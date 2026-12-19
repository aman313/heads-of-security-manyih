"""Run only inside a uniquely reserved GPU sandbox with the pinned NNceptor hook installed."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from .storage import commit_manifest

MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
CONTROL = Path("/tmp/manyih-phase5-control.json")


def select_capture(folder, prompt_length, replay, spans):
    tmp = CONTROL.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {
                "folder": str(folder.resolve()),
                "prompt_length": prompt_length,
                "replay": replay,
                "span_columns": {s["style"]: s["primary"] for s in spans},
            }
        )
    )
    tmp.replace(CONTROL)


def traced(model, ids, steps):
    from unittest.mock import patch

    out = []
    engine = model.vllm_entrypoint
    generate = engine.generate

    def record(*args, **kwargs):
        responses = generate(*args, **kwargs)
        out.extend(responses)
        return responses

    # A short sequence can park the trace iterator. The synchronous engine still
    # returns its normal RequestOutput independently of that mediator.
    attn = model.language_model.model.layers[11].self_attn.attn
    with patch.object(engine, "generate", record):
        with model.trace(temperature=0.0, max_tokens=steps, stop_token_ids=[248044]) as tracer:
            with tracer.invoke(ids):
                for step in tracer.iter[:]:
                    attn.kernel.probs(query=-1, key=0)
    if len(out) != 1 or list(out[0].prompt_token_ids) != ids:
        raise ValueError("Unexpected engine response association")
    return out[0].outputs[0]


def run(bundle, model_path, destination, volume_name, revision, recover_from=None):
    from importlib.metadata import version

    from nnsight.modeling.vllm import VLLM
    from tokenizers import Tokenizer

    src = json.loads(bundle.read_bytes())
    prov = src["provenance"]
    if prov["model_revision"] != MODEL_REVISION or version("vllm") != prov["vllm"]:
        raise ValueError("Unexpected checkpoint/backend")
    if len(revision) != 40 or len(src["cases"]) != 5:
        raise ValueError("Full code revision and five frozen rows required")
    tokfile = model_path / "tokenizer.json"
    if hashlib.sha256(tokfile.read_bytes()).hexdigest() != prov["tokenizer_sha256"]:
        raise ValueError("Unexpected tokenizer")
    tok = Tokenizer.from_file(str(tokfile))
    special = [int(k) for k, v in tok.get_added_tokens_decoder().items() if v.special]
    close = tok.token_to_id("</think>")
    cfg = json.loads((model_path / "config.json").read_bytes())
    destination.mkdir(parents=False, exist_ok=False)

    def flush_mount():
        subprocess.run(["sync", "-f", str(destination)], check=True)

    kwargs = dict(
        dtype="bfloat16",
        max_model_len=40600,
        max_num_batched_tokens=40600,
        max_num_seqs=2,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        compilation_config={"cudagraph_mode": "PIECEWISE"},
        disable_cascade_attn=True,
        gpu_memory_utilization=0.86,
        attention_config={"backend": "FLASH_ATTN"},
        limit_mm_per_prompt={"image": 0, "video": 0},
        generation_config="vllm",
    )
    model = VLLM(
        str(model_path), taps=["language_model.model.layers.11.self_attn.attn.kernel"], dispatch=True, **kwargs
    )
    for row in src["cases"]:
        folder = destination / row["key"]
        folder.mkdir()
        prompt = row["ids"]
        if not tok.decode(prompt[-10:], skip_special_tokens=False).endswith("<think>\n"):
            raise ValueError("Prompt lacks its frozen thinking prefill")
        (folder / "incomplete.json").write_text(
            json.dumps({"status": "incomplete", "key": row["key"], "commit": revision})
        )
        flush_mount()
        old = recover_from / row["key"] if recover_from is not None else None
        if old is not None and old.exists():
            if not (old / "completion.json").is_file():
                raise RuntimeError("Prior attempt is ambiguous; do not generate again")
            for file in list(old.glob("*.npy")) + [old / "completion.json"]:
                shutil.copyfile(file, folder / file.name)
            completed = json.loads((folder / "completion.json").read_bytes())
            ids, finish = completed["ids"], completed["finish"]
        else:
            select_capture(folder, len(prompt), False, row["span_records"])
            result = traced(model, prompt, 5000)
            ids, finish = list(result.token_ids), result.finish_reason
            if not 0 < len(ids) <= 5000 or finish not in {"length", "stop"}:
                raise ValueError("Invalid response")
            (folder / "completion.json").write_text(json.dumps({"ids": ids, "finish": finish}))
            flush_mount()
        select_capture(folder, len(prompt), True, row["span_records"])
        try:
            traced(model, prompt + ids, 1)  # teacher-forced final query; discard the prediction
        except Exception as exc:
            # Preserve the actual response and continue the frozen sample when only its
            # forensic replay fails. Never silently substitute reconstructed data.
            (folder / "replay-error.json").write_text(
                json.dumps({"type": type(exc).__name__, "message": str(exc)[:800]})
            )
            flush_mount()
            continue
        receipt = json.loads((folder / "capture-receipt.json").read_bytes())
        if receipt["generated_rows"] != len(ids):
            raise ValueError("Incomplete query capture")
        manifest = dict(
            schema=1,
            status="complete",
            layer=11,
            key=row["key"],
            task=row["task"],
            prompt_ids=prompt,
            generated_ids=ids,
            finish=finish,
            close_id=close,
            special_ids=special,
            q_heads=16,
            kv_heads=4,
            head_dim=256,
            head_to_kv=[i // 4 for i in range(16)],
            q_position_start=len(prompt),
            k_position_start=0,
            mask="dense_causal_unpadded",
            dtypes={"q": "bf16 little-endian bits", "k": "bf16 little-endian bits", "lse": "float32"},
            terminal_query_source="live"
            if receipt["live_generated_query_count"] == len(ids)
            else "same-ID prefill replay",
            spans={s["style"]: s["primary"] for s in row["span_records"]},
            span_records=row["span_records"],
            conflicts=row["conflicts"],
            provenance=prov,
            code_commit=revision,
            volume=volume_name,
            model_config=cfg,
            engine_config=kwargs,
            sampling={"temperature": 0.0, "max_tokens": 5000, "explicit_stop_token_ids": [248044]},
            installed_versions={n: version(n) for n in ("vllm", "tokenizers", "torch", "transformers", "nnsight")},
            **receipt,
        )
        commit_manifest(folder, manifest, flush_mount)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "model_path", "destination"):
        p.add_argument(name, type=Path)
    p.add_argument("volume_name")
    p.add_argument("revision")
    p.add_argument("--recover-from", type=Path)
    a = p.parse_args()
    run(a.bundle, a.model_path, a.destination, a.volume_name, a.revision, a.recover_from)
