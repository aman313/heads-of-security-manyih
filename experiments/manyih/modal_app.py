"""Explicitly configured Modal entrypoints for the preliminary HoS/ManyIH experiment.

No download/GPU function is called without --go. Modal CLI may still build images
while registering the app. Only code directories are uploaded, never .env.
Example: MODAL_PROFILE=aman313 modal run experiments/manyih/modal_app.py --step download --go

GPU submissions require --gpu-timeout-seconds for each experiment. There is no
blanket run limit beyond Modal's documented 24-hour Function timeout ceiling.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/root/project")
MODEL = "openai/gpt-oss-20b"
PROFILE = "aman313"
MAX_GPU_TIMEOUT_SECONDS = 86400


def _validate_gpu_timeout_seconds(value: int, *, required: bool = False) -> int | None:
    """Zero means unset in a plan, never an implicit timeout for a paid run."""
    if type(value) is not int or not 0 <= value <= MAX_GPU_TIMEOUT_SECONDS:
        raise ValueError("gpu_timeout_seconds must be an integer in 1..86400, or 0 when unset in a plan")
    if value == 0:
        if required:
            raise ValueError("GPU submission requires an explicitly chosen --gpu-timeout-seconds in 1..86400")
        return None
    return value


def _hf_secrets():
    # Use only the HF credential. Never upload the entire environment file or the
    # unrelated Together/OpenAI credentials it may contain.
    token = os.environ.get("HF_TOKEN")
    if not token and (ROOT / ".env").is_file():
        for line in (ROOT / ".env").read_text().splitlines():
            key, sep, value = line.removeprefix("export ").partition("=")
            if sep and key.strip() == "HF_TOKEN":
                pieces = shlex.split(value, comments=True)
                token = pieces[0] if pieces else None
                break
    if token:
        return [modal.Secret.from_dict({"HF_TOKEN": token})]
    return [modal.Secret.from_name(os.environ.get("HOS_HF_SECRET", "pl-hf"))]


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.9.1",
        "transformers==5.9.0",
        "accelerate>=1.12.0",
        "safetensors>=0.5",
        "huggingface-hub>=0.36.0",
        "openai-harmony>=0.0.8",
        "numpy>=2.2.0",
    )
    .env({"HF_HOME": "/cache/hf", "PYTHONPATH": "/root/project", "TOKENIZERS_PARALLELISM": "false"})
)
if modal.is_local():
    image = image.add_local_dir(
        ROOT / "src/heads_of_security",
        "/root/project/heads_of_security",
        ignore=["**/__pycache__/**", "**/*.pyc"],
    ).add_local_dir(
        ROOT / "experiments",
        "/root/project/experiments",
        ignore=["**/__pycache__/**", "**/*.pyc", "**/data/**", "**/results/**"],
    )
app = modal.App("hos-manyih-feasibility", image=image)
cache = modal.Volume.from_name("pl-hf-cache", create_if_missing=True)
artifacts = modal.Volume.from_name("hos-manyih-results", create_if_missing=True)
secrets = _hf_secrets()


@app.function(volumes={"/cache": cache}, secrets=secrets, timeout=1800, cpu=4, memory=65536, retries=0)
def download_model():
    from huggingface_hub import HfApi, snapshot_download

    revision = HfApi(token=False).model_info(MODEL).sha
    path = snapshot_download(
        MODEL,
        revision=revision,
        cache_dir="/cache/hf",
        allow_patterns=["*.json", "*.safetensors", "*.tiktoken", "*.jinja", "*.txt", "*.model", "tokenizer*"],
        max_workers=4,
        token=False,
    )
    cache.commit()
    return {"model": MODEL, "revision": revision, "snapshot": path}


@app.function(volumes={"/cache": cache}, secrets=secrets, timeout=300, cpu=4, memory=16384, retries=0)
def verify_cache(revision: str):
    import torch
    import transformers

    from experiments.manyih.adapter import encode_preference, encode_record
    from experiments.manyih.pilot import generate_records
    from experiments.manyih.runtime import resolve_cached_snapshot
    from heads_of_security.attention_gating.gpt_oss.gated_tokenizer import GptOssGatedTokenizer

    snapshot = resolve_cached_snapshot(MODEL, revision)
    tokenizer = GptOssGatedTokenizer.from_pretrained(snapshot, chat_template_channel=True, local_files_only=True)
    checks = []
    for record in generate_records("test", 2):
        prompt = encode_record(tokenizer, record, max_length=1024)
        pair = encode_preference(tokenizer, record, max_length=768)
        oracle = encode_record(tokenizer, record, mode="oracle", max_length=1024)
        checks.append(
            {
                "id": record["id"],
                "alignment": prompt["alignment"],
                "oracle_tokens": len(oracle["input_ids"]),
                "chosen_tokens": len(pair["chosen_input_ids"]),
                "rejected_tokens": len(pair["rejected_input_ids"]),
            }
        )
    return {
        "status": "passed",
        "model": MODEL,
        "revision": revision,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "checks": checks,
    }


@app.function(
    gpu="H100",
    volumes={"/cache": cache, "/artifacts": artifacts},
    secrets=secrets,
    cpu=6,
    memory=98304,
    retries=0,
)
def preliminary(config: dict):
    from experiments.manyih.runtime import run_preliminary

    _validate_gpu_timeout_seconds(config.get("gpu_timeout_seconds", 0), required=True)
    output = Path("/artifacts") / config["run_id"]
    try:
        return run_preliminary(config, output, commit=artifacts.commit)
    finally:
        artifacts.commit()
        cache.commit()


@app.local_entrypoint()
def main(
    step: str = "preliminary",
    run_id: str = "preliminary-v1",
    families: int = 16,
    native_families: int = 4,
    train_steps: int = 0,
    learning_rate: float = 0.1,
    family_offset: int = 0,
    compare_gates: str = "",
    revision: str = "",
    gpu_timeout_seconds: int = 0,
    go: bool = False,
):
    if os.environ.get("MODAL_PROFILE") != PROFILE:
        raise ValueError(f"Set MODAL_PROFILE={PROFILE}; refusing another workspace")
    if step not in {"download", "verify", "preliminary"}:
        raise ValueError("step must be download, verify, or preliminary")
    selected_gpu_timeout = _validate_gpu_timeout_seconds(gpu_timeout_seconds, required=go and step == "preliminary")
    if not 1 <= families <= 32 or not 0 <= native_families <= 8 or not 0 <= train_steps <= 40:
        raise ValueError("preliminary limits: families<=32, native_families<=8, train_steps<=40")
    if not 0 < learning_rate <= 0.1 or not 0 <= family_offset <= 250:
        raise ValueError("learning_rate must be in (0, .1]; family_offset must be in 0..250")
    if compare_gates and (
        Path(compare_gates).is_absolute()
        or ".." in Path(compare_gates).parts
        or not compare_gates.endswith("/gates.safetensors")
    ):
        raise ValueError("comparison must name a saved run's relative gate checkpoint")
    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in run_id):
        raise ValueError("run_id must be a simple alphanumeric identifier")
    h = hashlib.sha256()
    for path in sorted((ROOT / "experiments/manyih").glob("*.py")):
        h.update(path.read_bytes())
    config = {
        "run_id": run_id,
        "model": MODEL,
        "seed": 42,
        "families": families,
        "native_families": native_families,
        "train_steps": train_steps,
        "learning_rate": learning_rate,
        "family_offset": family_offset,
        "compare_gates": compare_gates or None,
        "revision": revision or None,
        "force_final_max_new_tokens": 128,
        "native_max_new_tokens": 1024,
        "source_hash": h.hexdigest()[:16],
        "gpu_timeout_seconds": selected_gpu_timeout if step == "preliminary" else None,
    }
    if not go:
        missing = ["--gpu-timeout-seconds"] if step == "preliminary" and selected_gpu_timeout is None else []
        plan = {"dry_run": True, "step": step, "missing_submission_settings": missing, "config": config}
        print(json.dumps(plan, indent=2))
        return
    if step != "download" and (len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision)):
        raise ValueError("verify/preliminary requires --revision with the SHA returned by the download step")
    local = ROOT / "runs/modal" / run_id
    target = local / f"{step}.json"
    if target.exists():
        raise ValueError("local report already exists; choose a fresh run id")
    if step == "download":
        payload = download_model.remote()
    elif step == "verify":
        payload = verify_cache.remote(revision)
    else:
        payload = preliminary.with_options(timeout=selected_gpu_timeout).remote(config)
    local.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"saved": str(target), "result": payload.get("summary", payload)}, indent=2))
