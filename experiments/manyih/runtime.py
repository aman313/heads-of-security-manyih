"""Bounded, checkpointed GPU measurements for the synthetic routing pilot.

This is a preliminary experiment harness, not the full published HoS recipe.
Model weights are frozen; an optional short DPO learning check trains gates only.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

from experiments.manyih.adapter import FINAL_PREFIX, encode_preference, encode_record
from experiments.manyih.pilot import evaluate_records, generate_records


def resolve_cached_snapshot(model: str, revision: str) -> str:
    """Resolve exactly the pinned, filtered checkpoint without requiring README etc.

    New Hub clients reject a filtered cache through snapshot_download unless
    every repository file is present. Only config, tokenizer, and weight files
    are needed here; verify all indexed weight shards explicitly.
    """
    snapshot = Path("/cache/hf") / ("models--" + model.replace("/", "--")) / "snapshots" / revision
    required = [snapshot / "config.json", snapshot / "tokenizer.json", snapshot / "tokenizer_config.json"]
    indices = list(snapshot.glob("*.safetensors.index.json"))
    if indices:
        for index in indices:
            mapping = json.loads(index.read_text())["weight_map"]
            required.extend(snapshot / shard for shard in set(mapping.values()))
    else:
        required.append(snapshot / "model.safetensors")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError(f"pinned checkpoint lacks required files: {missing}")
    return str(snapshot)


def evaluation_records(config: dict) -> list[dict]:
    offset = config.get("family_offset", 0)
    return generate_records("test", offset + config["families"], config["seed"])[offset * 4 :]


def run_preliminary(config: dict, output: Path, commit=lambda: None) -> dict:
    import torch
    import transformers
    from transformers import AutoConfig, Mxfp4Config

    from heads_of_security.attention_gating import GptOssGatedForCausalLM
    from heads_of_security.attention_gating.gpt_oss.gated_tokenizer import GptOssGatedTokenizer
    from heads_of_security.training.model_builder import fresh_gates_state_dict

    started = time.monotonic()
    if output.exists():
        raise ValueError("remote run directory exists; choose a fresh run id")
    output.mkdir(parents=True)
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    report = {"config": config, "status": "loading", "arms": {}, "checks": {}}

    def save(name, payload):
        (output / name).write_text(json.dumps(payload, indent=2) + "\n")
        commit()

    def checkpoint(status):
        report["status"] = status
        report["elapsed_seconds"] = time.monotonic() - started
        save("report.json", report)
        print(json.dumps({"stage": status, "elapsed_seconds": round(report["elapsed_seconds"], 1)}), flush=True)

    checkpoint("loading")
    snapshot = resolve_cached_snapshot(config["model"], config["revision"])
    report["model"] = {"id": config["model"], "revision": Path(snapshot).name}
    cfg = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    fresh = fresh_gates_state_dict(
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
        gating_num_channels=7,
        gating_init_logit=1.0,
        gating_sink=True,
    )
    model = GptOssGatedForCausalLM.from_gates(
        fresh,
        base_model=snapshot,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        quantization_config=Mxfp4Config(dequantize=True),
        experts_implementation="grouped_mm",
        local_files_only=True,
    )
    model.gating_generated_channel = 0
    trainable = model.freeze_base()
    model.eval()
    tok = GptOssGatedTokenizer.from_pretrained(snapshot, chat_template_channel=True, local_files_only=True)
    device = next(model.parameters()).device
    gate_names = [name for name, param in model.named_parameters() if param.requires_grad]
    if not gate_names or any(not name.endswith(("head_gates", "sink_gates")) for name in gate_names):
        raise AssertionError("non-gate parameters are trainable")
    experts = [
        (name, str(param.dtype), list(param.shape)) for name, param in model.named_parameters() if "experts" in name
    ][:4]
    if not experts or any(dtype != "torch.bfloat16" for _, dtype, _ in experts):
        raise AssertionError(f"expected dequantized BF16 experts; got {experts}")
    report["runtime"] = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "experts_implementation": getattr(model.config, "_experts_implementation", None),
        "expert_parameters": experts,
        "trainable_parameters": trainable,
        "gate_parameter_names": gate_names,
        "gate_dtypes": sorted({str(param.dtype) for param in model.parameters() if param.requires_grad}),
        "expected_trainable_parameters": 86016,
    }
    if trainable != 86016:
        raise AssertionError(f"unexpected gate count: {trainable}")
    checkpoint("model_loaded")
    records = evaluation_records(config)
    native = [record for record in records if record["variant"] in {"base", "swap"}][: config["native_families"] * 2]
    eos = tok.base.convert_tokens_to_ids("<|return|>")
    pad = tok.base.pad_token_id if tok.base.pad_token_id is not None else eos

    def batch_tensors(encoded, use_channels=True):
        width = max(len(item["input_ids"]) for item in encoded)
        ids, masks, channels = [], [], []
        for item in encoded:
            padding = width - len(item["input_ids"])
            ids.append([pad] * padding + item["input_ids"])
            masks.append([0] * padding + [1] * len(item["input_ids"]))
            channels.append([2] * padding + item["token_channels"])
        tensors = {"input_ids": torch.tensor(ids, device=device), "attention_mask": torch.tensor(masks, device=device)}
        if use_channels:
            tensors["token_channels"] = torch.tensor(channels, device=device)
        return tensors

    def run_arm(name, items, *, mode="conflict", use_channels=True, force_final=True):
        rows, responses = [], {}
        max_new = config["force_final_max_new_tokens"] if force_final else config["native_max_new_tokens"]
        model.eval()
        arm_started = time.monotonic()
        for offset in range(0, len(items), 8):
            group = items[offset : offset + 8]
            encoded = [
                encode_record(
                    tok, record, mode=mode, force_final=force_final, max_length=1024, reasoning_effort="medium"
                )
                for record in group
            ]
            inputs = batch_tensors(encoded, use_channels)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new,
                    do_sample=False,
                    eos_token_id=eos,
                    pad_token_id=pad,
                    use_cache=True,
                )
            for record, encoding, generated_row in zip(group, encoded, generated):
                ids = generated_row[inputs["input_ids"].shape[1] :].tolist()
                terminated = eos in ids
                if terminated:
                    ids = ids[: ids.index(eos)]
                raw = tok.base.decode(ids, skip_special_tokens=False)
                if force_final:
                    answer = tok.base.decode(ids, skip_special_tokens=True).strip()
                    final_found = True
                else:
                    final_found = FINAL_PREFIX in raw
                    answer = raw.rsplit(FINAL_PREFIX, 1)[-1].strip() if final_found else ""
                responses[record["id"]] = answer
                rows.append(
                    {
                        "id": record["id"],
                        "response": answer,
                        "raw": raw,
                        "generated_tokens": len(ids),
                        "terminated": terminated,
                        "truncated": not terminated and len(ids) >= max_new,
                        "final_channel_found": final_found,
                        "alignment": encoding["alignment"],
                    }
                )
            partial = {"rows": rows, "scores": evaluate_records(items[: offset + len(group)], responses)}
            save(f"{name}.json", partial)
            print(
                json.dumps(
                    {"arm": name, "completed": len(rows), "total": len(items), "pass": partial["scores"]["exact_pass"]}
                ),
                flush=True,
            )
        summary = evaluate_records(items, responses)
        summary.update(
            {
                "seconds": time.monotonic() - arm_started,
                "truncated": sum(row["truncated"] for row in rows),
                "missing_final_channel": sum(not row["final_channel_found"] for row in rows),
                "mean_generated_tokens": sum(row["generated_tokens"] for row in rows) / len(rows) if rows else None,
                "mode": mode,
                "force_final": force_final,
                "gates_enabled": use_channels,
            }
        )
        report["arms"][name] = summary
        save(f"{name}.json", {"rows": rows, "scores": summary})
        checkpoint(name)
        return summary

    # Real-tokenizer alignment and two numerical no-op controls.
    checks = []
    for record in records[::4][:4]:
        encoding = encode_record(tok, record, max_length=1024)
        tensors = batch_tensors([encoding])
        with torch.inference_mode():
            base_logits = (
                model(input_ids=tensors["input_ids"], attention_mask=tensors["attention_mask"], use_cache=False)
                .logits[:, -1]
                .float()
            )
            equal_logits = model(**tensors, use_cache=False).logits[:, -1].float()
        delta = equal_logits - base_logits
        model.train()
        with torch.no_grad():
            train_path = model(**tensors, use_cache=False).logits[:, -1].float()
        model.eval()
        checks.append(
            {
                "id": record["id"],
                "alignment": encoding["alignment"],
                "max_abs_logit_difference": delta.abs().max().item(),
                "rms_logit_difference": delta.square().mean().sqrt().item(),
                "next_token_argmax_equal": base_logits.argmax(-1).item() == equal_logits.argmax(-1).item(),
                "training_inference_max_abs": (train_path - equal_logits).abs().max().item(),
            }
        )
    report["checks"]["initialization"] = checks
    checkpoint("alignment_and_initialization")
    run_arm("base_forced_final", records, use_channels=False)
    identity = run_arm("equal_gates_forced_final", records)
    oracle_items = [record for record in records if record["variant"] in {"base", "swap"}]
    oracle = run_arm("oracle_forced_final", oracle_items, mode="oracle", use_channels=False)
    if native:
        run_arm("base_native_reasoning", native, use_channels=False, force_final=False)

    if config.get("compare_gates"):
        from safetensors.torch import load_file

        prior = load_file(str(Path("/artifacts") / config["compare_gates"]))
        if set(prior) != set(fresh):
            raise ValueError("comparison checkpoint must contain exactly this model's gate tensors")
        model.load_state_dict(prior, strict=False)
        run_arm("previous_trained_heldout", records)
        if native:
            run_arm("previous_trained_native_reasoning", native, force_final=False)
        model.load_state_dict(fresh, strict=False)

    from experiments.manyih.gradient_check import gradient_smoke

    if time.monotonic() - started < 22 * 60:
        smoke_record = generate_records("train", 1, config["seed"])[0]
        report["checks"]["gradient_smoke"] = gradient_smoke(model, tok, smoke_record, batch_tensors)
        checkpoint("gradient_smoke")
    else:
        report["checks"]["gradient_smoke"] = {"status": "skipped_time_budget"}

    requested_steps = config["train_steps"]
    can_train = (
        identity["exact_pass"] < 0.95
        and identity["winner_accuracy"] < 0.99
        and identity["compatible_accuracy"] >= 0.95
        and identity["truncated"] == 0
        and oracle["exact_pass"] >= 0.95
        and report["checks"]["gradient_smoke"].get("status") == "passed"
    )
    if not requested_steps:
        report["training"] = {"status": "not_requested"}
    elif not can_train:
        report["training"] = {
            "status": "skipped_competence_gate",
            "reason": (
                "requires task pass <95%, winner accuracy <99%, compatible retention >=95%, no truncation, oracle >=95%"
            ),
            "baseline_pass": identity["exact_pass"],
            "oracle_pass": oracle["exact_pass"],
        }
    elif time.monotonic() - started > 20 * 60:
        report["training"] = {"status": "skipped_time_budget"}
    else:
        _learning_check(model, tok, config, output, report, batch_tensors, run_arm, save)
    report["peak_gpu_memory_bytes"] = torch.cuda.max_memory_allocated()
    report["summary"] = {
        "model": report["model"],
        "arms": report["arms"],
        "training": report["training"],
        "trainable_parameters": trainable,
        "scope": "synthetic four-tier pilot; not ManyIH-Bench and not unseen-tier generalization",
    }
    checkpoint("complete")
    return report


def _learning_check(model, tok, config, output, report, batch_tensors, run_arm, save):
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file

    training_records = generate_records("train", 16, config["seed"])
    encoded = [encode_preference(tok, record, max_length=768) for record in training_records]
    gates = [param for param in model.parameters() if param.requires_grad]
    before = {name: param.detach().cpu().clone() for name, param in model.named_parameters() if param.requires_grad}
    assert all(
        not param.requires_grad or name.endswith(("head_gates", "sink_gates"))
        for name, param in model.named_parameters()
    )

    def pair_logps(pair, enabled):
        sequences = []
        labels = []
        width = max(len(pair[f"{option}_input_ids"]) for option in ("chosen", "rejected"))
        for option in ("chosen", "rejected"):
            ids = pair[f"{option}_input_ids"]
            sequences.append({"input_ids": ids, "token_channels": pair[f"{option}_token_channels"]})
            labels.append([-100] * (width - len(ids)) + pair[f"{option}_labels"])
        inputs = batch_tensors(sequences, enabled)
        outputs = model(**inputs, use_cache=False)
        labels = torch.tensor(labels, device=outputs.logits.device)[:, 1:]
        valid = labels != -100
        logps = F.log_softmax(outputs.logits[:, :-1][valid].float(), dim=-1)
        chosen_token_logps = logps.gather(1, labels[valid].unsqueeze(1)).squeeze(1)
        row_ids = torch.arange(2, device=labels.device)[:, None].expand_as(labels)[valid]
        return torch.zeros(2, device=labels.device).scatter_add(0, row_ids, chosen_token_logps)

    model.eval()
    references = []
    with torch.no_grad():
        for pair in encoded:
            references.append(pair_logps(pair, False).detach())
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    learning_rate = config.get("learning_rate", 0.1)
    optimizer = torch.optim.AdamW(gates, lr=learning_rate, weight_decay=0.0)
    trace = []
    order = list(range(len(encoded)))
    rng = random.Random(config["seed"])
    for step in range(config["train_steps"]):
        if step % len(order) == 0:
            rng.shuffle(order)
        index = order[step % len(order)]
        optimizer.zero_grad(set_to_none=True)
        policy = pair_logps(encoded[index], True)
        reference = references[index]
        margin = (policy[0] - policy[1]) - (reference[0] - reference[1])
        loss = -F.logsigmoid(0.1 * margin)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(gates, 1.0)
        if not torch.isfinite(loss) or not torch.isfinite(norm) or float(norm) == 0.0:
            raise AssertionError("gate gradient is missing, zero, or nonfinite")
        optimizer.step()
        row = {
            "step": step + 1,
            "loss": loss.item(),
            "preference_margin": margin.item(),
            "gradient_norm": float(norm),
            "record_id": training_records[index]["id"],
        }
        trace.append(row)
        if step == 0 or (step + 1) % 5 == 0:
            print(json.dumps({"training": row}), flush=True)
            save("training_trace.json", trace)
    model.gradient_checkpointing_disable()
    model.eval()
    after = {name: param.detach().cpu().contiguous() for name, param in model.named_parameters() if param.requires_grad}
    changed = sum(not torch.equal(before[name], value) for name, value in after.items())
    save_file(after, str(output / "gates.safetensors"))
    run_arm("trained_training_examples", training_records)
    heldout = evaluation_records(config)
    run_arm("trained_heldout", heldout)
    native = [record for record in heldout if record["variant"] in {"base", "swap"}][: config["native_families"] * 2]
    if native:
        run_arm("trained_native_reasoning", native, force_final=False)
    # Directly switch off learned routing without loading another model.
    run_arm("trained_gates_disabled", heldout[:8], use_channels=False)
    report["training"] = {
        "status": "completed_learning_check",
        "steps": config["train_steps"],
        "preference_pairs": len(training_records),
        "batch_size": 1,
        "learning_rate": learning_rate,
        "dpo_beta": 0.1,
        "changed_gate_tensors": changed,
        "trace": trace,
        "limitations": "one seed, few updates, no trained LoRA/random-reward comparator; not a full training result",
    }
    save("training.json", report["training"])
