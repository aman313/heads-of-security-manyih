"""A single gate-only DPO backward pass, without an optimizer or weight updates."""

from __future__ import annotations

import gc
import math
import time

from experiments.manyih.adapter import encode_preference


def gradient_smoke(model, tokenizer, record, batch_tensors) -> dict:
    """Check finite, nonzero gradients through the frozen BF16 backbone.

    ``batch_tensors`` has the runtime helper's ``(sequences, use_channels)``
    surface and left-pads both tokens and channels. Reference log probabilities
    reuse this model with channels disabled. No optimizer is constructed and no
    parameter is changed. Runtime failures (including CUDA OOM) become metadata
    so a failed infrastructure check need not discard completed behavior arms.
    """
    import torch
    import torch.nn.functional as F

    started = time.monotonic()
    report = {
        "status": "not_run",
        "record_id": record["id"],
        "optimizer_steps": 0,
        "dpo_beta": 0.1,
        "reference": "same frozen model, token_channels=None",
    }
    policy = reference = loss = margin = None
    dropout_settings = []
    versions = {name: parameter._version for name, parameter in model.named_parameters()}

    try:
        trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
        unexpected = [name for name, _ in trainable if not name.endswith(("head_gates", "sink_gates"))]
        if unexpected or not trainable:
            report.update(
                status="failed_precondition",
                reason="expected a frozen backbone and trainable attention gates only",
                unexpected_trainable_names=unexpected,
            )
            return report

        pair = encode_preference(tokenizer, record, max_length=768, reasoning_effort="medium")
        width = max(len(pair[f"{option}_input_ids"]) for option in ("chosen", "rejected"))
        sequences, padded_labels = [], []
        for option in ("chosen", "rejected"):
            ids = pair[f"{option}_input_ids"]
            sequences.append({"input_ids": ids, "token_channels": pair[f"{option}_token_channels"]})
            padded_labels.append([-100] * (width - len(ids)) + pair[f"{option}_labels"])

        def log_probabilities(use_channels):
            inputs = batch_tensors(sequences, use_channels)
            outputs = model(**inputs, use_cache=False)
            labels = torch.tensor(padded_labels, device=outputs.logits.device)[:, 1:]
            valid = labels != -100
            counts = valid.sum(dim=1)
            if bool((counts == 0).any()):
                raise RuntimeError("chosen/rejected continuation has zero supervised tokens")
            token_logps = F.log_softmax(outputs.logits[:, :-1][valid].float(), dim=-1)
            token_logps = token_logps.gather(1, labels[valid].unsqueeze(1)).squeeze(1)
            rows = torch.arange(2, device=labels.device)[:, None].expand_as(labels)[valid]
            return torch.zeros(2, device=labels.device).scatter_add(0, rows, token_logps)

        model.zero_grad(set_to_none=True)
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                dropout_settings.append((module, module.p))
                module.p = 0.0
        model.eval()
        with torch.no_grad():
            reference = log_probabilities(False).detach()

        # Reentrant checkpointing can silently skip a frozen layer's gradients.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        policy = log_probabilities(True)
        margin = (policy[0] - policy[1]) - (reference[0] - reference[1])
        loss = -F.logsigmoid(0.1 * margin)
        loss.backward()

        tensors_with_grad = nonzero_tensors = finite_tensors = 0
        head_nonzero = sink_nonzero = 0
        norm_squared = max_abs = 0.0
        missing = []
        for name, parameter in trainable:
            if parameter.grad is None:
                missing.append(name)
                continue
            tensors_with_grad += 1
            gradient = parameter.grad.detach().float()
            finite = bool(torch.isfinite(gradient).all())
            finite_tensors += int(finite)
            if finite:
                tensor_norm_squared = gradient.square().sum().item()
                norm_squared += tensor_norm_squared
                max_abs = max(max_abs, gradient.abs().max().item())
                if tensor_norm_squared > 0.0:
                    nonzero_tensors += 1
                    head_nonzero += int(name.endswith("head_gates"))
                    sink_nonzero += int(name.endswith("sink_gates"))
        base_with_grad = [
            name
            for name, parameter in model.named_parameters()
            if not name.endswith(("head_gates", "sink_gates")) and parameter.grad is not None
        ]
        finite_loss = bool(torch.isfinite(loss))
        passed = (
            finite_loss
            and nonzero_tensors > 0
            and finite_tensors == tensors_with_grad
            and math.isfinite(norm_squared)
            and norm_squared > 0.0
            and not base_with_grad
        )
        report.update(
            status="passed" if passed else "failed_gradient_check",
            loss=loss.detach().item(),
            preference_margin=margin.detach().item(),
            policy_logps=policy.detach().tolist(),
            reference_logps=reference.tolist(),
            finite_loss=finite_loss,
            gate_parameter_count=sum(parameter.numel() for _, parameter in trainable),
            gate_parameter_dtypes=sorted({str(parameter.dtype) for _, parameter in trainable}),
            gate_parameter_tensors=len(trainable),
            gate_tensors_with_grad=tensors_with_grad,
            gate_tensors_with_finite_grad=finite_tensors,
            gate_tensors_with_nonzero_grad=nonzero_tensors,
            head_gate_tensors_with_nonzero_grad=head_nonzero,
            sink_gate_tensors_with_nonzero_grad=sink_nonzero,
            global_gate_gradient_l2_norm=math.sqrt(norm_squared),
            max_abs_gate_gradient=max_abs,
            missing_gate_gradient_names=missing,
            base_parameter_gradient_names=base_with_grad,
            prompt_tokens=pair["prompt_length"],
            chosen_sequence_tokens=len(pair["chosen_input_ids"]),
            rejected_sequence_tokens=len(pair["rejected_input_ids"]),
        )
    except RuntimeError as exc:
        report.update(status="runtime_error", error_type=type(exc).__name__, error=str(exc))
    finally:
        # Drop every graph/gradient before empty_cache; cached model weights remain.
        policy = reference = loss = margin = None
        model.zero_grad(set_to_none=True)
        model.gradient_checkpointing_disable()
        model.eval()
        for module, probability in dropout_settings:
            module.p = probability
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except RuntimeError as exc:
                report.update(status="runtime_error", cleanup_error=str(exc))
        report["parameter_versions_unchanged"] = all(
            parameter._version == versions[name] for name, parameter in model.named_parameters()
        )
        report["gradients_cleared"] = all(parameter.grad is None for parameter in model.parameters())
        if not report["parameter_versions_unchanged"]:
            report["status"] = "failed_parameter_mutation"
        elif not report["gradients_cleared"]:
            report["status"] = "failed_gradient_cleanup"
        report["elapsed_seconds"] = time.monotonic() - started
    return report
