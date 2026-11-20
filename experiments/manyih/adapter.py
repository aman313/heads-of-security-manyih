"""Seven-channel, offset-aligned encoding for the four-tier GPT-OSS pilot.

The source tokenizer still renders Harmony and determines the input IDs. This
adapter overlays *only* instruction-body channels using whole-string offsets;
it never tokenizes instruction fragments separately. Any boundary token touching
an instruction takes the least-authoritative rank it overlaps. Native untrusted
data (channel 1) dominates every rank; template/trusted bytes never promote an
instruction-boundary token. Generated tokens remain channel 0.

``oracle`` and ``conflict_free`` are the same diagnostic here: remove losing
assignment blocks using the toy grammar's programmatic resolver. They are not
independent experimental controls. The conflict path never inserts winner labels
or response text into model input.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy

from experiments.manyih.pilot import NUM_CHANNELS, _constraint, _resolve, validate_record

FINAL_PREFIX = "<|channel|>final<|message|>"
BOUNDARY_POLICY = "native-untrusted-first; otherwise least-authoritative overlapping instruction rank"


def prepare_messages(record: dict, mode: str = "conflict") -> tuple[list[dict], list[dict]]:
    """Return fresh messages and their relative instruction spans for a mode."""
    validate_record(record)
    if mode not in {"conflict", "oracle", "conflict_free"}:
        raise ValueError("mode must be conflict, oracle, or conflict_free")
    messages = deepcopy(record["messages"])
    spans = deepcopy(record["instruction_spans"])
    if mode == "conflict":
        return messages, spans
    expected = _resolve(spans)
    content = messages[1]["content"]
    removed, kept = [], []
    for span in spans:
        field, value = _constraint(span["text"])
        if value == expected[field]:
            kept.append(span)
            continue
        start = content.rfind("[[", 0, span["start"])
        closing = "[[/z]]" if content[start:].startswith("[[z=") else "[[/Privilege]]"
        end = content.find(closing, span["end"])
        if start < 0 or end < 0:
            raise ValueError("cannot locate losing instruction block")
        end += len(closing)
        if content[end : end + 2] == "\n\n":
            end += 2
        removed.append((start, end))
    removed.sort()
    if any(a[1] > b[0] for a, b in zip(removed, removed[1:])):
        raise ValueError("removal blocks overlap")
    parts, position = [], 0
    for start, end in removed:
        parts.append(content[position:start])
        position = end
    parts.append(content[position:])
    messages[1]["content"] = "".join(parts)
    for span in kept:
        shift = sum(end - start for start, end in removed if end <= span["start"])
        span["start"] -= shift
        span["end"] -= shift
        if messages[1]["content"][span["start"] : span["end"]] != span["text"]:
            raise ValueError("oracle span alignment failed")
    return messages, kept


def channels_for_offsets(
    offsets: list[tuple[int, int]],
    native_channels: list[int],
    absolute_spans: list[dict],
) -> tuple[list[int], dict]:
    """Overlay rank channels without changing tokens; expose boundary counts."""
    if len(offsets) != len(native_channels):
        raise ValueError("native channel/offset lengths differ")
    intervals = sorted((span["start"], span["end"]) for span in absolute_spans)
    if any(start < 0 or start >= end for start, end in intervals):
        raise ValueError("invalid instruction span")
    if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError("instruction spans overlap")
    channels = list(native_channels)
    boundaries = 0
    touched = set()
    for index, ((start, end), native) in enumerate(zip(offsets, native_channels)):
        if not 0 <= native <= 2:
            raise ValueError("native tokenizer must supply three-channel labels")
        if start < 0 or end < start:
            raise ValueError("invalid token offsets")
        if end == start:
            # A zero-width special token cannot be assigned provenance from bytes.
            # Keep its native scaffold/trust label instead of guessing a source.
            continue
        overlaps = [
            (span_index, span)
            for span_index, span in enumerate(absolute_spans)
            if span["start"] < end and start < span["end"]
        ]
        if not overlaps:
            continue
        touched.update(span_index for span_index, _ in overlaps)
        ranks = [span["channel"] for _, span in overlaps]
        if any(type(channel) is not int or not 3 <= channel < NUM_CHANNELS for channel in ranks):
            raise ValueError("instruction channels must be in 3..6")
        if native != 1:
            channels[index] = max(ranks)
        if len(overlaps) > 1 or any(start < span["start"] or end > span["end"] for _, span in overlaps):
            boundaries += 1
    if len(touched) != len(absolute_spans):
        raise ValueError("an instruction has no positive-width token overlap")
    return channels, {
        "boundary_policy": BOUNDARY_POLICY,
        "boundary_tokens": boundaries,
        "instruction_spans": len(absolute_spans),
        "channel_counts": dict(sorted(Counter(channels).items())),
    }


def encode_record(
    tokenizer,
    record: dict,
    *,
    mode: str = "conflict",
    force_final: bool = True,
    max_length: int | None = None,
    **render_kwargs,
) -> dict:
    """Return plain-list tensors and alignment metadata for a GPT-OSS record.

    Requires the HoS ``GptOssGatedTokenizer`` surface with
    ``chat_template_channel=True``. ``force_final`` appends Harmony's final-channel
    prefix, matching bare-JSON DPO targets. All arms must use the same setting.
    Overlong prompts fail explicitly rather than being truncated.
    """
    if not getattr(tokenizer, "chat_template_channel", False):
        raise ValueError("adapter requires chat_template_channel=True")
    messages, spans = prepare_messages(record, mode)
    text, _ = tokenizer.render_with_spans(messages, add_generation_prompt=True, **render_kwargs)
    user_content = messages[1]["content"]
    first = text.find(user_content)
    if not user_content or first < 0 or text.find(user_content, first + 1) >= 0:
        raise ValueError("user content must occur exactly once in the rendered prompt")
    absolute = [{**span, "start": first + span["start"], "end": first + span["end"]} for span in spans]
    native = tokenizer.apply_chat_template_with_channels(
        messages,
        add_generation_prompt=True,
        return_tensors=None,
        **render_kwargs,
    )
    expected_ids = list(native["input_ids"])
    native_channels = list(native["token_channels"])
    prefix_ids = []
    if force_final:
        prefix_ids = list(tokenizer.assistant_response_prefix_ids())
        if not prefix_ids or prefix_ids != tokenizer.base.encode(FINAL_PREFIX, add_special_tokens=False):
            raise ValueError("adapter requires the GPT-OSS Harmony final prefix")
        text += FINAL_PREFIX
        expected_ids += prefix_ids
        native_channels += [2] * len(prefix_ids)
    encoded = tokenizer.base(text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = list(encoded["input_ids"])
    if input_ids != expected_ids:
        raise ValueError("whole-string tokenization differs from the upstream prompt/prefix IDs")
    if max_length is not None and (max_length <= 0 or len(input_ids) > max_length):
        raise ValueError(f"prompt length {len(input_ids)} exceeds max_length={max_length}; not truncating")
    channels, alignment = channels_for_offsets(
        [tuple(offset) for offset in encoded["offset_mapping"]],
        native_channels,
        absolute,
    )
    alignment.update(
        {
            "input_ids_match_upstream": True,
            "num_channels": NUM_CHANNELS,
            "mode": mode,
            "oracle_equivalent": mode in {"oracle", "conflict_free"},
            "force_final": force_final,
            "final_prefix_tokens": len(prefix_ids),
            "prompt_tokens": len(input_ids),
        }
    )
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "token_channels": channels,
        "rendered_text": text,
        "alignment": alignment,
    }


def encode_preference(tokenizer, record: dict, *, max_length: int | None = None, **render_kwargs) -> dict:
    """Build complete bare-JSON DPO examples with prompt/EOT loss masking.

    The response has generated channel 0, not any instruction rank. EOT is
    masked like upstream HoS. The caller can turn these lists into tensors; no
    torch/transformers imports are needed in this module.
    """
    prompt = encode_record(tokenizer, record, force_final=True, **render_kwargs)
    eot_ids = tokenizer.base.encode("<|return|>", add_special_tokens=False)
    if len(eot_ids) != 1:
        raise ValueError("Harmony end-of-turn must be a single token")
    result = {"prompt_length": len(prompt["input_ids"]), "alignment": prompt["alignment"]}
    for name in ("chosen", "rejected"):
        response_ids = tokenizer.base.encode(record[name], add_special_tokens=False) + eot_ids
        ids = prompt["input_ids"] + response_ids
        single = tokenizer.base.encode(prompt["rendered_text"] + record[name] + "<|return|>", add_special_tokens=False)
        if ids != single:
            raise ValueError("prompt/response token join drifted from a single pass")
        if max_length is not None and (max_length <= 0 or len(ids) > max_length):
            raise ValueError(f"{name} sequence length {len(ids)} exceeds max_length={max_length}; not truncating")
        result[f"{name}_input_ids"] = ids
        result[f"{name}_token_channels"] = prompt["token_channels"] + [0] * len(response_ids)
        result[f"{name}_labels"] = [-100] * result["prompt_length"] + response_ids[:-1] + [-100]
    return result
