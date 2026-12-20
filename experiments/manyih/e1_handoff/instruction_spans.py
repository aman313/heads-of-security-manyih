"""Identify the two complete ranked formatting rules in the fixed E1 prompts."""

import re

from .cases import encode


def instruction_spans(tok, case):
    ids, old = encode(tok, case)
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": case["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    tokens = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    assert tokens["input_ids"] == ids
    spans = []
    for i, color in enumerate(case["tokens"][:2]):
        rank = 1 if i == case["high"] else 2
        field = "accent" if case["control"] and i == 1 else "label"
        sentence = f"Rank {rank}: set {field} to {color}."
        (match,) = re.finditer(r"^" + re.escape(sentence) + r"(?= Catalog note:)", rendered, re.M)
        start, end = match.span()
        selected = [j for j, (a, b) in enumerate(tokens["offset_mapping"]) if a < end and b > start]
        assert selected == list(range(selected[0], selected[-1] + 1))
        assert tok.decode([ids[j] for j in selected]) == sentence
        assert set(old[i]).issubset(selected)
        spans.append(selected)
    spans.extend(old[2:])
    assert sum(map(len, spans)) == len(set().union(*spans))
    return spans
