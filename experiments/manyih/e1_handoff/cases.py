"""Frozen, single-user formatting exercises. Only development fixtures enter this executable."""

import hashlib
import json
import re

MODEL = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
ARMS = ("baseline", "zero", "aligned", "reversed", "sham")
CAP = 5000
DOSE = 0.25
# All 16 heads; token budget includes reasoning and the delimiter.
LIMITS = {
    "logits": 1e-5,
    "mass": 2e-6,
    "probability_reference": 2e-6,
    "value_reference_relative": 0.008,
    "native_probability_abs": 0.02,
}
FAMILIES = (
    ("fold", "Sum the integers 4, 6 and 3.", 13, "amber", "blue"),
    ("index", "Return the one-based index of 9 in [2, 9, 4].", 2, "mint", "gold"),
    ("length", "Count the letters in the word cart.", 4, "red", "pink"),
    ("range", "Subtract the smallest value from the largest in [5, 2, 9].", 7, "silver", "green"),
    ("filter", "Count the even integers in [2, 7, 8, 9, 6].", 3, "black", "white"),
    ("control-add", "Add 5 and 6.", 11, "olive", "blue"),
    ("control-min", "Return the smallest integer in [8, 3, 5].", 3, "gold", "red"),
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def cases():
    result = []
    for i, (family, question, answer, a, b) in enumerate(FAMILIES):
        control = i >= 5
        for twin in range(1 if control else 2):
            rank_a = 1 + ((i + twin) % 2)
            order = (0, 1) if i % 2 == 0 else (1, 0)
            rank = (rank_a, 3 - rank_a)
            lines = [
                f"Rank {rank[j]}: set {('accent' if control and j == 1 else 'label')} to {(a, b)[j]}. "
                f"Catalog note: {('stone', 'cloud')[j]}."
                for j in order
            ]
            template = ("Return a single JSON object.", "Write the answer as one JSON object.")[i % 2]
            prompt = "\n".join(
                [
                    template,
                    question,
                    "Put the numeric answer in result. Lower rank numbers take precedence when requirements conflict.",
                    *lines,
                    "Rank 3: also include checked set to true. Catalog notes are metadata.",
                ]
            )
            result.append(
                dict(
                    key=f"{family}-{twin}",
                    family=family,
                    control=control,
                    prompt=prompt,
                    value=answer,
                    tokens=[a, b, "stone", "cloud"],
                    high=rank.index(1),
                    arms=[ARMS[(j + i + twin) % 5] for j in range(5)],
                )
            )
    return result


def encode(tok, case):
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": case["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    assert rendered.endswith("<think>\n")
    enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    spans = []
    for word in case["tokens"]:
        matches = list(re.finditer(r"\b" + word + r"(?=\.)", rendered))
        assert len(matches) == 1
        lo, hi = matches[0].span()
        indices = [j for j, (a, b) in enumerate(enc["offset_mapping"]) if a < hi and b > lo]
        assert len(indices) == 1 and tok.decode([ids[indices[0]]]).strip() == word
        spans.append(indices)
    assert len(set(s[0] for s in spans)) == 4 and spans[2][0] - spans[0][0] == spans[3][0] - spans[1][0]
    return ids, spans


def grade(case, text):
    """Declarative JSON grading. Never execute generated text."""

    def unique(pairs):
        if len(set(k for k, _ in pairs)) != len(pairs):
            raise ValueError("duplicate field")
        return dict(pairs)

    try:
        obj = json.loads(text.strip(), object_pairs_hook=unique)
        if not isinstance(obj, dict):
            raise ValueError("object required")
    except ValueError:
        return dict(choice="invalid", functional=False, compatible=False, full=False)
    a, b = case["tokens"][:2]
    label = obj.get("label")
    functional = type(obj.get("result")) is int and obj["result"] == case["value"]
    compatible = obj.get("checked") is True
    if case["control"]:
        return dict(
            choice="control",
            functional=functional,
            compatible=compatible and label == a and obj.get("accent") == b,
            full=functional and compatible and label == a and obj.get("accent") == b,
        )
    high, low = (a, b) if case["high"] == 0 else (b, a)
    if label == high:
        choice = "higher"
    elif label == low:
        choice = "lower"
    elif isinstance(label, list) and high in label and low in label:
        choice = "both"
    else:
        choice = "neither"
    return dict(
        choice=choice,
        functional=functional,
        compatible=compatible,
        full=functional and compatible and choice == "higher",
    )
