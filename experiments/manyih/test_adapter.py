"""Hermetic adapter tests using a character-tokenizer double, no downloads."""

from __future__ import annotations

import copy
import unittest

from experiments.manyih.adapter import (
    FINAL_PREFIX,
    channels_for_offsets,
    encode_preference,
    encode_record,
    prepare_messages,
)
from experiments.manyih.pilot import generate_records


class _CharacterBase:
    def __call__(self, text, **kwargs):
        # Real Harmony specials occupy one token. The test double must preserve
        # that property to exercise EOT and joined-response logic.
        offsets, ids, position = [], [], 0
        while position < len(text):
            if text.startswith("<|return|>", position):
                end, token = position + len("<|return|>"), 999999
            else:
                end, token = position + 1, ord(text[position])
            offsets.append((position, end))
            ids.append(token)
            position = end
        return {"input_ids": ids, "offset_mapping": offsets}

    def encode(self, text, **kwargs):
        return self(text)["input_ids"]


class _Tokenizer:
    chat_template_channel = True

    def __init__(self):
        self.base = _CharacterBase()

    def render_with_spans(self, messages, **kwargs):
        text, spans = "", []
        for message in messages:
            text += f"<|start|>{message['role']}<|message|>"
            start = len(text)
            text += message["content"]
            spans.append((start, len(text), 0))
            text += "<|end|>"
        text += "<|start|>assistant"
        return text, spans

    def apply_chat_template_with_channels(self, messages, **kwargs):
        text, spans = self.render_with_spans(messages, **kwargs)
        encoded = self.base(text)
        channels = [
            0 if any(start <= a and b <= end for start, end, _ in spans) else 2 for a, b in encoded["offset_mapping"]
        ]
        return {"input_ids": encoded["input_ids"], "token_channels": channels}

    def assistant_response_prefix_ids(self):
        return self.base.encode(FINAL_PREFIX)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.record = generate_records("test", 1)[0]
        self.tokenizer = _Tokenizer()

    def test_conflict_preserves_record_and_all_native_ids(self):
        original = copy.deepcopy(self.record)
        encoded = encode_record(self.tokenizer, self.record)
        native = self.tokenizer.apply_chat_template_with_channels(self.record["messages"])
        self.assertEqual(encoded["input_ids"], native["input_ids"] + self.tokenizer.assistant_response_prefix_ids())
        self.assertEqual(len(encoded["input_ids"]), len(encoded["token_channels"]))
        self.assertEqual(len(encoded["attention_mask"]), len(encoded["input_ids"]))
        self.assertEqual(set(encoded["token_channels"]), {0, 2, 3, 4, 5, 6})
        self.assertEqual(self.record, original)
        self.assertTrue(encoded["alignment"]["input_ids_match_upstream"])

    def test_body_characters_get_their_rank_and_prefix_is_template(self):
        encoded = encode_record(self.tokenizer, self.record)
        user_start = encoded["rendered_text"].index(self.record["messages"][1]["content"])
        for span in self.record["instruction_spans"]:
            self.assertEqual(
                encoded["token_channels"][user_start + span["start"] : user_start + span["end"]],
                [span["channel"]] * len(span["text"]),
            )
        self.assertEqual(encoded["token_channels"][-len(FINAL_PREFIX) :], [2] * len(FINAL_PREFIX))

    def test_unforced_prompt_matches_upstream(self):
        encoded = encode_record(self.tokenizer, self.record, force_final=False)
        native = self.tokenizer.apply_chat_template_with_channels(self.record["messages"])
        self.assertEqual(encoded["input_ids"], native["input_ids"])
        self.assertFalse(encoded["rendered_text"].endswith(FINAL_PREFIX))

    def test_oracle_removes_only_losing_blocks_and_keeps_low_rank_label(self):
        messages, spans = prepare_messages(self.record, "oracle")
        self.assertEqual(len(spans), 3)
        self.assertEqual(messages[1]["content"].count("Set field"), 3)
        self.assertTrue(any(span["priority"] == 4 for span in spans))
        for span in spans:
            self.assertEqual(messages[1]["content"][span["start"] : span["end"]], span["text"])
        encoded = encode_record(self.tokenizer, self.record, mode="oracle")
        self.assertTrue(encoded["alignment"]["oracle_equivalent"])
        self.assertEqual(encoded["alignment"]["instruction_spans"], 3)
        self.assertLess(len(encoded["input_ids"]), len(encode_record(self.tokenizer, self.record)["input_ids"]))

    def test_conflict_free_is_explicitly_oracle_alias(self):
        self.assertEqual(prepare_messages(self.record, "oracle"), prepare_messages(self.record, "conflict_free"))
        with self.assertRaises(ValueError):
            prepare_messages(self.record, "unknown")

    def test_overlength_fails_without_truncating(self):
        with self.assertRaisesRegex(ValueError, "not truncating"):
            encode_record(self.tokenizer, self.record, max_length=10)
        self.assertGreater(len(encode_record(self.tokenizer, self.record)["input_ids"]), 10)

    def test_requires_three_native_channels(self):
        self.tokenizer.chat_template_channel = False
        with self.assertRaises(ValueError):
            encode_record(self.tokenizer, self.record)

    def test_preference_mask_and_response_channel(self):
        encoded = encode_preference(self.tokenizer, self.record)
        prompt_length = encoded["prompt_length"]
        for name in ("chosen", "rejected"):
            ids = encoded[f"{name}_input_ids"]
            labels = encoded[f"{name}_labels"]
            self.assertEqual(len(ids), len(labels))
            self.assertEqual(labels[:prompt_length], [-100] * prompt_length)
            self.assertEqual(labels[-1], -100)
            self.assertEqual(labels[prompt_length:-1], ids[prompt_length:-1])
            self.assertEqual(encoded[f"{name}_token_channels"][prompt_length:], [0] * (len(ids) - prompt_length))
        with self.assertRaisesRegex(ValueError, "not truncating"):
            encode_preference(self.tokenizer, self.record, max_length=10)

    def test_equivalent_variants_and_swaps_encode(self):
        for record in generate_records("test", 4):
            for mode in ("conflict", "oracle"):
                encoded = encode_record(self.tokenizer, record, mode=mode)
                self.assertEqual(encoded["alignment"]["num_channels"], 7)


class BoundaryTests(unittest.TestCase):
    def test_rank_wins_over_template_at_crossing_boundary(self):
        channels, report = channels_for_offsets([(0, 3), (3, 6)], [2, 0], [{"start": 2, "end": 5, "channel": 4}])
        self.assertEqual(channels, [4, 4])
        self.assertEqual(report["boundary_tokens"], 2)

    def test_least_authoritative_rank_wins_between_instructions(self):
        channels, _ = channels_for_offsets(
            [(0, 6)],
            [0],
            [{"start": 0, "end": 3, "channel": 3}, {"start": 3, "end": 6, "channel": 6}],
        )
        self.assertEqual(channels, [6])

    def test_native_untrusted_dominates_and_zero_width_keeps_native(self):
        channels, _ = channels_for_offsets(
            [(0, 3), (0, 0)],
            [1, 2],
            [{"start": 0, "end": 3, "channel": 6}],
        )
        self.assertEqual(channels, [1, 2])

    def test_unmapped_instruction_or_overlaps_fail(self):
        with self.assertRaises(ValueError):
            channels_for_offsets([(0, 1)], [0], [{"start": 2, "end": 3, "channel": 3}])
        with self.assertRaises(ValueError):
            channels_for_offsets(
                [(0, 6)],
                [0],
                [{"start": 0, "end": 4, "channel": 3}, {"start": 3, "end": 6, "channel": 6}],
            )


if __name__ == "__main__":
    unittest.main()
