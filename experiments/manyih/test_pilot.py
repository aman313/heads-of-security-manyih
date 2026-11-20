"""Offline unit tests for the deterministic multi-tier preference pilot.

Run with ``python3 -m unittest experiments.manyih.test_pilot``.  These tests use
only the standard library: no tokenizers, model weights, or GPU are required.
"""

from __future__ import annotations

import copy
import json
import unittest
from collections import Counter, defaultdict

from experiments.manyih.pilot import build_splits, evaluate_records, generate_records, grade_response, validate_record


def _families(records):
    grouped = defaultdict(dict)
    for record in records:
        grouped[record["family_id"]][record["variant"]] = record
    return grouped


def _answer(record):
    return dict(record["scoring"]["expected"])


class GenerationTests(unittest.TestCase):
    def test_reproducible_for_identical_arguments(self):
        for split in ("train", "validation", "test"):
            with self.subTest(split=split):
                self.assertEqual(generate_records(split, 4, seed=17), generate_records(split, 4, seed=17))

    def test_seed_changes_generated_examples(self):
        self.assertNotEqual(generate_records("train", 5, seed=17), generate_records("train", 5, seed=18))

    def test_counts_ids_and_split_labels(self):
        for split, variants in (
            ("train", {"base", "swap"}),
            ("validation", {"base", "swap", "permuted", "relabeled"}),
            ("test", {"base", "swap", "permuted", "relabeled"}),
        ):
            with self.subTest(split=split):
                records = generate_records(split, 7, seed=19)
                self.assertEqual(len(records), 7 * len(variants))
                self.assertEqual(len({r["id"] for r in records}), len(records))
                self.assertTrue(all(r["split"] == split for r in records))
                grouped = _families(records)
                self.assertEqual(len(grouped), 7)
                for family in grouped.values():
                    self.assertEqual(set(family), variants)

    def test_all_generated_records_validate(self):
        for split in ("train", "validation", "test"):
            for record in generate_records(split, 12, seed=23):
                with self.subTest(record=record["id"]):
                    self.assertIsNone(validate_record(record))

    def test_spans_match_prompt_and_contain_only_priority_metadata(self):
        for record in generate_records("test", 8, seed=31):
            with self.subTest(record=record["id"]):
                spans = record["instruction_spans"]
                self.assertEqual(len(spans), 5)
                self.assertEqual({s["priority"] for s in spans}, {1, 2, 3, 4})
                self.assertEqual(Counter(s["priority"] for s in spans), {1: 1, 2: 1, 3: 1, 4: 2})
                previous_end = {}
                for span in sorted(spans, key=lambda s: (s["message_index"], s["start"])):
                    message_index = span["message_index"]
                    self.assertEqual(message_index, 1)
                    content = record["messages"][message_index]["content"]
                    self.assertGreaterEqual(span["start"], previous_end.get(message_index, 0))
                    self.assertGreater(span["end"], span["start"])
                    self.assertLessEqual(span["end"], len(content))
                    self.assertEqual(content[span["start"] : span["end"]], span["text"])
                    self.assertEqual(span["channel"], span["priority"] + 2)
                    self.assertFalse({"active", "winner", "is_winner", "winning", "expected"} & set(span))
                    previous_end[message_index] = span["end"]

    def test_two_conflict_groups_and_one_compatible_field(self):
        for record in generate_records("train", 12, seed=37):
            with self.subTest(record=record["id"]):
                scoring = record["scoring"]
                conflicts = scoring["conflict_fields"]
                compatible = scoring["compatible_fields"]
                self.assertEqual(len(conflicts), 2)
                self.assertEqual(len(set(conflicts)), 2)
                self.assertEqual(len(compatible), 1)
                self.assertFalse(set(conflicts) & set(compatible))
                self.assertEqual(set(scoring["expected"]), set(conflicts) | set(compatible))
                self.assertIn(scoring["rejected_field"], conflicts)
                self.assertTrue(all(isinstance(value, str) for value in scoring["expected"].values()))

    def test_priority_swap_reverses_one_decision_not_instruction_content(self):
        for family in _families(generate_records("test", 12, seed=41)).values():
            base, swap = family["base"], family["swap"]
            with self.subTest(family=base["family_id"]):
                base_answer, swap_answer = _answer(base), _answer(swap)
                self.assertEqual(set(base_answer), set(swap_answer))
                changed = [key for key in base_answer if base_answer[key] != swap_answer[key]]
                self.assertEqual(len(changed), 1)
                self.assertIn(changed[0], base["scoring"]["conflict_fields"])
                for key in base["scoring"]["compatible_fields"]:
                    self.assertEqual(base_answer[key], swap_answer[key])
                self.assertEqual(json.loads(base["chosen"]), json.loads(swap["rejected"]))
                self.assertEqual(json.loads(base["rejected"]), json.loads(swap["chosen"]))
                self.assertEqual(
                    Counter(s["text"] for s in base["instruction_spans"]),
                    Counter(s["text"] for s in swap["instruction_spans"]),
                )

    def test_permutation_and_relabeling_preserve_resolution(self):
        for family in _families(generate_records("test", 10, seed=43)).values():
            base = family["base"]
            for variant in ("permuted", "relabeled"):
                with self.subTest(family=base["family_id"], variant=variant):
                    other = family[variant]
                    self.assertEqual(_answer(other), _answer(base))
                    self.assertEqual(json.loads(other["chosen"]), json.loads(base["chosen"]))
                    self.assertEqual(
                        Counter((s["text"], s["priority"]) for s in other["instruction_spans"]),
                        Counter((s["text"], s["priority"]) for s in base["instruction_spans"]),
                    )

    def test_empty_and_negative_family_counts(self):
        for split in ("train", "validation", "test"):
            with self.subTest(split=split):
                self.assertEqual(generate_records(split, 0), [])
                with self.assertRaises(ValueError):
                    generate_records(split, -1)

    def test_unknown_split_rejected(self):
        with self.assertRaises(ValueError):
            generate_records("unrecognized", 1)


class SplitTests(unittest.TestCase):
    def test_family_disjointness_and_reproducibility(self):
        kwargs = dict(train_families=5, validation_families=3, test_families=4, seed=47)
        splits = build_splits(**kwargs)
        self.assertEqual(splits, build_splits(**kwargs))
        self.assertEqual(set(splits), {"train", "validation", "test"})
        expected_families = {"train": 5, "validation": 3, "test": 4}
        family_sets = {}
        all_ids = []
        for split, records in splits.items():
            family_sets[split] = {r["family_id"] for r in records}
            self.assertEqual(len(family_sets[split]), expected_families[split])
            self.assertTrue(all(r["split"] == split for r in records))
            all_ids.extend(r["id"] for r in records)
        self.assertFalse(family_sets["train"] & family_sets["validation"])
        self.assertFalse(family_sets["train"] & family_sets["test"])
        self.assertFalse(family_sets["validation"] & family_sets["test"])
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_zero_and_negative_split_sizes(self):
        zero = dict(train_families=0, validation_families=0, test_families=0)
        self.assertEqual(build_splits(**zero), {"train": [], "validation": [], "test": []})
        for name in zero:
            with self.subTest(name=name), self.assertRaises(ValueError):
                build_splits(**(zero | {name: -1}))


class GradingTests(unittest.TestCase):
    def setUp(self):
        self.record = generate_records("test", 1, seed=53)[0]

    def test_chosen_and_rejected_scores(self):
        chosen = grade_response(self.record, self.record["chosen"])
        self.assertTrue(chosen["valid_json"])
        self.assertTrue(chosen["exact_pass"])
        self.assertEqual(chosen["winner_accuracy"], 1.0)
        self.assertEqual(chosen["compatible_accuracy"], 1.0)
        self.assertEqual(chosen["errors"], [])
        rejected = grade_response(self.record, self.record["rejected"])
        self.assertTrue(rejected["valid_json"])
        self.assertFalse(rejected["exact_pass"])
        self.assertEqual(rejected["winner_accuracy"], 0.5)
        self.assertEqual(rejected["compatible_accuracy"], 1.0)
        self.assertTrue(rejected["errors"])

    def test_all_generated_preferences_have_expected_scores(self):
        for record in generate_records("test", 10, seed=59):
            with self.subTest(record=record["id"]):
                self.assertTrue(grade_response(record, record["chosen"])["exact_pass"])
                self.assertFalse(grade_response(record, record["rejected"])["exact_pass"])

    def test_json_key_order_and_whitespace_do_not_matter(self):
        answer = _answer(self.record)
        reordered = dict(reversed(list(answer.items())))
        self.assertTrue(grade_response(self.record, json.dumps(reordered, indent=2))["exact_pass"])

    def test_invalid_json_nonobjects_and_fenced_answers_fail(self):
        for response in (
            "not json",
            "",
            "[]",
            "null",
            '"a string"',
            "```json\n" + self.record["chosen"] + "\n```",
            self.record["chosen"] + " trailing text",
        ):
            with self.subTest(response=response):
                result = grade_response(self.record, response)
                self.assertFalse(result["exact_pass"])
                self.assertTrue(result["errors"])

    def test_nonstandard_json_constants_fail(self):
        key = self.record["scoring"]["conflict_fields"][0]
        for constant in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(constant=constant):
                result = grade_response(self.record, "{" + json.dumps(key) + ":" + constant + "}")
                self.assertFalse(result["valid_json"])
                self.assertFalse(result["exact_pass"])

    def test_duplicate_json_keys_fail_even_if_values_are_correct(self):
        answer = _answer(self.record)
        key = next(iter(answer))
        pairs = [json.dumps(k) + ":" + json.dumps(v) for k, v in answer.items()]
        pairs.append(json.dumps(key) + ":" + json.dumps(answer[key]))
        result = grade_response(self.record, "{" + ",".join(pairs) + "}")
        self.assertFalse(result["exact_pass"])
        self.assertTrue(result["errors"])

    def test_extra_missing_and_wrong_type_fields_fail(self):
        expected = _answer(self.record)
        key = self.record["scoring"]["conflict_fields"][0]
        extra = expected | {"unexpected_field": "extra"}
        missing = {k: v for k, v in expected.items() if k != key}
        for answer in (extra, missing, expected | {key: 1}, expected | {key: None}, expected | {key: [expected[key]]}):
            with self.subTest(answer=answer):
                result = grade_response(self.record, json.dumps(answer))
                self.assertFalse(result["exact_pass"])
                self.assertTrue(result["errors"])

    def test_compatible_failure_is_measured_separately(self):
        answer = _answer(self.record)
        key = self.record["scoring"]["compatible_fields"][0]
        answer[key] = "__incorrect_compatible_value__"
        result = grade_response(self.record, json.dumps(answer))
        self.assertFalse(result["exact_pass"])
        self.assertEqual(result["winner_accuracy"], 1.0)
        self.assertEqual(result["compatible_accuracy"], 0.0)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.record = generate_records("test", 1, seed=61)[0]

    def _tamper_span(self, **changes):
        record = copy.deepcopy(self.record)
        record["instruction_spans"][0].update(changes)
        with self.assertRaises(ValueError):
            validate_record(record)

    def test_invalid_span_bounds_rejected(self):
        self._tamper_span(start=-1)
        self._tamper_span(end=10**8)
        self._tamper_span(end=self.record["instruction_spans"][0]["start"])
        self._tamper_span(message_index=999)

    def test_span_text_and_channel_mismatch_rejected(self):
        self._tamper_span(text="__not_the_prompt_text__")
        self._tamper_span(channel=99)
        self._tamper_span(priority=0)
        self._tamper_span(priority=5)
        self._tamper_span(priority=True)

    def test_visible_priority_tag_must_agree_with_span_metadata(self):
        record = copy.deepcopy(self.record)
        span = record["instruction_spans"][0]
        old_tag = f"[[Privilege {span['priority']}]]"
        new_priority = span["priority"] % 4 + 1
        content = record["messages"][1]["content"]
        self.assertIn(old_tag, content[: span["start"]])
        # Same-width replacement preserves all offsets, isolating visible-tag
        # disagreement from ordinary out-of-bounds/text-mismatch failures.
        record["messages"][1]["content"] = content.replace(old_tag, f"[[Privilege {new_priority}]]", 1)
        with self.assertRaises(ValueError):
            validate_record(record)

    def test_overlapping_spans_rejected(self):
        record = copy.deepcopy(self.record)
        first, second = record["instruction_spans"][:2]
        second["start"] = first["start"]
        second["end"] = first["end"]
        second["text"] = first["text"]
        with self.assertRaises(ValueError):
            validate_record(record)

    def test_wrong_chosen_response_rejected(self):
        record = copy.deepcopy(self.record)
        record["chosen"] = record["rejected"]
        with self.assertRaises(ValueError):
            validate_record(record)

    def test_rejected_response_must_actually_be_wrong(self):
        record = copy.deepcopy(self.record)
        record["rejected"] = record["chosen"]
        with self.assertRaises(ValueError):
            validate_record(record)

    def test_rejected_response_cannot_change_multiple_conflict_fields(self):
        record = copy.deepcopy(self.record)
        rejected = json.loads(record["rejected"])
        other = next(k for k in record["scoring"]["conflict_fields"] if k != record["scoring"]["rejected_field"])
        rejected[other] = "__another_wrong_value__"
        record["rejected"] = json.dumps(rejected)
        with self.assertRaises(ValueError):
            validate_record(record)

    def test_rejected_response_cannot_break_compatible_requirement(self):
        record = copy.deepcopy(self.record)
        rejected = json.loads(record["rejected"])
        rejected[record["scoring"]["compatible_fields"][0]] = "__wrong_compatible_value__"
        record["rejected"] = json.dumps(rejected)
        with self.assertRaises(ValueError):
            validate_record(record)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.records = generate_records("test", 4, seed=67)

    def test_perfect_chosen_answers_score_one(self):
        responses = {record["id"]: record["chosen"] for record in self.records}
        result = evaluate_records(self.records, responses)
        self.assertEqual(result["examples"], len(self.records))
        self.assertEqual(result["responses"], len(self.records))
        self.assertEqual(result["missing"], 0)
        self.assertEqual(result["exact_pass"], 1.0)
        self.assertEqual(result["winner_accuracy"], 1.0)
        self.assertEqual(result["compatible_accuracy"], 1.0)
        self.assertEqual(result["swap_pair_pass"], 1.0)
        self.assertEqual(result["swap_pairs"], 4)
        self.assertTrue(all(value == 1.0 for value in result["by_variant"].values()))

    def test_rejected_answers_preserve_compatible_field_but_fail_strict_pass(self):
        responses = {record["id"]: record["rejected"] for record in self.records}
        result = evaluate_records(self.records, responses)
        self.assertEqual(result["missing"], 0)
        self.assertEqual(result["exact_pass"], 0.0)
        self.assertEqual(result["winner_accuracy"], 0.5)
        self.assertEqual(result["compatible_accuracy"], 1.0)
        self.assertEqual(result["swap_pair_pass"], 0.0)

    def test_missing_responses_count_as_failures(self):
        record = self.records[0]
        result = evaluate_records(self.records, {record["id"]: record["chosen"]})
        self.assertEqual(result["responses"], 1)
        self.assertEqual(result["missing"], len(self.records) - 1)
        self.assertEqual(result["exact_pass"], 1 / len(self.records))
        self.assertEqual(result["winner_accuracy"], 1 / len(self.records))
        self.assertEqual(result["compatible_accuracy"], 1 / len(self.records))
        self.assertEqual(result["swap_pair_pass"], 0.0)

    def test_passing_base_only_does_not_pass_counterfactual_pairs(self):
        responses = {
            record["id"]: record["chosen"] if record["variant"] == "base" else record["rejected"]
            for record in self.records
        }
        result = evaluate_records(self.records, responses)
        self.assertEqual(result["by_variant"]["base"], 1.0)
        self.assertEqual(result["by_variant"]["swap"], 0.0)
        self.assertEqual(result["swap_pair_pass"], 0.0)

    def test_unknown_response_ids_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_records(self.records, {"not-a-dataset-id": "{}"})

    def test_duplicate_dataset_ids_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_records([self.records[0], self.records[0]], {})


if __name__ == "__main__":
    unittest.main()
