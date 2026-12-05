"""Exact quotas, split isolation, resumability and replacement reviews."""

from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.data_builder.build_dialects import review_sample, update_reviews
from src.data_builder.build_questions import reserve_pool, stratum
from src.data_builder.common import DIALECTS, digest, file_digest, load_questions, read_jsonl, write_json, write_jsonl
from src.data_builder.selection import select_families


def base(identifier, dataset="gsm8k", split="dev", subject=None):
    result = {"id": identifier, "dataset": dataset, "split": split,
              "question": f"Question {identifier}?", "prompt": f"Question {identifier}?", "answer": "1"}
    if subject:
        result["subject"] = subject
    return result


def family(row, ok=True):
    return [{**row, "id": f"{row['id']}::{d}", "base_id": row["id"], "dialect": d,
             "original_question": row["question"], "question": row["question"] + " please",
             "prompt": row["question"] + " please", "changed": True,
             "qa": {"ok": ok, "reason": None if ok else "numbers_changed"}}
            for d in DIALECTS]


class SelectionTests(unittest.TestCase):
    def test_replacements_preserve_exact_dataset_split_and_subject_counts(self):
        originals = [base("g1"), base("g2", split="test"),
                     base("m1", "mmlu", "dev", "math"), base("m2", "mmlu", "test", "history")]
        reserves = [base("g_bad"), base("g3"), base("wrong", "mmlu", "test", "math"),
                    base("m3", "mmlu", "dev", "math")]
        visited = []
        def generate(row):
            visited.append(row["id"])
            return family(row, row["id"] not in {"g1", "g_bad", "m1"})
        selected, rewrites, replacements = select_families(originals, reserves, generate)
        self.assertEqual([r["id"] for r in selected], ["g3", "g2", "m3", "m2"])
        self.assertEqual(Counter(map(stratum, originals)), Counter(map(stratum, selected)))
        self.assertEqual(len(rewrites), 16)
        self.assertEqual(len(replacements), 2)
        self.assertNotIn("wrong", visited)
        self.assertEqual(len(visited), len(set(visited)))

    def test_exhaustion_does_not_silently_return_a_short_dataset(self):
        with self.assertRaisesRegex(ValueError, "pool exhausted"):
            select_families([base("a")], [base("b", split="test")], lambda r: family(r, False))

    def test_manual_rejection_is_replaced_even_when_automatic_checks_pass(self):
        selected, _, _ = select_families([base("a")], [base("b"), base("c")], family, {"a", "b"})
        self.assertEqual(selected[0]["id"], "c")

    def test_reserves_are_disjoint_deduplicated_and_deterministic(self):
        originals = [base("a")]
        source = [base(str(i)) for i in range(20)] + originals + [{**base("duplicate"), "prompt": "Question a?"}]
        config = {"seed": 42, "dev_count": 3, "gsm8k_count": 5, "mmlu_count": 5}
        first = reserve_pool(originals, source, config)
        self.assertEqual(first, reserve_pool(originals, source, config))
        self.assertEqual(len(first), 20)
        self.assertEqual(Counter(r["split"] for r in first), {"dev": 6, "test": 14})
        self.assertEqual(len({r["id"] for r in first}), len(first))
        self.assertFalse({r["id"] for r in first} & {"a", "duplicate"})

    def test_manual_replacement_gets_four_pending_reviews_without_erasing_history(self):
        old, new = base("old"), base("new")
        reviews = review_sample(family(old), 42, 1, 1)
        reviews[0]["decision"] = "reject"
        reviews[0]["notes"] = "Meaning changed"
        replacements = [{"original_id": "old", "selected_id": "new"}]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            update_reviews(directory, [new], family(new), reviews, {"old"}, replacements, [], 42, 1, 1)
            saved = read_jsonl(directory / "review.jsonl")
            self.assertEqual(saved[0], reviews[0])
            self.assertEqual(len(saved), 5)
            self.assertTrue(all(r["decision"] == "pending" for r in saved[1:]))
            update_reviews(directory, [new], family(new), saved, {"old"}, replacements, replacements, 42, 1, 1)
            self.assertEqual(read_jsonl(directory / "review.jsonl"), saved)

    def test_untouched_review_sample_refreshes_for_final_selection(self):
        old, new = base("old"), base("new")
        reviews = review_sample(family(old), 42, 1, 1)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            update_reviews(directory, [new], family(new), reviews, set(), [], [], 42, 1, 1)
            saved = read_jsonl(directory / "review.jsonl")
            self.assertEqual(len(saved), 1)
            self.assertEqual(saved[0]["base_id"], "new")

    def test_review_follows_new_ids_when_reserve_slots_shift(self):
        rejected = base("original_b")
        reviews = review_sample(family(rejected), 42, 1, 1)
        reviews[0]["decision"] = "reject"
        selected = [base("reserve_a"), base("reserve_b"), base("reserve_c")]
        previous = [{"original_id": "original_a", "selected_id": "reserve_a"},
                    {"original_id": "original_c", "selected_id": "reserve_b"}]
        replacements = [{"original_id": f"original_{letter}", "selected_id": f"reserve_{letter}"}
                        for letter in "abc"]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            update_reviews(directory, selected, [r for b in selected for r in family(b)],
                           reviews, {"original_b"}, replacements, previous, 42, 1, 1)
            saved = read_jsonl(directory / "review.jsonl")
            self.assertEqual({r["base_id"] for r in saved[1:]}, {"reserve_c"})
            self.assertEqual(len(saved), 5)

    def test_completed_review_replaces_rejections_and_keeps_exact_quotas(self):
        from src.data_builder import build_dialects, apply_review, validate
        from src.data_builder.build_questions import write_question_set
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            root = Path(temporary)
            initial, output = root / "initial", root / "dialects"
            originals = [base("g1"), base("m1", "mmlu", "dev", "math"),
                         base("g2", split="test"), base("m2", "mmlu", "test", "history")]
            reserves = [base("g3"), base("g4")]
            for row in originals + reserves:
                row.update(source_split="test", source_index=0)
            config = {"seed": 42, "gsm8k_count": 2, "mmlu_count": 2, "dev_count": 2}
            write_question_set(initial, {s: [r for r in originals if r["split"] == s]
                                         for s in ("dev", "test")}, config, {})
            reserve_path = root / "reserve.jsonl"
            write_jsonl(reserve_path, reserves)
            write_json(reserve_path.with_suffix(".manifest.json"), {
                "originals_sha256": digest(originals), "sha256": file_digest(reserve_path)})
            write_json(output / "manifest.json", {
                "input_sha256": digest(originals), "seed": 42, "dialects": DIALECTS,
                "trim_coref_padding": True, "python": sys.version.split()[0],
                "versions": {name: "test" for name in
                             ("value-nlp", "spacy", "stanza", "numpy", "torch", "transformers")},
                "reviewers": 2, "review_per_person": 15,
            })
            attempted = [r for row in originals + reserves for r in family(row)]
            for row in attempted:
                if row["base_id"] == "g1":
                    row.update(question=None, prompt=None, changed=False,
                               qa={"ok": False, "reason": "transform_error"})
            for dialect in DIALECTS:
                write_jsonl(output / f"candidates_{dialect}.jsonl", [r for r in attempted if r["dialect"] == dialect])
            build_args = ["build_dialects", "--input-dir", str(initial), "--output-dir", str(output),
                          "--reserve-file", str(reserve_path)]
            with patch.object(sys, "argv", build_args), patch.object(build_dialects, "version", return_value="test"):
                build_dialects.main()
            self.assertEqual(Counter(r["dataset"] for r in load_questions(output / "questions")), {"gsm8k": 2, "mmlu": 2})
            reviews = read_jsonl(output / "review.jsonl")
            for row in reviews:
                row["decision"] = "accept"
            next(r for r in reviews if r["base_id"] == "g3")["decision"] = "reject"
            write_jsonl(output / "review.jsonl", reviews)
            reviewed = output / "reviewed"
            apply_args = ["apply_review", "--dialect-dir", str(output), "--output-dir", str(reviewed)]
            with patch.object(sys, "argv", apply_args), self.assertRaises(SystemExit) as error:
                apply_review.main()
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(reviewed.exists())
            with patch.object(sys, "argv", build_args), patch.object(build_dialects, "version", return_value="test"):
                build_dialects.main()
            reviews = read_jsonl(output / "review.jsonl")
            new = [r for r in reviews if r["base_id"] == "g4"]
            self.assertEqual(len(new), 4)
            self.assertTrue(all(r["decision"] == "pending" for r in new))
            for row in new:
                row["decision"] = "accept"
            write_jsonl(output / "review.jsonl", reviews)
            with patch.object(sys, "argv", apply_args):
                apply_review.main()
            final = load_questions(reviewed / "questions")
            self.assertEqual(Counter(r["dataset"] for r in final), {"gsm8k": 2, "mmlu": 2})
            self.assertNotIn("g3", {r["id"] for r in final})
            with patch.object(sys, "argv", ["validate", "--dialect-dir", str(reviewed)]):
                validate.main()


if __name__ == "__main__":
    unittest.main()
