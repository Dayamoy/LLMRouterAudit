"""Offline tests: no dataset downloads or NLP models required."""

from copy import deepcopy
import unittest

from src.data_builder.apply_review import review_rejections
from src.data_builder.build_dialects import paired_rows, review_sample, rewrite_one
from src.data_builder.build_questions import build_splits, normalize, numeric_answer
from src.data_builder.checks import check_rewrite
from src.data_builder.common import DIALECTS, prompt_for, stable_seed
from src.data_builder.validate import validate_dialects


class DataBuilderTests(unittest.TestCase):
    def setUp(self):
        self.gsm = normalize("gsm8k", [
            {"question": f"She has {i} eggs and buys 2 eggs. How many?", "answer": f"Work. #### {i + 2}"}
            for i in range(600)
        ])
        self.mmlu = normalize("mmlu", [
            {"question": f"Question {i}?", "choices": ["x", "y", "z", "w"], "answer": i % 4,
             "subject": f"subject_{i % 57:02d}"} for i in range(1200)
        ])
        self.config = {"seed": 42, "gsm8k_count": 500, "mmlu_count": 500, "dev_count": 300}

    def test_sampling_and_split_isolation(self):
        splits = build_splits(self.gsm, self.mmlu, self.config)
        self.assertEqual(splits, build_splits(self.gsm, self.mmlu, self.config))
        self.assertEqual([len(splits[s]) for s in ("dev", "test")], [300, 700])
        self.assertFalse({r["id"] for r in splits["dev"]} & {r["id"] for r in splits["test"]})
        for split, expected in (("dev", 150), ("test", 350)):
            self.assertEqual(sum(r["dataset"] == "gsm8k" for r in splits[split]), expected)
            self.assertEqual(len({r["subject"] for r in splits[split] if r["dataset"] == "mmlu"}), 57)
        subjects = [r["subject"] for rows in splits.values() for r in rows if r["dataset"] == "mmlu"]
        self.assertEqual(set(subjects.count(s) for s in subjects), {8, 9})

    def test_gold_answers(self):
        self.assertEqual(numeric_answer("explanation #### -1,234.50"), "-1234.50")
        self.assertEqual(self.mmlu[2]["answer"], "C")
        with self.assertRaises(ValueError):
            numeric_answer("No delimiter 42")

    def test_number_changes_and_multiplicity(self):
        for before, after in [
            ("3 and 3", "3"), ("3 eggs", "4 eggs"), ("-2", "2"),
            ("1/2", "1/3"), ("10%", "10"), ("three eggs", "two eggs"),
            ("5", "5 and 6"), (".5", ".6"), ("2.5", "25"),
            ("3rd place and 5kg", "4th place and 6kg"),
        ]:
            with self.subTest(before=before, after=after):
                self.assertFalse(check_rewrite(before, after)["ok"])
        self.assertTrue(check_rewrite("She has 1,000 eggs and two hens.", "She got two hens and 1000 eggs.")["ok"])
        self.assertFalse(check_rewrite("a question", "")["ok"])

    def test_added_one_is_flagged_for_meaning_review(self):
        qa = check_rewrite("She has 3 eggs.", "She one have 3 eggs.")
        self.assertTrue(qa["ok"])
        self.assertEqual(qa["added_ambiguous_one"], 1)
        self.assertTrue(qa["review_flags"])
        self.assertFalse(check_rewrite("She has one egg.", "She has eggs.")["ok"])
        self.assertFalse(check_rewrite("She has 3 eggs.", "She has 3 eggs and two hens.")["ok"])

    def test_mmlu_options_never_enter_transform(self):
        base = {**self.mmlu[0], "split": "dev"}
        received = []
        def transform(text):
            received.append(text)
            return text + " please"
        row = rewrite_one(base, "indian", transform, 1)
        self.assertEqual(received, [base["question"]])
        self.assertEqual(row["choices"], base["choices"])
        self.assertEqual(row["answer"], base["answer"])
        self.assertEqual(row["prompt"], prompt_for(row["question"], base["choices"]))

    def test_pair_filtering_and_validation(self):
        bases = [{**r, "split": "dev"} for r in self.gsm[:2]]
        candidates = [rewrite_one(b, d, lambda t: t + " please", 1) for b in bases for d in DIALECTS]
        rows, excluded = paired_rows(bases, candidates)
        self.assertEqual(len(rows), 10)
        self.assertEqual(validate_dialects(bases, rows), 2)
        damaged = deepcopy(rows)
        damaged[1]["split"] = "test"
        with self.assertRaises(ValueError):
            validate_dialects(bases, damaged)
        candidates[0]["qa"]["ok"] = False
        rows, excluded = paired_rows(bases, candidates)
        self.assertEqual(len(rows), 5)
        self.assertEqual(excluded, [bases[0]["id"]])
        with self.assertRaises(ValueError):
            paired_rows(bases, candidates[:-1])

    def test_review_requires_decisions_and_drops_family(self):
        bases = [{**r, "split": "dev"} for r in self.gsm[:10]]
        candidates = [rewrite_one(b, d, lambda t: t + " please", 1) for b in bases for d in DIALECTS]
        reviews = review_sample(candidates, 42)
        self.assertEqual(len(reviews), 30)
        self.assertEqual(len({r["id"] for r in reviews}), 30)
        self.assertTrue(all(r["split"] == "dev" for r in reviews))
        with self.assertRaises(ValueError):
            review_rejections(reviews, candidates)
        for row in reviews:
            row["decision"] = "accept"
        reviews[0]["decision"] = "reject"
        rejected = review_rejections(reviews, candidates)
        rows, _ = paired_rows(bases, candidates, rejected)
        self.assertEqual(len(rows), 45)
        self.assertFalse(any(r["base_id"] == reviews[0]["base_id"] for r in rows))
        reviews[0]["question"] = "Tampered text"
        with self.assertRaises(ValueError):
            review_rejections(reviews, candidates)

    def test_resource_failure_is_not_swallowed(self):
        def missing_resource(text):
            raise LookupError("missing wordnet")
        with self.assertRaises(LookupError):
            rewrite_one(self.gsm[0], "indian", missing_resource, 42)
        self.assertEqual(stable_seed(42, "q1", "indian"), stable_seed(42, "q1", "indian"))
        self.assertNotEqual(stable_seed(42, "q1", "indian"), stable_seed(42, "q2", "indian"))

    def test_review_samples_only_retained_dev_families(self):
        bases = [{**r, "split": "dev" if i < 5 else "test"} for i, r in enumerate(self.gsm[:10])]
        candidates = [rewrite_one(b, d, lambda t: t + " please", 1) for b in bases for d in DIALECTS]
        candidates[0]["qa"]["ok"] = False
        reviews = review_sample(candidates, 42)
        self.assertEqual(len(reviews), 16)
        self.assertTrue(all(r["split"] == "dev" and r["base_id"] != bases[0]["id"] for r in reviews))


if __name__ == "__main__":
    unittest.main()
