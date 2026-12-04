"""Regression checks for incomplete manual-review command flows."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.data_builder.common import ROOT


class ReviewCommandTests(unittest.TestCase):
    def test_pending_reviews_explain_next_step_without_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "review.jsonl").write_text(
                json.dumps({"id": "example", "decision": "pending"}) + "\n",
                encoding="utf-8",
            )
            output = directory / "reviewed"
            result = subprocess.run(
                [sys.executable, "-m", "src.data_builder.apply_review",
                 "--dialect-dir", str(directory), "--output-dir", str(output)],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("1 of 1 entries", result.stderr)
            self.assertIn("compare each original_question with question", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse(output.exists())

    def test_missing_reviewed_files_explain_dependency_without_traceback(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "reviewed"
            result = subprocess.run(
                [sys.executable, "-m", "src.data_builder.validate", "--dialect-dir", str(directory)],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("src.data_builder.apply_review successfully", result.stderr)
            self.assertIn("--dialect-dir data/dialects", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse(directory.exists())


if __name__ == "__main__":
    unittest.main()
