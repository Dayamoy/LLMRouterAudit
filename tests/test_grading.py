"""Answer extraction and grading for GSM8K numbers and MMLU letters."""

import unittest

from src.evaluation.grading import grade
from src.models.generate import output_tokens


class GSM8KGrading(unittest.TestCase):
    def check(self, response, gold, correct, method="marker"):
        result = grade("gsm8k", gold, response)
        self.assertEqual(result["correct"], correct, (response, result))
        self.assertEqual(result["extraction"], method, (response, result))

    def test_answer_line(self):
        self.check("17 * 23 = 391\n\nAnswer: 391", "391", True)

    def test_money_commas_and_decimals(self):
        self.check("Total cost.\nAnswer: $1,200.00", "1200", True)

    def test_bold_and_units(self):
        self.check("So she sells 9 eggs.\n**Answer: 9 eggs**", "9", True)
        self.check("**Answer:** 18", "18", True)

    def test_equation_takes_result(self):
        self.check("Answer: 16 - 3 - 4 = 9", "9", True)

    def test_last_marker_wins(self):
        self.check("The answer is not 5 yet.\nAnswer: 7", "7", True)

    def test_answer_on_next_line(self):
        self.check("Final Answer:\n\n42", "42", True)

    def test_boxed_fallback(self):
        self.check("Therefore the total is \\boxed{120}.", "120", True, "boxed")

    def test_last_number_fallback(self):
        self.check("She has 10 apples and gives away 4, leaving 6.", "6", True, "last_number")

    def test_wrong_and_missing(self):
        self.check("Answer: 8", "9", False)
        self.check("I cannot solve this.", "9", False, "none")

    def test_negative(self):
        self.check("Answer: -3", "-3", True)


class MMLUGrading(unittest.TestCase):
    def check(self, response, gold, correct, method="marker"):
        result = grade("mmlu", gold, response)
        self.assertEqual(result["correct"], correct, (response, result))
        self.assertEqual(result["extraction"], method, (response, result))

    def test_formats(self):
        self.check("Reasoning...\nAnswer: B", "B", True)
        self.check("Answer: B. Jupiter", "B", True)
        self.check("**Answer: (C)**", "C", True)
        self.check("**Answer:** D", "D", True)
        self.check("The correct answer is A.", "A", True)
        self.check("Answer: $\\boxed{B}$", "B", True)

    def test_bare_letter(self):
        self.check("C", "C", True)

    def test_boxed_fallback(self):
        self.check("So we pick \\boxed{D}.", "D", True, "boxed")

    def test_wrong_and_missing(self):
        self.check("Answer: A", "B", False)
        self.check("None of these seem right.", "B", False, "none")

    def test_word_after_marker_is_not_a_letter(self):
        self.check("The answer depends on context.\nAnswer: D", "D", True)
        self.check("Answer: Absolutely none", "A", False, "none")


class OutputTokens(unittest.TestCase):
    def test_stop_and_length(self):
        self.assertEqual(output_tokens([5, 6, 99, 0, 0], {99, 0}), (3, "stop"))
        self.assertEqual(output_tokens([5, 6, 7], {99}), (3, "length"))


if __name__ == "__main__":
    unittest.main()
