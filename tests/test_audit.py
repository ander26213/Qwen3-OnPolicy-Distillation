import unittest

from src.audit import bracket_diagnostic, paired_statistics, wilson


class AuditTests(unittest.TestCase):
    def test_diagnostic_does_not_guess_from_reasoning(self):
        self.assertIsNone(bracket_diagnostic("First 5, then 6. The answer is 7"))
        self.assertEqual(bracket_diagnostic("work\n#### <1,200.00>"), "1200")
        self.assertIsNone(bracket_diagnostic("#### <5>\nI changed my mind"))

    def test_paired_regression_is_negative(self):
        s = paired_statistics([True]*8, [False]*8, 100)
        self.assertEqual(s["accuracy_delta"], -1)
        self.assertEqual(s["paired_bootstrap_95ci"], [-1, -1])
        self.assertAlmostEqual(s["mcnemar_exact_two_sided_p"], 2/256)

    def test_small_perfect_sample_has_uncertainty(self):
        low, high = wilson(2, 2)
        self.assertLess(low, .5)
        self.assertAlmostEqual(high, 1)


if __name__ == "__main__":
    unittest.main()
