import json
import sys
import unittest
from unittest.mock import patch

from tools.benchmark_generated_skill_execution import EXPECTED, grade, main, parse_object


class GeneratedSkillExecutionBenchmarkTests(unittest.TestCase):
    def test_objective_grader_accepts_exact_expected_result(self):
        self.assertTrue(grade(json.dumps(EXPECTED))["passed"])

    def test_objective_grader_rejects_wrong_fact_or_unrequested_field(self):
        wrong = dict(EXPECTED, record_id="REC-B")
        self.assertFalse(grade(json.dumps(wrong))["passed"])
        extra = dict(EXPECTED, explanation="extra")
        self.assertFalse(grade(json.dumps(extra))["passed"])

    def test_parser_accepts_json_fence_and_rejects_non_object(self):
        self.assertEqual(parse_object("```json\n" + json.dumps(EXPECTED) + "\n```"), EXPECTED)
        with self.assertRaises(ValueError):
            parse_object("no structured answer")

    def test_cli_reports_model_acceptance_failure_without_crashing(self):
        with patch.object(sys, "argv", ["benchmark", "--output", "ignored.json"]), \
             patch("tools.benchmark_generated_skill_execution.run", return_value={"passed": False}):
            self.assertEqual(main(), 1)

    def test_cli_reports_success_from_actual_benchmark_result(self):
        with patch.object(sys, "argv", ["benchmark", "--output", "ignored.json"]), \
             patch("tools.benchmark_generated_skill_execution.run", return_value={"passed": True}):
            self.assertEqual(main(), 0)


if __name__ == "__main__":
    unittest.main()
