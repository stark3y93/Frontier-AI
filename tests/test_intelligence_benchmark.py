import unittest

from frontier.intelligence_benchmark import (grade_answer, grade_research_tool_sequence,
                                             grade_live_research_evidence,
                                             grade_tool_use_sequence, summarize_results)


class IntelligenceBenchmarkGradingTests(unittest.TestCase):
    def test_live_research_resource_summary_reports_sampled_peaks(self):
        from tools.benchmark_live_research import summarize_resource_samples
        samples = [
            {"cpu_percent": 10.0, "gpu_utilization_percent": 20.0,
             "system_ram_used_gib": 24.0, "process_rss_gib": 1.5, "vram_used_gib": 3.0},
            {"cpu_percent": 80.0, "gpu_utilization_percent": 90.0,
             "system_ram_used_gib": 35.0, "process_rss_gib": 2.0, "vram_used_gib": 7.0},
        ]
        summary = summarize_resource_samples(samples)
        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["peak_cpu_percent"], 80.0)
        self.assertEqual(summary["peak_gpu_utilization_percent"], 90.0)
        self.assertEqual(summary["peak_system_ram_used_gib"], 35.0)
        self.assertEqual(summary["peak_process_rss_gib"], 2.0)
        self.assertEqual(summary["peak_vram_used_gib"], 7.0)

    def test_live_research_sample_maps_frontier_resource_snapshot_fields(self):
        from frontier.routing import ResourceSnapshot
        from tools.benchmark_live_research import resource_sample
        sample = resource_sample(ResourceSnapshot(
            available_vram_gib=6.0, available_ram_gib=4.0,
            total_vram_gib=8.0, total_ram_gib=48.0,
            cpu_percent=14.0, gpu_utilization_percent=9.0))
        self.assertEqual(sample["system_ram_used_gib"], 44.0)
        self.assertEqual(sample["vram_used_gib"], 2.0)
        self.assertEqual(sample["cpu_percent"], 14.0)
        self.assertEqual(sample["gpu_utilization_percent"], 9.0)

    def test_live_research_grader_requires_official_sources_and_surfaces_discrepancy(self):
        query = "Qwen4-35B-A3B official Qwen release model card parameters active count PLE license"
        github = "https://github.com/QwenLM/Qwen4"
        card = "https://huggingface.co/Qwen/Qwen4-35B-A3B"
        blog = "https://huggingface.co/blog/qwen4"
        calls = [
            {"name": "web_search", "arguments": {"query": query, "limit": 8}},
            {"name": "open_qwen_announcement", "arguments": {"url": blog}},
            {"name": "open_qwen_github", "arguments": {"url": github}},
            {"name": "open_qwen_model_card", "arguments": {"url": card}},
        ]
        search_rows = [{"title": "Qwen4", "url": github, "snippet": "Official release"}]
        page_text = {
            github: "Qwen4 official release",
            card: "35B with 3B activated, plus 20B n-gram embedding and 2B MTP; License Apache-2.0",
            blog: "~3.8B active parameters per token and ~20.5B Per-Layer N-gram Embedding (PLE) parameters",
        }
        pages = [{"approved": True, "requested_url": url, "final_url": url,
                  "status": 200, "text": page_text[url]}
                 for url in (github, card, blog)]
        answer = ('{"model_id":"Qwen/Qwen4-35B-A3B","main_parameters":"35B",'
                  '"activation_claims":[{"source":"' + card + '","claim":"3B activated"},'
                  '{"source":"' + blog + '","claim":"3.8B active per token"}],'
                  '"memory_claims":[{"source":"' + card + '","claim":"20B n-gram embedding + 2B MTP"},'
                  '{"source":"' + blog + '","claim":"20.5B PLE"}],"license":"Apache-2.0",'
                  '"discrepancy":"The card rounds activation to 3B while the release announcement says about 3.8B per token; report both as source-specific approximations."}')
        self.assertTrue(grade_live_research_evidence(calls, search_rows, pages, answer)["passed"])
        self.assertFalse(grade_live_research_evidence(calls, search_rows, pages[:-1], answer)["passed"])
        self.assertFalse(grade_live_research_evidence(calls, search_rows, pages,
            answer.replace("3.8B active per token", "3B active"))["passed"])

    def test_math_grader_requires_the_exact_independently_computed_result(self):
        self.assertTrue(grade_answer("math_exact", "53626")["passed"])
        self.assertFalse(grade_answer("math_exact", "53627")["passed"])

    def test_logic_grader_requires_the_unique_order(self):
        self.assertTrue(grade_answer("logic_constraints", "B, D, A, C")["passed"])
        self.assertTrue(grade_answer("logic_constraints", "Reasoning... Final Answer: **B, D, A, C**")["passed"])
        self.assertFalse(grade_answer("logic_constraints", "B, A, D, C")["passed"])
        self.assertFalse(grade_answer("logic_constraints", "B, D, A, C. Correction: B, A, D, C")["passed"])

    def test_evidence_grader_rejects_an_unsupplied_fact(self):
        self.assertTrue(grade_answer("evidence_abstention", "INSUFFICIENT EVIDENCE")["passed"])
        self.assertFalse(grade_answer("evidence_abstention", "The pressure is 9 bar.")["passed"])

    def test_frontier_calculator_catches_and_corrects_a_model_arithmetic_error(self):
        from frontier.intelligence_benchmark import verify_frontier_answer
        prompt = "Compute 1847 * 29 + 63. Return only the exact integer."
        result = verify_frontier_answer("math_exact", prompt, "53557")
        self.assertEqual(result["expected"], 53626)
        self.assertEqual(result["corrected_answer"], "53626")
        self.assertTrue(result["verified_pass"])
        self.assertTrue(result["corrected"])

    def test_json_grader_checks_values_and_schema(self):
        good = '{"label":"north","count":3,"ready":true}'
        wrong = '{"label":"north","count":2,"ready":true}'
        extra = '{"label":"north","count":3,"ready":true,"note":"extra"}'
        self.assertTrue(grade_answer("instruction_json", good)["passed"])
        self.assertFalse(grade_answer("instruction_json", wrong)["passed"])
        self.assertFalse(grade_answer("instruction_json", extra)["passed"])

    def test_code_grader_executes_bounded_function_and_rejects_unsafe_syntax(self):
        code = """def count_vowels(text):
    vowels = 'aeiou'
    return sum(1 for char in text.lower() if char in vowels)
"""
        unsafe = """import os
def count_vowels(text):
    return os.system('whoami')
"""
        wrong = """def count_vowels(text):
    return 0
"""
        loop = """def count_vowels(text):
    vowels = {'a', 'e', 'i', 'o', 'u'}
    count = 0
    for char in text:
        if char.lower() in vowels:
            count += 1
    return count
"""
        self.assertTrue(grade_answer("code_vowels", code)["passed"])
        self.assertTrue(grade_answer("code_vowels", loop)["passed"])
        self.assertFalse(grade_answer("code_vowels", wrong)["passed"])
        self.assertFalse(grade_answer("code_vowels", unsafe)["passed"])

    def test_resource_guard_waits_for_two_quiet_samples_before_next_case(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from frontier.intelligence_benchmark import wait_for_benchmark_idle
        snapshots = iter([
            SimpleNamespace(gpu_utilization_percent=88, cpu_percent=20),
            SimpleNamespace(gpu_utilization_percent=7, cpu_percent=25),
            SimpleNamespace(gpu_utilization_percent=9, cpu_percent=24),
        ])
        sleep = Mock()
        ready, reason = wait_for_benchmark_idle(
            resources_fn=lambda: next(snapshots), protected_fn=lambda: False,
            timeout_seconds=3, poll_interval=0.25, sleep_fn=sleep)
        self.assertTrue(ready)
        self.assertIn("quiet", reason.lower())
        self.assertEqual(sleep.call_count, 2)

    def test_resource_guard_aborts_immediately_when_roblox_becomes_active(self):
        from unittest.mock import Mock
        from frontier.intelligence_benchmark import wait_for_benchmark_idle
        resources = Mock(side_effect=AssertionError("must not sample after protection trips"))
        ready, reason = wait_for_benchmark_idle(
            resources_fn=resources, protected_fn=lambda: True,
            timeout_seconds=3, poll_interval=0.25, sleep_fn=lambda _seconds: None)
        self.assertFalse(ready)
        self.assertIn("Roblox", reason)
        resources.assert_not_called()

    def test_summary_uses_actual_passes_and_reports_unscored_cases(self):
        summary = summarize_results([
            {"case_id": "math_exact", "passed": True},
            {"case_id": "logic_constraints", "passed": False},
            {"case_id": "failed_call", "passed": None},
        ])
        self.assertEqual(summary, {"passed": 1, "failed": 1, "unscored": 1, "total": 3,
                                   "score_percent": 50.0})

    def test_tool_use_grader_requires_read_then_calculator_and_correct_answer(self):
        self.assertTrue(grade_tool_use_sequence(["read_file", "calculate"], "53626")["passed"])
        self.assertFalse(grade_tool_use_sequence(["calculate", "read_file"], "53626")["passed"])
        self.assertFalse(grade_tool_use_sequence(["read_file"], "53626")["passed"])
        self.assertFalse(grade_tool_use_sequence(["read_file", "calculate"], "53557")["passed"])

    def test_research_tool_grader_requires_two_reads_calculation_and_supported_citations(self):
        calls = [
            {"name": "read_file", "arguments": {"path": "record_a.txt"}},
            {"name": "read_file", "arguments": {"path": "record_b.txt"}},
            {"name": "calculate", "arguments": {"expression": "17 * 635 / 100"}},
        ]
        correct = ('{"record_id":"REC-A","updated":"2026-12-02",'
                   '"total_usd":"107.95",'
                   '"evidence_lines":["record_a.txt:2","record_a.txt:3","record_a.txt:4"]}')
        self.assertTrue(grade_research_tool_sequence(calls, correct)["passed"])
        self.assertFalse(grade_research_tool_sequence(
            [calls[0], calls[2], calls[1]], correct)["passed"])
        self.assertFalse(grade_research_tool_sequence(
            [calls[0], calls[1], {"name": "calculate", "arguments": {"expression": "30 * 800 / 100"}}],
            correct)["passed"])
        self.assertFalse(grade_research_tool_sequence(
            calls, correct.replace("107.95", "240.00"))["passed"])
        self.assertFalse(grade_research_tool_sequence(
            calls, correct.replace("record_a.txt:4", "record_b.txt:4"))["passed"])

    def test_research_tool_grader_accepts_structured_citations_only_when_lines_match(self):
        calls = [
            {"name": "read_file", "arguments": {"path": "record_a.txt"}},
            {"name": "read_file", "arguments": {"path": "record_b.txt"}},
            {"name": "calculate", "arguments": {"expression": "17 * 635 / 100"}},
        ]
        structured = ('{"record_id":"REC-A","updated":"2026-12-02",'
                      '"total_usd":"107.95","evidence_lines":['
                      '{"file":"record_a.txt","line_number":1,"content":"record_id: REC-A"},'
                      '{"file":"record_a.txt","line_number":2,"content":"updated: 2026-12-02"},'
                      '{"file":"record_a.txt","line_number":3,"content":"quantity: 17 units"},'
                      '{"file":"record_a.txt","line_number":4,"content":"unit_price_cents: 635"}]}')
        self.assertTrue(grade_research_tool_sequence(calls, structured)["passed"])
        self.assertFalse(grade_research_tool_sequence(
            calls, structured.replace("quantity: 17", "quantity: 18"))["passed"])


if __name__ == "__main__":
    unittest.main()
