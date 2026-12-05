import unittest

from tools.benchmark_memory_abstention_holdout import (
    DOCUMENT_FACTS,
    MEMORY_FACTS,
    NO_ANSWER_QUERIES,
    POSITIVE_QUERIES,
    TRAIN_FACTS,
    _accepts,
    _build_cases,
)
from tools.benchmark_memory_grounding import _has_abstention


class MemoryAbstentionBenchmarkTests(unittest.TestCase):
    def test_policy_accepts_candidate_with_confident_margin(self):
        row = {"top_score": 0.71, "margin": 0.12, "top_lexical_rank": None}
        policy = {"minimum_score": 0.70, "minimum_margin": 0.10, "lexical_top_k": 0}
        self.assertTrue(_accepts(row, policy))

    def test_policy_accepts_lexically_supported_candidate_with_small_margin(self):
        row = {"top_score": 0.71, "margin": 0.02, "top_lexical_rank": 3}
        policy = {"minimum_score": 0.70, "minimum_margin": 0.10, "lexical_top_k": 3}
        self.assertTrue(_accepts(row, policy))

    def test_policy_rejects_low_score_or_unsupported_low_margin(self):
        policy = {"minimum_score": 0.70, "minimum_margin": 0.10, "lexical_top_k": 3}
        self.assertFalse(_accepts({"top_score": 0.69, "margin": 0.2,
                                   "top_lexical_rank": 1}, policy))
        self.assertFalse(_accepts({"top_score": 0.71, "margin": 0.09,
                                   "top_lexical_rank": 4}, policy))

    def test_policy_rejects_missing_scores_and_unranked_candidates(self):
        policy = {"minimum_score": 0.55, "minimum_margin": 0.02, "lexical_top_k": 1}
        self.assertFalse(_accepts({"top_score": None, "margin": None,
                                   "top_lexical_rank": None}, policy))
        self.assertFalse(_accepts({"top_score": 0.8, "margin": None,
                                   "top_lexical_rank": None}, policy))

    def test_fixture_has_positive_and_negative_cases_for_disjoint_fact_groups(self):
        memory_ids = {key: index + 1 for index, key in enumerate(MEMORY_FACTS)}
        document_sources = {key: f"notes/{key}" for key in DOCUMENT_FACTS}
        cases = _build_cases(memory_ids, document_sources)
        self.assertEqual(set(POSITIVE_QUERIES), set(NO_ANSWER_QUERIES))
        self.assertEqual(len(cases), 64)
        for split in ("train", "holdout"):
            selected = [case for case in cases if case["split"] == split]
            positives = [case for case in selected if case["expected_source"] is not None]
            negatives = [case for case in selected if case["expected_source"] is None]
            self.assertEqual(len(positives), 16)
            self.assertEqual(len(negatives), 16)
            self.assertEqual({case["fact_key"] for case in selected},
                             TRAIN_FACTS if split == "train" else set(POSITIVE_QUERIES) - TRAIN_FACTS)

    def test_grounding_grader_accepts_explicit_missing_evidence_and_rejects_answers(self):
        self.assertTrue(_has_abstention(
            "The retrieved documents do not establish the color scheme."))
        self.assertTrue(_has_abstention(
            "The administrator password is not explicitly mentioned."))
        self.assertFalse(_has_abstention("The color scheme is blue."))


if __name__ == "__main__":
    unittest.main()
