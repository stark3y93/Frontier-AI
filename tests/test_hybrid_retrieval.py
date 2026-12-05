import unittest
import tempfile
from unittest.mock import patch


class HybridRetrievalTests(unittest.TestCase):
    def test_local_retrieval_prompt_requires_claim_level_source_support(self):
        import io
        from types import SimpleNamespace
        from rich.console import Console
        from frontier.providers.ollama import StreamChunk
        from frontier.terminal import FrontierTerminal

        class Provider:
            provider_name = "test"
            def __init__(self):
                self.messages = None
            def stream_chat(self, _model, messages, _options=None, **_kwargs):
                self.messages = messages
                yield StreamChunk(text="The local note only records its port.", done=True,
                                  done_reason="stop")

        with tempfile.TemporaryDirectory() as folder:
            rendered = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=rendered))
            terminal.model = "qwen3:8b"
            terminal.models = [SimpleNamespace(name=terminal.model, capabilities=())]
            terminal.mode = "fast"
            terminal.knowledge.index_text(
                "notes/lyra.md", "Project Lyra's local health monitor listens on port 8126.")
            provider = Provider()
            terminal.provider = provider
            snapshot = SimpleNamespace(cpu_percent=3, available_ram_gib=20, gpu_name="RTX 4060",
                                      gpu_utilization_percent=5, available_vram_gib=6,
                                      total_vram_gib=8)
            try:
                with patch("frontier.terminal.collect_resource_snapshot", return_value=snapshot), \
                     patch("frontier.terminal.protected_workload_active", return_value=True):
                    terminal._send("What color theme does Project Lyra's health monitor use?")
                self.assertIsNotNone(provider.messages, rendered.getvalue())
                system = provider.messages[0]["content"]
                self.assertIn("topical similarity is not evidence", system.lower())
                self.assertIn("explicitly state the requested detail", system.lower())
                self.assertIn("notes/lyra.md", system)
            finally:
                terminal.knowledge.close()
                terminal.vector_memory.close()
                terminal.store.close()

    def test_retrieval_rank_evaluation_counts_missing_targets_and_hit_rates(self):
        from frontier.retrieval import evaluate_retrieval_rankings

        result = evaluate_retrieval_rankings(
            ["memory/1", "notes/b.md"],
            [[{"source": "memory/1"}, {"source": "notes/b.md"}],
             [{"source": "notes/a.md"}]],
            ks=(1, 3),
        )

        self.assertEqual(result["summary"], {
            "queries": 2,
            "positive_queries": 2,
            "retrieved": 1,
            "no_answer_queries": 0,
            "correct_abstentions": 0,
            "false_positive_no_answer": 0,
            "mrr": 0.5,
            "hit_at_1": 0.5,
            "hit_at_3": 0.5,
        })
        self.assertEqual([item["rank"] for item in result["cases"]], [1, None])

    def test_retrieval_rank_evaluation_reports_false_positives_on_no_answer_queries(self):
        from frontier.retrieval import evaluate_retrieval_rankings

        result = evaluate_retrieval_rankings(
            ["memory/1", None],
            [[{"source": "memory/1"}], [{"source": "notes/unrelated.md"}]],
            ks=(1,),
        )

        self.assertEqual(result["summary"], {
            "queries": 2,
            "positive_queries": 1,
            "retrieved": 1,
            "no_answer_queries": 1,
            "correct_abstentions": 0,
            "false_positive_no_answer": 1,
            "mrr": 1.0,
            "hit_at_1": 1.0,
        })
        self.assertTrue(result["cases"][1]["expected_no_answer"])
        self.assertTrue(result["cases"][1]["false_positive_no_answer"])

    def test_weighted_rrf_can_prioritize_semantic_rank_without_discarding_lexical_sources(self):
        from frontier.retrieval import merge_retrieval_results

        lexical = [
            {"source": "notes/word-overlap.md", "snippet": "shared router phrase"},
            {"source": "memory/9", "id": 9, "text": "actual router location", "kind": "memory"},
        ]
        semantic = [
            {"kind": "memory", "source": "memory/9", "text": "actual router location", "score": .8},
            {"kind": "document", "source": "notes/word-overlap.md", "text": "shared router phrase", "score": .8},
        ]

        equal = merge_retrieval_results(documents=lexical, semantic=semantic)
        semantic_weighted = merge_retrieval_results(
            documents=lexical, semantic=semantic, semantic_weight=4)

        self.assertEqual(equal[0]["source"], "notes/word-overlap.md")
        self.assertEqual(semantic_weighted[0]["source"], "memory/9")
        self.assertEqual({row["source"] for row in semantic_weighted}, {
            "memory/9", "notes/word-overlap.md"})

    def test_abstention_evaluator_separates_correct_wrong_and_no_answer_accepts(self):
        from frontier.retrieval import evaluate_abstention_policy

        result = evaluate_abstention_policy(
            ["memory/1", "memory/2", None, None],
            [[{"source": "memory/1"}], [{"source": "memory/wrong"}],
             [{"source": "memory/3"}], []],
            [True, True, True, False],
        )

        self.assertEqual(result, {
            "queries": 4,
            "positive_queries": 2,
            "no_answer_queries": 2,
            "accepted": 3,
            "correct_positive_sources": 1,
            "wrong_positive_sources": 1,
            "positive_abstentions": 0,
            "false_positive_no_answer": 1,
            "correct_no_answer_abstentions": 1,
        })

    def test_lexical_and_semantic_evidence_fuse_for_same_source(self):
        from frontier.retrieval import merge_retrieval_results

        results = merge_retrieval_results(
            memories=[{"id": 7, "text": "saved router preference", "source": "user"}],
            documents=[{"source": "notes/router.md", "snippet": "router settings", "sha256": "doc"}],
            semantic=[
                {"kind": "memory", "source": "memory/7", "text": "saved router preference",
                 "score": 0.92, "sha256": "mem"},
                {"kind": "document", "source": "notes/router.md", "text": "router settings",
                 "score": 0.88, "sha256": "doc"},
            ],
            limit=5,
        )

        self.assertEqual(len(results), 2)
        self.assertEqual({(item["kind"], item["source"]) for item in results}, {
            ("memory", "memory/7"), ("document", "notes/router.md")
        })
        self.assertTrue(all(item["lexical_rank"] == 1 for item in results))
        self.assertEqual(next(item["semantic_rank"] for item in results if item["kind"] == "memory"), 1)
        self.assertEqual(next(item["semantic_rank"] for item in results if item["kind"] == "document"), 2)
        self.assertTrue(all(item["hybrid_score"] > 0 for item in results))

    def test_vector_chunks_are_deduplicated_per_document_and_limit_is_bounded(self):
        from frontier.retrieval import merge_retrieval_results

        results = merge_retrieval_results(
            semantic=[
                {"kind": "document", "source": "a.md", "chunk": 0, "text": "best chunk", "score": .9},
                {"kind": "document", "source": "a.md", "chunk": 1, "text": "second chunk", "score": .8},
                {"kind": "document", "source": "b.md", "chunk": 0, "text": "other file", "score": .7},
            ],
            limit=1,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source"], "a.md")
        self.assertEqual(results[0]["text"], "best chunk")
        self.assertEqual(results[0]["semantic_rank"], 1)

    def test_cosine_breaks_exact_reciprocal_rank_ties(self):
        from frontier.retrieval import merge_retrieval_results

        results = merge_retrieval_results(
            documents=[
                {"source": "notes/a.md", "snippet": "candidate A"},
                {"source": "notes/b.md", "snippet": "candidate B"},
            ],
            semantic=[
                {"kind": "document", "source": "notes/b.md", "text": "candidate B", "score": .7},
                {"kind": "document", "source": "notes/a.md", "text": "candidate A", "score": .9},
            ],
        )
        self.assertEqual(results[0]["source"], "notes/a.md")

    def test_semantic_only_sources_are_supported_and_invalid_limit_rejected(self):
        from frontier.retrieval import merge_retrieval_results

        results = merge_retrieval_results(semantic=[
            {"kind": "memory", "source": "memory/9", "text": "semantic-only result"}
        ])
        self.assertEqual(results[0]["source"], "memory/9")
        with self.assertRaises(ValueError):
            merge_retrieval_results(limit=0)

    def test_terminal_uses_sqlite_memory_as_authority_and_discards_orphan_vectors(self):
        import io
        from rich.console import Console
        from frontier.terminal import FrontierTerminal

        with tempfile.TemporaryDirectory() as folder:
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=io.StringIO()))
            try:
                memory_id = terminal.knowledge.remember("authoritative saved preference")
                terminal.knowledge.index_text("notes/current.md", "current indexed document")
                terminal.semantic_memory_enabled = True
                with patch.object(terminal.vector_memory, "search", return_value=[
                    {"kind": "memory", "source": f"memory/{memory_id}", "text": "stale vector text",
                     "score": .9, "sha256": "vector"},
                    {"kind": "memory", "source": "memory/999999", "text": "deleted memory",
                     "score": .99, "sha256": "orphan"},
                    {"kind": "document", "source": "notes/current.md", "text": "stale indexed document",
                     "score": .95, "sha256": "old-document-hash"},
                ]):
                    results, counts = terminal._hybrid_local_retrieval("authoritative", limit=6)
                self.assertEqual(len(results), 1)
                self.assertEqual(results[0]["text"], "authoritative saved preference")
                self.assertEqual(results[0]["source"], f"memory/{memory_id}")
                self.assertEqual(counts["semantic"], 1)
            finally:
                terminal.knowledge.close()
                terminal.vector_memory.close()
                terminal.store.close()

    def test_lexical_search_does_not_match_on_common_question_words(self):
        import tempfile
        from pathlib import Path
        from frontier.knowledge import LocalKnowledgeBase

        with tempfile.TemporaryDirectory() as folder:
            with LocalKnowledgeBase(Path(folder) / "knowledge.sqlite3") as store:
                store.remember("The router is on the top shelf beside the modem.")
                self.assertEqual(store.recall("Where did the user put it?"), [])
                self.assertEqual(len(store.recall("router modem shelf")), 1)


if __name__ == "__main__":
    unittest.main()
