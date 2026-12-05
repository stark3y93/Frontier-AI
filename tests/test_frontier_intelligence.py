import io
import tempfile
import unittest
import importlib.util
from pathlib import Path

from rich.console import Console

from frontier.terminal import FrontierTerminal


class EncodingTests(unittest.TestCase):
    def test_banner_does_not_contain_mojibake(self):
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            terminal.provider.list_models = lambda: []
            terminal._banner()
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()
        self.assertNotIn("Â·", output.getvalue())
        self.assertNotIn("â€“", output.getvalue())


class IntelligenceTests(unittest.TestCase):
    def test_intelligence_module_is_available(self):
        self.assertIsNotNone(importlib.util.find_spec("frontier.intelligence"))

    def test_balanced_mode_spends_no_extra_call_on_simple_question(self):
        from frontier.intelligence import classify_task, reasoning_policy
        policy = reasoning_policy("balanced", classify_task("What is 2 + 2?"))
        self.assertEqual(policy["reasoning"], "direct")
        self.assertEqual(policy["verification_passes"], 0)

    def test_complex_task_gets_reasoning_and_second_pass_verification(self):
        from frontier.intelligence import classify_task, reasoning_policy
        complexity = classify_task("Compare these approaches, identify edge cases, and verify the result.")
        policy = reasoning_policy("balanced", complexity)
        self.assertEqual(complexity, "complex")
        self.assertEqual(policy["reasoning"], "structured")
        self.assertEqual(policy["verification_passes"], 1)

    def test_safe_python_math_and_rejects_arbitrary_calls(self):
        from frontier.intelligence import safe_calculate
        self.assertAlmostEqual(safe_calculate("sqrt(144) + 2**3"), 20.0)
        with self.assertRaises(ValueError):
            safe_calculate("__import__('os').system('whoami')")

    def test_direct_arithmetic_check_is_deterministic_and_rejects_word_problem_guessing(self):
        from frontier.intelligence import verify_direct_arithmetic
        self.assertTrue(verify_direct_arithmetic("What is 6 * 7?", "42")["correct"])
        wrong = verify_direct_arithmetic("Compute 123 + 456", "578")
        self.assertEqual(wrong["expected"], 579)
        self.assertFalse(wrong["correct"])
        worked = verify_direct_arithmetic("Compute 123 + 456",
                                          "123 + 456 = 579, so the final answer is 579.")
        self.assertTrue(worked["correct"])
        self.assertEqual(worked["observed"], 579)
        equation = verify_direct_arithmetic("Is 123 + 456 equal to 579?", "579")
        self.assertTrue(equation["correct"])
        self.assertIsNone(verify_direct_arithmetic(
            "What is the probability if three unknown events happen?", "0.5"))

    def test_verification_parser_never_treats_malformed_text_as_pass(self):
        from frontier.intelligence import parse_verification
        self.assertEqual(parse_verification("not JSON, looks okay").verdict, "unknown")
        verdict = parse_verification('{"verdict":"revise","issues":["wrong sum"],"revised_answer":"2"}')
        self.assertEqual(verdict.verdict, "revise")
        self.assertEqual(verdict.issues, ("wrong sum",))
        self.assertEqual(verdict.revised_answer, "2")

    def test_compaction_keeps_summary_and_recent_turns(self):
        from frontier.intelligence import compact_history
        messages = [{"role": "user", "content": f"old-{i}"} for i in range(12)]
        compacted = compact_history(messages, "facts retained", recent_messages=4)
        self.assertEqual(compacted[0]["role"], "system")
        self.assertIn("facts retained", compacted[0]["content"])
        self.assertEqual([m["content"] for m in compacted[1:]], ["old-8", "old-9", "old-10", "old-11"])

    def test_tool_intent_only_triggers_for_explicit_actions(self):
        from frontier.intelligence import requests_tools
        self.assertTrue(requests_tools("Search the web for current CUDA docs."))
        self.assertTrue(requests_tools("Run Python to inspect this CSV."))
        self.assertFalse(requests_tools("What is a CUDA graph?"))


class KnowledgeTests(unittest.TestCase):
    def test_knowledge_module_is_available(self):
        self.assertIsNotNone(importlib.util.find_spec("frontier.knowledge"))

    def test_persistent_memory_is_searchable(self):
        from frontier.knowledge import LocalKnowledgeBase
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "knowledge.sqlite3"
            with LocalKnowledgeBase(path) as kb:
                kb.remember("The Frontier workspace uses Ollama on port 11434.", source="user")
                self.assertEqual(kb.memory_count(), 1)
            with LocalKnowledgeBase(path) as kb:
                results = kb.recall("Ollama port")
            self.assertEqual(len(results), 1)
            self.assertIn("11434", results[0]["text"])

    def test_retrieval_returns_document_source_and_snippet(self):
        from frontier.knowledge import LocalKnowledgeBase
        with tempfile.TemporaryDirectory() as folder:
            with LocalKnowledgeBase(Path(folder) / "knowledge.sqlite3") as kb:
                kb.index_text("notes/runtime.md", "Flash attention is enabled only when the engine supports it.")
                results = kb.search_documents("flash attention engine")
            self.assertEqual(results[0]["source"], "notes/runtime.md")
            self.assertIn("enabled", results[0]["snippet"])

    def test_embedding_vector_index_persists_provenance_and_semantic_ranking(self):
        import numpy as np
        from frontier.vector_memory import LocalVectorMemory
        class FakeEmbedder:
            def _vector(self, text):
                value = text.casefold()
                if "database" in value or "sql" in value:
                    return np.array([1.0, 0.0, 0.0], dtype=np.float32)
                if "basketball" in value or "sport" in value:
                    return np.array([0.0, 1.0, 0.0], dtype=np.float32)
                return np.array([0.0, 0.0, 1.0], dtype=np.float32)
            def embed(self, texts, **_kwargs): return iter(self._vector(text) for text in texts)
            def query_embed(self, texts, **_kwargs): return iter(self._vector(text) for text in texts)
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "vectors.sqlite3"
            with LocalVectorMemory(db, Path(folder) / "model", embedder=FakeEmbedder()) as index:
                a = index.index("docs/data.md", "SQL database schema and relational indexes")
                index.index("docs/sport.md", "Basketball rules and sports training")
                result = index.search("relational database", limit=1)
                self.assertEqual(result[0]["source"], "docs/data.md")
                self.assertGreater(result[0]["score"], 0.99)
                self.assertEqual(result[0]["sha256"], a["sha256"])
            with LocalVectorMemory(db, Path(folder) / "model", embedder=FakeEmbedder()) as reopened:
                self.assertEqual(reopened.count(), 2)
                self.assertEqual(reopened.search("SQL database", kind="document")[0]["source"], "docs/data.md")


if __name__ == "__main__":
    unittest.main()
