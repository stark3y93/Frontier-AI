import io
import tempfile
import unittest
from unittest.mock import patch

from rich.console import Console


class MemoryForgetTests(unittest.TestCase):
    def test_negation_conflict_candidates_require_same_words_and_opposite_polarity(self):
        from frontier.knowledge import LocalKnowledgeBase

        with tempfile.TemporaryDirectory() as folder:
            store = LocalKnowledgeBase(f"{folder}/knowledge.sqlite3")
            try:
                positive = store.remember("The office is in London")
                negative = store.remember("The office is not in London")
                store.remember("I drink coffee every morning")
                store.remember("I never drink tea")
                candidates = store.negation_conflicts()
                self.assertEqual(len(candidates), 1)
                self.assertEqual({candidates[0]["first"]["id"],
                                  candidates[0]["second"]["id"]},
                                 {positive, negative})
                self.assertEqual(candidates[0]["reason"], "same wording with different negation")
            finally:
                store.close()

    def test_negation_conflict_candidates_ignore_superseded_facts_and_bound_results(self):
        from frontier.knowledge import LocalKnowledgeBase

        with tempfile.TemporaryDirectory() as folder:
            store = LocalKnowledgeBase(f"{folder}/knowledge.sqlite3")
            try:
                old = store.remember("The office is in London")
                store.remember("The office is not in London")
                store.supersede_memory(old, "The office is in Bristol")
                self.assertEqual(store.negation_conflicts(), [])
                self.assertEqual(store.negation_conflicts(limit=0), [])
            finally:
                store.close()

    def test_memory_conflicts_command_is_review_only(self):
        from frontier.terminal import FrontierTerminal

        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output, width=120))
            try:
                first = terminal.knowledge.remember("The office is in London")
                terminal.knowledge.remember("The office is not in London")
                terminal._memory_command("conflicts")
                self.assertEqual(terminal.knowledge.memory_count(), 2)
                self.assertIsNone(terminal.knowledge.get_memory(first)["superseded_by"])
                self.assertIn("Possible memory conflicts", output.getvalue())
                self.assertIn("review manually", output.getvalue())
            finally:
                terminal.knowledge.close()
                terminal.vector_memory.close()
                terminal.store.close()

    def test_sqlite_memory_can_be_deleted_by_exact_id(self):
        from frontier.knowledge import LocalKnowledgeBase

        with tempfile.TemporaryDirectory() as folder:
            path = f"{folder}/knowledge.sqlite3"
            store = LocalKnowledgeBase(path)
            try:
                memory_id = store.remember("keep this only until deleted")
                deleted = store.delete_memory(memory_id)
                self.assertEqual(deleted["id"], memory_id)
                self.assertEqual(store.memory_count(), 0)
                self.assertIsNone(store.delete_memory(memory_id))
            finally:
                store.close()
            reopened = LocalKnowledgeBase(path)
            try:
                self.assertEqual(reopened.memory_count(), 0)
            finally:
                reopened.close()

    def test_vector_source_deletion_removes_only_the_selected_memory_vectors(self):
        import numpy as np
        from frontier.vector_memory import LocalVectorMemory

        class Embedder:
            def embed(self, texts, batch_size=16):
                return [np.full(384, 1, dtype=np.float32) for _ in texts]

        with tempfile.TemporaryDirectory() as folder:
            memory = LocalVectorMemory(f"{folder}/vectors.sqlite3", f"{folder}/cache",
                                       embedder=Embedder())
            try:
                memory.index("memory/7", "saved memory", kind="memory")
                memory.index("document/note", "indexed note", kind="document")
                self.assertEqual(memory.delete_source("memory", "memory/7"), 1)
                self.assertEqual(memory.count("memory"), 0)
                self.assertEqual(memory.count("document"), 1)
            finally:
                memory.close()

    def test_memory_forget_previews_and_deletes_only_after_confirmation(self):
        from frontier.terminal import FrontierTerminal

        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            try:
                memory_id = terminal.knowledge.remember("favorite color is green")
                with patch("frontier.terminal.Confirm.ask", return_value=True) as confirm, \
                     patch.object(terminal.vector_memory, "delete_source", return_value=1) as delete_vectors:
                    terminal._memory_command(f"forget {memory_id}")
                self.assertEqual(terminal.knowledge.memory_count(), 0)
                delete_vectors.assert_called_once_with("memory", f"memory/{memory_id}")
                self.assertIn("favorite color is green", output.getvalue())
                self.assertIn("deleted", output.getvalue().lower())
                confirm.assert_called_once()
            finally:
                terminal.knowledge.close()
                terminal.vector_memory.close()
                terminal.store.close()

    def test_declined_memory_forget_keeps_the_fact_and_vector(self):
        from frontier.terminal import FrontierTerminal

        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            try:
                memory_id = terminal.knowledge.remember("do not remove this")
                with patch("frontier.terminal.Confirm.ask", return_value=False), \
                     patch.object(terminal.vector_memory, "delete_source") as delete_vectors:
                    terminal._memory_command(f"forget {memory_id}")
                self.assertEqual(terminal.knowledge.memory_count(), 1)
                delete_vectors.assert_not_called()
                self.assertIn("kept", output.getvalue().lower())
            finally:
                terminal.knowledge.close()
                terminal.vector_memory.close()
                terminal.store.close()

    def test_schema_migrates_existing_memories_without_losing_history(self):
        import sqlite3
        from frontier.knowledge import LocalKnowledgeBase

        with tempfile.TemporaryDirectory() as folder:
            path = f"{folder}/knowledge.sqlite3"
            db = sqlite3.connect(path)
            db.executescript("""
                CREATE TABLE memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                INSERT INTO memories(text,source,created_at)
                VALUES('old favorite is blue','user','2025-01-01T00:00:00+00:00');
                CREATE TABLE documents (
                    source TEXT PRIMARY KEY,text TEXT NOT NULL,sha256 TEXT NOT NULL,indexed_at TEXT NOT NULL
                );
            """)
            db.commit()
            db.close()

            store = LocalKnowledgeBase(path)
            try:
                old = store.get_memory(1)
                self.assertEqual(old["text"], "old favorite is blue")
                self.assertIsNone(old["superseded_by"])
                self.assertEqual(store.active_memory_count(), 1)
            finally:
                store.close()

    def test_superseding_memory_preserves_history_and_removes_old_fact_from_recall(self):
        from frontier.knowledge import LocalKnowledgeBase

        with tempfile.TemporaryDirectory() as folder:
            store = LocalKnowledgeBase(f"{folder}/knowledge.sqlite3")
            try:
                old_id = store.remember("favorite color is green")
                result = store.supersede_memory(old_id, "favorite color is blue")

                self.assertEqual(result["old"]["id"], old_id)
                self.assertEqual(result["new"]["text"], "favorite color is blue")
                self.assertEqual(store.get_memory(old_id)["superseded_by"], result["new"]["id"])
                self.assertEqual(store.active_memory_count(), 1)
                self.assertEqual(store.memory_count(), 2)
                self.assertEqual([item["text"] for item in store.recall("favorite color")],
                                 ["favorite color is blue"])
                self.assertEqual(store.recall("green"), [])
                self.assertEqual(store.get_memory(old_id)["text"], "favorite color is green")
            finally:
                store.close()

    def test_supersession_rejects_missing_already_superseded_and_duplicate_facts_atomically(self):
        from frontier.knowledge import LocalKnowledgeBase

        with tempfile.TemporaryDirectory() as folder:
            store = LocalKnowledgeBase(f"{folder}/knowledge.sqlite3")
            try:
                old_id = store.remember("favorite color is green")
                replacement = store.supersede_memory(old_id, "favorite color is blue")
                for memory_id, text in (
                    (999, "unrelated replacement"),
                    (old_id, "another replacement"),
                    (replacement["new"]["id"], "favorite color is blue"),
                ):
                    with self.subTest(memory_id=memory_id, text=text):
                        before = store.memory_count()
                        with self.assertRaises(ValueError):
                            store.supersede_memory(memory_id, text)
                        self.assertEqual(store.memory_count(), before)
            finally:
                store.close()

    def test_hybrid_retrieval_discards_stale_vector_for_superseded_memory(self):
        from frontier.terminal import FrontierTerminal

        with tempfile.TemporaryDirectory() as folder:
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=io.StringIO()))
            try:
                old_id = terminal.knowledge.remember("favorite color is green")
                terminal.knowledge.supersede_memory(old_id, "favorite color is blue")
                terminal.semantic_memory_enabled = True
                stale = [{"kind": "memory", "source": f"memory/{old_id}", "score": 0.99,
                          "text": "favorite color is green"}]
                with patch.object(terminal.vector_memory, "search", return_value=stale):
                    results, counts = terminal._hybrid_local_retrieval("green")
                self.assertEqual(results, [])
                self.assertEqual(counts["semantic"], 0)
            finally:
                terminal.knowledge.close()
                terminal.vector_memory.close()
                terminal.store.close()

    def test_memory_correction_previews_and_commits_only_after_confirmation(self):
        from frontier.terminal import FrontierTerminal

        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            try:
                old_id = terminal.knowledge.remember("favorite color is green")
                with patch("frontier.terminal.Confirm.ask", return_value=False) as confirm, \
                     patch.object(terminal.vector_memory, "delete_source") as delete_vectors:
                    terminal._memory_command(f"correct {old_id} favorite color is blue")
                self.assertEqual(terminal.knowledge.memory_count(), 1)
                self.assertIsNone(terminal.knowledge.get_memory(old_id)["superseded_by"])
                delete_vectors.assert_not_called()
                self.assertIn("favorite color is green", output.getvalue())
                self.assertIn("favorite color is blue", output.getvalue())
                confirm.assert_called_once()
            finally:
                terminal.knowledge.close()
                terminal.vector_memory.close()
                terminal.store.close()

    def test_confirmed_memory_correction_replaces_active_vector_and_preserves_history(self):
        from frontier.terminal import FrontierTerminal

        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            try:
                old_id = terminal.knowledge.remember("favorite color is green")
                with patch("frontier.terminal.Confirm.ask", return_value=True), \
                     patch.object(terminal.vector_memory, "delete_source", return_value=1) as delete_vectors:
                    with patch.object(terminal.vector_memory, "index", return_value={"chunks": 1}) as index:
                        terminal.semantic_memory_enabled = True
                        terminal._memory_command(f"correct {old_id} favorite color is blue")
                old = terminal.knowledge.get_memory(old_id)
                active = terminal.knowledge.get_memory(old["superseded_by"])
                self.assertEqual(old["text"], "favorite color is green")
                self.assertEqual(active["text"], "favorite color is blue")
                self.assertEqual(terminal.knowledge.active_memory_count(), 1)
                delete_vectors.assert_called_once_with("memory", f"memory/{old_id}")
                index.assert_called_once_with(f"memory/{active['id']}", "favorite color is blue", kind="memory")
                self.assertIn("corrected", output.getvalue().lower())
            finally:
                terminal.knowledge.close()
                terminal.vector_memory.close()
                terminal.store.close()

    def test_correction_keeps_lexical_update_when_vector_cleanup_fails(self):
        from frontier.terminal import FrontierTerminal

        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            try:
                old_id = terminal.knowledge.remember("favorite color is green")
                terminal.semantic_memory_enabled = True
                with patch("frontier.terminal.Confirm.ask", return_value=True), \
                     patch.object(terminal.vector_memory, "delete_source", side_effect=OSError("index busy")), \
                     patch.object(terminal.vector_memory, "index", return_value={"chunks": 1}) as index:
                    terminal._memory_command(f"correct {old_id} favorite color is blue")
                old = terminal.knowledge.get_memory(old_id)
                self.assertIsNotNone(old["superseded_by"])
                self.assertEqual(terminal.knowledge.active_memory_count(), 1)
                index.assert_called_once_with(f"memory/{old['superseded_by']}",
                                              "favorite color is blue", kind="memory")
                self.assertIn("cleanup failed", output.getvalue())
                self.assertIn("indexed 1 replacement", output.getvalue())
            finally:
                terminal.knowledge.close()
                terminal.vector_memory.close()
                terminal.store.close()


if __name__ == "__main__":
    unittest.main()
