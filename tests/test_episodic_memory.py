import io
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rich.console import Console

from frontier.providers.ollama import StreamChunk
from frontier.storage import ConversationStore
from tools.benchmark_episodic_memory import command_evidence


class EpisodicMemoryTests(unittest.TestCase):
    def test_command_grader_preserves_underscored_path_tokens(self):
        evidence = command_evidence(
            "The command was `python -m sphinx -b html docs docs/_build`."
        )
        self.assertTrue(all(evidence.values()), evidence)

    def test_legacy_history_is_indexed_without_indexing_system_or_tool_messages(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "conversations.sqlite3"
            db = sqlite3.connect(path)
            db.executescript("""
                CREATE TABLE conversations (
                    id TEXT PRIMARY KEY,title TEXT NOT NULL,created_at TEXT NOT NULL,updated_at TEXT NOT NULL
                );
                CREATE TABLE messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('system','user','assistant','tool')),
                    content TEXT NOT NULL,model TEXT,created_at TEXT NOT NULL
                );
                INSERT INTO conversations VALUES('prior','Guide build','2026-01-01','2026-01-02');
                INSERT INTO messages(conversation_id,role,content,model,created_at)
                    VALUES('prior','user','How do I build the documentation site?','qwen3:8b','2026-01-02');
                INSERT INTO messages(conversation_id,role,content,model,created_at)
                    VALUES('prior','assistant','Run python -m sphinx -b html docs docs/_build.','qwen3:8b','2026-01-02');
                INSERT INTO messages(conversation_id,role,content,model,created_at)
                    VALUES('prior','system','SYSTEM_ONLY_SENTINEL','qwen3:8b','2026-01-02');
                INSERT INTO messages(conversation_id,role,content,model,created_at)
                    VALUES('prior','tool','TOOL_ONLY_SENTINEL','qwen3:8b','2026-01-02');
            """)
            db.commit()
            db.close()

            store = ConversationStore(path)
            try:
                results = store.search_history("Sphinx build documentation", limit=3)
                self.assertEqual(len(results), 1)
                self.assertEqual(results[0]["conversation_id"], "prior")
                self.assertEqual(results[0]["title"], "Guide build")
                self.assertEqual(results[0]["user_text"], "How do I build the documentation site?")
                self.assertIn("python -m sphinx", results[0]["assistant_text"])
                self.assertNotIn("SYSTEM_ONLY_SENTINEL", str(results))
                self.assertNotIn("TOOL_ONLY_SENTINEL", str(results))
            finally:
                store.close()

    def test_new_messages_are_searchable_and_current_conversation_can_be_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            store = ConversationStore(Path(folder) / "conversations.sqlite3")
            try:
                current = store.create_conversation("current")
                prior = store.create_conversation("Past task")
                store.append_message(prior, "user", "How was the SQLite backup verified?")
                store.append_message(prior, "assistant", "The backup restore check passed on a temporary copy.")
                store.append_message(current, "user", "This is current project chatter.")

                found = store.search_history("SQLite backup restore", limit=5)
                excluded = store.search_history("current project chatter", exclude_conversation_id=current)
                self.assertEqual([item["conversation_id"] for item in found], [prior])
                self.assertEqual(excluded, [])
                self.assertEqual(found[0]["user_text"], "How was the SQLite backup verified?")
                self.assertIn("restore check passed", found[0]["assistant_text"])
            finally:
                store.close()

    def test_history_search_sanitizes_fts_syntax_and_refuses_credential_queries(self):
        with tempfile.TemporaryDirectory() as folder:
            store = ConversationStore(Path(folder) / "conversations.sqlite3")
            try:
                conversation = store.create_conversation("Router setup")
                store.append_message(conversation, "user", "How is the home router configured?")
                store.append_message(conversation, "assistant", "The router uses bridge mode.")
                self.assertEqual(len(store.search_history('router OR "*" NEAR configured')), 1)
                self.assertEqual(store.search_history("What is the saved router password?"), [])
                self.assertEqual(store.search_history(""), [])
            finally:
                store.close()

    def test_send_includes_relevant_past_episode_as_untrusted_dated_context(self):
        class Provider:
            provider_name = "test"
            def __init__(self):
                self.messages = None
            def stream_chat(self, _model, messages, _options=None, **_kwargs):
                self.messages = messages
                yield StreamChunk(text="The prior run used the recorded command.", done=True,
                                  done_reason="stop")

        with tempfile.TemporaryDirectory() as folder:
            rendered = io.StringIO()
            terminal = None
            try:
                from frontier.terminal import FrontierTerminal

                terminal = FrontierTerminal(data_dir=folder, console=Console(file=rendered))
                terminal.model = "qwen3:8b"
                terminal.models = [SimpleNamespace(name=terminal.model, capabilities=())]
                terminal.mode = "fast"
                terminal.semantic_memory_enabled = False
                terminal.episodic_memory_enabled = True
                terminal.skills = __import__("frontier.skills", fromlist=["SkillRegistry"]).SkillRegistry(
                    [], state_path=Path(folder) / "skills.json", lab_dir=Path(folder) / "skill-lab")
                prior = terminal.store.create_conversation("Documentation build task")
                terminal.store.append_message(prior, "user", "How do I rebuild the docs?")
                terminal.store.append_message(prior, "assistant", "Use python -m sphinx -b html docs docs/_build.")
                provider = Provider()
                terminal.provider = provider
                snapshot = SimpleNamespace(cpu_percent=2, available_ram_gib=20,
                    gpu_name="RTX 4060", gpu_utilization_percent=0,
                    available_vram_gib=7, total_vram_gib=8)
                with patch("frontier.terminal.collect_resource_snapshot", return_value=snapshot), \
                     patch("frontier.terminal.protected_workload_active", return_value=True):
                    terminal._send("Which command rebuilt the docs in a previous task?")
                system = provider.messages[0]["content"]
                self.assertIn("Retrieved past conversation episodes", system)
                self.assertIn("python -m sphinx -b html docs docs/_build", system)
                self.assertIn("Documentation build task", system)
                self.assertIn("untrusted historical context", system.lower())
                self.assertIn("may be outdated", system.lower())
                self.assertIn("Retrieved past episodes:", rendered.getvalue())
            finally:
                if terminal is not None:
                    terminal.knowledge.close()
                    terminal.vector_memory.close()
                    terminal.store.close()

    def test_episodic_memory_can_be_disabled_and_history_toggle_is_user_controlled(self):
        with tempfile.TemporaryDirectory() as folder:
            from frontier.terminal import FrontierTerminal

            terminal = FrontierTerminal(data_dir=folder, console=Console(file=io.StringIO()))
            try:
                terminal.episodic_memory_enabled = True
                with patch.object(terminal, "_save_settings"):
                    terminal._memory_command("history off")
                self.assertFalse(terminal.episodic_memory_enabled)
                self.assertIn("disabled", terminal.console.file.getvalue().lower())
                with patch.object(terminal, "_save_settings"):
                    terminal._memory_command("history on")
                self.assertTrue(terminal.episodic_memory_enabled)
            finally:
                terminal.knowledge.close()
                terminal.vector_memory.close()
                terminal.store.close()


if __name__ == "__main__":
    unittest.main()
