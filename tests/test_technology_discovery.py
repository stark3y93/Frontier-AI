import io
import tempfile
import unittest
from unittest.mock import patch

from rich.console import Console


class TechnologyDiscoveryTests(unittest.TestCase):
    def test_discovery_labels_results_as_unverified_and_uses_official_source_scope(self):
        from frontier.technology_discovery import discover_technologies

        seen = {}

        def search(query, *, limit):
            seen["query"] = query
            seen["limit"] = limit
            return [{"title": "Qwen release", "url": "https://github.com/QwenLM/Qwen4",
                     "snippet": "Release notes"}]

        results = discover_technologies("Qwen4", search)

        self.assertEqual(seen["limit"], 8)
        self.assertIn("GitHub", seen["query"])
        self.assertIn("Hugging Face", seen["query"])
        self.assertIn("arXiv", seen["query"])
        self.assertEqual(results[0]["evidence_status"], "unverified")
        self.assertEqual(results[0]["url"], "https://github.com/QwenLM/Qwen4")

    def test_discovery_discards_malformed_and_non_http_results(self):
        from frontier.technology_discovery import discover_technologies

        results = discover_technologies("models", lambda *_args, **_kwargs: [
            {"title": "", "url": "https://example.com", "snippet": "missing title"},
            {"title": "unsafe", "url": "file:///secret", "snippet": "bad scheme"},
            {"title": "ok", "url": "https://arxiv.org/abs/1234", "snippet": "paper"},
        ])

        self.assertEqual([item["title"] for item in results], ["ok"])

    def test_tech_command_shows_unverified_sources_without_changing_model_selection(self):
        from frontier.terminal import FrontierTerminal

        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            try:
                original_model = terminal.model
                with patch("frontier.terminal.search_web", return_value=[{
                    "title": "Official project", "url": "https://github.com/example/project",
                    "snippet": "Release notes",
                }]) as search:
                    terminal._command("/tech", "example project")
                self.assertEqual(terminal.model, original_model)
                self.assertIn("unverified", output.getvalue().lower())
                self.assertIn("github.com/example/project", output.getvalue())
                search.assert_called_once()
            finally:
                terminal.knowledge.close()
                terminal.vector_memory.close()
                terminal.store.close()


if __name__ == "__main__":
    unittest.main()
