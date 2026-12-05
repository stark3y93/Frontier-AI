import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path


class OfficialTechnologyMonitorTests(unittest.TestCase):
    def test_reads_only_allowlisted_official_github_endpoints_and_records_new_release(self):
        from frontier.technology_monitor import WATCHED_REPOSITORIES, watch_official_releases

        with tempfile.TemporaryDirectory() as folder:
            urls = []

            def fetch(url):
                urls.append(url)
                return [{
                    "tag_name": "v0.40.21", "name": "Qwen4 and CUDA support",
                    "html_url": "https://github.com/ollama/ollama/releases/tag/v0.40.21",
                    "published_at": "2026-12-04T12:00:00Z", "body": "Windows CUDA build and llama.cpp update",
                    "prerelease": False,
                }]

            result = watch_official_releases(
                Path(folder) / "technology-watch.json", repositories=["ollama/ollama"],
                fetcher=fetch, now=datetime(2026, 12, 5, tzinfo=timezone.utc),
                installed_components={"ollama": {"version": "0.40.19"},
                                      "selected_model": {"engine": "ollama", "model": "qwen3:8b", "manual": True}})

            self.assertEqual(len(urls), 1)
            self.assertTrue(urls[0].startswith("https://api.github.com/repos/ollama/ollama/"))
            self.assertTrue(result["repositories"]["ollama/ollama"]["latest"]["first_observed"])
            self.assertFalse(result["repositories"]["ollama/ollama"]["latest"]["new_release"])
            self.assertEqual(result["repositories"]["ollama/ollama"]["latest"]["tag"], "v0.40.21")
            self.assertTrue(result["repositories"]["ollama/ollama"]["upstream_update_available"])
            self.assertEqual(result["repositories"]["ollama/ollama"]["installed_version"], "0.40.19")
            self.assertIn("qwen3:8b", result["installed_capabilities"]["selected_model"]["model"])
            self.assertGreater(result["repositories"]["ollama/ollama"]["review_priority"], 0)
            saved = json.loads((Path(folder) / "technology-watch.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["repositories"], result["repositories"])
            self.assertEqual(set(WATCHED_REPOSITORIES) >= {"ggml-org/llama.cpp"}, True)

    def test_rejects_repositories_not_in_the_compiled_allowlist(self):
        from frontier.technology_monitor import watch_official_releases

        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                watch_official_releases(Path(folder) / "watch.json", repositories=["attacker/repo"])

    def test_http_redirects_are_rejected_to_preserve_official_host_boundary(self):
        from frontier.technology_monitor import _NoRedirectHandler

        handler = _NoRedirectHandler()
        result = handler.redirect_request(None, None, 302, "Found", {}, "https://evil.test/payload")
        self.assertIsNone(result)

    def test_tracks_pinned_hugging_face_model_metadata_without_fetching_weights(self):
        from frontier.technology_monitor import watch_official_releases

        with tempfile.TemporaryDirectory() as folder:
            urls = []

            def fetch(url):
                urls.append(url)
                return [{"id": "Qwen/Qwen4-35B-A3B", "sha": "a" * 40,
                         "lastModified": "2026-12-04T12:00:00Z", "pipeline_tag": "image-text-to-text",
                         "siblings": [{"rfilename": "model.safetensors"}]}]

            result = watch_official_releases(Path(folder) / "watch.json",
                repositories=["Qwen/Qwen4-35B-A3B"], fetcher=fetch,
                now=datetime(2026, 12, 5, tzinfo=timezone.utc))
            row = result["repositories"]["Qwen/Qwen4-35B-A3B"]
            self.assertEqual(urls, ["https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B"])
            self.assertEqual(row["latest"]["revision"], "a" * 40)
            self.assertEqual(row["latest"]["url"], "https://huggingface.co/Qwen/Qwen4-35B-A3B")
            self.assertIn("weights_not_downloaded", row["latest"]["evidence_status"])

    def test_keeps_last_known_release_and_marks_error_when_official_source_fails(self):
        from frontier.technology_monitor import watch_official_releases

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "watch.json"
            def first_fetch(_url):
                return [{"name": "b1", "commit": {"sha": "abc123"}}]

            first = watch_official_releases(path, repositories=["ggml-org/llama.cpp"], fetcher=first_fetch)
            second = watch_official_releases(path, repositories=["ggml-org/llama.cpp"],
                                             fetcher=lambda _url: (_ for _ in ()).throw(TimeoutError("offline")))
            row = second["repositories"]["ggml-org/llama.cpp"]
            self.assertEqual(row["latest"], first["repositories"]["ggml-org/llama.cpp"]["latest"])
            self.assertEqual(row["check_status"], "error")
            self.assertEqual(row["error"], "TimeoutError")

    def test_release_fields_are_sanitized_and_bounded(self):
        from frontier.technology_monitor import watch_official_releases

        with tempfile.TemporaryDirectory() as folder:
            result = watch_official_releases(
                Path(folder) / "watch.json", repositories=["ollama/ollama"],
                fetcher=lambda _url: [{
                    "tag_name": "v2", "name": "x" * 500, "html_url": "https://evil.test/steal",
                    "published_at": "not-a-time", "body": "z" * 10000, "prerelease": False,
                }])
            latest = result["repositories"]["ollama/ollama"]["latest"]
            self.assertLessEqual(len(latest["title"]), 240)
            self.assertLessEqual(len(latest["notes"]), 4000)
            self.assertTrue(latest["url"].startswith("https://github.com/ollama/ollama/"))
            self.assertIsNone(latest["published_at"])

    def test_terminal_watch_command_uses_local_registry_and_discloses_heuristic(self):
        import io
        from rich.console import Console
        from unittest.mock import patch
        from frontier.terminal import FrontierTerminal

        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            fake = {
                "repositories": {
                    "ollama/ollama": {"repository": "ollama/ollama", "review_priority": 60,
                        "latest": {"tag": "v1", "title": "Local inference", "url":
                            "https://github.com/ollama/ollama/releases/tag/v1", "new_release": True,
                            "evidence_status": "official_repository_metadata; compatibility_and_quality_unverified"},
                        "check_status": "ok"},
                }
            }
            original_model = terminal.model
            try:
                with patch("frontier.terminal.watch_official_releases", return_value=fake) as watch:
                    terminal._command("/tech", "watch")
                watch.assert_called_once_with(Path(folder) / "technology-watch.json")
                self.assertEqual(terminal.model, original_model)
                self.assertIn("heuristic only", output.getvalue())
                self.assertIn("downloaded or executed", output.getvalue())
            finally:
                terminal.knowledge.close()
                terminal.vector_memory.close()
                terminal.store.close()


if __name__ == "__main__":
    unittest.main()
