import shutil
import io
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rich.console import Console

from frontier.resources import collect_resource_snapshot
from frontier.terminal import FrontierTerminal


class ResourceTelemetryTests(unittest.TestCase):
    def test_snapshot_reports_project_and_model_store_disk_headroom(self):
        import psutil

        def usage_for(path):
            if str(path).endswith("project"):
                return shutil._ntuple_diskusage(100, 80, 20)
            return shutil._ntuple_diskusage(200, 150, 50)

        with patch.object(psutil, "virtual_memory", return_value=SimpleNamespace(
                available=8 * 1024**3, total=16 * 1024**3)), \
                patch.object(psutil, "cpu_percent", return_value=12.0), \
                patch("frontier.resources.shutil.which", return_value=None), \
                patch("frontier.resources.shutil.disk_usage", side_effect=usage_for):
            snapshot = collect_resource_snapshot(
                project_path="C:/project", model_store_path="D:/models")

        self.assertEqual(snapshot.project_disk_free_gib, round(20 / 1024**3, 3))
        self.assertEqual(snapshot.model_store_disk_free_gib, round(50 / 1024**3, 3))
        self.assertEqual(snapshot.model_store_path, "D:\\models")

    def test_disk_telemetry_failure_does_not_disable_resource_snapshot(self):
        import psutil

        with patch.object(psutil, "virtual_memory", return_value=SimpleNamespace(
                available=8 * 1024**3, total=16 * 1024**3)), \
                patch.object(psutil, "cpu_percent", return_value=12.0), \
                patch("frontier.resources.shutil.which", return_value=None), \
                patch("frontier.resources.shutil.disk_usage", side_effect=OSError("offline volume")):
            snapshot = collect_resource_snapshot(
                project_path="C:/project", model_store_path="D:/models")

        self.assertEqual(snapshot.available_ram_gib, 8.0)
        self.assertIsNone(snapshot.project_disk_free_gib)
        self.assertIsNone(snapshot.model_store_disk_free_gib)

    def test_pull_discloses_model_store_headroom_without_starting_download_on_decline(self):
        from unittest.mock import Mock

        output = io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            provider = Mock()
            terminal.provider = provider
            terminal.provider_key = "ollama"
            provider.estimate_model_pull.return_value = SimpleNamespace(
                download_bytes=0, reused_bytes=5 * 1024**3,
                available_bytes=int(7.5 * 1024**3), reserve_bytes=2 * 1024**3,
                model_store_path="D:\\OllamaModels", fits=True)
            with patch("frontier.terminal.Confirm.ask", return_value=False):
                terminal._pull("qwen4:latest")
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()

        text = " ".join(output.getvalue().split())
        self.assertIn("7.50 GiB free", text)
        self.assertIn("estimated new blobs 0.00 GiB", text)
        self.assertIn("protected reserve 2.00 GiB", text)
        self.assertIn("Download cancelled", text)
        provider.estimate_model_pull.assert_called_once_with("qwen4:latest")
        provider.pull_model.assert_not_called()

    def test_pull_blocks_insufficient_storage_before_confirmation_or_download(self):
        from unittest.mock import Mock

        output = io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            provider = Mock()
            provider.estimate_model_pull.return_value = SimpleNamespace(
                download_bytes=37 * 1024**3, reused_bytes=0,
                available_bytes=7 * 1024**3, reserve_bytes=2 * 1024**3,
                model_store_path="D:\\OllamaModels", fits=False)
            terminal.provider = provider
            terminal.provider_key = "ollama"
            with patch("frontier.terminal.Confirm.ask") as confirm:
                terminal._pull("qwen4:latest")
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()

        self.assertIn("Pull blocked", output.getvalue())
        self.assertIn("No download started", output.getvalue())
        confirm.assert_not_called()
        provider.pull_model.assert_not_called()

    def test_pull_blocks_when_remote_size_cannot_be_verified(self):
        from unittest.mock import Mock

        output = io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            provider = Mock()
            provider.estimate_model_pull.side_effect = OSError("registry unavailable")
            terminal.provider = provider
            terminal.provider_key = "ollama"
            with patch("frontier.terminal.Confirm.ask") as confirm:
                terminal._pull("model:new")
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()

        self.assertIn("registry size or model-store headroom could not be verified", output.getvalue())
        self.assertIn("No download started", output.getvalue())
        confirm.assert_not_called()
        provider.pull_model.assert_not_called()

    def test_pull_rechecks_registry_fingerprint_after_confirmation(self):
        from unittest.mock import Mock

        output = io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            provider = Mock()
            estimate = SimpleNamespace(download_bytes=100, reused_bytes=0,
                                       available_bytes=8 * 1024**3,
                                       reserve_bytes=2 * 1024**3,
                                       model_store_path="D:\\OllamaModels",
                                       manifest_sha256="before", fits=True)
            changed = SimpleNamespace(**{**vars(estimate), "manifest_sha256": "after"})
            provider.estimate_model_pull.side_effect = [estimate, changed]
            terminal.provider = provider
            terminal.provider_key = "ollama"
            with patch("frontier.terminal.Confirm.ask", return_value=True):
                terminal._pull("model:latest")
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()

        self.assertIn("manifest changed since review", " ".join(output.getvalue().split()))
        self.assertEqual(provider.estimate_model_pull.call_count, 2)
        provider.pull_model.assert_not_called()

    def test_pull_rechecks_storage_reserve_after_confirmation(self):
        from unittest.mock import Mock

        output = io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            provider = Mock()
            reviewed = SimpleNamespace(download_bytes=100, reused_bytes=0,
                                       available_bytes=8 * 1024**3,
                                       reserve_bytes=2 * 1024**3,
                                       model_store_path="D:\\OllamaModels",
                                       manifest_sha256="same", fits=True)
            current = SimpleNamespace(**{**vars(reviewed), "available_bytes": 2 * 1024**3 - 1,
                                         "fits": False})
            provider.estimate_model_pull.side_effect = [reviewed, current]
            terminal.provider = provider
            terminal.provider_key = "ollama"
            with patch("frontier.terminal.Confirm.ask", return_value=True):
                terminal._pull("model:latest")
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()

        self.assertIn("Pull blocked after confirmation", " ".join(output.getvalue().split()))
        provider.pull_model.assert_not_called()

    def test_pull_downloads_only_after_matching_manifest_and_space_recheck(self):
        from unittest.mock import Mock

        output = io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            provider = Mock()
            estimate = SimpleNamespace(download_bytes=100, reused_bytes=0,
                                       available_bytes=8 * 1024**3,
                                       reserve_bytes=2 * 1024**3,
                                       model_store_path="D:\\OllamaModels",
                                       manifest_sha256="same", fits=True)
            provider.estimate_model_pull.side_effect = [estimate, estimate]
            provider.pull_model.return_value = iter([{"status": "success"}])
            terminal.provider = provider
            terminal.provider_key = "ollama"
            with patch("frontier.terminal.Confirm.ask", return_value=True):
                terminal._pull("model:latest")
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()

        self.assertIn("Model pull finished", output.getvalue())
        self.assertEqual(provider.estimate_model_pull.call_count, 2)
        provider.pull_model.assert_called_once_with("model:latest")


if __name__ == "__main__":
    unittest.main()
