import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from frontier.model_storage import (
    GIB,
    ModelStorageError,
    estimate_ollama_pull,
    parse_ollama_model_reference,
)


def _descriptor(label, size):
    import hashlib
    digest = hashlib.sha256(label.encode()).hexdigest()
    return {"digest": f"sha256:{digest}", "size": size,
            "mediaType": "application/vnd.ollama.image.model"}


class ModelStorageTests(unittest.TestCase):
    def test_parses_official_registry_model_reference_forms(self):
        self.assertEqual(parse_ollama_model_reference("qwen3:8b"),
                         ("library/qwen3", "8b"))
        self.assertEqual(parse_ollama_model_reference("team/model:v1.2"),
                         ("team/model", "v1.2"))
        self.assertEqual(parse_ollama_model_reference("model"),
                         ("library/model", "latest"))

    def test_rejects_cloud_tags_and_registry_or_path_injection(self):
        for model in ("qwen3:cloud", "https://evil.invalid/model:latest",
                      "../escape:latest", "team/model/extra:latest", "model:tag:other"):
            with self.subTest(model=model), self.assertRaises(ValueError):
                parse_ollama_model_reference(model)

    def test_estimate_counts_unique_missing_blobs_and_reserve(self):
        config = _descriptor("config", 100)
        shared = _descriptor("shared", 300)
        new = _descriptor("new", 500)
        manifest = {"schemaVersion": 2, "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
                    "config": config, "layers": [shared, new, shared]}
        with tempfile.TemporaryDirectory() as folder:
            store = Path(folder)
            blobs = store / "blobs"
            blobs.mkdir()
            digest = shared["digest"].split(":", 1)[1]
            (blobs / f"sha256-{digest}").write_bytes(b"x" * shared["size"])
            with patch("frontier.model_storage.fetch_ollama_manifest", return_value=manifest), \
                    patch("frontier.model_storage.disk_free_bytes", return_value=2 * GIB + 600):
                estimate = estimate_ollama_pull("model:test", model_store_path=store,
                                                reserve_bytes=2 * GIB)

        self.assertEqual(estimate.download_bytes, 600)
        self.assertEqual(estimate.reused_bytes, 300)
        self.assertEqual(estimate.available_bytes, 2 * GIB + 600)
        self.assertTrue(estimate.fits)

    def test_blocks_when_missing_blobs_plus_reserve_exceed_free_space(self):
        manifest = {"schemaVersion": 2, "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
                    "config": _descriptor("config", 100), "layers": [_descriptor("weights", 5 * GIB)]}
        with tempfile.TemporaryDirectory() as folder, \
                patch("frontier.model_storage.fetch_ollama_manifest", return_value=manifest), \
                patch("frontier.model_storage.disk_free_bytes", return_value=6 * GIB):
            estimate = estimate_ollama_pull("model:big", model_store_path=folder,
                                            reserve_bytes=2 * GIB)
        self.assertFalse(estimate.fits)
        self.assertEqual(estimate.download_bytes, 5 * GIB + 100)

    def test_invalid_manifest_fails_closed(self):
        invalid = {"schemaVersion": 2,
                   "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
                   "config": _descriptor("config", -1), "layers": []}
        with tempfile.TemporaryDirectory() as folder, \
                patch("frontier.model_storage.fetch_ollama_manifest", return_value=invalid), \
                self.assertRaises(ModelStorageError):
            estimate_ollama_pull("model:big", model_store_path=folder)

    def test_manifest_fetch_uses_only_fixed_registry_without_redirects(self):
        body = json.dumps({"schemaVersion": 2,
                           "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
                           "config": _descriptor("config", 1),
                           "layers": [_descriptor("weights", 2)]}).encode()

        class Response(io.BytesIO):
            headers = {"Content-Type": "application/vnd.docker.distribution.manifest.v2+json"}
            def __enter__(self): return self
            def __exit__(self, *_args): self.close()

        opener = SimpleNamespace(open=unittest.mock.Mock(return_value=Response(body)))
        with patch("frontier.model_storage.urllib.request.build_opener", return_value=opener):
            from frontier.model_storage import fetch_ollama_manifest
            manifest = fetch_ollama_manifest("qwen3:8b")
        request = opener.open.call_args.args[0]
        self.assertEqual(request.full_url,
                         "https://registry.ollama.ai/v2/library/qwen3/manifests/8b")
        self.assertEqual(manifest["schemaVersion"], 2)

    def test_manifest_redirect_is_rejected(self):
        from frontier.model_storage import fetch_ollama_manifest

        opener = SimpleNamespace(open=unittest.mock.Mock(side_effect=urllib.error.HTTPError(
            "https://registry.ollama.ai/v2/library/model/manifests/latest", 302,
            "Found", {}, io.BytesIO(b""))))
        with patch("frontier.model_storage.urllib.request.build_opener", return_value=opener), \
                self.assertRaises(ModelStorageError):
            fetch_ollama_manifest("model")


if __name__ == "__main__":
    unittest.main()
