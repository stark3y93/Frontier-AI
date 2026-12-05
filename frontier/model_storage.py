"""Conservative storage preflight for public Ollama model pulls."""

from __future__ import annotations

import json
import hashlib
import os
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GIB = 1024 ** 3
_MAX_MANIFEST_BYTES = 64 * 1024
_MAX_LAYER_BYTES = 4 * 1024 ** 4
_DEFAULT_RESERVE_BYTES = 2 * GIB
_ACCEPT = ", ".join((
    "application/vnd.docker.distribution.manifest.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
))
_SEGMENT_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,127}$")
_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_DIGEST_RE = re.compile(r"^sha256:([0-9a-f]{64})$")
_MANIFEST_TYPES = frozenset({
    "application/vnd.docker.distribution.manifest.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
})


class ModelStorageError(ValueError):
    """The remote manifest or local model-store capacity cannot be trusted."""


@dataclass(frozen=True)
class ModelPullEstimate:
    model: str
    registry_url: str
    model_store_path: str
    available_bytes: int
    download_bytes: int
    reused_bytes: int
    reserve_bytes: int
    manifest_sha256: str

    @property
    def fits(self) -> bool:
        return self.available_bytes - self.download_bytes >= self.reserve_bytes

    @property
    def free_after_download_bytes(self) -> int:
        return self.available_bytes - self.download_bytes


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def parse_ollama_model_reference(model: str) -> tuple[str, str]:
    """Map standard Ollama model[:tag] names to the fixed public registry path."""
    if not isinstance(model, str) or not model or len(model) > 260:
        raise ValueError("Enter a bounded Ollama model[:tag] name")
    if model.casefold().endswith(":cloud") or any(char in model for char in "@?#\\"):
        raise ValueError("Cloud, URL, digest, and path-based model references cannot be preflighted")
    if model.count(":") > 1:
        raise ValueError("Model reference may contain only one tag separator")
    name, separator, tag = model.partition(":")
    if separator and not _TAG_RE.fullmatch(tag):
        raise ValueError("Model tag contains unsupported characters")
    if not separator:
        tag = "latest"
    segments = name.split("/")
    if len(segments) not in {1, 2} or any(not _SEGMENT_RE.fullmatch(part) for part in segments):
        raise ValueError("Only standard public Ollama model and namespace/model names are supported")
    if len(segments) == 1:
        segments.insert(0, "library")
    return "/".join(segments), tag


def fetch_ollama_manifest(model: str, *, timeout: float = 5.0) -> dict[str, Any]:
    """Fetch bounded, read-only metadata from Ollama's fixed public registry."""
    repository, tag = parse_ollama_model_reference(model)
    url = "https://registry.ollama.ai/v2/" + repository + "/manifests/" + urllib.parse.quote(tag, safe="")
    request = urllib.request.Request(url, headers={"Accept": _ACCEPT, "Accept-Encoding": "identity"})
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        with opener.open(request, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if content_type not in _MANIFEST_TYPES:
                raise ModelStorageError("registry returned an unsupported manifest content type")
            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                try:
                    if int(content_length) < 0 or int(content_length) > _MAX_MANIFEST_BYTES:
                        raise ModelStorageError("registry manifest exceeds the size limit")
                except ValueError as exc:
                    if isinstance(exc, ModelStorageError):
                        raise
                    raise ModelStorageError("registry returned an invalid content length") from exc
            body = response.read(_MAX_MANIFEST_BYTES + 1)
    except ModelStorageError:
        raise
    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
        raise ModelStorageError(f"cannot verify Ollama registry manifest: {type(exc).__name__}: {exc}") from exc
    if len(body) > _MAX_MANIFEST_BYTES:
        raise ModelStorageError("registry manifest exceeds the size limit")
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelStorageError("registry returned malformed manifest JSON") from exc
    if not isinstance(payload, dict):
        raise ModelStorageError("registry manifest must be a JSON object")
    return payload


def disk_free_bytes(path: str | Path) -> int | None:
    """Return free bytes on the nearest existing ancestor volume."""
    try:
        candidate = Path(path).expanduser().resolve()
        probe = candidate
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        return int(shutil.disk_usage(probe).free)
    except (OSError, RuntimeError, TypeError, ValueError):
        return None


def _manifest_blobs(manifest: dict[str, Any]) -> dict[str, int]:
    if (manifest.get("schemaVersion") != 2
            or manifest.get("mediaType") not in _MANIFEST_TYPES):
        raise ModelStorageError("registry manifest schema or media type is unsupported")
    descriptors: list[Any] = []
    config = manifest.get("config")
    if config is not None:
        descriptors.append(config)
    layers = manifest.get("layers")
    if not isinstance(layers, list) or not layers or len(layers) > 128:
        raise ModelStorageError("registry manifest has no bounded model-layer list")
    descriptors.extend(layers)
    blobs: dict[str, int] = {}
    for descriptor in descriptors:
        if not isinstance(descriptor, dict):
            raise ModelStorageError("registry manifest contains an invalid blob descriptor")
        digest = descriptor.get("digest")
        match = _DIGEST_RE.fullmatch(digest) if isinstance(digest, str) else None
        size = descriptor.get("size")
        if (not match or isinstance(size, bool) or not isinstance(size, int)
                or size < 0 or size > _MAX_LAYER_BYTES):
            raise ModelStorageError("registry manifest contains an invalid digest or blob size")
        key = match.group(1)
        if key in blobs and blobs[key] != size:
            raise ModelStorageError("registry manifest assigns conflicting sizes to a digest")
        blobs[key] = size
    if not blobs:
        raise ModelStorageError("registry manifest describes no downloadable blobs")
    return blobs


def estimate_ollama_pull(model: str, *, model_store_path: str | Path | None = None,
                         reserve_bytes: int = _DEFAULT_RESERVE_BYTES) -> ModelPullEstimate:
    """Estimate uncached bytes and require a fixed reserve before model pulls."""
    if isinstance(reserve_bytes, bool) or not isinstance(reserve_bytes, int) or reserve_bytes < 0:
        raise ValueError("disk reserve must be a non-negative integer byte count")
    repository, tag = parse_ollama_model_reference(model)
    store = Path(model_store_path or os.environ.get("OLLAMA_MODELS")
                 or Path.home() / ".ollama" / "models").expanduser().resolve()
    available = disk_free_bytes(store)
    if available is None:
        raise ModelStorageError(f"free space cannot be measured for model store {store}")
    manifest = fetch_ollama_manifest(model)
    blobs = _manifest_blobs(manifest)
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                                ensure_ascii=False).encode("utf-8")
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    blob_dir = store / "blobs"
    download_bytes = 0
    reused_bytes = 0
    for digest, size in blobs.items():
        blob_path = blob_dir / f"sha256-{digest}"
        try:
            already_present = blob_path.is_file() and blob_path.stat().st_size == size
        except OSError:
            already_present = False
        if already_present:
            reused_bytes += size
        else:
            download_bytes += size
    url = "https://registry.ollama.ai/v2/" + repository + "/manifests/" + urllib.parse.quote(tag, safe="")
    return ModelPullEstimate(model=model, registry_url=url, model_store_path=str(store),
                             available_bytes=available, download_bytes=download_bytes,
                             reused_bytes=reused_bytes, reserve_bytes=reserve_bytes,
                             manifest_sha256=manifest_sha256)
