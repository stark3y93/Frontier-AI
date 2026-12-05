"""Bounded, read-only polling of allowlisted official AI project feeds.

Release metadata is a discovery signal, not evidence that a component is useful,
secure, compatible, or safe to install. This module never downloads artifacts.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


# Only official upstream repositories are queried. Feed type is explicitly
# configured because some projects (notably llama.cpp) publish tags rather than
# GitHub Release objects.
WATCHED_REPOSITORIES: dict[str, dict[str, object]] = {
    "ggml-org/llama.cpp": {"feed": "tags", "focus": ["inference", "GGUF", "quantization", "Windows", "CUDA"]},
    "ollama/ollama": {"feed": "releases", "focus": ["local inference", "Windows", "CUDA", "models"]},
    "Qwen/Qwen4-35B-A3B": {"feed": "huggingface", "focus": ["open-weight models", "reasoning", "multimodal"]},
    "unslothai/unsloth": {"feed": "releases", "focus": ["quantization", "inference", "training"]},
    "LMCache/LMCache": {"feed": "releases", "focus": ["KV cache", "memory offload", "inference"]},
    "vllm-project/vllm": {"feed": "releases", "focus": ["inference", "quantization", "Windows", "CUDA"]},
    "NousResearch/hermes-agent": {"feed": "releases", "focus": ["agents", "skills", "memory", "security"]},
    "allenai/Molmo3-8B": {"feed": "huggingface", "focus": ["vision", "spatial intelligence", "open weights"]},
}

SCHEMA = "frontier.technology-watch.v1"
_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/+:-]{0,119}$")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INTEREST_TERMS = (
    "windows", "cuda", "gguf", "quant", "local", "offline", "memory",
    "cache", "embedding", "rerank", "tool", "agent", "browser", "vision",
    "spatial", "speech", "audio", "multimodal", "reasoning", "speculative",
)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail closed if an allowlisted metadata endpoint redirects elsewhere."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def detect_installed_capabilities(project_root: str | Path | None = None) -> dict:
    """Read the selected local model and installed Ollama binary version."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    detected: dict = {}
    settings_path = root / "config" / "settings.json"
    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        settings = {}
    if isinstance(settings, dict):
        engine, model = settings.get("engine"), settings.get("model")
        if isinstance(engine, str) and isinstance(model, str):
            detected["selected_model"] = {"engine": engine[:80], "model": model[:160], "manual": True}

    executable = shutil.which("ollama")
    if executable:
        try:
            result = subprocess.run([executable, "--version"], capture_output=True, text=True,
                                    timeout=3, check=False,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            match = re.search(r"\bversion\s+is\s+([0-9]+(?:\.[0-9]+){1,3})\b",
                              result.stdout + " " + result.stderr, re.IGNORECASE)
            if match:
                detected["ollama"] = {"version": match.group(1), "executable": executable}
        except (OSError, subprocess.SubprocessError):
            pass
    return detected


def _version_tuple(value: object) -> tuple[int, ...] | None:
    if not isinstance(value, str):
        return None
    match = re.match(r"^[vV]?([0-9]+(?:\.[0-9]+){1,3})(?:[-+].*)?$", value.strip())
    if not match:
        return None
    try:
        return tuple(int(part) for part in match.group(1).split("."))
    except ValueError:
        return None


def _now_utc(now: datetime | None = None) -> datetime:
    value = now or datetime.now(timezone.utc)
    if value.tzinfo is None:
        raise ValueError("now must include a timezone")
    return value.astimezone(timezone.utc)


def _timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _clean_text(value: object, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return _CONTROL_RE.sub("", value).strip()[:limit]


def _default_fetcher(url: str) -> list[dict]:
    """Fetch bounded JSON only from the configured GitHub/Hugging Face APIs."""
    github = url.startswith("https://api.github.com/repos/")
    huggingface = url.startswith("https://huggingface.co/api/models/")
    if not (github or huggingface) or len(url) > 500:
        raise ValueError("refusing a non-allowlisted official API URL")
    request = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github+json" if github else "application/json",
        "User-Agent": "Frontier-Technology-Monitor/1.0",
    })
    if github:
        request.add_header("X-GitHub-Api-Version", "2022-11-28")
    opener = urllib.request.build_opener(_NoRedirectHandler)
    with opener.open(request, timeout=7) as response:
        payload = response.read(1_000_001)
    if len(payload) > 1_000_000:
        raise ValueError("GitHub response exceeded the 1 MB limit")
    decoded = json.loads(payload.decode("utf-8"))
    if huggingface:
        if not isinstance(decoded, dict):
            raise ValueError("Hugging Face response was not a JSON object")
        return [decoded]
    if not isinstance(decoded, list):
        raise ValueError("GitHub response was not a JSON list")
    return decoded[:10]


def _entry(repo: str, item: dict, feed: str) -> dict | None:
    if feed == "huggingface":
        model_id = _clean_text(item.get("id") or item.get("modelId"), 240)
        revision = _clean_text(item.get("sha"), 64)
        if model_id.casefold() != repo.casefold() or not revision or not _TAG_RE.fullmatch(revision):
            return None
        date = _timestamp(item.get("lastModified"))
        return {
            "tag": revision[:12],
            "revision": revision,
            "title": model_id,
            "published_at": date.isoformat(timespec="seconds").replace("+00:00", "Z") if date else None,
            "url": f"https://huggingface.co/{repo}",
            "notes": _clean_text(item.get("pipeline_tag"), 4000),
            "prerelease": False,
            "evidence_status": "official_model_repository_metadata; weights_not_downloaded; compatibility_and_quality_unverified",
        }
    tag = _clean_text(item.get("tag_name") if feed == "releases" else item.get("name"), 120)
    if not tag or not _TAG_RE.fullmatch(tag):
        return None
    date_value = item.get("published_at") if feed == "releases" else None
    date = _timestamp(date_value)
    slug = tag.replace("/", "-")
    route = "releases/tag" if feed == "releases" else "tree"
    return {
        "tag": tag,
        "title": _clean_text(item.get("name") or tag, 240),
        "published_at": date.isoformat(timespec="seconds").replace("+00:00", "Z") if date else None,
        "url": f"https://github.com/{repo}/{route}/{slug}",
        "notes": _clean_text(item.get("body"), 4000),
        "prerelease": bool(item.get("prerelease", False)),
        "evidence_status": "official_repository_metadata; compatibility_and_quality_unverified",
    }


def _priority(entry: dict | None, focus: list[str], now: datetime) -> tuple[int, list[str]]:
    if not entry:
        return 0, []
    text = f"{entry.get('title', '')} {entry.get('notes', '')}".casefold()
    reasons: list[str] = []
    matched = [term for term in _INTEREST_TERMS if term in text]
    if matched:
        reasons.append("release text matches local capability interests: " + ", ".join(matched[:5]))
    if entry.get("published_at"):
        published = _timestamp(entry["published_at"])
        if published:
            age_days = max(0, (now - published).total_seconds() / 86400)
            if age_days <= 7:
                reasons.append("published within 7 days")
            elif age_days <= 30:
                reasons.append("published within 30 days")
            elif age_days <= 90:
                reasons.append("published within 90 days")
    # This score only orders human review. It is not a model-quality or fit score.
    score = min(55, len(matched) * 8)
    for days, points in ((7, 35), (30, 25), (90, 10)):
        published = _timestamp(entry.get("published_at"))
        if published and max(0, (now - published).total_seconds() / 86400) <= days:
            score += points
            break
    if focus:
        reasons.append("tracked capability areas: " + ", ".join(focus[:4]))
        score += 10
    return min(100, score), reasons


def _load_registry(path: Path) -> dict:
    if not path.exists():
        return {"schema": SCHEMA, "repositories": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("technology watch registry is unreadable; refusing to overwrite it") from exc
    if (not isinstance(payload, dict) or payload.get("schema") != SCHEMA
            or not isinstance(payload.get("repositories"), dict)):
        raise ValueError("technology watch registry has an unsupported schema")
    return payload


def _atomic_json_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def watch_official_releases(
    registry_path: str | Path,
    *,
    repositories: list[str] | tuple[str, ...] | None = None,
    fetcher: Callable[[str], list[dict]] = _default_fetcher,
    now: datetime | None = None,
    installed_components: dict | None = None,
) -> dict:
    """Poll allowlisted GitHub official feeds; never install or execute code."""
    selected = list(WATCHED_REPOSITORIES if repositories is None else repositories)
    if not selected or len(selected) > len(WATCHED_REPOSITORIES):
        raise ValueError("select between 1 and the allowlisted repositories")
    if len(set(selected)) != len(selected) or any(repo not in WATCHED_REPOSITORIES for repo in selected):
        raise ValueError("repository selection contains a duplicate or non-allowlisted project")

    path = Path(registry_path)
    registry = _load_registry(path)
    installed = detect_installed_capabilities() if installed_components is None else installed_components
    if not isinstance(installed, dict):
        raise ValueError("installed component snapshot must be an object")
    previous = {repo: row for repo, row in registry["repositories"].items()
                if repo in WATCHED_REPOSITORIES and isinstance(row, dict)}
    checked = _now_utc(now).isoformat(timespec="seconds").replace("+00:00", "Z")
    results = dict(previous)

    for repo in selected:
        spec = WATCHED_REPOSITORIES[repo]
        feed = str(spec["feed"])
        if feed == "huggingface":
            endpoint = f"https://huggingface.co/api/models/{repo}"
        else:
            endpoint = f"https://api.github.com/repos/{repo}/{feed}?per_page=10"
        old = previous.get(repo, {})
        row = dict(old) if isinstance(old, dict) else {}
        try:
            items = fetcher(endpoint)
            if not isinstance(items, list) or len(items) > 10:
                raise ValueError("feed response exceeded its item limit")
            latest = None
            for item in items:
                if not isinstance(item, dict) or item.get("draft", False):
                    continue
                latest = _entry(repo, item, feed)
                if latest is not None:
                    break
            if latest:
                old_latest = row.get("latest") if isinstance(row.get("latest"), dict) else {}
                latest["new_release"] = latest["tag"] != old_latest.get("tag")
                latest["first_observed"] = not bool(old_latest.get("tag"))
                latest["new_release"] = bool(old_latest.get("tag")) and latest["new_release"]
                row["latest"] = latest
            row["check_status"] = "ok" if latest else "empty"
            row.pop("error", None)
        except Exception as exc:
            row["check_status"] = "error"
            row["error"] = type(exc).__name__

        latest = row.get("latest") if isinstance(row.get("latest"), dict) else None
        priority, reasons = _priority(latest, list(spec["focus"]), _now_utc(now))
        installed_version = (installed.get("ollama", {}).get("version")
                             if repo == "ollama/ollama" and isinstance(installed.get("ollama"), dict)
                             else None)
        upstream_version = _version_tuple(latest.get("tag")) if latest else None
        local_version = _version_tuple(installed_version)
        update_available = (upstream_version > local_version and not latest.get("prerelease", False)
                            if upstream_version is not None and local_version is not None else None)
        if update_available:
            reasons.append(f"upstream Ollama {latest['tag']} is newer than installed {installed_version}")
            priority = min(100, priority + 20)
        row.update({
            "repository": repo,
            "feed": feed,
            "official_source": f"https://github.com/{repo}",
            "focus": list(spec["focus"]),
            "last_checked": checked,
            "review_priority": priority,
            "priority_reasons": reasons,
            "installed_version": installed_version,
            "upstream_update_available": update_available,
            "decision": "metadata-only; verify compatibility and quality before proposing installation",
        })
        results[repo] = row

    document = {"schema": SCHEMA, "checked_at": checked,
                "installed_capabilities": installed, "repositories": results,
                "policy": "Official GitHub metadata only. No downloads, code execution, model changes, or installation."}
    _atomic_json_write(path, document)
    return document
