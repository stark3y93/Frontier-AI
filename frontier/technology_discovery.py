"""Read-only discovery of emerging AI technology leads."""

from __future__ import annotations

from typing import Callable
from urllib.parse import urlsplit

from .websearch import search_web


def discover_technologies(
    query: str,
    search: Callable = search_web,
    *,
    limit: int = 8,
) -> list[dict[str, str]]:
    """Search public sources and return bounded, explicitly unverified leads.

    This routine does not fetch result pages, install packages, download
    artifacts, or execute code. Its results require primary-source review.
    """
    if not isinstance(query, str) or not query.strip() or len(query) > 500:
        raise ValueError("technology query must be 1 to 500 characters")
    limit = max(1, min(int(limit), 8))
    scoped_query = (
        f"{query.strip()} recent AI technology release official source "
        "GitHub Hugging Face arXiv research paper model card"
    )
    raw_results = search(scoped_query, limit=limit)
    if not isinstance(raw_results, list):
        return []

    results = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        title, url, snippet = item.get("title"), item.get("url"), item.get("snippet", "")
        if not isinstance(title, str) or not title.strip() or not isinstance(url, str):
            continue
        try:
            parsed = urlsplit(url)
        except ValueError:
            continue
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            continue
        results.append({
            "title": title.strip()[:300],
            "url": url[:2000],
            "snippet": snippet[:1200] if isinstance(snippet, str) else "",
            "evidence_status": "unverified",
        })
        if len(results) >= limit:
            break
    return results
