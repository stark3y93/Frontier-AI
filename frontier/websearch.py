"""Small opt-in public web search using DuckDuckGo's HTML results endpoint."""

from __future__ import annotations

from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote_plus, urlsplit
from urllib.request import Request, urlopen


class _ResultsParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self.capture: str | None = None
        self.capture_tag: str | None = None
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())
        if tag == "a" and ("result__a" in classes or "result-link" in classes):
            href = attributes.get("href", "")
            self.results.append({"title": "", "url": _unwrap_url(href), "snippet": ""})
            self.capture, self.capture_tag, self.parts = "title", tag, []
        elif self.results and ("result__snippet" in classes or "result-snippet" in classes):
            self.capture, self.capture_tag, self.parts = "snippet", tag, []

    def handle_data(self, data):
        if self.capture:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if self.capture and tag == self.capture_tag:
            value = " ".join("".join(self.parts).split())
            if self.capture == "title" and self.results:
                self.results[-1]["title"] = value
            elif self.capture == "snippet" and self.results:
                self.results[-1]["snippet"] = value
            self.capture = self.capture_tag = None
            self.parts = []


def _unwrap_url(value: str) -> str:
    parsed = urlsplit(value)
    query = parse_qs(parsed.query)
    target = query.get("uddg", [value])[0]
    candidate = urlsplit(target)
    return target if candidate.scheme in {"http", "https"} and candidate.hostname else ""


def parse_search_results(html: str, *, limit: int = 5) -> list[dict[str, str]]:
    if not isinstance(html, str):
        raise ValueError("search response must be text")
    parser = _ResultsParser()
    parser.feed(html[:2_000_000])
    rows = [row for row in parser.results if row["title"] and row["url"]]
    return rows[:max(1, min(int(limit), 10))]


def search_web(query: str, *, limit: int = 5, timeout: float = 12.0) -> list[dict[str, str]]:
    """Search public web results; only the query is sent to DuckDuckGo."""
    if not isinstance(query, str) or not query.strip() or len(query) > 500:
        raise ValueError("search query must be 1 to 500 characters")
    # DuckDuckGo's main HTML endpoint may return a bot-check page (HTTP 202);
    # its Lite endpoint provides a stable lightweight result table instead.
    url = "https://lite.duckduckgo.com/lite/?q=" + quote_plus(query.strip())
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; Frontier-AI/0.1; user-initiated local search)"})
    try:
        with urlopen(request, timeout=max(2.0, min(timeout, 30.0))) as response:
            body = response.read(2_000_000)
            charset = response.headers.get_content_charset() or "utf-8"
        text = body.decode(charset, errors="replace")
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"web search unavailable: {exc}") from exc
    return parse_search_results(text, limit=limit)
