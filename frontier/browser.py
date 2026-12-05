"""Ephemeral, read-only Playwright browser without the user's browser profile."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from urllib.parse import urlsplit
from typing import Callable, Any


VENDOR = Path(__file__).resolve().parent / "_deps" / "playwright"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _browser_executable() -> Path | None:
    """Find a user-configured or commonly installed browser without downloading one."""
    configured = os.environ.get("FRONTIER_BROWSER_EXECUTABLE", "").strip()
    if configured:
        path = Path(configured).expanduser()
        if not path.is_file():
            raise RuntimeError("FRONTIER_BROWSER_EXECUTABLE does not name an existing file")
        return path
    for command in ("msedge", "microsoft-edge", "google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(command)
        if found:
            return Path(found)
    candidates = []
    for variable in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
        base = os.environ.get(variable)
        if base:
            candidates.append(Path(base) / "Microsoft/Edge/Application/msedge.exe")
    candidates.extend((Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
                       Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")))
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def read_page(url: str, *, approve_external: Callable[[str], bool],
              timeout_ms: int = 15_000, text_limit: int = 8_000) -> dict[str, Any]:
    """Navigate to one approved URL and return bounded visible text and metadata.

    Each visit uses an isolated temporary browser context, no existing profile,
    no credentials, no JavaScript, and same-origin network requests only.
    """
    if not isinstance(url, str) or len(url) > 2048:
        raise ValueError("URL must be 1-2,048 characters")
    parsed = urlsplit(url)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username or parsed.password or parsed.fragment):
        raise ValueError("only credential-free http(s) URLs without fragments are accepted")
    host = parsed.hostname.casefold().rstrip(".")
    if host not in LOCAL_HOSTS and not approve_external(url):
        return {"approved": False, "url": url, "message": "External browser navigation was not approved."}
    if VENDOR.is_dir() and str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError("Playwright is not installed; install the project requirements first") from exc

    allowed_netloc = parsed.netloc.casefold()
    executable = _browser_executable()
    with sync_playwright() as playwright:
        launch_options = {"headless": True, "chromium_sandbox": True,
                          "args": ["--disable-background-networking", "--disable-component-update",
                                   "--no-first-run", "--disable-sync", "--disable-default-apps"]}
        if executable:
            launch_options["executable_path"] = str(executable)
        browser = playwright.chromium.launch(**launch_options)
        try:
            context = browser.new_context(java_script_enabled=False, accept_downloads=False,
                                          service_workers="block", permissions=[])
            page = context.new_page()

            def filter_request(route, request):
                request_url = urlsplit(request.url)
                if request_url.scheme in {"http", "https"} and request_url.netloc.casefold() == allowed_netloc:
                    route.continue_()
                else:
                    route.abort("blockedbyclient")

            page.route("**/*", filter_request)
            response = page.goto(url, wait_until="domcontentloaded",
                                 timeout=max(1000, min(int(timeout_ms), 30_000)))
            text = page.locator("body").inner_text(timeout=3000) if page.locator("body").count() else ""
            return {"approved": True, "requested_url": url, "final_url": page.url,
                    "status": response.status if response else None,
                    "title": page.title()[:500], "text": text[:max(1, min(text_limit, 12_000))],
                    "browser": "system browser via Playwright" if executable else "Playwright-managed Chromium",
                    "profile": "temporary; no user profile",
                    "javascript": False, "cross_origin_requests": "blocked"}
        finally:
            browser.close()
