"""Explicitly refresh Frontier's read-only official AI technology watch."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontier.technology_monitor import watch_official_releases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=ROOT / "data" / "technology-watch.json",
                        help="local JSON registry path (default: Frontier data folder)")
    parser.add_argument("--repo", action="append", dest="repositories",
                        help="poll one allowlisted owner/repository; may be repeated")
    args = parser.parse_args()
    try:
        result = watch_official_releases(args.registry, repositories=args.repositories)
    except Exception as exc:
        print(f"Technology watch failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    rows = sorted(result["repositories"].values(),
                  key=lambda row: row.get("review_priority", 0), reverse=True)
    new_count = sum(bool(row.get("latest", {}).get("new_release")) for row in rows)
    first_count = sum(bool(row.get("latest", {}).get("first_observed")) for row in rows)
    error_count = sum(row.get("check_status") == "error" for row in rows)
    print(f"Checked {len(rows)} official feeds; {new_count} changes since last check; "
          f"{first_count} first observations; {error_count} feed errors.")
    for row in rows:
        latest = row.get("latest") or {}
        print(f"[{row.get('review_priority', 0):02d}] {row['repository']} "
              f"{latest.get('tag', '(no known version)')} — {row.get('check_status')}")
        if latest.get("url"):
            print(f"     {latest['url']}")
        if row.get("installed_version"):
            update = row.get("upstream_update_available")
            status = "stable update available" if update else "no newer stable upstream release"
            print(f"     installed {row['installed_version']}; {status}")
        if row.get("error"):
            print(f"     error: {row['error']}")
    print(f"Registry: {args.registry.resolve()}")
    print("Metadata only: compatibility/quality are unverified; no artifacts were downloaded or executed.")
    return 1 if error_count == len(rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
