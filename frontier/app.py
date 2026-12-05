"""Standalone Frontier AI conversational application."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def configure_utf8_streams(streams=None) -> None:
    """Keep the terminal usable for Unicode paths, citations and model output."""
    for stream in streams if streams is not None else (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def main(argv=None) -> int:
    configure_utf8_streams()
    parser = argparse.ArgumentParser(description="Standalone local AI assistant using existing inference engines")
    parser.add_argument("--workspace", default=str(Path.cwd()), help="initial directory for optional workspace tools")
    args = parser.parse_args(argv)
    from .terminal import FrontierTerminal
    try:
        return FrontierTerminal(Path(args.workspace)).run()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
