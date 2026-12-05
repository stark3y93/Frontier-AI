# Contributing

Thanks for helping improve Frontier AI. The project is experimental; reproducible evidence and clear limits matter more than ambitious claims.

## Before opening a change

- Search existing issues and source to avoid duplicating work.
- Keep changes scoped and preserve existing approval and resource protections.
- Do not include local memory databases, logs, model files, credentials, private paths or personal information.
- Do not add a dependency without explaining its license, maintenance status, offline behavior and measured benefit.

## Development

Verified development uses Windows 11 and Python 3.12. Create a virtual environment, install `requirements.txt`, and run:

```powershell
python -m unittest discover -s tests -v
```

Tests should use synthetic fixtures and local stubs unless a live-model test is explicitly documented as optional. A mocked test does not prove a model capability works.

## Pull requests

Describe the user-visible or engineering benefit, files changed, tests run, compatibility limits and security implications. For performance or intelligence claims, include baseline and changed measurements, model/runtime versions, scoring method and limitations. Do not report only the best run or tune tests to a known answer.

Contributors agree to follow [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Contributions are licensed under the repository's Apache-2.0 license, subject to its terms.
