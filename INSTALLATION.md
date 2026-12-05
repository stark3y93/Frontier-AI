# Installation

## Verified platform

This alpha was prepared and tested on Windows 11 with Python 3.12. Other operating systems are not yet verified. Frontier uses a separately installed inference engine; the documented quick path is Ollama. CPU-only use is possible when the chosen engine/model supports it. GPU acceleration is optional and depends on compatible engine builds, drivers and available VRAM.

## Requirements

- Windows 11 (verified platform) and Python 3.12.
- Git, if cloning this repository.
- Ollama installed separately for the default example provider.
- Enough memory, disk and compute for the model you choose; model requirements vary. The example `qwen3:8b` is not bundled.
- Optional browser, speech and embedding features may require separate engines/assets or first-use model downloads.

## Set up

```powershell
git clone https://github.com/stark3y93/Frontier-AI.git
cd Frontier-AI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item config\settings.example.json config\settings.json
Copy-Item config\skills.example.json config\skills.json
Copy-Item config\mcp.example.json config\mcp.json
Copy-Item config\model-capabilities.example.json config\model-capabilities.json
```

The `.gitignore` excludes those local runtime files. Edit `config/settings.json` as needed, or let `Launch_Frontier.bat` provision user-level copies. If PowerShell blocks activation, use the venv interpreter directly: `\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

Install Ollama using its official instructions, then obtain a model through Ollama's own CLI. For the example primary model:

```powershell
ollama pull qwen3:8b
ollama list
```

This model download is an explicit, separate action; model weights and licenses remain governed by their publisher. The example settings use the loopback Ollama endpoint and model name `qwen3:8b`.

## Launch

```powershell
python -m frontier
```

Or run `Launch_Frontier.bat` after installing dependencies. To start in a workspace directory, pass `--workspace PATH`. Review and approve sensitive operations in the application when prompted.

## Configuration

Environment overrides include `FRONTIER_SETTINGS`, `FRONTIER_DATA_DIR`, `FRONTIER_MODELS_DIR`, `FRONTIER_SKILL_STATE`, `FRONTIER_SKILL_LAB_DIR`, `FRONTIER_MCP_CONFIG`, `FRONTIER_CAPABILITIES`, `FRONTIER_OLLAMA_URL`, `FRONTIER_OLLAMA_ROLLBACK_URL` and `FRONTIER_OPENAI_COMPATIBLE_URL`. Provider endpoints default to loopback; do not expose them to a network without configuring appropriate access controls.

The launcher creates user data under `%LOCALAPPDATA%\Frontier AI` where available and does not relocate or delete existing model storage. To use an existing Ollama model store, configure Ollama according to its own documentation; avoid copying large weights unnecessarily.

## Optional components

Browser functionality uses Playwright and an available browser executable; Frontier does not automatically download a browser. If you choose Playwright-managed Chromium, install it explicitly with `python -m playwright install chromium`. Speech and embedding integrations may download assets on first use. Review upstream license and storage requirements before enabling them.

## Troubleshooting

- Check that the inference engine is running and the configured model appears in `ollama list`.
- Confirm endpoint overrides use a trusted local endpoint.
- If an optional dependency is missing, install only the documented package or component required for that feature.
- Check available RAM/VRAM and close or defer competing workloads yourself; Frontier does not change drivers or overclock hardware.
- Run the regression suite with `python -m unittest discover -s tests -v`.
