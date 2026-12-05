# Third-party notices

Frontier's original source is offered under Apache-2.0. Python dependencies are installed separately from their upstream distributions; this repository does not include their source or model weights. The following are pinned runtime dependencies with the license identified from package metadata/upstream project information at release preparation. Always consult the license shipped by the exact installed version.

| Package | Version | License | Project |
|---|---:|---|---|
| rich | 13.9.4 | MIT | https://github.com/Textualize/rich |
| psutil | 7.2.2 | BSD-3-Clause | https://github.com/giampaolo/psutil |
| mcp | 1.27.2 | MIT | https://github.com/modelcontextprotocol/python-sdk |
| python-docx | 1.2.0 | MIT | https://github.com/python-openxml/python-docx |
| pandas | 3.0.3 | BSD-3-Clause | https://github.com/pandas-dev/pandas |
| openpyxl | 3.1.5 | MIT | https://foss.heptapod.net/openpyxl/openpyxl |
| fastembed | 0.9.1 | Apache-2.0 | https://github.com/qdrant/fastembed |
| py-rust-stemmers | 0.1.8 | MIT | https://pypi.org/project/py-rust-stemmers/ |
| playwright | 1.65.3 | Apache-2.0 | https://github.com/microsoft/playwright-python |
| faster-whisper | 1.2.1 | MIT | https://github.com/SYSTRAN/faster-whisper |
| pyttsx3 | 2.99 | MPL-2.0 | https://github.com/nateshmbhat/pyttsx3 |
| truststore | 0.10.4 | MIT | https://github.com/sethmlarson/truststore |
| PyYAML | 6.0.3 | MIT | https://github.com/yaml/pyyaml |

Some packages can download optional models or browser components at runtime. Those assets are separate works and can have distinct terms. FastEmbed in particular supports model assets with different licenses; Frontier does not bundle or redistribute any embedding models. Ollama, Qwen, browser engines, speech models and other external runtimes retain their publishers' terms and are not included in this source release.

## License review notes

The dependencies are consumed as separately installed packages rather than copied into the source tree. Their identified terms do not prevent offering original Frontier code under Apache-2.0. This notice is informational, not legal advice; downstream users must review the precise artifacts they install and the terms of any models they select.
