# Frontier AI

**More intelligence from the same model. More capability from the same hardware.**

Frontier is an experimental, model-independent local AI architecture designed to improve the task-solving capabilities, reliability and efficiency of language models through persistent memory, adaptive skills, executable workflows, deterministic verification and hardware-aware resource management.

Its research objective is to maximise useful intelligence on consumer-grade hardware without relying exclusively on larger neural networks. Frontier is a research project, not a claim of artificial general intelligence or general superiority over commercial AI systems.

## Why Frontier exists

A capable language model can still miss arithmetic, source evidence, task constraints or a required tool call. Frontier adds software around the model: it routes requests, retrieves relevant context, exposes permission-gated tools, executes deterministic operations where appropriate, and checks structured results. The goal is to improve successful task completion, not just make a model produce longer answers.

## Current status

Implemented code includes a local conversational application, Ollama and OpenAI-compatible local endpoints, an agent tool loop, workspace file and document tools, guarded write and command approvals, web research, browser page reading, MCP integration, semantic and episodic memory, hybrid retrieval, skill lifecycle checks, model/resource monitoring, and technology discovery. Optional components require their own compatible local software or models.

The current default example selects `qwen3:8b` through Ollama. Model selection remains configurable; the example does not download model weights. Features marked experimental in the documentation should not be treated as production guarantees.

## Architecture

```mermaid
flowchart TD
  U[User] --> UI[Terminal application]
  UI --> R[Task and model routing]
  R --> L[Local model provider\nOllama or OpenAI-compatible endpoint]
  R --> W[Working context selection]
  W --> M[Memory and hybrid retrieval]
  L --> O[Agent orchestration]
  O --> S[Skills and workflow contracts]
  O --> T[Permission-gated tools]
  T --> F[Files, documents, calculations, web, browser, MCP]
  F --> V[Deterministic checks and evidence]
  V --> O
  O --> UI
  H[Resource and protected-workload monitor] --> R
  D[Technology discovery] --> UI
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for component boundaries and limits.

## Quick start

See [INSTALLATION.md](INSTALLATION.md) for tested environment details, setup, Ollama configuration, CPU/GPU notes, and troubleshooting. The verified platform is Windows 11 with Python 3.12. Other platforms have not been validated for this release.

1. Install Python 3.12 and Ollama separately.
2. Download a model supported by your Ollama installation (the example uses `qwen3:8b`).
3. Create an isolated environment and install pinned Python dependencies.
4. Copy the example configurations to the user data directory, or launch with `Launch_Frontier.bat`.
5. Start Frontier with `python -m frontier`.

Frontier does not include model weights. First-run model downloads, browser engine downloads and optional speech assets are separate, explicit operations.

## Capabilities

- **Local model access:** Ollama and OpenAI-compatible HTTP APIs; provider defaults bind to loopback. Frontier does not silently select a paid cloud service.
- **Tools and approvals:** file inspection, document and spreadsheet analysis, calculations, web research, browser page reading, and optional MCP tools. Mutating or host-executing operations use caller-provided approval callbacks; inspect the tool descriptions and [SECURITY.md](SECURITY.md) before enabling them.
- **Memory:** SQLite-backed application state, optional semantic embeddings, episodic records, hybrid lexical/semantic retrieval, and memory deletion support. Memory is opt-in in the example configuration. It is not neural-network training.
- **Skills:** skill validation, lifecycle management and controlled skill execution. A skill is not trusted merely because it exists; production execution remains subject to policy and approval checks.
- **Verification:** deterministic calculations, structured output contracts, source/evidence checks and executable tests can verify specific properties. Verification is task-specific and does not eliminate hallucinations.
- **Resources:** system/model resource snapshots and workload guards inform execution. Hardware-aware behavior depends on supported monitoring tools and the local runtime.
- **Technology discovery:** read-oriented discovery and monitoring code can compare public release information against installed capabilities. Discovery never authorizes automatic installation or execution of arbitrary code.
- **Optional modalities:** browser, speech recognition/synthesis and document/image related integrations exist behind optional dependencies or local assets. Availability varies by platform and installation; camera and microphone capture are not activated by this repository.

## Benchmark evidence

On 5 December 2026, a three-case synthetic record-comparison holdout using the same local `qwen3:8b` model and digest scored **0/3 exact** for standalone answers, **3/3 exact** for the deterministic comparison tool, and **3/3 exact** for Frontier's required-tool workflow. A previous synthetic generated-skill experiment scored **3/5** both without and with the skill; it showed no improvement and was not promoted.

These results cover a narrow, small synthetic task family. They do not establish broad intelligence improvement, general reliability, or superiority to other systems. [BENCHMARKS.md](BENCHMARKS.md) gives the scoring, measurements and reproduction commands.

## Security and privacy

Frontier runs locally, but tool permissions and model endpoints matter. Review [SECURITY.md](SECURITY.md) and [PRIVACY.md](PRIVACY.md). Local databases, model weights, configuration and logs are excluded from source control by default. Web content and retrieved documents are untrusted input. Never provide credentials in prompts or publish private local state.

## Limitations

- Quality remains bounded by the selected model, prompt, available tools and task-specific checks.
- Tool integrations can fail or return incomplete data; Frontier cannot guarantee autonomous task completion.
- Semantic retrieval requires model downloads on first use and is optional.
- Browser and speech functionality depends on separately installed engines, models and platform support.
- Benchmarks are small engineering evaluations, not standardized tests.
- Windows 11 with Python 3.12 is the only platform verified for this release.

## Roadmap

Planned research includes deeper hierarchical planning, safer executable procedures, stronger held-out evaluations, provenance-aware knowledge graphs, broader multimodal support, optional distributed workers, and measured intelligence-per-watt optimization. See [ROADMAP.md](ROADMAP.md) for the implemented, experimental and planned distinctions.

## Contributing

Contributions are welcome, especially reproducible capability evaluations, security fixes and portable integrations. Please read [CONTRIBUTING.md](CONTRIBUTING.md), include tests for behavior changes and report benchmark limitations clearly.

## License

Original Frontier source is offered under [Apache License 2.0](LICENSE). Third-party packages, models and runtimes retain their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No model weights are included.
