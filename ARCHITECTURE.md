# Architecture

## Request path

`frontier.app` starts the terminal UI. `frontier.terminal` assembles providers and application services. `frontier.routing` and related model catalog/resource code inform which configured route can handle a request. `frontier.agent` manages the model/tool cycle and passes each tool through explicit policy callbacks. Provider adapters live under `frontier.providers`.

## Capability layers

- **Model interface:** Ollama and OpenAI-compatible HTTP adapters. The latter can point to a local compatible server. No paid remote provider is selected implicitly.
- **Agent/tools:** typed tool definitions and dispatch cover workspace inspection, calculations, document/spreadsheet handling, web research, browser page reading, skill operations and optional MCP calls. Write/command/Python actions are approval-gated by the calling interface.
- **Memory and context:** SQLite-backed memory modules provide episodic and semantic records. Retrieval combines available lexical and embedding-based signals; embedding support is optional and may fetch a model from its upstream source on first activation. Context is assembled by application logic rather than serializing an unlimited transcript.
- **Skills:** skill records are validated and can be exercised through lifecycle and temporary-lab mechanisms. Their presence does not grant arbitrary host permissions.
- **Verification:** deterministic tools and validators check task-specific outputs such as calculations, schema fields and evidence references. The verifier is not a universal factuality layer.
- **Resources:** local snapshots and guards expose resource availability to model/inference operations. Actual placement and acceleration are controlled by the local engine.
- **Research integrations:** web search, browser reading, MCP bridge and technology discovery connect external data. External data must be treated as untrusted.

## Data and configuration

The checked-in configuration is an example only. `Launch_Frontier.bat` sets user data/config/model paths under the platform's local user-data location (or a home-directory fallback) and copies example config files only when needed. Environment variables can override path and endpoint settings. Runtime state and local databases are excluded by `.gitignore`.

## Trust boundaries

The model proposes actions; the application controls dispatch and caller approval. Browser page reading uses a temporary browser context and restrictive settings. An approved command executes with the user's Windows permissions, and Python execution is not a sandbox. MCP servers may execute outside Frontier's process and must be audited separately. There is no guarantee that every optional plugin or provider has identical protections.

## Platform status

The public alpha source was tested on Windows 11 with Python 3.12. Other operating systems are unverified. CPU inference is provided by separately installed inference software such as Ollama. GPU use is optional and depends on that runtime's installed build, drivers and available memory.
