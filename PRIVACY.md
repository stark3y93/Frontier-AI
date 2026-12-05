# Privacy

Frontier is designed for local use with locally configured providers, but local processing alone does not guarantee privacy. Ollama and compatible providers, web search, websites, MCP servers, optional embedding downloads and other external services have their own data handling.

## Local data

Runtime configuration and user data are stored outside the source checkout by the launcher under the current user's application data directory (with a home-directory fallback). Memory and conversation state may be written to local databases or files depending on enabled settings. Review and protect those files as personal data. Do not upload them in an issue or pull request.

The repository excludes local config, databases, logs, model weights, reports, checkpoints, caches and automation state. Example configurations contain generic defaults only. The application can be pointed to other paths through environment variables; check the effective configuration on your own system.

## External data flows

If enabled, web search sends a search query to the selected search integration. Browser reading downloads page content. MCP servers and local model endpoints receive the inputs required for their tasks. Frontier does not silently choose a paid cloud model, but a user-configured compatible endpoint can be remote. Verify each endpoint before sending sensitive data.

Camera and microphone access are not activated by this repository. Optional speech recognition and synthesis can process audio when explicitly configured and invoked.

## User controls

Memory features are optional in the example configuration. Inspect, correct or delete local state using the application and storage controls. Back up local data before manually editing databases. Do not treat retrieved memory as authoritative without checking its source and age.
