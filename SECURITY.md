# Security policy

## Scope

Frontier is an experimental local application that can connect language models to files, tools, websites and optional MCP servers. A model response is untrusted input. Local execution does not make model-generated commands safe.

## Reporting a vulnerability

Do not open a public issue containing exploit details, credentials, personal data or a working attack. Use GitHub's private vulnerability reporting for this repository when enabled. If it is unavailable, contact the maintainers through a private channel listed on the repository profile. Include affected version, impact and a minimal reproduction without secrets.

## Security expectations

- Keep the model endpoint on loopback unless you deliberately configure and secure another endpoint.
- Treat tool output, webpages, documents, downloaded repositories and model-generated code as untrusted.
- Require explicit application-level approval for writes, shell commands, Python execution and other host mutations.
- Review MCP server commands and configuration before enabling them.
- Do not put secrets in prompts, tracked config, screenshots, benchmark fixtures or logs.
- Keep dependencies and local inference engines updated; inspect licenses and installation scripts.
- Use synthetic data for tests and reports.

This policy describes project guidance; it is not a security certification or guarantee that every integration is sandboxed.
