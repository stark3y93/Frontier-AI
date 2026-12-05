"""Opt-in stdio MCP client with per-tool approval left to the caller."""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any


def load_mcp_servers(path: str | Path) -> dict[str, dict[str, Any]]:
    config = Path(path)
    if not config.exists():
        return {}
    payload = json.loads(config.read_text(encoding="utf-8"))
    servers = payload.get("mcpServers") if isinstance(payload, dict) else None
    if not isinstance(servers, dict):
        raise ValueError("MCP config must contain an mcpServers object")
    result = {}
    for name, server in servers.items():
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,48}", name)
                or not isinstance(server, dict) or not isinstance(server.get("command"), str)
                or not server["command"].strip()
                or not isinstance(server.get("args", []), list)
                or not all(isinstance(arg, str) for arg in server.get("args", []))
                or not isinstance(server.get("env", {}), dict)
                or not all(isinstance(k, str) and isinstance(v, str)
                           for k, v in server.get("env", {}).items())):
            raise ValueError(f"invalid MCP server entry: {name!r}")
        result[name] = server
    return result


def declares_skills_extension(capabilities: Any) -> bool:
    """Recognize current extensions and the legacy experimental negotiation key."""
    if capabilities is None:
        return False
    extensions = getattr(capabilities, "extensions", None) or {}
    experimental = getattr(capabilities, "experimental", None) or {}
    return ("io.modelcontextprotocol/skills" in extensions
            or "io.modelcontextprotocol/skills" in experimental)


class MCPServerConnection:
    """One explicitly approved local stdio server, kept in a private loop."""

    def __init__(self, name: str, config: dict[str, Any]):
        self.name = name
        self.config = config
        self.ready = threading.Event()
        self._error: Exception | None = None
        self._loop = asyncio.new_event_loop()
        self._stack: AsyncExitStack | None = None
        self._session = None
        self._tools: list[Any] = []
        self._skill_extension = False
        self._skills: list[dict[str, Any]] = []
        self._thread = threading.Thread(target=self._serve, name=f"frontier-mcp-{name}", daemon=True)
        self._thread.start()
        if not self.ready.wait(30):
            self.close()
            raise TimeoutError(f"MCP server {name} did not initialize in 30 seconds")
        if self._error:
            self.close()
            raise RuntimeError(f"MCP server {name} failed to initialize: {self._error}") from self._error

    def _serve(self):
        asyncio.set_event_loop(self._loop)
        self._loop.create_task(self._initialize())
        try:
            self._loop.run_forever()
        finally:
            pending = asyncio.all_tasks(self._loop)
            for task in pending:
                task.cancel()
            if pending:
                self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            self._loop.close()

    async def _initialize(self):
        try:
            from mcp import ClientSession, types
            from mcp.client.session import SUPPORTED_PROTOCOL_VERSIONS
            from mcp.client.stdio import StdioServerParameters, stdio_client

            class SkillsAwareSession(ClientSession):
                async def initialize(self):
                    # The installed v1 SDK predates the Skills extension field,
                    # but Pydantic's protocol models allow forward-compatible
                    # extra fields. Advertise support during legacy negotiation.
                    params = types.InitializeRequestParams(
                        protocolVersion=types.LATEST_PROTOCOL_VERSION,
                        capabilities=types.ClientCapabilities(extensions={
                            "io.modelcontextprotocol/skills": {}}),
                        clientInfo=self._client_info)
                    result = await self.send_request(
                        types.ClientRequest(types.InitializeRequest(params=params)),
                        types.InitializeResult)
                    if result.protocolVersion not in SUPPORTED_PROTOCOL_VERSIONS:
                        raise RuntimeError(f"Unsupported MCP protocol version: {result.protocolVersion}")
                    self._server_capabilities = result.capabilities
                    await self.send_notification(types.ClientNotification(types.InitializedNotification()))
                    return result

            # Do not pass the full Frontier environment to a child MCP server.
            safe_env = {key: os.environ[key] for key in
                        ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE")
                        if key in os.environ}
            safe_env.update(self.config.get("env", {}))
            params = StdioServerParameters(
                command=self.config["command"], args=self.config.get("args", []),
                env=safe_env, cwd=self.config.get("cwd"),
            )
            self._stack = AsyncExitStack()
            await self._stack.__aenter__()
            read_stream, write_stream = await self._stack.enter_async_context(stdio_client(params))
            self._session = await self._stack.enter_async_context(SkillsAwareSession(read_stream, write_stream))
            initialized = await self._session.initialize()
            capabilities = getattr(initialized, "capabilities", None)
            self._skill_extension = declares_skills_extension(capabilities)
            response = await self._session.list_tools()
            self._tools = list(response.tools)
            if self._skill_extension:
                from mcp import types
                # ClientSession.send_request serializes any Pydantic request. The
                # current v1 union predates this extension, so use the forward-
                # compatible generic Request and follow its standard cursor.
                cursor = None
                all_skills = []
                for _page in range(100):
                    result = await self._session.send_request(
                        types.Request(method="skills/list", params={"cursor": cursor} if cursor else {}), dict)
                    all_skills.extend(parse_mcp_skills(result))
                    cursor = result.get("nextCursor") if isinstance(result, dict) else None
                    if not isinstance(cursor, str) or not cursor or len(all_skills) >= 512:
                        break
                self._skills = all_skills[:512]
        except Exception as exc:
            self._error = exc
        finally:
            self.ready.set()

    @property
    def tool_schemas(self) -> list[dict[str, Any]]:
        output = []
        for tool in self._tools:
            original = tool.name
            safe_name = f"mcp__{self.name}__{original}"
            description = f"MCP server {self.name}: {tool.description or original}. User approval is required for each call."
            schema = tool.inputSchema if isinstance(tool.inputSchema, dict) else {"type": "object", "properties": {}}
            output.append({"type": "function", "function": {
                "name": safe_name, "description": description[:1000], "parameters": schema
            }})
        return output

    @property
    def skill_extension_available(self) -> bool:
        return self._skill_extension

    @property
    def skills(self) -> list[dict[str, Any]]:
        return list(self._skills)

    def load_skill(self, uri: str) -> str:
        if not self._skill_extension:
            raise RuntimeError("MCP server did not declare the Skills extension")
        if uri not in {item.get("uri") for item in self._skills}:
            raise ValueError("MCP skill URI is not in the discovered list")

        async def invoke():
            from mcp import types
            response = await self._session.send_request(
                types.Request(method="skills/get", params={"uri": uri}), dict)
            entry = response.get("skill") if isinstance(response, dict) else None
            if not isinstance(entry, dict):
                raise ValueError("MCP skills/get returned no skill manifest")
            normalized = parse_mcp_skills({"skills": [entry]})
            if not normalized or normalized[0]["uri"] != uri:
                raise ValueError("MCP skills/get returned a mismatched skill manifest")
            resource = await self._session.read_resource(uri)
            return entry, resource

        entry, result = asyncio.run_coroutine_threadsafe(invoke(), self._loop).result(timeout=60)
        chunks = []
        entry_uri = entry.get("uri") if isinstance(entry, dict) else ""
        expected = next((item for item in entry.get("resources", [])
                         if isinstance(item, dict) and item.get("uri") == entry_uri), None)
        if expected is None:
            raise ValueError("MCP skill manifest did not list its SKILL.md resource")
        for item in getattr(result, "contents", []) or []:
            content = getattr(item, "text", None)
            if isinstance(content, str):
                chunks.append(content)
        if len(chunks) != 1:
            raise ValueError("MCP skill resource had no readable text")
        return verify_mcp_skill_document(entry_uri, chunks[0], entry)

    def call_tool(self, safe_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        prefix = f"mcp__{self.name}__"
        if not safe_name.startswith(prefix):
            raise ValueError("MCP tool does not belong to this connection")
        tool_name = safe_name[len(prefix):]
        if tool_name not in {tool.name for tool in self._tools}:
            raise ValueError("MCP tool is not in the initialized server inventory")

        async def invoke():
            return await self._session.call_tool(tool_name, arguments)

        result = asyncio.run_coroutine_threadsafe(invoke(), self._loop).result(timeout=120)
        text_blocks = []
        for item in getattr(result, "content", []) or []:
            if getattr(item, "type", None) == "text":
                text_blocks.append(item.text[:20_000])
        return {"isError": bool(getattr(result, "isError", False)),
                "content": "\n".join(text_blocks)[:20_000]}

    def close(self):
        if self._loop.is_running():
            if self._stack is not None:
                future = asyncio.run_coroutine_threadsafe(self._stack.aclose(), self._loop)
                try:
                    future.result(timeout=5)
                except Exception:
                    pass
            self._loop.call_soon_threadsafe(self._loop.stop)
            if self._thread is not threading.current_thread():
                self._thread.join(timeout=5)


def parse_mcp_skills(payload: Any) -> list[dict[str, Any]]:
    """Normalize the stable MCP Skills extension listing shape; reject bad entries."""
    if not isinstance(payload, dict):
        return []
    entries = payload.get("skills", [])
    if not isinstance(entries, list):
        return []
    output = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        uri = item.get("uri")
        frontmatter = item.get("frontmatter")
        if isinstance(frontmatter, dict):
            name, description = frontmatter.get("name"), frontmatter.get("description")
        else:
            name, description = item.get("name"), item.get("description")
            frontmatter = {"name": name, "description": description}
        resources = item.get("resources", [])
        if (isinstance(uri, str) and isinstance(name, str) and isinstance(description, str)
                and len(uri) <= 2048 and len(name) <= 64 and len(description) <= 1024
                and isinstance(resources, list)):
            valid_resources = [resource for resource in resources if isinstance(resource, dict)
                               and isinstance(resource.get("uri"), str)
                               and isinstance(resource.get("digest"), str)
                               and isinstance(resource.get("size"), int)
                               and not isinstance(resource.get("size"), bool)]
            output.append({"uri": uri, "name": name, "description": description,
                           "digest": item.get("digest") if isinstance(item.get("digest"), str) else "",
                           "frontmatter": frontmatter, "resources": valid_resources})
    return output


def verify_mcp_skill_document(uri: str, text: str, entry: dict[str, Any]) -> str:
    """Verify stable MCP manifest raw-byte length/hash and SKILL.md frontmatter."""
    import hashlib
    from .skills import _frontmatter
    if not isinstance(text, str) or len(text.encode("utf-8")) > 1_048_576:
        raise ValueError("MCP SKILL.md is missing or exceeds the 1 MiB limit")
    resource = next((item for item in entry.get("resources", [])
                     if isinstance(item, dict) and item.get("uri") == uri), None)
    if resource is None:
        raise ValueError("MCP skill manifest does not include the SKILL.md URI")
    raw = text.encode("utf-8")
    expected_hash = resource.get("digest", "")
    if (resource.get("size") != len(raw)
            or not isinstance(expected_hash, str)
            or expected_hash != "sha256:" + hashlib.sha256(raw).hexdigest()):
        raise ValueError("MCP skill resource failed its SHA-256 or byte-size check")
    expected_frontmatter = entry.get("frontmatter")
    actual_frontmatter, body = _frontmatter(text)
    if actual_frontmatter != expected_frontmatter:
        raise ValueError("MCP SKILL.md frontmatter does not match its manifest")
    return body.strip()[:20_000]
