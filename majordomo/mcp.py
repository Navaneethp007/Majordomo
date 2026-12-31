"""MCP (Model Context Protocol) client — connect external tool servers to the agent.

The agent loop uses nine built-in tools. MCP servers expose additional tools via
JSON-RPC 2.0, and this module makes them look like native tools to the agent:
same schema shape, same handler protocol, same gate model.

Two transports:

- **stdio** — spawn a local process and exchange JSON-RPC over stdin/stdout.
  One process per server, started on first use, kept alive for the agent run.
  Any language works; the common servers are Node packages run with ``npx``.

- **http** — POST JSON-RPC to a URL. No persistent connection needed. Good for
  servers that are already running independently of the agent.

Gate behaviour:
  All MCP tools require confirmation by default — they are external and can do
  anything.  The ``mcp.auto_approve`` config list opts specific tools out, using
  the namespaced name ``server/tool_name``. Those are treated as free reads by
  the parallel dispatcher and skipped at the confirmation gate.
"""
from __future__ import annotations

import json
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Data shapes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MCPToolDef:
    """One tool advertised by an MCP server.

    ``input_schema`` is a JSON Schema object — the same shape OpenAI's function
    calling expects, so it can be inserted into the tool schemas list unchanged.
    """

    name: str
    description: str
    input_schema: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Client implementations
# ---------------------------------------------------------------------------


class MCPClient(ABC):
    """Abstract base. Each transport subclasses this and fills in two methods."""

    def __init__(self, server_name: str) -> None:
        self.server_name = server_name
        self._id = 0

    def _next_id(self) -> int:
        self._id += 1
        return self._id

    def _request(self, method: str, params: dict) -> Any:
        """Send one JSON-RPC request and return the ``result`` field."""
        payload = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
            "id": self._next_id(),
        }
        raw = self._send(payload)
        if isinstance(raw, dict) and "error" in raw:
            raise RuntimeError(
                f"MCP {self.server_name} returned an error for {method!r}: "
                f"{raw['error']}"
            )
        return raw.get("result") if isinstance(raw, dict) else raw

    def _notify(self, method: str, params: dict) -> None:
        """Send a JSON-RPC notification (no response expected)."""
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        self._send_notification(payload)

    @abstractmethod
    def _send(self, payload: dict) -> dict:
        """Send ``payload`` and return the parsed response dict."""

    def _send_notification(self, payload: dict) -> None:
        """Send a notification. Default: same wire as a request, discard reply."""
        # For HTTP this is fine; stdio overrides to skip the readline.
        try:
            self._send(payload)
        except Exception:
            pass

    def initialize(self) -> None:
        """MCP handshake: announce capabilities and confirm readiness."""
        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "majordomo", "version": "0.1"},
            },
        )
        self._notify("notifications/initialized", {})

    def list_tools(self) -> list[MCPToolDef]:
        """Fetch the server's tool list."""
        try:
            result = self._request("tools/list", {})
        except Exception as exc:
            # A server that cannot list its tools is not usable. Say so once.
            raise RuntimeError(
                f"MCP {self.server_name}: tools/list failed — {exc}"
            ) from exc
        tools_raw = (result or {}).get("tools") or [] if isinstance(result, dict) else []
        out = []
        for t in tools_raw:
            if not isinstance(t, dict):
                continue
            out.append(
                MCPToolDef(
                    name=str(t.get("name", "")),
                    description=str(t.get("description", "")),
                    input_schema=t.get("inputSchema") or {},
                )
            )
        return out

    def call_tool(self, tool_name: str, arguments: dict) -> str:
        """Call one tool and return the text result.

        MCP responses carry a ``content`` list. This extracts the first text
        item. Non-text items (images, resources) are noted but not decoded.
        """
        try:
            result = self._request(
                "tools/call",
                {"name": tool_name, "arguments": arguments},
            )
        except Exception as exc:
            return f"ERROR: MCP {self.server_name}/{tool_name} failed: {exc}"

        if not isinstance(result, dict):
            return str(result) if result is not None else "(empty result)"

        content = result.get("content") or []
        parts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            kind = item.get("type", "")
            if kind == "text":
                text = item.get("text", "")
                if text:
                    parts.append(text)
            elif kind in ("image", "resource"):
                parts.append(f"[{kind} content — not displayed]")
        return "\n".join(parts) if parts else "(no text content)"


class StdioMCPClient(MCPClient):
    """JSON-RPC 2.0 over stdin/stdout. One long-lived process per server.

    The process is started on construction and kept alive for the agent run.
    stdout lines are read one at a time; each is a complete JSON-RPC message.

    Lifecycle guarantees:
    - A ``threading.Lock`` serializes all request/response pairs so concurrent
      callers (e.g. auto-approved tools running via ``_run_parallel``) cannot
      interleave their writes and reads.
    - stdout reads run in a daemon thread with a 30-second timeout; a hung
      server raises ``TimeoutError`` rather than blocking the agent forever.
    - A daemon thread drains stderr continuously so the subprocess pipe buffer
      never fills and blocks the server process.
    """

    #: Seconds to wait for a response before giving up.
    _READ_TIMEOUT = 30.0

    def __init__(self, server_name: str, command: list[str]) -> None:
        import threading
        super().__init__(server_name)
        self._proc: subprocess.Popen | None = None
        self._command = command
        self._lock = threading.Lock()
        self._start()

    def _start(self) -> None:
        import threading

        try:
            self._proc = subprocess.Popen(
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except (OSError, FileNotFoundError) as exc:
            raise RuntimeError(
                f"MCP {self.server_name}: could not start {self._command[0]!r}: {exc}"
            ) from exc

        # Drain stderr continuously so the pipe buffer never fills.
        def _drain_stderr() -> None:
            try:
                assert self._proc is not None and self._proc.stderr is not None
                for _ in self._proc.stderr:
                    pass  # read and discard
            except OSError:
                pass

        t = threading.Thread(target=_drain_stderr, daemon=True, name=f"mcp-stderr-{self.server_name}")
        t.start()

    def _readline_with_timeout(self) -> str:
        """Read one line from stdout with a deadline. Raises TimeoutError on hang."""
        import queue
        import threading

        result_q: queue.Queue = queue.Queue()

        def _read() -> None:
            try:
                assert self._proc is not None and self._proc.stdout is not None
                result_q.put(("ok", self._proc.stdout.readline()))
            except Exception as exc:
                result_q.put(("err", exc))

        t = threading.Thread(target=_read, daemon=True)
        t.start()
        try:
            tag, value = result_q.get(timeout=self._READ_TIMEOUT)
        except queue.Empty:
            # The reader thread is still alive and will consume the late response,
            # corrupting the next request/response pair. Kill the process so the
            # thread's read fails and dies, then mark this client as permanently dead.
            self._kill()
            raise TimeoutError(
                f"MCP {self.server_name}: no response within {self._READ_TIMEOUT:.0f}s"
                " — connection closed"
            )
        if tag == "err":
            raise RuntimeError(
                f"MCP {self.server_name}: read from process failed: {value}"
            )
        assert isinstance(value, str)  # narrowed: tag == "ok" branch
        return value

    def _send(self, payload: dict) -> dict:
        # Lock so concurrent callers (auto-approved parallel reads) cannot
        # interleave their write→readline pairs.
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                raise RuntimeError(
                    f"MCP {self.server_name}: process has exited"
                )
            line = json.dumps(payload, ensure_ascii=False) + "\n"
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.write(line)
                self._proc.stdin.flush()
            except OSError as exc:
                raise RuntimeError(
                    f"MCP {self.server_name}: write to process failed: {exc}"
                ) from exc

            # Notifications have no id — no response expected.
            if "id" not in payload:
                return {}

            response_line = self._readline_with_timeout()
            if not response_line:
                raise RuntimeError(
                    f"MCP {self.server_name}: process closed stdout unexpectedly"
                )
            try:
                return json.loads(response_line)
            except (ValueError, TypeError) as exc:
                raise RuntimeError(
                    f"MCP {self.server_name}: invalid JSON response: {response_line[:200]!r}"
                ) from exc

    def _send_notification(self, payload: dict) -> None:
        """Notifications have no id; just write them under the lock."""
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return
            line = json.dumps(payload, ensure_ascii=False) + "\n"
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.write(line)
                self._proc.stdin.flush()
            except OSError:
                pass

    def _kill(self) -> None:
        """Hard-kill the subprocess immediately. Used after a read timeout so the
        lingering reader thread cannot consume a future request's response."""
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.kill()
            except OSError:
                pass
        self._proc = None  # mark dead; subsequent _send calls will raise immediately

    def close(self) -> None:
        """Terminate the server process. Best-effort."""
        proc = self._proc
        self._proc = None
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                except OSError:
                    pass


class HttpMCPClient(MCPClient):
    """JSON-RPC 2.0 over HTTP POST. Stateless — each call is a fresh request."""

    def __init__(self, server_name: str, url: str, api_key: str = "") -> None:
        super().__init__(server_name)
        self._url = url
        self._api_key = api_key

    def _send(self, payload: dict) -> dict:
        import httpx

        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        try:
            response = httpx.post(
                self._url, json=payload, headers=headers, timeout=60.0
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"MCP {self.server_name}: HTTP {exc.response.status_code}"
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise RuntimeError(
                f"MCP {self.server_name}: request failed: {exc}"
            ) from exc


# ---------------------------------------------------------------------------
# Schema and handler factories
# ---------------------------------------------------------------------------


def to_openai_schema(full_name: str, tool_def: MCPToolDef) -> dict:
    """Convert an MCP tool definition to an OpenAI function schema.

    ``full_name`` is ``server_name/tool_name``, namespaced to avoid collisions
    with native tools and with tools from other servers.
    """
    return {
        "type": "function",
        "function": {
            "name": full_name,
            "description": tool_def.description or f"MCP tool {full_name}",
            "parameters": tool_def.input_schema or {"type": "object", "properties": {}},
        },
    }


def make_handler(client: MCPClient, tool_name: str, auto_approve: list[str]):
    """Return a handler callable for one MCP tool.

    The callable matches the ``tools.Handler`` protocol:
    ``(project: Path, **arguments) -> str``.

    ``mcp_free`` is set to ``True`` when the full tool name is in
    ``auto_approve``; ``_needs_gate`` in ``agent.py`` reads this attribute to
    skip the confirmation gate for declared-safe reads.
    """
    full_name = f"{client.server_name}/{tool_name}"

    def handler(_project: Path, **arguments: Any) -> str:
        return client.call_tool(tool_name, arguments)

    # Plain function objects do not declare arbitrary attributes in stubs, but
    # attaching `mcp_free` here is the lightest way to let `_needs_gate` read
    # the approval flag without an import or a wrapper class.
    handler.mcp_free = full_name in auto_approve  # type: ignore[attr-defined]
    return handler


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


def connect_all(config) -> dict[str, MCPClient]:
    """Start clients for every configured MCP server.

    Servers that fail to start are logged to stderr and skipped — a broken
    server should not prevent the agent from running with the ones that work.
    Returns a ``{server_name: MCPClient}`` dict for the successful ones.
    """
    import sys

    from majordomo import config as config_mod

    clients: dict[str, MCPClient] = {}

    for server_cfg in config.mcp.servers:
        name = server_cfg.name or server_cfg.transport
        # Initialised to None so the except block below can safely call
        # client.close() without risk of UnboundLocalError (construction
        # failure) or accidentally closing the previous iteration's healthy
        # client (which is already in `clients` and should not be touched).
        # Using Optional[MCPClient] avoids a re-def annotation conflict with the
        # narrowed assignments in the branches below.
        client: "MCPClient | None" = None
        try:
            if server_cfg.transport == "stdio":
                if not server_cfg.command:
                    print(
                        f"warning: MCP server {name!r} has transport=stdio but no command",
                        file=sys.stderr,
                    )
                    continue
                client = StdioMCPClient(name, server_cfg.command)
            elif server_cfg.transport == "http":
                if not server_cfg.url:
                    print(
                        f"warning: MCP server {name!r} has transport=http but no url",
                        file=sys.stderr,
                    )
                    continue
                api_key = config_mod.resolve_api_key(server_cfg.api_key_env) or ""
                client = HttpMCPClient(name, server_cfg.url, api_key)
            else:
                print(
                    f"warning: MCP server {name!r} has unknown transport "
                    f"{server_cfg.transport!r} — skipped (use stdio or http)",
                    file=sys.stderr,
                )
                continue

            # Handshake. If this fails the server is unusable. At this point
            # `client` is always set (the else/continue branches exit above).
            assert client is not None
            client.initialize()
            clients[name] = client

        except Exception as exc:
            print(
                f"warning: MCP server {name!r} failed to connect: {exc}",
                file=sys.stderr,
            )
            # Close any stdio client that was started but failed initialization
            # so its subprocess does not become an orphan. `client` is None when
            # construction itself raised (e.g. the command was not found).
            if isinstance(client, StdioMCPClient):
                client.close()
            client = None  # prevent any accidental reuse across iterations

    return clients


def close_all(clients: dict) -> None:
    """Terminate all stdio MCP clients in ``clients``. Call at the end of an
    agent run so server processes are cleaned up per-run rather than at exit.

    HTTP clients have no persistent state and need no cleanup.
    """
    for client in clients.values():
        if isinstance(client, StdioMCPClient):
            client.close()
