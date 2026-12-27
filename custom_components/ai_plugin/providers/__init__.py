"""Shared types and utilities for AI Plugin provider adapters.

Keeps provider-specific adapters (openai_compat.py, future Gemini/Anthropic)
DRY by centralising the data structures and schema conversion helpers.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

_LOGGER = logging.getLogger(__name__)


# ── Tool call data structures ─────────────────────────────────────────────────


def result_ok(text: object) -> bool:
    """Whether a tool's text result says the call did what was asked. Tools
    put a failure or refusal in square brackets ("[Not set: …]"); MCP errors
    are turned into that form by the MCP client."""
    return not str(text or "").lstrip().startswith("[")


class ToolResult(str):
    """A tool's text result that also carries whether the call worked, for a
    result whose text alone cannot say it (several calls joined into one)."""

    ok: bool

    def __new__(cls, text: str, ok: bool | None = None) -> ToolResult:
        obj = super().__new__(cls, text)
        obj.ok = result_ok(text) if ok is None else bool(ok)
        return obj


class Picture(ToolResult):
    """A tool result with a picture for the model to see in this turn.

    ``image`` is (content type, base64). ``kept`` is what the conversation
    holds in its place: a picture is not stored and not sent twice.
    """

    image: tuple[str, str]
    kept: str

    def __new__(cls, text: str, image: tuple[str, str], kept: str) -> Picture:
        obj = super().__new__(cls, text, True)
        obj.image = image
        obj.kept = kept
        return obj


def tool_ok(result: object) -> bool:
    """Whether ``result`` (a ToolResult or plain text) worked."""
    return result.ok if isinstance(result, ToolResult) else result_ok(result)


# The key a tool-result message carries its outcome under. It is ours, not
# the API's: _wire_messages takes it out before a request goes to a server.
OK_KEY = "_ok"
# The picture of a tool-result message, as (content type, base64).
IMAGE_KEY = "_image"
_OWN_KEYS = frozenset({OK_KEY, IMAGE_KEY})
PICTURE_REFUSED = (
    "[The model this assistant runs on could not read the picture. Tell the user.]"
)


def wire_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``messages`` as a model server may see them: without our own keys."""
    return [
        {k: v for k, v in m.items() if k not in _OWN_KEYS}
        if not _OWN_KEYS.isdisjoint(m) else m
        for m in messages
    ]


def add_tool_result(
    messages: list[dict[str, Any]],
    history: list[dict[str, Any]],
    message: dict[str, Any],
    result: object,
) -> None:
    """Append a tool-result message to the turn and to what is kept of it."""
    if not isinstance(result, Picture):
        messages.append(message)
        history.append(message)
        return
    messages.append({**message, IMAGE_KEY: result.image})
    history.append({**message, "content": result.kept})


def drop_pictures(
    messages: list[dict[str, Any]], history: list[dict[str, Any]]
) -> bool:
    """Replace every picture by a refusal, for a server that did not take
    it. False when there was none."""
    dropped: set[Any] = set()
    for i, m in enumerate(messages):
        if IMAGE_KEY in m:
            messages[i] = {
                **{k: v for k, v in m.items() if k != IMAGE_KEY},
                "content": PICTURE_REFUSED, OK_KEY: False,
            }
            dropped.add(m.get("tool_call_id"))
    for i, m in enumerate(history):
        if m.get("role") == "tool" and m.get("tool_call_id") in dropped:
            history[i] = {**m, "content": PICTURE_REFUSED, OK_KEY: False}
    return bool(dropped)


@dataclass
class ToolCall:
    """A single tool-call request from the LLM."""

    id: str
    name: str
    arguments: dict[str, Any]

    def to_assistant_message(self) -> dict[str, Any]:
        """Return the assistant message dict that contains this tool call.

        This must be appended to the message list before the tool result so
        the LLM knows what call it made.
        """
        return {
            "role": "assistant",
            "content": "",  # empty string instead of null — Ollama rejects null
            "tool_calls": [
                {
                    "id": self.id,
                    "type": "function",
                    "function": {
                        "name": self.name,
                        "arguments": json.dumps(self.arguments),
                    },
                }
            ],
        }

    def to_tool_result_message(self, result: str) -> dict[str, Any]:
        """Return the tool result message to append after executing the call.
        It records whether the call worked (OK_KEY), which never reaches the
        model."""
        return {
            "role": "tool",
            "tool_call_id": self.id,
            "content": str(result),
            OK_KEY: tool_ok(result),
        }


@dataclass
class ChatResponse:
    """Structured response from a chat completions call."""

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    def reply_text(self) -> str:
        """Return the content as a non-None string (empty string fallback)."""
        return self.content or ""


# ── Schema conversion helpers ─────────────────────────────────────────────────


def mcp_tool_input_schema(mcp_tool: Any) -> Any:
    """An MCP tool's JSON Schema. mcp 2 renamed inputSchema to input_schema."""
    schema = getattr(mcp_tool, "inputSchema", None)
    if schema is None:
        schema = getattr(mcp_tool, "input_schema", None)
    return schema


def openai_tool_schema(mcp_tool: Any) -> dict[str, Any]:
    """Convert an MCP Tool object to OpenAI function-calling schema format.

    MCP tool objects expose: .name, .description and the JSON Schema dict
    read by mcp_tool_input_schema().
    """
    schema = mcp_tool_input_schema(mcp_tool)
    return {
        "type": "function",
        "function": {
            "name": mcp_tool.name,
            "description": mcp_tool.description or "",
            "parameters": schema
            if isinstance(schema, dict)
            else {"type": "object", "properties": {}},
        },
    }


def _plain_value(text: str) -> Any:
    """A value written inside a key, as the type it would have had."""
    value = text.strip().strip("'\"")
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    for kind in (int, float):
        try:
            return kind(value)
        except ValueError:
            pass
    return value


def _unglue_arguments(arguments: Any) -> Any:
    """{"minutes=1,name": "pasta"} becomes {"minutes": 1, "name": "pasta"}.

    gemma sometimes writes a number as ``minutes=1`` inside a tool call, and the
    runtime's parser then takes everything up to the next colon for one key. The
    tool sees no duration and refuses, and the model tries again: "Set a timer
    for one minute." took four calls and 3.5 s more (2026-11-02). A key the
    arguments spell out themselves wins over one recovered this way.
    """
    if not isinstance(arguments, dict):
        return arguments
    out = {key: value for key, value in arguments.items() if "=" not in key}
    for key, value in arguments.items():
        if "=" not in key:
            continue
        parts = [part.partition("=") for part in key.split(",")]
        if not all(name.strip().isidentifier() for name, _, _ in parts):
            out[key] = value
            continue
        for name, equals, written in parts:
            out.setdefault(name.strip(), _plain_value(written) if equals else value)
    return out


def normalize_tool_calls(raw_message: dict[str, Any]) -> list[ToolCall]:
    """Extract and normalise tool calls from a provider response message.

    Handles differences between providers:
    - OpenAI / Ollama: message.tool_calls list with function.name + function.arguments
    - Returns [] if no tool calls present.
    """
    raw_calls = raw_message.get("tool_calls") or []
    result: list[ToolCall] = []
    for tc in raw_calls:
        try:
            fn = tc["function"]
            name = fn["name"]
            raw_args = fn.get("arguments", "{}")
            arguments = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            result.append(
                ToolCall(id=tc.get("id", name), name=name, arguments=_unglue_arguments(arguments))
            )
        except (KeyError, json.JSONDecodeError) as exc:
            _LOGGER.warning("Skipping malformed tool call: %s — %s", tc, exc)
    return result
