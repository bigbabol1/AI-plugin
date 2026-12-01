"""OpenAI-compatible provider for AI Plugin.

Covers: Ollama, llama.cpp, OpenAI, LM Studio, xAI Grok, and any
endpoint that speaks the OpenAI chat completions API.

Uses raw aiohttp — no openai SDK dependency per CEO plan ("zero new
pip dependencies").

Ollama note: the OpenAI-compat shim at /v1/chat/completions silently
drops unknown body fields, so per-request `options.num_ctx` has no
effect. When we detect Ollama (via /api/version), we switch to the
native /api/chat endpoint which honours `options.num_ctx` and reloads
the runner at the requested context size. Non-Ollama backends keep
using the OpenAI endpoint.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

import aiohttp

from ..exceptions import BackendUnreachable, CannotConnect, OrchestratorError
from . import ChatResponse, normalize_tool_calls
from .base import AbstractProvider

_LOGGER = logging.getLogger(__name__)

# Ollama's HTTP 400 text for think: true on a model without the capability.
_NO_THINKING = "does not support thinking"

_MODEL_FETCH_TIMEOUT = 10
_PROBE_TIMEOUT = 3

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

# A token count above this is not a count: drop it rather than log it.
_MAX_TOKEN_COUNT = 10_000_000


def _token_count(value: Any) -> int | None:
    """``value`` when it is a plausible token count, else None."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 0 <= value <= _MAX_TOKEN_COUNT else None


def usage_counts(data: Any) -> dict[str, int]:
    """The token counts an OpenAI-style response reports, numbers only.

    Missing, non-numeric and implausible values are left out, so a server
    that reports no usage (or odd usage) gives an empty dict. Nothing else
    from the response is read.
    """
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return {}
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict):
        details = {}
    counts = {
        name: count
        for name, raw in (
            ("prompt_tokens", usage.get("prompt_tokens")),
            ("cached_tokens", details.get("cached_tokens")),
            ("completion_tokens", usage.get("completion_tokens")),
        )
        if (count := _token_count(raw)) is not None
    }
    if counts.get("cached_tokens", 0) > counts.get("prompt_tokens", _MAX_TOKEN_COUNT):
        del counts["cached_tokens"]  # more cached than sent: not a real count
    return counts


def _strip_v1(base_url: str) -> str:
    """Return the server root with any trailing /v1 segment removed."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root


class OpenAICompatProvider(AbstractProvider):
    """Provider adapter for OpenAI-compatible endpoints.

    Two code paths:
    • OpenAI spec (/v1/chat/completions) — default.
    • Ollama native (/api/chat) — used when server identifies as Ollama.
      Needed so options.num_ctx actually reaches the runtime.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None,
        timeout: int,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        context_window: int | None = None,
        enable_thinking: bool = False,
        keep_alive: str | None = None,
        cache_metrics: bool = False,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._server_root = _strip_v1(self._base_url)
        self._model = model
        self._api_key = api_key
        self._timeout = timeout
        self._temperature = temperature
        self._top_p = top_p
        self._max_tokens = max_tokens
        self._context_window = context_window
        self._enable_thinking = enable_thinking
        # The server refused reasoning for this model; read by the orchestrator.
        self.thinking_refused = False
        self._keep_alive = (keep_alive or "").strip() or None
        self._cache_metrics = cache_metrics
        self._session: aiohttp.ClientSession | None = None
        self._is_ollama: bool | None = None
        self._probe_lock = asyncio.Lock()

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> "OpenAICompatProvider":
        """Build a provider from config-entry options (single source of truth
        for option parsing — used by the orchestrator and the ai_task entity)."""
        from ..const import (  # noqa: PLC0415 — avoid import cycle at module load
            CONF_API_KEY,
            CONF_BASE_URL,
            CONF_CACHE_METRICS,
            CONF_CONTEXT_WINDOW,
            CONF_ENABLE_THINKING,
            CONF_KEEP_ALIVE,
            CONF_MAX_TOKENS,
            CONF_MODEL,
            CONF_RESPONSE_TIMEOUT,
            CONF_TEMPERATURE,
            CONF_TOP_P,
            DEFAULT_BASE_URL,
            DEFAULT_CACHE_METRICS,
            DEFAULT_CONTEXT_WINDOW,
            DEFAULT_ENABLE_THINKING,
            DEFAULT_KEEP_ALIVE,
            DEFAULT_RESPONSE_TIMEOUT,
        )

        raw_temp = options.get(CONF_TEMPERATURE)
        raw_top_p = options.get(CONF_TOP_P)
        raw_max_tokens = options.get(CONF_MAX_TOKENS, 0)
        return cls(
            base_url=options.get(CONF_BASE_URL, DEFAULT_BASE_URL),
            model=options.get(CONF_MODEL, ""),
            api_key=options.get(CONF_API_KEY) or None,
            timeout=options.get(CONF_RESPONSE_TIMEOUT, DEFAULT_RESPONSE_TIMEOUT),
            temperature=float(raw_temp) if raw_temp is not None else None,
            top_p=float(raw_top_p) if raw_top_p is not None else None,
            max_tokens=int(raw_max_tokens) if raw_max_tokens else None,
            context_window=int(
                options.get(CONF_CONTEXT_WINDOW, DEFAULT_CONTEXT_WINDOW)
            ),
            enable_thinking=bool(
                options.get(CONF_ENABLE_THINKING, DEFAULT_ENABLE_THINKING)
            ),
            keep_alive=str(options.get(CONF_KEEP_ALIVE, DEFAULT_KEEP_ALIVE) or ""),
            cache_metrics=(
                options.get(CONF_CACHE_METRICS, DEFAULT_CACHE_METRICS) is True
            ),
        )

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(headers=self._build_headers())
        return self._session

    async def _detect_ollama(self) -> bool:
        """Probe /api/version once; cache the result.

        Ollama returns {"version":"X.Y.Z"} at /api/version. OpenAI, xAI,
        LM Studio, llama.cpp all return 404. On any probe failure we
        assume non-Ollama so behaviour falls back to the OpenAI path.
        """
        if self._is_ollama is not None:
            return self._is_ollama
        async with self._probe_lock:
            if self._is_ollama is not None:
                return self._is_ollama
            url = f"{self._server_root}/api/version"
            session = self._get_session()
            try:
                async with session.get(
                    url, timeout=aiohttp.ClientTimeout(total=_PROBE_TIMEOUT)
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json(content_type=None)
                        self._is_ollama = isinstance(data, dict) and "version" in data
                        if self._is_ollama:
                            _LOGGER.info(
                                "AI Plugin: Ollama %s detected — using native /api/chat",
                                data.get("version"),
                            )
                    else:
                        self._is_ollama = False
            except (aiohttp.ClientError, TimeoutError, ValueError):
                self._is_ollama = False
            return self._is_ollama

    def _strip_think(self, content: str | None) -> str | None:
        if not content:
            return content
        stripped = _THINK_RE.sub("", content).strip()
        if stripped != content:
            _LOGGER.debug(
                "AI Plugin: stripped thinking tokens (%d chars) from response",
                len(content) - len(stripped),
            )
            return stripped
        return content

    async def async_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        """Dispatch to Ollama native or OpenAI-spec path based on server."""
        if await self._detect_ollama():
            return await self._chat_ollama(messages, tools, num_predict=max_tokens)
        return await self._chat_openai(messages, tools, max_tokens=max_tokens)

    def _reply_limit(self, cap: int | None) -> int | None:
        """The token limit for one reply: the configured one, lowered (never
        raised) by a per-call ``cap``."""
        if cap is None:
            return self._max_tokens or None
        return min(cap, self._max_tokens) if self._max_tokens else cap

    async def async_warm(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> bool | None:
        """Have Ollama read a prompt in without answering it (one token).

        Every option that decides how the prompt is held (num_ctx, think,
        keep_alive) is the same as on a real turn, so the next turn
        starting with the same messages finds them already read. None when
        the server is not Ollama.
        """
        if not await self._detect_ollama():
            return None
        await self._chat_ollama(messages, tools, num_predict=1)
        return True

    def _note_usage(self, data: Any) -> None:
        """Log the reported token counts when cache metrics are on.

        Numbers only: no prompt text, message, tool, model, URL, key or
        conversation id ever reaches the log, and nothing here can fail a
        request.
        """
        if not self._cache_metrics:
            return
        counts = usage_counts(data)
        _LOGGER.info(
            "AI Plugin cache metrics: prompt_tokens=%s cached_tokens=%s "
            "completion_tokens=%s",
            counts.get("prompt_tokens", "n/a"),
            counts.get("cached_tokens", "n/a"),
            counts.get("completion_tokens", "n/a"),
        )

    async def _chat_openai(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        session = self._get_session()
        url = f"{self._base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if self._temperature is not None:
            payload["temperature"] = self._temperature
        if self._top_p is not None:
            payload["top_p"] = self._top_p
        if limit := self._reply_limit(max_tokens):
            payload["max_tokens"] = limit

        try:
            async with session.post(
                url,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=self._timeout),
            ) as resp:
                if resp.status in (401, 403):
                    raise OrchestratorError(
                        f"Invalid API key (HTTP {resp.status})"
                    ) from None
                resp.raise_for_status()
                data = await resp.json(content_type=None)
                self._note_usage(data)
                try:
                    message = data["choices"][0]["message"]
                except (KeyError, IndexError) as exc:
                    raise OrchestratorError(
                        f"Unexpected response format: {exc}"
                    ) from exc
                return ChatResponse(
                    content=self._strip_think(message.get("content")),
                    tool_calls=normalize_tool_calls(message),
                )
        except OrchestratorError:
            raise
        except (aiohttp.ClientConnectorError, aiohttp.ServerDisconnectedError) as exc:
            raise BackendUnreachable(
                f"Cannot connect to {self._base_url}: {exc}"
            ) from exc
        except TimeoutError as exc:
            raise BackendUnreachable(
                f"Request timed out after {self._timeout}s"
            ) from exc
        except aiohttp.ClientError as exc:
            raise OrchestratorError(f"HTTP error: {exc}") from exc

    @staticmethod
    def _messages_for_ollama(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Adapt OpenAI-shape history to Ollama's native /api/chat shape.

        OpenAI stores `function.arguments` as a JSON-encoded string; Ollama
        native expects it as an object and returns HTTP 400 ("Value looks
        like object, but can't find closing '}' symbol") on a string.
        """
        adapted: list[dict[str, Any]] = []
        for msg in messages:
            tcs = msg.get("tool_calls")
            if not tcs:
                adapted.append(msg)
                continue
            new_tcs = []
            for tc in tcs:
                fn = tc.get("function", {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args) if args else {}
                    except json.JSONDecodeError:
                        parsed = {}
                    fn = {**fn, "arguments": parsed}
                new_tcs.append({**tc, "function": fn})
            adapted.append({**msg, "tool_calls": new_tcs})
        return adapted

    async def async_chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_delta: Any = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        """Like async_chat, but invokes on_delta(text) for each content chunk.

        Only the Ollama native path streams; other backends (and calls
        without a listener) fall back to the buffered request. The returned
        ChatResponse is always complete — callers keep working with full
        replies; the deltas are a side channel for early TTS.
        """
        if on_delta is None or not await self._detect_ollama():
            return await self.async_chat(messages, tools, max_tokens=max_tokens)
        return await self._chat_ollama(
            messages, tools, on_delta=on_delta, num_predict=max_tokens
        )

    async def _chat_ollama(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        on_delta: Any = None,
        num_predict: int | None = None,
    ) -> ChatResponse:
        """Call Ollama's native /api/chat so options.num_ctx actually takes effect."""
        session = self._get_session()
        url = f"{self._server_root}/api/chat"
        options: dict[str, Any] = {}
        if self._temperature is not None:
            options["temperature"] = self._temperature
        if self._top_p is not None:
            options["top_p"] = self._top_p
        if limit := self._reply_limit(num_predict):
            options["num_predict"] = limit
        if self._context_window:
            options["num_ctx"] = self._context_window
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": self._messages_for_ollama(messages),
            "stream": on_delta is not None,
            # Toggle qwen3-style chain-of-thought via the integration option.
            # Reasoning models (qwen3, deepseek-r1) emit CoT into a separate
            # `thinking` field and may also wrap it in <think>...</think>
            # blocks inside `content`. We always strip the latter via
            # _strip_think regardless of this flag — "in any configuration the
            # thinking blocks should always be hidden". Ollama answers true
            # with HTTP 400 for a model that cannot reason, handled below.
            "think": self._enable_thinking,
        }
        if tools:
            payload["tools"] = tools
        if options:
            payload["options"] = options
        if self._keep_alive:
            # Ollama accepts duration strings ("30m", "24h") or numbers
            # (seconds; -1 = keep loaded forever, 0 = unload immediately).
            ka = self._keep_alive
            payload["keep_alive"] = (
                int(ka) if ka.lstrip("-").isdigit() else ka
            )

        retry_without_thinking = False
        try:
            async with session.post(
                url,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=self._timeout),
            ) as resp:
                if resp.status in (401, 403):
                    raise OrchestratorError(
                        f"Invalid API key (HTTP {resp.status})"
                    ) from None
                if resp.status == 400:
                    detail = await resp.text()
                    if self._enable_thinking and _NO_THINKING in detail:
                        # One checkbox must not break every turn: 2026-11-03,
                        # each voice turn spoke the HTTP error instead.
                        _LOGGER.warning(
                            "AI Plugin: model %s cannot reason, so 'Enable model "
                            "reasoning' has no effect on it. Turn the option off "
                            "or choose a model that can.",
                            self._model,
                        )
                        self._enable_thinking = False
                        self.thinking_refused = True
                        retry_without_thinking = True
                    else:
                        _LOGGER.warning(
                            "AI Plugin: Ollama refused the request: %s", detail[:300]
                        )
                if not retry_without_thinking:
                    resp.raise_for_status()
                    if on_delta is not None:
                        return await self._read_ollama_stream(resp, on_delta)
                    data = await resp.json(content_type=None)
                    message = data.get("message")
                    if not isinstance(message, dict):
                        raise OrchestratorError(
                            f"Unexpected Ollama response: missing 'message' ({list(data.keys())})"
                        )
                    return ChatResponse(
                        content=self._strip_think(message.get("content")),
                        tool_calls=normalize_tool_calls(message),
                    )
        except OrchestratorError:
            raise
        except (aiohttp.ClientConnectorError, aiohttp.ServerDisconnectedError) as exc:
            raise BackendUnreachable(
                f"Cannot connect to {self._server_root}: {exc}"
            ) from exc
        except TimeoutError as exc:
            raise BackendUnreachable(
                f"Request timed out after {self._timeout}s"
            ) from exc
        except aiohttp.ClientError as exc:
            raise OrchestratorError(f"HTTP error: {exc}") from exc
        return await self._chat_ollama(messages, tools, on_delta, num_predict)

    async def _read_ollama_stream(self, resp: Any, on_delta: Any) -> ChatResponse:
        """Consume an Ollama NDJSON stream, forwarding content chunks.

        Each line is a JSON object with a partial ``message``; content
        arrives in fragments, tool_calls usually as one discrete chunk.
        on_delta receives raw content fragments — sanitation and
        hold-back policy are the caller's job. Forwarding stops the
        moment a tool call appears (that response is not user-facing
        prose). The returned ChatResponse carries the full accumulation.
        """
        content_parts: list[str] = []
        raw_tool_calls: list[dict[str, Any]] = []
        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                _LOGGER.debug("AI Plugin: undecodable stream line %r", line[:120])
                continue
            message = chunk.get("message") or {}
            if tcs := message.get("tool_calls"):
                raw_tool_calls.extend(tcs)
            if fragment := message.get("content"):
                content_parts.append(fragment)
                if not raw_tool_calls:
                    try:
                        on_delta(fragment)
                    except Exception:  # noqa: BLE001
                        _LOGGER.debug("AI Plugin: on_delta raised", exc_info=True)
            if chunk.get("done"):
                break
        full = "".join(content_parts)
        return ChatResponse(
            content=self._strip_think(full),
            tool_calls=normalize_tool_calls({"tool_calls": raw_tool_calls}),
        )

    async def async_complete(
        self,
        messages: list[dict[str, Any]],
    ) -> str:
        """Send messages, return reply text only. Used for no-tools paths."""
        response = await self.async_chat(messages)
        if response.content is None:
            raise OrchestratorError("Unexpected response format: content is None")
        return response.content

    async def async_list_models(self) -> list[str]:
        """Fetch available models from /models endpoint."""
        session = self._get_session()
        url = f"{self._base_url}/models"
        try:
            async with session.get(
                url,
                timeout=aiohttp.ClientTimeout(total=_MODEL_FETCH_TIMEOUT),
            ) as resp:
                resp.raise_for_status()
                data = await resp.json(content_type=None)
                return [m["id"] for m in data.get("data", [])]
        except (aiohttp.ClientError, TimeoutError) as exc:
            raise CannotConnect(f"Cannot reach {url}: {exc}") from exc
        except (KeyError, TypeError) as exc:
            raise CannotConnect(f"Unexpected /models response: {exc}") from exc

    async def async_close(self) -> None:
        """Close the aiohttp session."""
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None


async def async_fetch_models(
    base_url: str,
    api_key: str | None = None,
) -> list[str]:
    """Standalone model fetch for use in the config flow."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = f"{base_url.rstrip('/')}/models"
    try:
        async with aiohttp.ClientSession(headers=headers) as session:
            async with session.get(
                url,
                timeout=aiohttp.ClientTimeout(total=_MODEL_FETCH_TIMEOUT),
            ) as resp:
                resp.raise_for_status()
                data = await resp.json(content_type=None)
                return [m["id"] for m in data.get("data", [])]
    except (aiohttp.ClientError, TimeoutError) as exc:
        raise CannotConnect(f"Cannot reach {url}: {exc}") from exc
    except (KeyError, TypeError) as exc:
        raise CannotConnect(f"Unexpected /models response: {exc}") from exc


_SHOW_TIMEOUT = 10


async def async_show_model(
    base_url: str,
    model: str,
    api_key: str | None = None,
) -> dict[str, Any] | None:
    """Ollama-only model introspection via POST /api/show.

    Returns the raw show payload, or None for non-Ollama backends and any
    failure — callers must treat None as "unknown", never as "bad model".
    """
    root = _strip_v1(base_url.rstrip("/"))
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        async with aiohttp.ClientSession(headers=headers) as session:
            async with session.post(
                f"{root}/api/show",
                json={"model": model},
                timeout=aiohttp.ClientTimeout(total=_SHOW_TIMEOUT),
            ) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json(content_type=None)
                return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def model_capabilities(show: dict[str, Any] | None) -> list[str] | None:
    """Capability list from a show payload ("completion", "tools", ...)."""
    if not show:
        return None
    caps = show.get("capabilities")
    return caps if isinstance(caps, list) else None


def model_limit_errors(
    user_input: dict[str, Any],
    capabilities: list[str] | None,
    context_limit: int | None,
) -> dict[str, str]:
    """Form errors for what the model itself rules out. Unknown limits pass:
    only Ollama reports them, and "unknown" must never read as "not supported"."""
    from ..const import (  # noqa: PLC0415 — avoid import cycle at module load
        CONF_CONTEXT_WINDOW,
        CONF_ENABLE_THINKING,
        ERROR_CONTEXT_EXCEEDS_MODEL,
        ERROR_MODEL_NO_THINKING,
    )

    errors: dict[str, str] = {}
    window = user_input.get(CONF_CONTEXT_WINDOW)
    if window and context_limit and int(window) > context_limit:
        errors[CONF_CONTEXT_WINDOW] = ERROR_CONTEXT_EXCEEDS_MODEL
    if (
        user_input.get(CONF_ENABLE_THINKING)
        and capabilities is not None
        and "thinking" not in capabilities
    ):
        errors[CONF_ENABLE_THINKING] = ERROR_MODEL_NO_THINKING
    return errors


def model_context_length(show: dict[str, Any] | None) -> int | None:
    """The model's maximum context length (arch-prefixed model_info key)."""
    if not show:
        return None
    info = show.get("model_info")
    if not isinstance(info, dict):
        return None
    for key, val in info.items():
        if key.endswith(".context_length") and isinstance(val, (int, float)):
            return int(val)
    return None
