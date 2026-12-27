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
import ipaddress
import json
import logging
import re
import time
from typing import Any
from urllib.parse import urlsplit

import aiohttp

from ..exceptions import (
    BackendUnreachable,
    CannotConnect,
    OrchestratorError,
    WarmUpRefused,
)
from . import IMAGE_KEY, ChatResponse, normalize_tool_calls, wire_messages
from .base import AbstractProvider

_LOGGER = logging.getLogger(__name__)

# Ollama's HTTP 400 text for think: true on a model without the capability.
_NO_THINKING = "does not support thinking"

_MODEL_FETCH_TIMEOUT = 10
_PROBE_TIMEOUT = 3
# After a probe that says nothing about the server type (no answer, a
# timeout, 408, 429 or a 5xx from a proxy in front of a server that is
# down), the next probe waits this long. Until then calls take the
# OpenAI path, as before a probe could succeed.
_PROBE_RETRY_S = 30.0
_PROBE_TRANSIENT_STATUSES = frozenset({408, 429})
# A warm-up the server refuses with one of these will be refused again:
# a bad request, a wrong path or method, a missing or wrong key.
_WARM_REFUSED_STATUSES = frozenset({400, 401, 403, 404, 405, 422})

# Prompt warm-up (CONF_PROMPT_WARMUP). "auto": Ollama, except Ollama's own
# cloud, and any other server on the home network. "always": every server.
# "never": none.
WARMUP_AUTO = "auto"
WARMUP_ALWAYS = "always"
WARMUP_NEVER = "never"
# Host names that only exist on a home network.
_LOCAL_SUFFIXES = (
    ".local", ".lan", ".home", ".internal", ".localdomain", ".home.arpa",
    ".intranet", ".private",
)
# Carrier-grade NAT range, which Tailscale uses for its addresses.
_SHARED_NET = ipaddress.ip_network("100.64.0.0/10")


def _address_is_local(address: str) -> bool:
    """True for a loopback, private, link-local or Tailscale address.
    Raises ValueError when ``address`` is not an IP address."""
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        ip.is_loopback or ip.is_private or ip.is_link_local
        or (ip.version == 4 and ip in _SHARED_NET)
    )


async def _resolve(host: str) -> set[str]:
    """The addresses a host name resolves to."""
    infos = await asyncio.get_running_loop().getaddrinfo(host, None)
    return {str(info[4][0]) for info in infos}


# Ollama unloads an idle model after this long when no keep_alive is sent
# (and OLLAMA_KEEP_ALIVE on the server is not known here).
OLLAMA_DEFAULT_KEEP_ALIVE_S = 300.0
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_DURATION_UNIT_S = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}


def keep_alive_seconds(value: str | None) -> float | None:
    """How long Ollama keeps a model loaded after a request with this
    keep_alive, in seconds; None means forever.

    Empty is Ollama's default of 5 minutes. A number is seconds, a duration
    is Go's format ("30m", "1h30m", "1.5h", "90s"), and anything negative
    means forever. Something Ollama would not read counts as the default.
    """
    text = (value or "").strip().lower()
    if not text:
        return OLLAMA_DEFAULT_KEEP_ALIVE_S
    try:
        number = float(text)
    except ValueError:
        number = None
    if number is not None:
        if number != number:
            return OLLAMA_DEFAULT_KEEP_ALIVE_S
        return None if number < 0 else number
    negative = text.startswith("-")
    body = text.lstrip("+-")
    parts = _DURATION_PART_RE.findall(body)
    if not parts or "".join(n + u for n, u in parts) != body:
        return OLLAMA_DEFAULT_KEEP_ALIVE_S
    if negative:
        return None
    return sum(float(n) * _DURATION_UNIT_S[u] for n, u in parts)


def _is_ollama_cloud(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    return host == "ollama.com" or host.endswith(".ollama.com")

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
        prompt_warmup: str = WARMUP_AUTO,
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
        self._probe_retry_at = 0.0
        self._warmup = (
            prompt_warmup
            if prompt_warmup in (WARMUP_AUTO, WARMUP_ALWAYS, WARMUP_NEVER)
            else WARMUP_AUTO
        )
        self._is_local: bool | None = None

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
            CONF_PROMPT_WARMUP,
            CONF_RESPONSE_TIMEOUT,
            CONF_TEMPERATURE,
            CONF_TOP_P,
            DEFAULT_BASE_URL,
            DEFAULT_CACHE_METRICS,
            DEFAULT_CONTEXT_WINDOW,
            DEFAULT_ENABLE_THINKING,
            DEFAULT_KEEP_ALIVE,
            DEFAULT_PROMPT_WARMUP,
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
            prompt_warmup=str(options.get(CONF_PROMPT_WARMUP, DEFAULT_PROMPT_WARMUP)),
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

    async def _probe_ollama(self) -> bool | None:
        """Whether the server is Ollama, or None while that is not known.

        Ollama returns {"version":"X.Y.Z"} at /api/version; OpenAI, xAI,
        LM Studio and llama.cpp answer 404. Only an answer that says which
        server it is gets cached. A server that is asleep or still starting
        says nothing about its type: taken as "not Ollama" for good, it was
        used through /v1, which ignores num_ctx, so the prompt was cut to
        Ollama's default context until a reload (found on Isaac Finnegan's
        fork). Such a probe is repeated after _PROBE_RETRY_S instead.
        """
        if self._is_ollama is not None:
            return self._is_ollama
        if time.monotonic() < self._probe_retry_at:
            return None
        async with self._probe_lock:
            if self._is_ollama is not None or time.monotonic() < self._probe_retry_at:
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
                    elif resp.status in _PROBE_TRANSIENT_STATUSES or (
                        isinstance(resp.status, int) and resp.status >= 500
                    ):
                        self._probe_retry_at = time.monotonic() + _PROBE_RETRY_S
                    else:
                        self._is_ollama = False
            except ValueError:
                self._is_ollama = False  # a 200 that is not JSON: not Ollama
            except (aiohttp.ClientError, TimeoutError):
                self._probe_retry_at = time.monotonic() + _PROBE_RETRY_S
                _LOGGER.debug(
                    "AI Plugin: server type not known yet (no answer); asking again in %.0f s",
                    _PROBE_RETRY_S,
                )
            return self._is_ollama

    def idle_unload_seconds(self) -> float | None:
        """How long after a request the server unloads the model while idle,
        or None when it keeps it (not Ollama, Ollama not confirmed yet, or
        keep_alive forever)."""
        if self._is_ollama is not True:
            return None
        return keep_alive_seconds(self._keep_alive)

    async def _detect_ollama(self) -> bool:
        """Whether this call goes to Ollama's native API. While the server
        type is not known, it takes the OpenAI path."""
        return await self._probe_ollama() is True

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
        """Have the server read a prompt in without answering it (one token).

        Every option that decides how the prompt is held (num_ctx, think,
        keep_alive, the tools) is the same as on a real turn, so the next
        turn starting with the same messages finds them already read. The
        reply is never looked at.

        None when this server is not warmed: the setting says never, or, on
        "auto", it is Ollama's cloud or another server off the home network,
        where a warm-up costs money and saves little. Raises when it could
        not be done now (BackendUnreachable, OrchestratorError) or will
        never be (WarmUpRefused).
        """
        if self._warmup == WARMUP_NEVER:
            return None
        state = await self._probe_ollama()
        if state is None:
            raise BackendUnreachable("warm-up: server not reached yet")
        auto = self._warmup == WARMUP_AUTO
        if state:
            if auto and _is_ollama_cloud(self._server_root):
                return None
            await self._chat_ollama(messages, tools, num_predict=1)
            return True
        if auto and not await self._server_is_local():
            return None
        await self._warm_openai(messages, tools)
        return True

    async def _server_is_local(self) -> bool:
        """True when the server is on this machine or the home network:
        an address that is loopback, private, link-local or Tailscale, a
        host name only a home network has, or a name resolving only to
        such addresses. A name that cannot be resolved now is asked again
        next time."""
        if self._is_local is not None:
            return self._is_local
        host = (urlsplit(self._base_url).hostname or "").lower().rstrip(".")
        try:
            local = _address_is_local(host)
        except ValueError:
            if host == "localhost" or "." not in host or host.endswith(_LOCAL_SUFFIXES):
                local = True
            else:
                try:
                    addresses = await _resolve(host)
                except OSError:
                    return False
                local = bool(addresses) and all(_address_is_local(a) for a in addresses)
        self._is_local = local
        return local

    async def _warm_openai(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> None:
        """The warm-up on an OpenAI-compatible server: the turn's own
        request with a one-token reply. llama.cpp, LM Studio, vLLM and MLX
        servers keep the prompt they last read, as Ollama does."""
        payload = self._openai_payload(messages, tools, None)
        payload["max_tokens"] = 1
        try:
            async with self._get_session().post(
                f"{self._base_url}/chat/completions",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=self._timeout),
            ) as resp:
                if resp.status in _WARM_REFUSED_STATUSES:
                    raise WarmUpRefused(resp.status)
                if resp.status != 200:
                    raise OrchestratorError(f"warm-up failed (HTTP {resp.status})")
                await resp.read()
        except OrchestratorError:
            raise
        except TimeoutError as exc:
            raise BackendUnreachable("warm-up timed out") from exc
        except aiohttp.ClientError as exc:
            raise BackendUnreachable("warm-up request failed") from exc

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

    def _openai_payload(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        max_tokens: int | None,
    ) -> dict[str, Any]:
        """The body of a chat request, shared with the warm-up so both send
        the same model, tools and settings."""
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": self._messages_for_openai(messages),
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
        return payload

    async def _chat_openai(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        session = self._get_session()
        url = f"{self._base_url}/chat/completions"
        payload = self._openai_payload(messages, tools, max_tokens)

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
    def _messages_for_openai(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """The API has no pictures in tool results, so they follow in a user
        message, after the last of the results: those must stay together."""
        if not any(IMAGE_KEY in m for m in messages):
            return wire_messages(messages)
        out: list[dict[str, Any]] = []
        pictures: list[dict[str, Any]] = []

        def flush() -> None:
            if pictures:
                out.append({"role": "user", "content": [
                    {"type": "text", "text": "The picture the camera took:"}, *pictures,
                ]})
                pictures.clear()

        for msg, wire in zip(messages, wire_messages(messages), strict=True):
            if msg.get("role") != "tool":
                flush()
            out.append(wire)
            if IMAGE_KEY in msg:
                kind, data = msg[IMAGE_KEY]
                pictures.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{kind};base64,{data}"},
                })
        flush()
        return out

    async def async_sees_pictures(self) -> bool | None:
        """Whether the model can see pictures; None when the server does not
        say (only Ollama does)."""
        if not await self._detect_ollama():
            return None
        capabilities = model_capabilities(
            await async_show_model(self._base_url, self._model, self._api_key)
        )
        return None if capabilities is None else "vision" in capabilities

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
        for own, msg in zip(messages, wire_messages(messages), strict=True):
            if IMAGE_KEY in own:
                msg = {**msg, "images": [own[IMAGE_KEY][1]]}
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
