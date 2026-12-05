"""Tests for the OpenAI-compatible provider."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from custom_components.ai_plugin.exceptions import CannotConnect, OrchestratorError
from custom_components.ai_plugin.providers.openai_compat import (
    OpenAICompatProvider,
    async_fetch_models,
)


def _make_provider(
    base_url: str = "http://localhost:11434/v1",
    model: str = "llama3.2:3b",
    api_key: str | None = None,
    timeout: int = 30,
) -> OpenAICompatProvider:
    return OpenAICompatProvider(base_url=base_url, model=model, api_key=api_key, timeout=timeout)


def _mock_response(status: int, json_data: dict) -> MagicMock:
    """Build a mock aiohttp response context manager."""
    resp = MagicMock()
    resp.status = status
    resp.json = AsyncMock(return_value=json_data)
    resp.raise_for_status = MagicMock()
    if status >= 400:
        resp.raise_for_status.side_effect = aiohttp.ClientResponseError(
            request_info=MagicMock(), history=(), status=status
        )
    resp.__aenter__ = AsyncMock(return_value=resp)
    resp.__aexit__ = AsyncMock(return_value=False)
    return resp


# ══════════════════════════════════════════════════════════════════════════════
# async_complete
# ══════════════════════════════════════════════════════════════════════════════


async def test_complete_returns_reply() -> None:
    """Happy path: valid response returns the assistant message content."""
    provider = _make_provider()
    mock_resp = _mock_response(
        200,
        {"choices": [{"message": {"content": "Hello from Ollama!"}}]},
    )

    with patch.object(provider, "_get_session") as mock_session:
        mock_session.return_value.post = MagicMock(return_value=mock_resp)
        result = await provider.async_complete([{"role": "user", "content": "hi"}])

    assert result == "Hello from Ollama!"


async def test_complete_raises_on_401() -> None:
    """401 response raises OrchestratorError (invalid API key)."""
    provider = _make_provider(api_key="bad-key")
    mock_resp = _mock_response(401, {})

    with patch.object(provider, "_get_session") as mock_session:
        mock_session.return_value.post = MagicMock(return_value=mock_resp)
        with pytest.raises(OrchestratorError, match="Invalid API key"):
            await provider.async_complete([{"role": "user", "content": "hi"}])


async def test_complete_raises_on_connection_error() -> None:
    """Network connection failure raises OrchestratorError."""
    provider = _make_provider()

    with patch.object(provider, "_get_session") as mock_session:
        mock_session.return_value.post = MagicMock(
            side_effect=aiohttp.ClientConnectorError(
                connection_key=MagicMock(), os_error=OSError("Connection refused")
            )
        )
        with pytest.raises(OrchestratorError, match="Cannot connect"):
            await provider.async_complete([{"role": "user", "content": "hi"}])


async def test_complete_raises_on_timeout() -> None:
    """Request timeout raises OrchestratorError."""
    provider = _make_provider(timeout=1)

    with patch.object(provider, "_get_session") as mock_session:
        mock_session.return_value.post = MagicMock(side_effect=TimeoutError)
        with pytest.raises(OrchestratorError, match="timed out"):
            await provider.async_complete([{"role": "user", "content": "hi"}])


async def test_complete_raises_on_malformed_response() -> None:
    """Missing 'choices' key raises OrchestratorError."""
    provider = _make_provider()
    mock_resp = _mock_response(200, {"unexpected": "format"})

    with patch.object(provider, "_get_session") as mock_session:
        mock_session.return_value.post = MagicMock(return_value=mock_resp)
        with pytest.raises(OrchestratorError, match="Unexpected response format"):
            await provider.async_complete([{"role": "user", "content": "hi"}])


async def test_api_key_added_to_header() -> None:
    """API key is sent as Bearer token."""
    provider = _make_provider(api_key="sk-test-key")
    headers = provider._build_headers()
    assert headers["Authorization"] == "Bearer sk-test-key"


async def test_no_api_key_omits_auth_header() -> None:
    """No API key means no Authorization header."""
    provider = _make_provider(api_key=None)
    headers = provider._build_headers()
    assert "Authorization" not in headers


# ══════════════════════════════════════════════════════════════════════════════
# async_list_models
# ══════════════════════════════════════════════════════════════════════════════


async def test_list_models_returns_ids() -> None:
    """Happy path: /models returns a list of model IDs."""
    provider = _make_provider()
    mock_resp = _mock_response(
        200,
        {"data": [{"id": "llama3.2:3b"}, {"id": "qwen2.5:7b"}]},
    )

    with patch.object(provider, "_get_session") as mock_session:
        mock_session.return_value.get = MagicMock(return_value=mock_resp)
        models = await provider.async_list_models()

    assert models == ["llama3.2:3b", "qwen2.5:7b"]


async def test_list_models_raises_cannot_connect_on_error() -> None:
    """Connection failure during model list raises CannotConnect."""
    provider = _make_provider()

    with patch.object(provider, "_get_session") as mock_session:
        mock_session.return_value.get = MagicMock(
            side_effect=aiohttp.ClientConnectorError(
                connection_key=MagicMock(), os_error=OSError("refused")
            )
        )
        with pytest.raises(CannotConnect):
            await provider.async_list_models()


# ══════════════════════════════════════════════════════════════════════════════
# async_fetch_models (standalone config flow helper)
# ══════════════════════════════════════════════════════════════════════════════


async def test_async_fetch_models_returns_ids() -> None:
    """Standalone fetch returns model IDs on success."""
    mock_resp = _mock_response(
        200, {"data": [{"id": "llama3.2:3b"}, {"id": "mistral"}]}
    )
    mock_session_ctx = MagicMock()
    mock_session_ctx.__aenter__ = AsyncMock(return_value=mock_session_ctx)
    mock_session_ctx.__aexit__ = AsyncMock(return_value=False)
    mock_session_ctx.get = MagicMock(return_value=mock_resp)

    with patch("aiohttp.ClientSession", return_value=mock_session_ctx):
        models = await async_fetch_models("http://localhost:11434/v1")

    assert "llama3.2:3b" in models
    assert "mistral" in models


async def test_async_fetch_models_raises_cannot_connect() -> None:
    """Standalone fetch raises CannotConnect on network error."""
    mock_session_ctx = MagicMock()
    mock_session_ctx.__aenter__ = AsyncMock(return_value=mock_session_ctx)
    mock_session_ctx.__aexit__ = AsyncMock(return_value=False)
    mock_session_ctx.get = MagicMock(
        side_effect=aiohttp.ClientConnectorError(
            connection_key=MagicMock(), os_error=OSError("refused")
        )
    )

    with patch("aiohttp.ClientSession", return_value=mock_session_ctx):
        with pytest.raises(CannotConnect):
            await async_fetch_models("http://localhost:11434/v1")


# ══════════════════════════════════════════════════════════════════════════════
# Session lifecycle
# ══════════════════════════════════════════════════════════════════════════════


async def test_async_close_closes_session() -> None:
    """async_close closes the aiohttp session."""
    provider = _make_provider()
    mock_session = MagicMock()
    mock_session.closed = False
    mock_session.close = AsyncMock()
    provider._session = mock_session

    await provider.async_close()

    mock_session.close.assert_awaited_once()
    assert provider._session is None


async def test_async_close_is_idempotent_when_no_session() -> None:
    """async_close does nothing if no session was ever created."""
    provider = _make_provider()
    await provider.async_close()  # should not raise


async def test_get_session_recreates_when_closed() -> None:
    """_get_session creates a new session when the existing one is closed."""
    provider = _make_provider()
    mock_closed = MagicMock()
    mock_closed.closed = True
    provider._session = mock_closed

    with patch("aiohttp.ClientSession") as mock_cls:
        new_session = MagicMock()
        mock_cls.return_value = new_session
        result = provider._get_session()

    assert result is new_session
    assert provider._session is new_session


async def test_async_chat_includes_tools_in_payload() -> None:
    """async_chat sends tools and tool_choice when tools are provided."""
    provider = _make_provider()
    mock_resp = _mock_response(
        200,
        {"choices": [{"message": {"content": "reply", "tool_calls": None}}]},
    )

    captured_kwargs = {}

    def capturing_post(url, **kwargs):
        captured_kwargs.update(kwargs)
        return mock_resp

    with patch.object(provider, "_get_session") as mock_session:
        mock_session.return_value.post = capturing_post
        tools = [{"type": "function", "function": {"name": "get_time"}}]
        await provider.async_chat([{"role": "user", "content": "hi"}], tools=tools)

    assert "tools" in captured_kwargs.get("json", {})
    assert captured_kwargs["json"]["tool_choice"] == "auto"


async def test_async_complete_raises_when_content_is_none() -> None:
    """async_complete raises OrchestratorError when response content is None."""
    from custom_components.ai_plugin.providers import ChatResponse

    provider = _make_provider()
    with patch.object(
        provider,
        "async_chat",
        new_callable=AsyncMock,
        return_value=ChatResponse(content=None, tool_calls=[]),
    ):
        with pytest.raises(OrchestratorError, match="content is None"):
            await provider.async_complete([{"role": "user", "content": "hi"}])


async def test_async_chat_raises_on_generic_client_error() -> None:
    """Generic aiohttp.ClientError in async_chat raises OrchestratorError."""
    provider = _make_provider()

    with patch.object(provider, "_get_session") as mock_session:
        mock_session.return_value.post = MagicMock(
            side_effect=aiohttp.ClientError("generic error")
        )
        with pytest.raises(OrchestratorError, match="HTTP error"):
            await provider.async_complete([{"role": "user", "content": "hi"}])


async def test_list_models_raises_cannot_connect_on_malformed_response() -> None:
    """Malformed /models response (missing 'id' key) raises CannotConnect."""
    provider = _make_provider()
    # Data where items don't have 'id' key
    mock_resp = _mock_response(200, {"data": [{"name": "llama"}]})

    with patch.object(provider, "_get_session") as mock_session:
        mock_session.return_value.get = MagicMock(return_value=mock_resp)
        with pytest.raises(CannotConnect, match="Unexpected"):
            await provider.async_list_models()


async def test_async_fetch_models_with_api_key_sends_auth_header() -> None:
    """async_fetch_models includes Authorization header when api_key is given."""
    mock_resp = _mock_response(200, {"data": [{"id": "gpt-4"}]})
    mock_session_ctx = MagicMock()
    mock_session_ctx.__aenter__ = AsyncMock(return_value=mock_session_ctx)
    mock_session_ctx.__aexit__ = AsyncMock(return_value=False)
    mock_session_ctx.get = MagicMock(return_value=mock_resp)

    captured_headers = {}

    def fake_client_session(headers=None, **kwargs):
        if headers:
            captured_headers.update(headers)
        return mock_session_ctx

    with patch("aiohttp.ClientSession", side_effect=fake_client_session):
        models = await async_fetch_models("http://localhost:11434/v1", api_key="sk-test")

    assert models == ["gpt-4"]
    assert "Authorization" in captured_headers
    assert captured_headers["Authorization"] == "Bearer sk-test"


async def test_async_fetch_models_raises_cannot_connect_on_malformed_response() -> None:
    """async_fetch_models raises CannotConnect when response lacks 'id' key."""
    mock_resp = _mock_response(200, {"data": [{"name": "no-id"}]})
    mock_session_ctx = MagicMock()
    mock_session_ctx.__aenter__ = AsyncMock(return_value=mock_session_ctx)
    mock_session_ctx.__aexit__ = AsyncMock(return_value=False)
    mock_session_ctx.get = MagicMock(return_value=mock_resp)

    with patch("aiohttp.ClientSession", return_value=mock_session_ctx):
        with pytest.raises(CannotConnect, match="Unexpected"):
            await async_fetch_models("http://localhost:11434/v1")


# ══════════════════════════════════════════════════════════════════════════════
# AbstractProvider: default async_chat fallback
# ══════════════════════════════════════════════════════════════════════════════


async def test_abstract_provider_default_async_chat_wraps_complete() -> None:
    """AbstractProvider.async_chat default wraps async_complete in a ChatResponse."""
    from custom_components.ai_plugin.providers import ChatResponse
    from custom_components.ai_plugin.providers.base import AbstractProvider

    class ConcreteProvider(AbstractProvider):
        async def async_complete(self, messages):
            return "hello from complete"

        async def async_list_models(self):
            return []

        async def async_close(self):
            pass

    provider = ConcreteProvider()
    response = await provider.async_chat([{"role": "user", "content": "hi"}])

    assert isinstance(response, ChatResponse)
    assert response.content == "hello from complete"
    assert response.tool_calls == []


# ── v0.9.27: keep_alive ───────────────────────────────────────────────────────


def _make_ollama_provider(keep_alive: str | None) -> OpenAICompatProvider:
    provider = OpenAICompatProvider(
        base_url="http://localhost:11434/v1",
        model="qwen3:8b",
        api_key=None,
        timeout=30,
        context_window=8192,
        keep_alive=keep_alive,
    )
    provider._is_ollama = True  # skip the /api/version probe
    return provider


async def _capture_ollama_payload(provider: OpenAICompatProvider) -> dict:
    mock_resp = _mock_response(200, {"message": {"content": "ok"}})
    captured: dict = {}

    def capturing_post(url, **kwargs):
        captured.update(kwargs)
        return mock_resp

    with patch.object(provider, "_get_session") as mock_session:
        mock_session.return_value.post = capturing_post
        await provider.async_chat([{"role": "user", "content": "hi"}])
    return captured["json"]


async def _capture_capped(max_tokens_option: int, cap: int | None) -> dict:
    provider = OpenAICompatProvider(
        base_url="http://localhost:11434/v1", model="qwen3:8b", api_key=None,
        timeout=30, max_tokens=max_tokens_option,
    )
    provider._is_ollama = True
    mock_resp = _mock_response(200, {"message": {"content": "ok"}})
    captured: dict = {}

    def capturing_post(url, **kwargs):
        captured.update(kwargs)
        return mock_resp

    with patch.object(provider, "_get_session") as mock_session:
        mock_session.return_value.post = capturing_post
        await provider.async_chat([{"role": "user", "content": "hi"}], max_tokens=cap)
    return captured["json"].get("options", {})


async def test_a_per_call_cap_lowers_the_limit_but_never_raises_it() -> None:
    assert (await _capture_capped(512, 128))["num_predict"] == 128
    assert (await _capture_capped(64, 128))["num_predict"] == 64
    assert (await _capture_capped(0, 128))["num_predict"] == 128
    assert (await _capture_capped(512, None))["num_predict"] == 512
    assert "num_predict" not in await _capture_capped(0, None)


async def test_ollama_payload_includes_keep_alive_duration() -> None:
    payload = await _capture_ollama_payload(_make_ollama_provider("30m"))
    assert payload["keep_alive"] == "30m"
    assert payload["options"]["num_ctx"] == 8192


async def test_ollama_keep_alive_numeric_string_sent_as_int() -> None:
    payload = await _capture_ollama_payload(_make_ollama_provider("-1"))
    assert payload["keep_alive"] == -1


async def test_ollama_keep_alive_omitted_when_unset() -> None:
    payload = await _capture_ollama_payload(_make_ollama_provider(""))
    assert "keep_alive" not in payload


# ── v0.9.30: /api/show introspection ─────────────────────────────────────────


def test_model_capabilities_and_context_length_parsing() -> None:
    from custom_components.ai_plugin.providers.openai_compat import (
        model_capabilities,
        model_context_length,
    )

    show = {
        "capabilities": ["completion", "tools"],
        "model_info": {"qwen3.context_length": 40960, "qwen3.embedding_length": 4096},
    }
    assert model_capabilities(show) == ["completion", "tools"]
    assert model_context_length(show) == 40960
    assert model_capabilities(None) is None
    assert model_context_length({"model_info": {}}) is None
    assert model_capabilities({"capabilities": "bogus"}) is None


async def test_read_in_asks_for_one_token_with_the_turn_options() -> None:
    provider = _make_ollama_provider("-1")
    mock_resp = _mock_response(200, {"message": {"content": "o"}})
    captured: dict = {}

    def capturing_post(url, **kwargs):
        captured.update(kwargs)
        return mock_resp

    with patch.object(provider, "_get_session") as mock_session:
        mock_session.return_value.post = capturing_post
        assert await provider.async_warm([{"role": "user", "content": "."}]) is True
    payload = captured["json"]
    assert payload["options"]["num_predict"] == 1
    assert payload["options"]["num_ctx"] == 8192
    assert payload["keep_alive"] == -1


async def test_read_in_is_skipped_when_switched_off() -> None:
    provider = OpenAICompatProvider(
        base_url="http://localhost:11434/v1", model="m", api_key=None, timeout=30,
        prompt_warmup="never",
    )
    provider._is_ollama = True
    assert await provider.async_warm([{"role": "user", "content": "."}]) is None


def _thinking_provider() -> OpenAICompatProvider:
    provider = OpenAICompatProvider(
        base_url="http://localhost:11434/v1", model="gemma:test", api_key=None,
        timeout=30, enable_thinking=True,
    )
    provider._is_ollama = True
    return provider


def _refused(text: str) -> MagicMock:
    resp = _mock_response(400, {})
    resp.status = 400
    resp.text = AsyncMock(return_value=text)
    resp.raise_for_status = MagicMock(side_effect=aiohttp.ClientError("400 Bad Request"))
    return resp


async def test_a_model_that_cannot_reason_still_answers(caplog) -> None:
    """2026-11-03: the option broke every voice turn on such a model."""
    provider = _thinking_provider()
    refused = _refused('{"error":"\\"gemma:test\\" does not support thinking"}')
    answered = _mock_response(200, {"message": {"content": "ok"}})
    sent: list[bool] = []

    def post(url, **kwargs):
        sent.append(kwargs["json"]["think"])
        return refused if len(sent) == 1 else answered

    with patch.object(provider, "_get_session") as mock_session:
        mock_session.return_value.post = post
        first = await provider.async_chat([{"role": "user", "content": "hi"}])
        second = await provider.async_chat([{"role": "user", "content": "hi"}])

    assert first.content == "ok" and second.content == "ok"
    # Refused once, then not asked again.
    assert sent == [True, False, False]
    assert provider.thinking_refused is True
    warnings = [r for r in caplog.records if "cannot reason" in r.getMessage()]
    assert len(warnings) == 1 and "gemma:test" in warnings[0].getMessage()


async def test_another_bad_request_still_fails_and_logs_why(caplog) -> None:
    provider = _thinking_provider()
    sent: list[bool] = []

    def post(url, **kwargs):
        sent.append(kwargs["json"]["think"])
        return _refused('{"error":"model not found"}')

    with patch.object(provider, "_get_session") as mock_session:
        mock_session.return_value.post = post
        with pytest.raises(OrchestratorError):
            await provider.async_chat([{"role": "user", "content": "hi"}])

    assert sent == [True]
    assert any("model not found" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    ("user_input", "capabilities", "limit", "expected"),
    [
        ({"enable_thinking": True}, ["completion", "tools"], None,
         {"enable_thinking": "model_no_thinking"}),
        ({"enable_thinking": True}, ["tools", "thinking"], None, {}),
        # Not Ollama, or Ollama did not answer: unknown is not "no".
        ({"enable_thinking": True}, None, None, {}),
        ({"enable_thinking": False}, ["tools"], None, {}),
        ({"context_window": 32768}, ["tools"], 16384,
         {"context_window": "context_exceeds_model"}),
        ({"context_window": 8192}, ["tools"], 16384, {}),
    ],
)
def test_model_limit_errors(user_input, capabilities, limit, expected) -> None:
    from custom_components.ai_plugin.providers.openai_compat import model_limit_errors

    assert model_limit_errors(user_input, capabilities, limit) == expected


def test_a_cleared_setting_is_removed_and_others_stay() -> None:
    from custom_components.ai_plugin.option_values import merge_advanced_options

    saved = {"temperature": 1.0, "top_p": 0.4, "model": "m", "max_tokens": 512}
    merged = merge_advanced_options(saved, {"max_tokens": 256})
    assert merged == {"model": "m", "max_tokens": 256}
    # A form that kept them keeps them.
    assert merge_advanced_options(saved, {"temperature": 0.7, "top_p": 0.4, "max_tokens": 512})[
        "temperature"
    ] == 0.7
    assert saved["temperature"] == 1.0


# ── Opt-in cache metrics ─────────────────────────────────────────────────────


def _openai_provider(**kwargs) -> OpenAICompatProvider:
    provider = OpenAICompatProvider(
        base_url="http://gmlx.local:8080/v1", model="secret-model-name",
        api_key="sk-secret-key", timeout=30, **kwargs,
    )
    provider._is_ollama = False  # skip the /api/version probe
    return provider


async def _post_openai(provider: OpenAICompatProvider, body: dict, call) -> dict:
    captured: dict = {}

    def capturing_post(url, **kwargs):
        captured.update(kwargs, url=url)
        return _mock_response(200, body)

    with patch.object(provider, "_get_session") as mock_session:
        mock_session.return_value.post = capturing_post
        await call(provider)
    return captured


_OK = {"choices": [{"message": {"content": "o"}}]}
_HEAD = [{"role": "system", "content": "PRIVATE PROMPT"}, {"role": "user", "content": "hi"}]
_TOOLS = [{"type": "function", "function": {"name": "get_entity", "parameters": {}}}]


async def test_warm_never_reaches_a_paid_server_by_default() -> None:
    """On "auto" a server off the home network is not read in ahead."""
    provider = OpenAICompatProvider(
        base_url="https://api.example.com/v1", model="m", api_key="sk-secret-key",
        timeout=30, cache_metrics=True,
    )
    provider._is_ollama = False
    post = MagicMock()
    with (
        patch.object(provider, "_get_session") as mock_session,
        patch(
            "custom_components.ai_plugin.providers.openai_compat._resolve",
            AsyncMock(return_value={"93.184.215.14"}),
        ),
    ):
        mock_session.return_value.post = post
        assert await provider.async_warm(_HEAD, _TOOLS) is None
    post.assert_not_called()


async def test_ollama_still_warms() -> None:
    provider = _make_ollama_provider("")
    mock_resp = _mock_response(200, {"message": {"content": "o"}})
    with patch.object(provider, "_get_session") as mock_session:
        mock_session.return_value.post = MagicMock(return_value=mock_resp)
        assert await provider.async_warm(_HEAD) is True


def test_from_options_reads_cache_metrics_strictly() -> None:
    assert OpenAICompatProvider.from_options({})._cache_metrics is False
    assert OpenAICompatProvider.from_options({"cache_metrics": True})._cache_metrics is True
    for odd in ("false", "true", 1, "yes", None):
        assert OpenAICompatProvider.from_options({"cache_metrics": odd})._cache_metrics is False


def test_cache_metrics_default_off_in_the_settings_form() -> None:
    from custom_components.ai_plugin.const import CONF_CACHE_METRICS, DEFAULT_CACHE_METRICS

    assert CONF_CACHE_METRICS == "cache_metrics"
    assert DEFAULT_CACHE_METRICS is False


def test_cache_metrics_advanced_option_persists_and_can_be_disabled() -> None:
    from custom_components.ai_plugin.option_values import merge_advanced_options

    saved = merge_advanced_options({"unrelated": "kept"}, {"cache_metrics": True})
    assert saved == {"unrelated": "kept", "cache_metrics": True}
    assert OpenAICompatProvider.from_options(saved)._cache_metrics is True
    saved = merge_advanced_options(saved, {"cache_metrics": False})
    assert saved == {"unrelated": "kept", "cache_metrics": False}
    assert OpenAICompatProvider.from_options(saved)._cache_metrics is False


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (
            {"usage": {"prompt_tokens": 11, "completion_tokens": 1,
                       "prompt_tokens_details": {"cached_tokens": 8}}},
            {"prompt_tokens": 11, "cached_tokens": 8, "completion_tokens": 1},
        ),
        # The shape GMLX reports.
        (
            {"usage": {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23,
                       "prompt_tokens_details": {"cached_tokens": 0}}},
            {"prompt_tokens": 20, "cached_tokens": 0, "completion_tokens": 3},
        ),
        ({"usage": {"prompt_tokens": 11}}, {"prompt_tokens": 11}),
        ({}, {}),
        (None, {}),
        ([], {}),
        ({"usage": None}, {}),
        ({"usage": "lots"}, {}),
        ({"usage": {"prompt_tokens": "11", "completion_tokens": 1.5}}, {}),
        ({"usage": {"prompt_tokens": True, "completion_tokens": None}}, {}),
        ({"usage": {"prompt_tokens": -1, "completion_tokens": 10**12}}, {}),
        ({"usage": {"prompt_tokens": 5, "prompt_tokens_details": None}},
         {"prompt_tokens": 5}),
        ({"usage": {"prompt_tokens": 5, "prompt_tokens_details": {"cached_tokens": "x"}}},
         {"prompt_tokens": 5}),
        # More cached than sent cannot be true: drop the cached count.
        ({"usage": {"prompt_tokens": 5, "prompt_tokens_details": {"cached_tokens": 9}}},
         {"prompt_tokens": 5}),
    ],
)
def test_usage_counts_keeps_only_plausible_numbers(data, expected) -> None:
    from custom_components.ai_plugin.providers.openai_compat import usage_counts

    assert usage_counts(data) == expected


async def test_cache_metrics_are_silent_by_default(caplog) -> None:
    provider = _openai_provider()
    body = {**_OK, "usage": {"prompt_tokens": 11, "completion_tokens": 1}}
    with caplog.at_level("DEBUG"):
        await _post_openai(provider, body, lambda p: p.async_chat(_HEAD))
    assert "cache metrics" not in caplog.text


async def test_cache_metrics_log_only_numbers(caplog) -> None:
    provider = _openai_provider(cache_metrics=True)
    body = {
        "choices": [{"message": {"content": "PRIVATE REPLY"}}],
        "id": "chatcmpl-conversation-id",
        "usage": {"prompt_tokens": 11, "completion_tokens": 1,
                  "prompt_tokens_details": {"cached_tokens": 8}},
    }
    with caplog.at_level("DEBUG"):
        await _post_openai(provider, body, lambda p: p.async_chat(_HEAD, _TOOLS))
        # The streaming entry point falls back to the same buffered request.
        await _post_openai(
            provider, body, lambda p: p.async_chat_stream(_HEAD, _TOOLS, on_delta=print)
        )
        await _post_openai(provider, body, lambda p: p.async_complete(_HEAD))
    lines = [r.getMessage() for r in caplog.records if "cache metrics" in r.getMessage()]
    assert lines == [
        "AI Plugin cache metrics: prompt_tokens=11 cached_tokens=8 completion_tokens=1"
    ] * 3
    for secret in ("PRIVATE", "sk-secret-key", "secret-model-name", "gmlx.local",
                   "chatcmpl", "get_entity"):
        assert secret not in caplog.text


@pytest.mark.parametrize(
    "usage",
    [None, "x", {}, {"prompt_tokens": "many"}, {"prompt_tokens": {"n": 1}}],
)
async def test_cache_metrics_report_na_and_never_fail_the_request(caplog, usage) -> None:
    provider = _openai_provider(cache_metrics=True)
    body = {**_OK} if usage is None else {**_OK, "usage": usage}
    with caplog.at_level("INFO"):
        result = None

        async def call(p):
            nonlocal result
            result = await p.async_chat(_HEAD)

        await _post_openai(provider, body, call)
    assert result is not None and result.content == "o"
    assert "prompt_tokens=n/a cached_tokens=n/a completion_tokens=n/a" in caplog.text


async def test_cache_metrics_log_nothing_when_the_request_fails(caplog) -> None:
    provider = _openai_provider(cache_metrics=True)
    with caplog.at_level("DEBUG"):
        with patch.object(provider, "_get_session") as mock_session:
            mock_session.return_value.post = MagicMock(return_value=_mock_response(500, {}))
            with pytest.raises(OrchestratorError):
                await provider.async_chat(_HEAD)
    assert "cache metrics" not in caplog.text
