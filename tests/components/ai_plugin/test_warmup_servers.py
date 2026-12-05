"""Which servers get the voice prompt read in ahead, and how the server type
is found out.

Ideas from Isaac Finnegan's fork: warming OpenAI-compatible servers, and a
server-type probe that does not give up for good when nothing answered.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from custom_components.ai_plugin.exceptions import (
    BackendUnreachable,
    OrchestratorError,
    WarmUpRefused,
)
from custom_components.ai_plugin.orchestrator import warmup
from custom_components.ai_plugin.providers import openai_compat
from custom_components.ai_plugin.providers.openai_compat import (
    OpenAICompatProvider,
    _address_is_local,
)

from .test_prompt_warmup import _ticks, _tool, orch  # noqa: F401  (fixture)

HEAD = [{"role": "system", "content": "head"}, {"role": "user", "content": "."}]
TOOLS = [{"type": "function", "function": {"name": "get_entity", "parameters": {}}}]
RESOLVE = "custom_components.ai_plugin.providers.openai_compat._resolve"


def _provider(url: str = "http://192.168.1.20:8080/v1", **kwargs) -> OpenAICompatProvider:
    return OpenAICompatProvider(base_url=url, model="m", api_key=None, timeout=30, **kwargs)


def _resp(status: int, body=None) -> MagicMock:
    resp = MagicMock()
    resp.status = status
    resp.json = AsyncMock(return_value=body if body is not None else {})
    resp.read = AsyncMock(return_value=b"{}")
    resp.__aenter__ = AsyncMock(return_value=resp)
    resp.__aexit__ = AsyncMock(return_value=False)
    return resp


def _session(get=None, post=None) -> MagicMock:
    session = MagicMock()
    if get is not None:
        session.get = MagicMock(side_effect=get) if isinstance(get, Exception) else MagicMock(return_value=get)
    if post is not None:
        session.post = MagicMock(side_effect=post) if isinstance(post, Exception) else MagicMock(return_value=post)
    return session


# --- The server-type probe ---------------------------------------------------


@pytest.mark.parametrize("failure", [
    aiohttp.ClientConnectionError("refused"), TimeoutError(),
])
async def test_a_server_that_did_not_answer_is_asked_again(failure) -> None:
    """Asleep or still starting: not "not Ollama" for good."""
    p = _provider("http://192.168.1.20:11434/v1")
    with patch.object(p, "_get_session", return_value=_session(get=failure)):
        assert await p._probe_ollama() is None
        assert await p._detect_ollama() is False  # this call: the OpenAI path
    assert p._is_ollama is None
    p._probe_retry_at = 0.0  # the wait is over
    with patch.object(p, "_get_session", return_value=_session(get=_resp(200, {"version": "0.40.14"}))):
        assert await p._detect_ollama() is True
    assert p._is_ollama is True


async def test_no_second_probe_before_the_wait_is_over() -> None:
    p = _provider()
    session = _session(get=aiohttp.ClientConnectionError("refused"))
    with patch.object(p, "_get_session", return_value=session):
        await p._probe_ollama()
        await p._probe_ollama()
    assert session.get.call_count == 1


@pytest.mark.parametrize(("status", "known"), [
    (503, None), (502, None), (429, None), (408, None), (404, False), (401, False),
])
async def test_only_an_answer_that_says_what_it_is_counts(status, known) -> None:
    p = _provider()
    with patch.object(p, "_get_session", return_value=_session(get=_resp(status))):
        assert await p._probe_ollama() is known


async def test_a_200_that_is_not_ollama_counts() -> None:
    p = _provider()
    resp = _resp(200)
    resp.json = AsyncMock(side_effect=ValueError("not JSON"))
    with patch.object(p, "_get_session", return_value=_session(get=resp)):
        assert await p._probe_ollama() is False


async def test_a_warm_up_before_the_type_is_known_is_tried_again_later() -> None:
    p = _provider()
    p._probe_retry_at = float("inf")
    with pytest.raises(BackendUnreachable):
        await p.async_warm(HEAD, TOOLS)


# --- Which servers are on the home network ----------------------------------


@pytest.mark.parametrize(("address", "local"), [
    ("127.0.0.1", True), ("192.168.0.50", True), ("10.0.0.5", True), ("172.16.3.4", True),
    ("100.105.41.83", True),  # Tailscale
    ("169.254.1.1", True), ("::1", True), ("fd12:3456::1", True), ("fe80::1%eth0", True),
    ("::ffff:192.168.1.2", True),
    ("93.184.215.14", False), ("2a00:1450:4001:82b::200e", False), ("100.128.0.1", False),
])
def test_local_addresses(address, local) -> None:
    assert _address_is_local(address) is local


@pytest.mark.parametrize("url", [
    "http://localhost:1234/v1", "http://ollama:11434/v1", "http://gmlx.local:8080/v1",
    "http://host.docker.internal:8000/v1", "http://llm.home.arpa/v1", "http://[::1]:8080/v1",
])
async def test_home_network_names_need_no_lookup(url) -> None:
    p = _provider(url)
    with patch(RESOLVE, AsyncMock(side_effect=AssertionError("no lookup"))):
        assert await p._server_is_local() is True


@pytest.mark.parametrize(("addresses", "local"), [
    ({"192.168.1.10"}, True),
    ({"100.101.2.3"}, True),  # a Tailscale name
    ({"93.184.215.14"}, False),
    ({"192.168.1.10", "93.184.215.14"}, False),
])
async def test_a_name_is_local_when_all_its_addresses_are(addresses, local) -> None:
    p = _provider("https://llm.example.org/v1")
    with patch(RESOLVE, AsyncMock(return_value=addresses)):
        assert await p._server_is_local() is local


async def test_a_name_that_cannot_be_looked_up_is_asked_again() -> None:
    p = _provider("https://llm.example.org/v1")
    with patch(RESOLVE, AsyncMock(side_effect=OSError("no DNS"))):
        assert await p._server_is_local() is False
    with patch(RESOLVE, AsyncMock(return_value={"192.168.1.10"})):
        assert await p._server_is_local() is True


# --- What gets warmed --------------------------------------------------------


async def test_a_local_openai_server_is_warmed_with_the_turns_own_request() -> None:
    p = _provider("http://192.168.1.20:8080/v1", temperature=0.7, max_tokens=512)
    p._is_ollama = False
    session = _session(post=_resp(200))
    with patch.object(p, "_get_session", return_value=session):
        assert await p.async_warm(HEAD, TOOLS) is True
    url, kwargs = session.post.call_args.args[0], session.post.call_args.kwargs
    assert url == "http://192.168.1.20:8080/v1/chat/completions"
    assert kwargs["json"] == {**p._openai_payload(HEAD, TOOLS, None), "max_tokens": 1}
    assert kwargs["json"]["tools"] == TOOLS and kwargs["json"]["temperature"] == 0.7


async def test_ollama_is_warmed_wherever_it_runs() -> None:
    p = _provider("https://gpu.example.org/v1")
    p._is_ollama = True
    with (
        patch.object(p, "_chat_ollama", AsyncMock()) as chat,
        patch(RESOLVE, AsyncMock(side_effect=AssertionError("no lookup for Ollama"))),
    ):
        assert await p.async_warm(HEAD, TOOLS) is True
    chat.assert_awaited_once_with(HEAD, TOOLS, num_predict=1)


async def test_ollamas_cloud_is_not_warmed_by_default() -> None:
    p = _provider("https://ollama.com/v1")
    p._is_ollama = True
    with patch.object(p, "_chat_ollama", AsyncMock()) as chat:
        assert await p.async_warm(HEAD, TOOLS) is None
    chat.assert_not_awaited()


async def test_always_warms_a_paid_server_too() -> None:
    p = _provider("https://api.example.com/v1", prompt_warmup="always")
    p._is_ollama = False
    session = _session(post=_resp(200))
    with patch.object(p, "_get_session", return_value=session):
        assert await p.async_warm(HEAD, TOOLS) is True
    session.post.assert_called_once()


async def test_never_warms_ollama_either() -> None:
    p = _provider("http://localhost:11434/v1", prompt_warmup="never")
    with patch.object(p, "_get_session", side_effect=AssertionError("no request")):
        assert await p.async_warm(HEAD, TOOLS) is None


@pytest.mark.parametrize("status", [400, 401, 403, 404, 405, 422])
async def test_a_refusal_for_good(status) -> None:
    p = _provider()
    p._is_ollama = False
    with (
        patch.object(p, "_get_session", return_value=_session(post=_resp(status))),
        pytest.raises(WarmUpRefused) as err,
    ):
        await p.async_warm(HEAD, TOOLS)
    assert err.value.status == status


@pytest.mark.parametrize(("outcome", "raised"), [
    (_resp(500), OrchestratorError),
    (_resp(503), OrchestratorError),
    (TimeoutError(), BackendUnreachable),
    (aiohttp.ClientConnectionError("refused"), BackendUnreachable),
])
async def test_a_failure_for_now(outcome, raised) -> None:
    p = _provider()
    p._is_ollama = False
    with (
        patch.object(p, "_get_session", return_value=_session(post=outcome)),
        pytest.raises(raised) as err,
    ):
        await p.async_warm(HEAD, TOOLS)
    assert not isinstance(err.value, WarmUpRefused)


@pytest.mark.parametrize(("value", "mode"), [
    (None, "auto"), ("auto", "auto"), ("always", "always"), ("never", "never"), ("sometimes", "auto"),
])
def test_the_setting(value, mode) -> None:
    options = {} if value is None else {"prompt_warmup": value}
    assert OpenAICompatProvider.from_options(options)._warmup == mode


# --- The loop ---------------------------------------------------------------


def test_backoff_doubles_up_to_15_minutes() -> None:
    assert [warmup.backoff_delay(n) for n in (1, 2, 3, 4, 5, 6, 50)] == [
        60, 120, 240, 480, 900, 900, 900,
    ]


async def test_a_failed_read_in_waits_and_the_loop_goes_on(orch) -> None:  # noqa: F811
    orch._provider.async_warm = AsyncMock(side_effect=BackendUnreachable("down"))
    orch.async_start_warmup()
    await _ticks(10)
    assert orch._provider.async_warm.await_count == 1  # then 60 s of waiting
    assert not all(t.done() for t in orch._bg_tasks)  # not given up


async def test_a_refusal_stops_the_loop(orch) -> None:  # noqa: F811
    orch._provider.async_warm = AsyncMock(side_effect=WarmUpRefused(400))
    orch.async_start_warmup()
    await _ticks()
    assert orch._provider.async_warm.await_count == 1
    assert all(t.done() for t in orch._bg_tasks)


async def test_a_voice_turn_with_the_same_head_lets_the_read_in_finish(orch) -> None:  # noqa: F811
    release = asyncio.Event()

    async def _slow(messages, tools):
        await release.wait()
        return True

    orch._provider.async_warm = AsyncMock(side_effect=_slow)
    orch.async_start_warmup()
    await _ticks()
    call = orch._warm_call
    assert call is not None and not call.done()
    orch._note_prompt_head("You are a voice assistant.", list(orch._tools), True)
    await asyncio.sleep(0)
    assert not call.cancelled()
    release.set()
    await _ticks(2)
    assert call.done() and not call.cancelled()


async def test_a_turn_with_another_prompt_stops_the_read_in(orch) -> None:  # noqa: F811
    async def _forever(messages, tools):
        await asyncio.Event().wait()

    orch._provider.async_warm = AsyncMock(side_effect=_forever)
    orch.async_start_warmup()
    await _ticks()
    call = orch._warm_call
    assert call is not None
    orch._note_prompt_head("You are a chat assistant.", [], False)
    await asyncio.sleep(0)
    assert call.cancelled()
    await _ticks(2)
    assert not all(t.done() for t in orch._bg_tasks)  # the loop goes on


async def test_closing_cancels_a_read_in_in_flight(orch) -> None:  # noqa: F811
    async def _forever(messages, tools):
        await asyncio.Event().wait()

    orch._provider.async_warm = AsyncMock(side_effect=_forever)
    orch.async_start_warmup()
    await _ticks()
    call = orch._warm_call
    for task in list(orch._bg_tasks):
        task.cancel()
    await _ticks(2)
    assert call.cancelled()
    assert orch._warm_call is None


def test_the_option_is_offered() -> None:
    from custom_components.ai_plugin import const

    assert const.DEFAULT_PROMPT_WARMUP == openai_compat.WARMUP_AUTO
