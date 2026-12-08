"""Tests for the opt-in transient LLM wait filler."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.ai_plugin.const import CONF_LLM_WAIT_FILLER, CONF_LLM_WAIT_FILLER_TEXT
from custom_components.ai_plugin.orchestrator import core
from custom_components.ai_plugin.exceptions import OrchestratorError

from .test_conversation import _make_mock_entry


class _VoiceOrchestrator:
    """Minimal orchestrator that reaches the LLM-start hook once."""

    def __init__(self, *, raises: bool = False) -> None:
        self.is_voice_device = MagicMock(return_value=True)
        self._raises = raises
        self.async_process = AsyncMock(side_effect=self._process)

    async def _process(self, **kwargs):
        callback = kwargs.get("on_llm_start")
        if callback is not None:
            callback()
        if self._raises:
            raise OrchestratorError("provider unavailable")
        return "The answer."


def _entity(hass, *, enabled: bool, orchestrator, text=None):
    from custom_components.ai_plugin.conversation import AIPluginConversationEntity

    entity = AIPluginConversationEntity.__new__(AIPluginConversationEntity)
    entity.hass = hass
    options = {CONF_LLM_WAIT_FILLER: enabled}
    if text is not None:
        options[CONF_LLM_WAIT_FILLER_TEXT] = text
    entity._entry = _make_mock_entry(options)
    entity._attr_unique_id = "test"
    entity._orchestrator = orchestrator
    entity._cancel_follow_up = MagicMock()
    entity._satellite_history_id = lambda device_id, conversation_id, language: conversation_id
    entity._continued_conversation_id = lambda device_id, conversation_id: conversation_id
    entity._count_chain_turn = MagicMock(return_value=0)
    entity._recent_replies = {}
    entity._remember_reply = MagicMock(wraps=entity._remember_reply)
    entity._reset_chain_turns = MagicMock()
    entity._follow_up_conv_store = lambda: {}
    entity._enrollment_active = MagicMock(return_value=False)
    return entity


def _input():
    from homeassistant.components.conversation import ConversationInput
    from homeassistant.core import Context

    return ConversationInput(
        text="Tell me something",
        context=Context(),
        conversation_id="filler-conversation",
        device_id="satellite-device",
        language="en",
        agent_id=None,
    )


async def test_filler_is_one_transient_event_not_history_or_model_input(hass) -> None:
    from homeassistant.components.conversation import ChatLog

    orch = _VoiceOrchestrator()
    entity = _entity(hass, enabled=True, orchestrator=orch)
    chat_log = ChatLog("filler-conversation")
    events = []
    chat_log.delta_listener = lambda log, delta: events.append((log, delta))

    result = await entity._async_handle_message(_input(), chat_log)

    assert result.response.speech["plain"]["speech"] == "The answer."
    # HA starts a single streaming-TTS input after the filler. A buffered
    # OpenAI-compatible backend never invokes on_delta, so the final must be
    # explicitly sent to that already-open stream exactly once.
    assert [event[1] for event in events] == [
        {
            "role": "assistant",
            "content": "Okay, one moment. ".ljust(61) + "\n\n",
        },
    ]
    filler = events[0][1]
    assert filler["role"] == "assistant"
    assert filler["content"].startswith("Okay, one moment.")
    assert len(filler["content"][:-2]) == 61
    assert filler["content"].endswith("\n\n")
    assert chat_log.content == [{"role": "assistant", "content": "The answer."}]
    assert chat_log.deltas == ["The answer."]
    # Although transient to ChatLog/model history, the audible filler is an
    # echo candidate so a satellite cannot execute its own preamble.
    entity._remember_reply.assert_any_call("satellite-device", filler["content"])
    assert entity._recent_replies_for("satellite-device") == [
        filler["content"], "The answer."
    ]
    # The deployed filler is shorter than the self-echo matcher's minimum;
    # recording it does not mean a re-heard filler will be filtered.
    from custom_components.ai_plugin.conversation import _is_self_echo
    assert not _is_self_echo(filler["content"], entity._recent_replies_for("satellite-device"))
    kwargs = orch.async_process.await_args.kwargs
    assert kwargs["on_delta"] is not None
    assert kwargs["on_llm_start"] is not None


async def test_pipeline_listener_gets_filler_then_final_stream_ends(hass) -> None:
    """Mirror HA's pipeline wiring: listener is distinct from ChatLog history.

    The listener receives the transient preamble first. The normal delta stream
    contains only the final reply and must receive its terminating sentinel so
    the pipeline does not wait indefinitely for more audio.
    """
    from homeassistant.components.conversation import ChatLog

    class PipelineChatLog(ChatLog):
        def __init__(self):
            super().__init__("filler-conversation")
            self.pipeline_events: list[dict] = []
            self.stream_finished = False
            self.delta_listener = lambda _log, delta: self.pipeline_events.append(delta)

        async def async_add_delta_content_stream(self, agent_id, stream):
            text = ""
            async for delta in stream:
                # HA's stream path invokes the same pipeline listener for
                # ordinary final-reply deltas. The direct filler event must
                # therefore precede the final reply event.
                self.delta_listener(self, delta)
                text += delta.get("content", "")
            self.stream_finished = True
            self.content.append({"role": "assistant", "content": text})
            if False:
                yield None

    async def process(**kwargs):
        kwargs["on_llm_start"]()
        kwargs["on_delta"]("The final answer.")
        return "The final answer."

    orch = _VoiceOrchestrator()
    orch.async_process = AsyncMock(side_effect=process)
    entity = _entity(hass, enabled=True, orchestrator=orch)
    chat_log = PipelineChatLog()

    result = await entity._async_handle_message(_input(), chat_log)

    assert result.response.speech["plain"]["speech"] == "The final answer."
    assert [
        event["content"] for event in chat_log.pipeline_events if "content" in event
    ] == [
        "Okay, one moment. ".ljust(61) + "\n\n",
        "The final answer.",
    ]
    assert chat_log.stream_finished is True
    assert chat_log.content == [{"role": "assistant", "content": "The final answer."}]
    assert entity._recent_replies_for("satellite-device") == [
        "Okay, one moment. ".ljust(61) + "\n\n", "The final answer."
    ]


async def test_filler_is_disabled_by_default(hass) -> None:
    from homeassistant.components.conversation import ChatLog

    orch = _VoiceOrchestrator()
    entity = _entity(hass, enabled=False, orchestrator=orch)
    chat_log = ChatLog("filler-conversation")
    events = []
    chat_log.delta_listener = lambda log, delta: events.append(delta)

    await entity._async_handle_message(_input(), chat_log)

    assert events == []
    assert orch.async_process.await_args.kwargs["on_llm_start"] is None


async def test_local_shortcut_does_not_emit_filler(hass) -> None:
    from homeassistant.components.conversation import ChatLog

    orch = _VoiceOrchestrator()
    entity = _entity(hass, enabled=True, orchestrator=orch)
    chat_log = ChatLog("filler-conversation")
    events = []
    chat_log.delta_listener = lambda log, delta: events.append(delta)

    # The hook is only called at the LLM boundary; a local shortcut returns
    # before it, exactly as the real orchestrator's pre-LLM shortcuts do.
    async def local_shortcut(**kwargs):
        assert kwargs["on_llm_start"] is not None
        return "Shortcut answer."

    orch.async_process = AsyncMock(side_effect=local_shortcut)
    result = await entity._async_handle_message(_input(), chat_log)

    assert result.response.speech["plain"]["speech"] == "Shortcut answer."
    assert events == []
    assert chat_log.content == []


async def test_buffered_provider_error_reaches_the_same_tts_stream(hass) -> None:
    """A filler-started HA stream must receive the surfaced provider error too."""
    from homeassistant.components.conversation import ChatLog

    orch = _VoiceOrchestrator(raises=True)
    entity = _entity(hass, enabled=True, orchestrator=orch)

    class PipelineChatLog(ChatLog):
        def __init__(self):
            super().__init__("filler-conversation")
            self.pipeline_events: list[dict] = []
            self.delta_listener = lambda _log, delta: self.pipeline_events.append(delta)

        async def async_add_delta_content_stream(self, agent_id, stream):
            text = ""
            async for delta in stream:
                self.delta_listener(self, delta)
                text += delta.get("content", "")
            self.content.append({"role": "assistant", "content": text})
            if False:
                yield None

    chat_log = PipelineChatLog()
    result = await entity._async_handle_message(_input(), chat_log)

    error = result.response.speech["plain"]["speech"]
    assert "provider unavailable" in error
    assert [event.get("content") for event in chat_log.pipeline_events if "content" in event] == [
        "Okay, one moment. ".ljust(61) + "\n\n",
        error,
    ]
    assert chat_log.content == [{"role": "assistant", "content": error}]


def _pipeline_chat_log():
    from homeassistant.components.conversation import ChatLog

    class PipelineChatLog(ChatLog):
        def __init__(self):
            super().__init__("filler-conversation")
            self.pipeline_events: list[dict] = []
            self.delta_listener = lambda _log, delta: self.pipeline_events.append(delta)

        async def async_add_delta_content_stream(self, agent_id, stream):
            text = ""
            async for delta in stream:
                self.delta_listener(self, delta)
                text += delta.get("content", "")
            self.content.append({"role": "assistant", "content": text})
            if False:
                yield None

    return PipelineChatLog()


def _unreachable_orchestrator():
    from custom_components.ai_plugin.exceptions import BackendUnreachable

    async def process(**kwargs):
        kwargs["on_llm_start"]()
        exc = BackendUnreachable("Cannot connect to the model server")
        exc.nothing_done = True
        raise exc

    orch = _VoiceOrchestrator()
    orch.async_process = AsyncMock(side_effect=process)
    return orch


def _spoken(chat_log):
    return [e["content"] for e in chat_log.pipeline_events if "content" in e]


async def test_offline_fallback_after_filler_speaks_assist_answer_on_the_stream(hass) -> None:
    """The filler opened HA's TTS stream, so Assist's answer must be put on it."""
    from custom_components.ai_plugin import const as c

    orch = _unreachable_orchestrator()
    entity = _entity(hass, enabled=True, orchestrator=orch)
    entity._entry.options[c.CONF_OFFLINE_FALLBACK] = True
    entity._backend_down_until = 0.0
    entity._activity = MagicMock(return_value=None)
    response = MagicMock()
    response.speech = {"plain": {"speech": "Turned on the light."}}
    converse = AsyncMock(
        return_value=MagicMock(response=response, continue_conversation=False)
    )
    chat_log = _pipeline_chat_log()

    with patch(
        "custom_components.ai_plugin.conversation.conversation.async_converse",
        converse,
        create=True,
    ):
        result = await entity._async_handle_message(_input(), chat_log)

    # Assist ran exactly once (not again after the stream was completed).
    assert converse.await_count == 1
    assert result.response is response
    assert result.continue_conversation is False
    assert _spoken(chat_log) == [
        "Okay, one moment. ".ljust(61) + "\n\n",
        "Turned on the light.",
    ]
    assert chat_log.content == [
        {"role": "assistant", "content": "Turned on the light."}
    ]
    assert entity._backend_down_until > 0.0
    # Only what was actually heard is an echo candidate: the filler, then
    # Assist's answer last. The unspoken backend error must not be recorded.
    heard = entity._recent_replies_for("satellite-device")
    assert heard == ["Okay, one moment. ".ljust(61) + "\n\n", "Turned on the light."]
    assert not any("Cannot connect" in reply or "Sorry" in reply for reply in heard)


async def test_offline_fallback_failure_after_filler_streams_the_error(hass) -> None:
    """A failing Assist must not leave the filler-started stream without a reply."""
    from custom_components.ai_plugin import const as c

    orch = _unreachable_orchestrator()
    entity = _entity(hass, enabled=True, orchestrator=orch)
    entity._entry.options[c.CONF_OFFLINE_FALLBACK] = True
    entity._backend_down_until = 0.0
    entity._activity = MagicMock(return_value=None)
    converse = AsyncMock(side_effect=RuntimeError("no agent"))
    chat_log = _pipeline_chat_log()

    with patch(
        "custom_components.ai_plugin.conversation.conversation.async_converse",
        converse,
        create=True,
    ):
        result = await entity._async_handle_message(_input(), chat_log)

    assert converse.await_count == 1
    error = result.response.speech["plain"]["speech"]
    assert "Cannot connect to the model server" in error
    assert _spoken(chat_log) == [
        "Okay, one moment. ".ljust(61) + "\n\n",
        error,
    ]
    assert chat_log.content == [{"role": "assistant", "content": error}]
    # Assist failed, so the error is what was spoken and is the latest echo
    # candidate (recorded once, after the filler).
    assert entity._recent_replies_for("satellite-device") == [
        "Okay, one moment. ".ljust(61) + "\n\n", error
    ]


def _assist_response(response_type, speech=""):
    from homeassistant.helpers import intent

    response = intent.IntentResponse(language="en")
    response.response_type = response_type
    response.failed_results = []
    response.error_code = None
    if speech is not None:
        response.async_set_speech(speech)
    return response


async def _offline_turn_with_assist_response(hass, response):
    from custom_components.ai_plugin import const as c

    entity = _entity(hass, enabled=True, orchestrator=_unreachable_orchestrator())
    entity._entry.options[c.CONF_OFFLINE_FALLBACK] = True
    entity._backend_down_until = 0.0
    entity._activity = MagicMock(return_value=None)
    converse = AsyncMock(
        return_value=MagicMock(response=response, continue_conversation=False)
    )
    chat_log = _pipeline_chat_log()
    with patch(
        "custom_components.ai_plugin.conversation.conversation.async_converse",
        converse,
        create=True,
    ):
        result = await entity._async_handle_message(_input(), chat_log)
    assert converse.await_count == 1
    return entity, chat_log, result


async def test_assist_action_done_with_empty_speech_gets_neutral_confirmation(hass) -> None:
    """A handled action must not be announced as the backend failure."""
    response = _assist_response("action_done", speech="")
    entity, chat_log, result = await _offline_turn_with_assist_response(hass, response)

    assert result.response is response
    assert response.speech["plain"]["speech"] == "Done."
    assert _spoken(chat_log) == ["Okay, one moment. ".ljust(61) + "\n\n", "Done."]
    assert chat_log.content == [{"role": "assistant", "content": "Done."}]
    heard = entity._recent_replies_for("satellite-device")
    assert heard == ["Okay, one moment. ".ljust(61) + "\n\n", "Done."]
    assert not any("Cannot connect" in reply for reply in heard)


async def test_assist_action_done_confirmation_follows_the_language(hass) -> None:
    from custom_components.ai_plugin.i18n import L

    response = _assist_response("action_done", speech="")
    entity = _entity(hass, enabled=True, orchestrator=_unreachable_orchestrator())
    from custom_components.ai_plugin import const as c

    entity._entry.options[c.CONF_OFFLINE_FALLBACK] = True
    entity._backend_down_until = 0.0
    entity._activity = MagicMock(return_value=None)
    converse = AsyncMock(
        return_value=MagicMock(response=response, continue_conversation=False)
    )
    user_input = _input()
    user_input.language = "de"
    chat_log = _pipeline_chat_log()
    with patch(
        "custom_components.ai_plugin.conversation.conversation.async_converse",
        converse,
        create=True,
    ):
        await entity._async_handle_message(user_input, chat_log)

    expected = L.template("action_done", "de")
    assert _spoken(chat_log)[-1] == expected


@pytest.mark.parametrize(
    "response_type", ["error", "query_answer", "partial_action_done", None]
)
async def test_assist_empty_speech_without_action_done_keeps_the_error(
    hass, response_type
) -> None:
    """Only an explicit action_done is confirmed; anything else stays an error."""
    response = _assist_response(response_type, speech="")
    entity, chat_log, result = await _offline_turn_with_assist_response(hass, response)

    error = _spoken(chat_log)[-1]
    assert "Cannot connect to the model server" in error
    assert error != "Done."
    assert result.response.speech["plain"]["speech"] == error
    assert chat_log.content == [{"role": "assistant", "content": error}]
    assert entity._recent_replies_for("satellite-device")[-1] == error


@pytest.mark.parametrize("status", ["mixed", "failed", "missing", "unknown", "error_code"])
async def test_assist_action_done_with_failed_or_unknown_status_does_not_confirm(
    hass, status
) -> None:
    response = _assist_response("action_done", speech="")
    response.success_results = [object()] if status == "mixed" else []
    if status in ("mixed", "failed"):
        response.failed_results = [object()]
    if status == "missing":
        del response.failed_results
    if status == "unknown":
        response.failed_results = None
    if status == "error_code":
        response.error_code = "unknown"

    entity, chat_log, result = await _offline_turn_with_assist_response(hass, response)
    spoken = _spoken(chat_log)[-1]
    assert "Cannot connect to the model server" in spoken
    assert result.response.speech["plain"]["speech"] == spoken
    assert chat_log.content == [{"role": "assistant", "content": spoken}]
    assert entity._recent_replies_for("satellite-device")[-1] == spoken


async def test_assist_explicit_speech_is_never_replaced_by_the_confirmation(hass) -> None:
    response = _assist_response("action_done", speech="Turned on the light.")
    _entity_, chat_log, _result = await _offline_turn_with_assist_response(hass, response)

    assert _spoken(chat_log)[-1] == "Turned on the light."
    assert "Done." not in _spoken(chat_log)


async def test_offline_fallback_without_filler_is_unchanged(hass) -> None:
    """With the filler off, Assist's response is returned as before, no stream."""
    from custom_components.ai_plugin import const as c

    orch = _VoiceOrchestrator()
    entity = _entity(hass, enabled=False, orchestrator=orch)
    entity._entry.options[c.CONF_OFFLINE_FALLBACK] = True
    entity._backend_down_until = 0.0
    entity._activity = MagicMock(return_value=None)
    response = MagicMock()
    response.speech = {"plain": {"speech": "Done."}}
    converse = AsyncMock(
        return_value=MagicMock(response=response, continue_conversation=False)
    )
    chat_log = _pipeline_chat_log()

    # on_llm_start is not passed when the filler is off.
    async def process(**kwargs):
        from custom_components.ai_plugin.exceptions import BackendUnreachable

        assert kwargs["on_llm_start"] is None
        exc = BackendUnreachable("down")
        exc.nothing_done = True
        raise exc

    orch.async_process = AsyncMock(side_effect=process)
    with patch(
        "custom_components.ai_plugin.conversation.conversation.async_converse",
        converse,
        create=True,
    ):
        result = await entity._async_handle_message(_input(), chat_log)

    assert converse.await_count == 1
    assert result.response is response
    assert chat_log.pipeline_events == []
    assert chat_log.content == []


async def test_streaming_provider_final_is_not_duplicated_after_filler(hass) -> None:
    """A real provider delta already carries the final; do not append it again."""
    from homeassistant.components.conversation import ChatLog

    async def process(**kwargs):
        kwargs["on_llm_start"]()
        kwargs["on_delta"]("The streamed answer.")
        return "The streamed answer."

    orch = _VoiceOrchestrator()
    orch.async_process = AsyncMock(side_effect=process)
    entity = _entity(hass, enabled=True, orchestrator=orch)
    chat_log = ChatLog("filler-conversation")
    events = []
    chat_log.delta_listener = lambda _log, delta: events.append(delta)

    result = await entity._async_handle_message(_input(), chat_log)

    assert result.response.speech["plain"]["speech"] == "The streamed answer."
    assert chat_log.deltas == ["The streamed answer."]
    assert chat_log.content == [{"role": "assistant", "content": "The streamed answer."}]
    assert [event["content"] for event in events] == [
        "Okay, one moment. ".ljust(61) + "\n\n",
    ]


async def test_filler_listener_failures_do_not_hide_llm_errors(hass) -> None:
    from homeassistant.components.conversation import ChatLog

    orch = _VoiceOrchestrator(raises=True)
    entity = _entity(hass, enabled=True, orchestrator=orch)
    chat_log = ChatLog("filler-conversation")

    def broken_listener(log, delta):
        raise RuntimeError("stream unavailable")

    chat_log.delta_listener = broken_listener
    result = await entity._async_handle_message(_input(), chat_log)

    speech = result.response.speech["plain"]["speech"]
    assert "provider unavailable" in speech
    # The final error is still persisted through the ordinary delta stream;
    # the failed direct filler listener never pollutes it.
    assert chat_log.content == [{"role": "assistant", "content": speech}]
    assert chat_log.deltas == [speech]


async def test_non_voice_request_never_receives_filler(hass) -> None:
    from homeassistant.components.conversation import ChatLog

    orch = _VoiceOrchestrator()
    orch.is_voice_device.return_value = False
    entity = _entity(hass, enabled=True, orchestrator=orch)
    chat_log = ChatLog("filler-conversation")
    events = []
    chat_log.delta_listener = lambda log, delta: events.append(delta)

    await entity._async_handle_message(_input(), chat_log)

    assert events == []
    assert orch.async_process.await_args.kwargs["on_llm_start"] is None


async def test_orchestrator_calls_hook_only_after_local_shortcuts_miss() -> None:
    from .test_conversation import _baseline_orch

    orch = _baseline_orch()
    orch._hass = MagicMock()
    orch._provider = MagicMock()
    orch._provider.async_complete = AsyncMock(return_value="LLM answer.")
    started = MagicMock()

    with patch.object(core, "try_shortcut", return_value="Local answer."):
        reply = await orch.async_process("local question", "local", "en", on_llm_start=started)

    assert reply == "Local answer."
    started.assert_not_called()
    orch._provider.async_complete.assert_not_awaited()


async def test_orchestrator_hook_failure_does_not_block_llm() -> None:
    from .test_conversation import _baseline_orch

    orch = _baseline_orch()
    orch._provider = MagicMock()
    orch._provider.async_complete = AsyncMock(return_value="LLM answer.")

    def broken_hook():
        raise RuntimeError("progress failed")

    reply = await orch.async_process("ordinary question", "llm", "en", on_llm_start=broken_hook)

    assert reply == "LLM answer."
    orch._provider.async_complete.assert_awaited_once()


@pytest.mark.parametrize("name", ["strings.json", "translations/en.json"])
@pytest.mark.parametrize("flow", ["config", "options"])
def test_wait_filler_option_has_a_label_and_a_description(name, flow) -> None:
    import json
    from pathlib import Path

    import custom_components.ai_plugin as integration

    strings = json.loads(
        (Path(integration.__file__).parent / name).read_text(encoding="utf-8")
    )
    step = strings[flow]["step"]["advanced"]
    assert step["data"][CONF_LLM_WAIT_FILLER]
    assert "experimental" in step["data"][CONF_LLM_WAIT_FILLER].lower()
    assert "transient" in step["data_description"][CONF_LLM_WAIT_FILLER]


def test_en_translation_matches_strings_for_the_wait_filler() -> None:
    """translations/en.json is generated from strings.json; they must agree."""
    import json
    from pathlib import Path

    import custom_components.ai_plugin as integration

    root = Path(integration.__file__).parent
    strings = json.loads((root / "strings.json").read_text(encoding="utf-8"))
    en = json.loads((root / "translations/en.json").read_text(encoding="utf-8"))
    for flow in ("config", "options"):
        for section in ("data", "data_description"):
            key = CONF_LLM_WAIT_FILLER
            assert (
                en[flow]["step"]["advanced"][section][key]
                == strings[flow]["step"]["advanced"][section][key]
            )
    assert en == strings


async def test_the_configured_wording_is_spoken(hass) -> None:
    from homeassistant.components.conversation import ChatLog

    entity = _entity(hass, enabled=True, orchestrator=_VoiceOrchestrator(), text="One moment sir.")
    chat_log = ChatLog("filler-conversation")
    events = []
    chat_log.delta_listener = lambda log, delta: events.append(delta)

    await entity._async_handle_message(_input(), chat_log)

    assert events[0]["content"] == "One moment sir. ".ljust(61) + "\n\n"


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        (None, "Okay, one moment."),
        ("", "Okay, one moment."),
        ("   ", "Okay, one moment."),
        (42, "Okay, one moment."),
        ("  Hang on,\n  a second.  ", "Hang on, a second."),
    ],
)
def test_the_wording_is_cleaned_and_padded(configured, expected) -> None:
    from custom_components.ai_plugin.conversation import _wait_filler

    filler = _wait_filler(configured)
    assert filler.rstrip() == expected
    assert filler.endswith("\n\n")
    assert len(filler) >= 63


def test_a_long_wording_is_kept_whole() -> None:
    from custom_components.ai_plugin.conversation import _wait_filler

    text = "Please give me a moment while I look that up in the house and on the web."
    assert _wait_filler(text) == text + " \n\n"


async def test_a_possible_false_wake_gets_no_filler_and_stays_silent(hass) -> None:
    """A short turn that may be talk in the room is held back until the model
    has shown it is a request. Saying "one moment" first would make a false
    wake audible, and would remember a reply that was never meant to be said."""
    from homeassistant.components.conversation import ChatLog

    from custom_components.ai_plugin import conversation as conv
    from custom_components.ai_plugin.exceptions import TurnOverheard

    async def process(**kwargs):
        # The orchestrator takes the turn back after its first model call.
        assert kwargs["on_llm_start"] is None
        raise TurnOverheard

    orch = _VoiceOrchestrator()
    orch.async_process = AsyncMock(side_effect=process)
    entity = _entity(hass, enabled=True, orchestrator=orch)
    entity._turn_was_just_now = MagicMock(return_value=False)
    chat_log = ChatLog("filler-conversation")
    events = []
    chat_log.delta_listener = lambda _log, delta: events.append(delta)

    with (
        patch.object(conv, "short_talk_candidate", return_value=True),
        patch.object(conv, "names_something_here", return_value=False),
    ):
        result = await entity._async_handle_message(_input(), chat_log)

    kwargs = orch.async_process.await_args.kwargs
    assert kwargs["overheard_suspect"] is True
    assert kwargs["on_llm_start"] is None
    assert kwargs["on_delta"] is None
    assert events == []
    assert result.response.speech["plain"]["speech"] == ""
    assert entity._recent_replies_for("satellite-device") == []
