"""A satellite says "22°", not "22°C": some TTS engines spell the scale out."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from custom_components.ai_plugin import conversation as conv
from custom_components.ai_plugin.orchestrator.textproc import _speak_degrees

from .test_music_false_wake import _full_entity, _voice_input


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("It's 78°F outside.", "It's 78° outside."),
        ("The temperature is 22°C.", "The temperature is 22°."),
        ("The temperature is 21.5°C.", "The temperature is 21.5°."),
        ("Between 18 and 20 °C.", "Between 18 and 20°."),
        ("It is 20° C now.", "It is 20° now."),
        ("20-22°C in the hall, -3°C outside.", "20-22° in the hall, -3° outside."),
        ("It is 78 degrees F right now.", "It is 78 degrees right now."),
        ("Es sind 21,5 °C im Bad.", "Es sind 21,5° im Bad."),
        ("Es sind 5 Grad C draußen.", "Es sind 5 Grad draußen."),
        ("Il fait 19 degrés C.", "Il fait 19 degrés."),
        ("Jest 2 stopnie C.", "Jest 2 stopnie."),
        ("High 12°, low 4°.", "High 12°, low 4°."),
        ("(22°C)", "(22°)"),
    ],
)
def test_the_scale_letter_is_dropped(text, spoken) -> None:
    assert _speak_degrees(text) == spoken
    assert _speak_degrees(spoken) == spoken


@pytest.mark.parametrize(
    "text",
    [
        "Turn the heating to Celsius.",
        "Section C of the manual.",
        "Row 2 seat C.",
        "The F key is broken.",
        "It is 22°Celsius.",
        "He got 5 degrees of separation.",
        "",
    ],
)
def test_text_without_a_scale_letter_is_left_alone(text) -> None:
    assert _speak_degrees(text) == text


async def test_a_satellite_drops_the_scale() -> None:
    ent = _full_entity()
    ent._orchestrator.async_process.return_value = "It's 78°F in the kitchen."
    with patch.object(conv, "room_players", return_value=[]):
        result = await ent.async_process(_voice_input("How warm is the kitchen?"))
    assert result.response.speech["plain"]["speech"] == "It's 78° in the kitchen."


async def test_typed_assist_keeps_the_scale() -> None:
    from homeassistant.components.conversation import ConversationInput
    from homeassistant.core import Context

    ent = _full_entity()
    ent._orchestrator.is_voice_device.return_value = False
    ent._orchestrator.async_process.return_value = "It's 78°F in the kitchen."
    typed = ConversationInput(
        text="How warm is the kitchen?", context=Context(), conversation_id="c",
        device_id=None, language="en", agent_id=None,
    )
    with patch.object(conv, "room_players", return_value=[]):
        result = await ent.async_process(typed)
    assert result.response.speech["plain"]["speech"] == "It's 78°F in the kitchen."


async def test_a_streamed_sentence_drops_the_scale_too() -> None:
    """Streamed sentences are what a satellite speaks first: same rule."""
    ent = _full_entity()
    streamed: list[str] = []

    class _ChatLog:
        conversation_id = "c"

        async def async_add_delta_content_stream(self, _agent, deltas):
            async for delta in deltas:
                if "content" in delta:
                    streamed.append(delta["content"])
                yield delta

    async def _process(**kwargs):
        kwargs["on_delta"]("It's 78°F in the kitchen. ")
        return "It's 78°F in the kitchen."

    ent._orchestrator.async_process.side_effect = _process
    with patch.object(conv, "room_players", return_value=[]):
        await ent._async_handle_message(_voice_input("How warm is the kitchen?"), _ChatLog())
    assert streamed == ["It's 78° in the kitchen. "]
