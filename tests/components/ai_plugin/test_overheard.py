"""Talk in the room that woke a satellite is dropped; requests are not."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from custom_components.ai_plugin import conversation as conv
from custom_components.ai_plugin.shortcuts.classify import sounds_overheard

from .test_music_false_wake import _full_entity, _voice_input

# Shaped like the turns overheard after false wakes, 2026-11-26 to 2026-11-30
# (words changed).
OVERHEARD = [
    "It is, I think it is a smart move to do it. And I say that even more. "
    "I know a guy who was going through",
    "It doesn't seem fun to me to just sell some sell some stuff all day as a job.",
    "Villain. Older version of her. I mean, it was, it was strange. I liked that.",
    "I'll ask the neighbours and see what they wanna do, if they wanna go "
    "somewhere for lunch or if maybe they just wanna have a quiet day. Maybe "
    "you ask them over. Then you lot can join if you feel like it. OK.",
    "Ich weiß nicht, ob er morgen kommt. Er hat das schon dreimal gesagt.",
    "Je pense que c'est une bonne idée mais il faut voir avec ma sœur demain.",
]

# Spoken to the assistant: shaped like the voice turns of the same week
# (names changed), plus the kinds of long requests it has to keep.
SAID_TO_IT = [
    "Turn the light off.", "I'm back home.", "Make it brighter.", "Bye.",
    "I'm leaving.", "What did you just say?", "I missed you.",
    "Goodnight, turn off all the lights.", "When is the first Advent?",
    "Is the cost of Zarantha tomorrow?", "Are shops open tomorrow in Lisbon?",
    "How much is a parcel of the smallest possible size using XYZ sending to Norway?",
    "I was talking about ABC.", "You check that.", "But left to 40%.",
    "Put olive oil on the shopping list.",
    "Turn off the air purifier in the living room in 20 minutes.",
    "Turn on the the TV. Can you please shower in?",
    "Remind me on Friday at 10 AM that the courier is coming to pick up parcels.",
    "Turn on all lights except for twirly.", "Is it the old guy?",
    "Until when is check out at the Harbour Hotel in Porto.",
    "I would like you to switch on everything in the living room for me now.",
    "My sister's birthday is on the fifth of March, remember that for me.",
    "Tell me a joke about cats and dogs and the neighbours downstairs.",
    "Schalte das Licht im Wohnzimmer aus und mach die Musik ein bisschen leiser.",
    "Wie wird das Wetter morgen in Leipzig und brauche ich einen Schirm.",
    "Allume la lumière du salon et mets un peu de musique douce.",
    "Message Sam. I'll be there in 40 minutes.",
    "Text Sam that I'm running late and will be there in twenty minutes.",
    "Ask Sam what time she is arriving at the girls' place tonight.",
    "Schreib Sam, dass ich in vierzig Minuten da bin und Brot mitbringe.",
    "Let Sam know I'll be there in forty minutes and that I'm bringing bread.",
    "Inform Sam that the parcel arrived and is at the neighbours downstairs.",
    "Notify Sam that I'm leaving the office now and will be home soon.",
    "Ping Sam that I'll be there in forty minutes because of the traffic.",
    "Gib Sam Bescheid, dass ich in vierzig Minuten da bin und Brot mitbringe.",
    "Lass Sam wissen, dass ich in vierzig Minuten da bin und Brot mitbringe.",
    "Nachricht an Sam: ich bin in vierzig Minuten da und bringe Brot mit.",
    # Speech-to-text heard "Add" as "Adds", and the list was named (2026-12-09).
    "Adds the required ingredients for the Christmas Butter Cookie recipe to the cookie baking list.",
    "Create a new list for the party with balloons cake and candles and plates.",
    "Erstelle eine neue Liste für die Party mit Luftballons, Kuchen, Kerzen und Tellern.",
    "Leg eine Packliste an mit Zahnbürste, Ladekabel, Pass und einer warmen Jacke.",
    # Dropped twice as talk, 2026-12-11 (speech-to-text wrote "Calculates").
    "Calculates the K factor for me for sheet metal banding for the material "
    "3.3535 with a thickness of 1.5mm and.",
    "Explain the difference between the two screw standards and which one is stronger.",
    "Convert three and a half cups of flour to grams for the bread recipe tonight.",
    "Berechne den K-Faktor für das Blech aus Aluminium mit einer Dicke von 1,5 Millimeter.",
    "Erklär mir den Unterschied zwischen den beiden Normen für die Muttern bitte.",
]


@pytest.mark.parametrize("text", OVERHEARD)
def test_overheard_talk_is_recognised(text) -> None:
    assert sounds_overheard(text) is True


@pytest.mark.parametrize("text", SAID_TO_IT)
def test_requests_are_kept(text) -> None:
    assert sounds_overheard(text) is False


async def test_an_overheard_turn_says_nothing_and_ends_the_session() -> None:
    ent = _full_entity()
    ent._orchestrator._voice_id.too_few_words_for_the_audio.return_value = False
    with patch.object(conv, "room_players", return_value=[]):
        result = await ent.async_process(_voice_input(OVERHEARD[1]))
    assert result.response.speech["plain"]["speech"] == ""
    assert result.continue_conversation is False
    ent._orchestrator.async_process.assert_not_awaited()


async def test_a_typed_turn_is_never_dropped() -> None:
    from homeassistant.components.conversation import ConversationInput
    from homeassistant.core import Context

    ent = _full_entity()
    ent._orchestrator._voice_id.too_few_words_for_the_audio.return_value = False
    ent._orchestrator.is_voice_device.return_value = False
    typed = ConversationInput(
        text=OVERHEARD[1], context=Context(), conversation_id="c",
        device_id=None, language="en", agent_id=None,
    )
    with patch.object(conv, "room_players", return_value=[]):
        await ent.async_process(typed)
    ent._orchestrator.async_process.assert_awaited()


async def test_a_turn_from_a_phone_is_never_taken_for_talk_in_the_room() -> None:
    """A phone has no wake word, so nothing it hears is a false wake."""
    ent = _full_entity()
    ent._orchestrator._voice_id.too_few_words_for_the_audio.return_value = False
    ent._orchestrator.is_voice_device.return_value = False
    with patch.object(conv, "room_players", return_value=[]):
        await ent.async_process(_voice_input(OVERHEARD[1]))
    ent._orchestrator.async_process.assert_awaited()


async def test_talk_said_again_on_the_same_satellite_is_kept() -> None:
    """Talk in the room does not repeat itself: a dropped turn said again,
    in other words around the same ones, was meant."""
    ent = _full_entity()
    ent._orchestrator._voice_id.too_few_words_for_the_audio.return_value = False
    first = "I'd say the cutting tool for the gasket of the sheet goes in the third drawer."
    again = "The cutting tool for the gasket of that sheet goes in the third drawer I'd say."
    assert sounds_overheard(first) and sounds_overheard(again)
    with patch.object(conv, "room_players", return_value=[]):
        await ent.async_process(_voice_input(first))
        ent._orchestrator.async_process.assert_not_awaited()
        await ent.async_process(_voice_input(again))
    ent._orchestrator.async_process.assert_awaited()


async def test_different_talk_after_a_drop_is_still_dropped() -> None:
    ent = _full_entity()
    ent._orchestrator._voice_id.too_few_words_for_the_audio.return_value = False
    with patch.object(conv, "room_players", return_value=[]):
        await ent.async_process(_voice_input(OVERHEARD[1]))
        await ent.async_process(_voice_input(OVERHEARD[0]))
    ent._orchestrator.async_process.assert_not_awaited()
