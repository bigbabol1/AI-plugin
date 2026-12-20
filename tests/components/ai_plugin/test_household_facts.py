"""Saved facts shared between the people in the home (Configure -> Memory)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from custom_components.ai_plugin.tools.memory import MemoryTool, _memory_path

from .test_conversation import _baseline_orch


def _person(entity_id: str, name: str, user_id: str | None):
    st = MagicMock()
    st.entity_id = entity_id
    st.attributes = {"friendly_name": name, **({"user_id": user_id} if user_id else {})}
    return st


def _orch(tmp_path, share: bool = True, speaker: str | None = None):
    people = {
        "person.anna": _person("person.anna", "Anna", "u_anna"),
        "person.ben": _person("person.ben", "Ben", None),
    }
    hass = MagicMock()
    hass.states.async_all.side_effect = lambda domain=None: list(people.values())
    hass.states.get.side_effect = people.get
    orch = _baseline_orch()
    orch._hass = hass
    orch._memory = MemoryTool(str(tmp_path))
    orch._facts_share = share
    orch._turn_speakers = {"sat1": speaker} if speaker else {}
    for key, facts in {
        "u_anna": ["Anna works at a notary office"],
        "person_ben": ["Ben is a service engineer", "ALWAYS use the metric system"],
    }.items():
        with open(_memory_path(str(tmp_path), key), "w", encoding="utf-8") as f:
            json.dump({"facts": facts}, f)
    return orch


async def test_off_shows_nothing(tmp_path) -> None:
    orch = _orch(tmp_path, share=False)
    assert await orch._build_household_facts_block("u_anna") == ""


async def test_lists_only_the_others_under_their_names(tmp_path) -> None:
    block = await _orch(tmp_path)._build_household_facts_block("u_anna")
    assert block.startswith("[HOUSEHOLD FACTS]\n")
    assert "Ben:\n- Ben is a service engineer\n- ALWAYS use the metric system" in block
    assert "notary" not in block
    assert "not about the person speaking now" in block
    assert "1." not in block  # never numbered: forget is for [USER FACTS] only


async def test_unknown_speaker_sees_everyone(tmp_path) -> None:
    block = await _orch(tmp_path)._build_household_facts_block(None, known=False)
    assert "Anna:\n- Anna works at a notary office" in block
    assert "Ben:\n- Ben is a service engineer" in block
    assert "Who is speaking now is not known" in block


async def test_nothing_saved_by_others(tmp_path) -> None:
    orch = _orch(tmp_path)
    (tmp_path / ".ai_plugin_memory_person_ben.json").unlink()
    assert await orch._build_household_facts_block("u_anna") == ""


async def test_recall_adds_the_others(tmp_path) -> None:
    orch = _orch(tmp_path, speaker="person.ben")
    result = await orch._dispatch_tool(
        "recall", {}, "person_ben", user_message="What do you know about Anna?",
        device_id="sat1", language="en",
    )
    assert result.startswith("Stored memories:\n1. Ben is a service engineer")
    assert "Anna:\n- Anna works at a notary office" in result


async def test_recall_unchanged_when_off(tmp_path) -> None:
    orch = _orch(tmp_path, share=False, speaker="person.ben")
    result = await orch._dispatch_tool(
        "recall", {}, "person_ben", user_message="What do you know about Anna?",
        device_id="sat1", language="en",
    )
    assert "HOUSEHOLD" not in result


async def test_volatile_block_carries_it_once(tmp_path) -> None:
    orch = _orch(tmp_path)
    block = await orch._build_volatile_block(
        None, "c1", speaker=None, speaker_checked=True, system_prompt="sys"
    )
    assert "[HOUSEHOLD FACTS]" in block
    orch._context_mgr._history["c1"] = [
        {"role": "system", "content": block},
        {"role": "user", "content": "What do you know about Anna?"},
    ]
    again = await orch._build_volatile_block(
        None, "c1", speaker=None, speaker_checked=True, system_prompt="sys", tool_tokens=0
    )
    assert "[HOUSEHOLD FACTS]" not in again
