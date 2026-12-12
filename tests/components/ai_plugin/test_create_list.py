"""Creating a new to-do list by voice."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_components.ai_plugin.const import CONF_TOOL_LISTS, FEATURE_TOOLS, tools_off
from custom_components.ai_plugin.orchestrator import grounding
from custom_components.ai_plugin.tools import lists


class _Home:
    """A Home Assistant with to-do lists, a Local To-do flow and an exposure store."""

    def __init__(self, lists_now=(), flow_result=None, flow_error=None, entity="todo.hardware_store"):
        self.states = MagicMock()
        self.states.async_all = lambda domain: [
            SimpleNamespace(entity_id=eid, attributes={"friendly_name": name})
            for eid, name in lists_now
        ]
        self.flows: list[tuple] = []

        async def _init(domain, context=None, data=None):
            self.flows.append((domain, context, data))
            if flow_error is not None:
                raise flow_error
            return flow_result or {
                "type": "create_entry", "result": SimpleNamespace(entry_id="new1"),
            }

        self.config_entries = SimpleNamespace(flow=SimpleNamespace(async_init=_init))
        self.added: list[tuple] = []

        async def _call(domain, service, data, target=None, blocking=False):
            self.added.append((domain, service, data["item"], target["entity_id"]))

        self.services = SimpleNamespace(async_call=_call)
        self.exposed: list[tuple] = []
        self.entity = entity


@pytest.fixture
def home(monkeypatch):
    def make(**kw):
        hass = _Home(**kw)
        registry = types.ModuleType("homeassistant.helpers.entity_registry")
        registry.async_get = lambda h: "registry"
        registry.async_entries_for_config_entry = lambda reg, entry_id: (
            [SimpleNamespace(entity_id=hass.entity)] if hass.entity and entry_id == "new1" else []
        )
        monkeypatch.setitem(sys.modules, "homeassistant.helpers.entity_registry", registry)
        helpers = sys.modules["homeassistant.helpers"]
        monkeypatch.setattr(helpers, "entity_registry", registry, raising=False)
        exposed = types.ModuleType("homeassistant.components.homeassistant.exposed_entities")
        exposed.async_expose_entity = lambda h, assistant, eid, on: hass.exposed.append(
            (assistant, eid, on)
        )
        monkeypatch.setitem(
            sys.modules, "homeassistant.components.homeassistant.exposed_entities", exposed
        )
        monkeypatch.setattr(lists, "_ENTITY_WAIT_S", 0.05)
        monkeypatch.setattr(lists, "_ENTITY_POLL_S", 0.01)
        return hass

    return make


async def test_creates_exposes_and_adds_each_item(home) -> None:
    hass = home()
    reply = await lists.async_create_list(
        hass, {"name": " Hardware store ", "items": ["screws", "glue", "nails"]}
    )
    assert hass.flows == [
        ("local_todo", {"source": "user"}, {"todo_list_name": "Hardware store"})
    ]
    assert hass.exposed == [("conversation", "todo.hardware_store", True)]
    assert [a[2] for a in hass.added] == ["screws", "glue", "nails"]
    assert all(a[:2] == ("todo", "add_item") and a[3] == "todo.hardware_store" for a in hass.added)
    assert reply == 'Created the to-do list "Hardware store". Added: screws, glue, nails.'


async def test_items_sent_as_a_list_are_not_split_again(home) -> None:
    """The voice model sent ["1 cup unsalted butter, softened", ...] (2026-12-09)."""
    hass = home()
    await lists.async_create_list(
        hass, {"name": "Cookies", "items": ["1 cup unsalted butter, softened", "2 cups flour"]}
    )
    assert [a[2] for a in hass.added] == ["1 cup unsalted butter, softened", "2 cups flour"]


async def test_one_string_in_a_list_is_split(home) -> None:
    hass = home()
    await lists.async_create_list(hass, {"name": "Cookies", "items": ["flour, sugar and eggs"]})
    assert [a[2] for a in hass.added] == ["flour", "sugar", "eggs"]


async def test_one_item_with_and_stays_whole(home) -> None:
    """As for HassListAddItem: "mac and cheese" said alone is one item."""
    hass = home()
    await lists.async_create_list(hass, {"name": "Dinner", "items": ["mac and cheese"]})
    assert [a[2] for a in hass.added] == ["mac and cheese"]


async def test_items_as_one_string_are_split(home) -> None:
    hass = home()
    await lists.async_create_list(hass, {"name": "Packing", "items": "toothbrush, charger"})
    assert [a[2] for a in hass.added] == ["toothbrush", "charger"]


async def test_lower_case_name_gets_a_capital(home) -> None:
    hass = home()
    reply = await lists.async_create_list(hass, {"name": "party"})
    assert hass.flows[0][2] == {"todo_list_name": "Party"}
    assert reply == 'Created the to-do list "Party".'


async def test_no_items_makes_an_empty_list(home) -> None:
    hass = home()
    reply = await lists.async_create_list(hass, {"name": "Packing"})
    assert hass.added == []
    assert reply == 'Created the to-do list "Packing".'


async def test_existing_name_adds_there_and_creates_nothing(home) -> None:
    hass = home(lists_now=[("todo.einkaufsliste", "Shopping list")])
    reply = await lists.async_create_list(
        hass, {"name": "shopping LIST", "items": ["milk"]}
    )
    assert hass.flows == []
    assert hass.exposed == []
    assert hass.added == [("todo", "add_item", "milk", "todo.einkaufsliste")]
    assert "already existed" in reply and "Added: milk" in reply


async def test_flow_abort_counts_as_existing(home) -> None:
    hass = home(flow_result={"type": "abort", "reason": "already_configured"})
    reply = await lists.async_create_list(hass, {"name": "Hardware store", "items": ["x"]})
    assert hass.exposed == [] and hass.added == []
    assert "already exists" in reply


async def test_flow_error_is_reported_and_nothing_else_happens(home) -> None:
    hass = home(flow_error=RuntimeError("boom"))
    reply = await lists.async_create_list(hass, {"name": "Hardware store", "items": ["x"]})
    assert hass.exposed == [] and hass.added == []
    assert reply.startswith("[The list could not be created")
    assert "boom" not in reply


async def test_entity_not_ready_adds_nothing(home) -> None:
    hass = home(entity=None)
    reply = await lists.async_create_list(hass, {"name": "Hardware store", "items": ["x"]})
    assert hass.exposed == [] and hass.added == []
    assert "not ready yet" in reply


async def test_no_name_asks_for_one(home) -> None:
    hass = home()
    reply = await lists.async_create_list(hass, {"name": "  ", "items": ["x"]})
    assert hass.flows == []
    assert "Ask the user" in reply


def test_feature_switch_and_list_write() -> None:
    assert FEATURE_TOOLS[CONF_TOOL_LISTS] == frozenset({"create_list"})
    assert "create_list" in tools_off({CONF_TOOL_LISTS: False})
    assert "create_list" not in tools_off({})
    assert "create_list" in grounding._LIST_WRITE_TOOL_NAMES


def test_schema_offered_only_while_the_feature_is_on() -> None:
    from .test_find_phone import _orch

    orch = _orch()
    orch._mcp = orch._web_search = orch._browse_url = orch._memory = orch._ha_local = None
    orch._prune_schemas = False

    def names():
        return [s["function"]["name"] for s in orch._tool_schemas_for("hi", False, None)]

    assert "create_list" in names()
    orch._entry.options = {**orch._entry.options, CONF_TOOL_LISTS: False}
    assert "create_list" not in names()


async def test_dispatch_goes_to_the_list_tool(monkeypatch) -> None:
    from custom_components.ai_plugin.orchestrator import core

    from .test_find_phone import _orch

    orch = _orch()
    orch._mcp = orch._web_search = orch._browse_url = orch._memory = orch._ha_local = None
    seen = []

    async def _create(hass, arguments):
        seen.append(arguments)
        return "[Created]"

    monkeypatch.setattr(core, "async_create_list", _create)
    result = await orch._dispatch_tool("create_list", {"name": "Packing"}, None, True, "make a list")
    assert result == "[Created]" and seen == [{"name": "Packing"}]


# ── the list-write retry in a whole turn ─────────────────────────────────────

RECIPE_TURN = (
    "Give me a recipe for Christmas butter cookies and put the ingredients on the "
    "cookie baking list."
)


def _turn_orch(*responses):
    from custom_components.ai_plugin.providers import ChatResponse  # noqa: F401

    from .test_conversation import _voice_orch_with_intent

    orch = _voice_orch_with_intent("HassListAddItem", "unused")
    orch._hass = None
    orch._provider.async_chat = AsyncMock(side_effect=list(responses))
    orch._mcp.call_tool = AsyncMock(return_value='{"response_type": "action_done"}')
    return orch


async def test_a_claimed_but_missing_list_write_is_retried() -> None:
    from custom_components.ai_plugin.providers import ChatResponse, ToolCall

    recipe = "Cream 1 cup butter with 1 cup sugar, then add 2 cups flour."
    orch = _turn_orch(
        ChatResponse(content=f"{recipe} I've added the ingredients to the shopping list.", tool_calls=[]),
        ChatResponse(content=None, tool_calls=[ToolCall(
            id="r1", name="HassListAddItem",
            arguments={"name": "Cookie baking", "item": "butter, sugar, flour"},
        )]),
        ChatResponse(content="Done.", tool_calls=[]),
    )
    reply = await orch.async_process(RECIPE_TURN, "c1", "en")
    assert orch._mcp.call_tool.await_count == 3  # one entry per item
    assert reply.startswith(recipe)
    # The guessed claim goes; the list the items really went to is named.
    assert "I've added the ingredients" not in reply
    assert reply.endswith("I've put them on the Cookie baking list.")


async def test_a_failed_retry_keeps_the_recipe_and_says_so() -> None:
    from custom_components.ai_plugin.i18n import L
    from custom_components.ai_plugin.providers import ChatResponse

    recipe = "Cream 1 cup butter with 1 cup sugar, then add 2 cups flour."
    orch = _turn_orch(
        ChatResponse(content=f"{recipe} I've added the ingredients to the list.", tool_calls=[]),
        ChatResponse(content="Sure, they are on the list.", tool_calls=[]),
    )
    reply = await orch.async_process(RECIPE_TURN, "c2", "en")
    orch._mcp.call_tool.assert_not_awaited()
    assert reply.startswith(recipe)
    assert reply.endswith(L.template("list_not_added", "en"))
    assert "I've added" not in reply


async def test_no_retry_without_a_list_request() -> None:
    from custom_components.ai_plugin.providers import ChatResponse

    orch = _turn_orch(ChatResponse(content="Cream butter with sugar.", tool_calls=[]))
    reply = await orch.async_process("Give me a recipe for butter cookies.", "c3", "en")
    assert reply == "Cream butter with sugar."
    assert orch._provider.async_chat.await_count == 1


@pytest.mark.parametrize(
    "text",
    [
        RECIPE_TURN,
        "Put flour and sugar on the shopping list",
        "Setz die Zutaten auf die Einkaufsliste",
        "Füge Mehl zur Liste Cookie baking hinzu",
        "Ajoute du lait à la liste",
    ],
)
def test_list_requests_are_recognised(text) -> None:
    from custom_components.ai_plugin.orchestrator.grounding import asks_to_add_to_list

    assert asks_to_add_to_list(text)


@pytest.mark.parametrize(
    "text", ["What's on the shopping list?", "Give me a recipe for cookies.", "Add 5 and 7"]
)
def test_other_turns_are_not_list_requests(text) -> None:
    from custom_components.ai_plugin.orchestrator.grounding import asks_to_add_to_list

    assert not asks_to_add_to_list(text)


# ── found in the review (2026-12-09) ─────────────────────────────────────────


async def test_a_list_kept_from_assist_is_not_written_to(home, monkeypatch) -> None:
    hass = home(lists_now=[("todo.private", "Private")])
    monkeypatch.setattr(lists, "_is_exposed", lambda h, eid: False)
    reply = await lists.async_create_list(hass, {"name": "private", "items": ["x"]})
    assert hass.added == [] and hass.flows == []
    assert reply.startswith('[There is a list called "Private", but it is not available')


async def test_a_failed_item_is_named_even_when_items_repeat(home) -> None:
    hass = home()
    calls = {"n": 0}

    async def _call(domain, service, data, target=None, blocking=False):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("store busy")
        hass.added.append(data["item"])

    hass.services.async_call = _call
    reply = await lists.async_create_list(hass, {"name": "Shop", "items": ["eggs", "eggs", "milk"]})
    assert reply == 'Created the to-do list "Shop". Added: eggs, milk. Could not add: eggs.'


def test_claims_go_but_ingredient_lines_stay() -> None:
    from custom_components.ai_plugin.orchestrator.grounding import without_claims

    reply = (
        "Here is the recipe.\nIngredients:\n- 250 g butter\n- 100 g sugar\n"
        "I have added them to the cookie baking list.\nPreheat the oven."
    )
    assert without_claims(reply) == (
        "Here is the recipe.\nIngredients:\n- 250 g butter\n- 100 g sugar\nPreheat the oven."
    )


def test_written_list_name_survives_odd_arguments() -> None:
    from custom_components.ai_plugin.orchestrator.grounding import written_list_name

    msgs = [
        {"role": "assistant", "tool_calls": [
            {"id": "a", "function": {"name": "HassListAddItem", "arguments": "[]"}},
            {"id": "b", "function": {"name": "HassListAddItem", "arguments": '{"name": "Cookies"}'}},
            {"id": "c", "function": {"name": "HassListAddItem", "arguments": '{"name": "Nope"}'}},
        ]},
        {"role": "tool", "tool_call_id": "a", "content": "ok"},
        {"role": "tool", "tool_call_id": "b", "content": "ok"},
        {"role": "tool", "tool_call_id": "c", "content": "[failed]"},
    ]
    assert written_list_name(msgs) == "Cookies"


def test_a_question_about_a_list_is_not_a_list_request() -> None:
    from custom_components.ai_plugin.orchestrator.grounding import asks_to_add_to_list

    assert not asks_to_add_to_list("What did I put on the shopping list?")
    assert not asks_to_add_to_list("What did I put on the shopping list")


async def test_a_list_command_gets_one_retry_not_two() -> None:
    """"Put milk on the shopping list" is also an action command; only the
    list retry runs, with the list tools."""
    from custom_components.ai_plugin.providers import ChatResponse

    orch = _turn_orch(
        ChatResponse(content="Okay.", tool_calls=[]),
        ChatResponse(content="Okay.", tool_calls=[]),
        ChatResponse(content="Okay.", tool_calls=[]),
    )
    await orch.async_process("Put milk on the shopping list", "c4", "en")
    assert orch._provider.async_chat.await_count == 2
    retry_tools = orch._provider.async_chat.await_args_list[1].args[1]
    assert [t["function"]["name"] for t in retry_tools] == ["HassListAddItem"]
