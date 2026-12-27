"""look_at_camera: the picture reaches the model in the turn, and only then."""

from __future__ import annotations

import base64
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.ai_plugin import const as c
from custom_components.ai_plugin.exceptions import BackendUnreachable, OrchestratorError
from custom_components.ai_plugin.providers import (
    IMAGE_KEY,
    OK_KEY,
    PICTURE_REFUSED,
    ChatResponse,
    Picture,
    ToolCall,
    tool_ok,
    wire_messages,
)
from custom_components.ai_plugin.providers.openai_compat import OpenAICompatProvider
from custom_components.ai_plugin.tools import camera

PRINTER, DOOR = "camera.printer", "camera.door"
JPEG = SimpleNamespace(content_type="image/jpeg", content=b"\xff\xd8pic")
B64 = base64.b64encode(JPEG.content).decode()


def _hass(*ids: str):
    names = {PRINTER: "Printer camera", DOOR: "Front door"}
    states = [
        SimpleNamespace(entity_id=i, state="idle", attributes={"friendly_name": names[i]})
        for i in ids
    ]
    return SimpleNamespace(
        states=SimpleNamespace(async_all=lambda domain: states if domain == "camera" else [])
    )


def _yes(_entity_id: str) -> bool:
    return True


@pytest.fixture(autouse=True)
def _no_rooms(request):
    if "room" in request.node.name:
        yield
        return
    with patch.object(camera, "_area_name", return_value=""):
        yield


@contextmanager
def _image(**kw):
    get = AsyncMock(**kw)
    module = SimpleNamespace(async_get_image=get)
    with patch.dict(sys.modules, {"homeassistant.components.camera": module}):
        yield get


async def _look(name="Printer camera", sees=None, ids=(PRINTER, DOOR), exposed=_yes, **image):
    with _image(**(image or {"return_value": JPEG})) as get:
        out = await camera.async_look(
            _hass(*ids), {"camera": name}, exposed, AsyncMock(return_value=sees)
        )
    return out, get


def test_only_exposed_cameras_are_offered_in_a_steady_order() -> None:
    assert camera.cameras(_hass(PRINTER, DOOR), _yes) == {
        "Front door": DOOR, "Printer camera": PRINTER,
    }
    assert camera.cameras(_hass(PRINTER, DOOR), lambda e: e == DOOR) == {"Front door": DOOR}
    assert camera.cameras(None, _yes) == {}


def test_a_room_not_in_the_name_is_added() -> None:
    with patch.object(camera, "_area_name", return_value="Attic"):
        assert list(camera.cameras(_hass(PRINTER), _yes)) == ["Printer camera (Attic)"]
    with patch.object(camera, "_area_name", return_value="Printer"):
        assert list(camera.cameras(_hass(PRINTER), _yes)) == ["Printer camera"]


@pytest.mark.parametrize("sees", [True, None])
async def test_the_picture_comes_back_with_its_note(sees) -> None:
    out, get = await _look(sees=sees)
    assert isinstance(out, Picture) and tool_ok(out)
    assert out.image == ("image/jpeg", B64)
    assert "Printer camera" in out and "Printer camera" in out.kept
    assert get.await_args.args[1] == PRINTER


async def test_another_camera_is_never_shown_instead() -> None:
    out, get = await _look("Garage")
    assert "no such camera" in out and "Front door; Printer camera" in out
    get.assert_not_awaited()


async def test_an_unexposed_camera_cannot_be_named() -> None:
    out, get = await _look("Printer camera", exposed=lambda e: e == DOOR)
    assert "no such camera" in out and "Printer camera" not in out
    get.assert_not_awaited()


async def test_a_model_without_vision_gets_no_picture() -> None:
    out, get = await _look(sees=False)
    assert "cannot see pictures" in out and not tool_ok(out)
    get.assert_not_awaited()


@pytest.mark.parametrize("image", [
    {"side_effect": RuntimeError("off")},
    {"side_effect": TimeoutError()},
    {"return_value": SimpleNamespace(content_type="image/jpeg", content=b"")},
    {"return_value": SimpleNamespace(content_type="image/svg+xml", content=b"<svg/>")},
    {"return_value": SimpleNamespace(content_type="image/jpeg", content=b"x" * 8_000_001)},
])
async def test_a_camera_without_a_usable_picture_says_so(image) -> None:
    out, _ = await _look(**image)
    assert out.startswith("[The camera Printer camera gave no picture") and not tool_ok(out)


# ── on the wire ──────────────────────────────────────────────────────────────

TURN = [
    {"role": "user", "content": "q"},
    {"role": "assistant", "content": "", "tool_calls": []},
    {"role": "tool", "tool_call_id": "1", "content": "note", OK_KEY: True,
     IMAGE_KEY: ("image/jpeg", B64)},
    {"role": "tool", "tool_call_id": "2", "content": "other"},
]


def test_ollama_takes_it_on_the_tool_result() -> None:
    sent = OpenAICompatProvider._messages_for_ollama(TURN)
    assert sent[2]["images"] == [B64] and len(sent) == 4
    assert not any(k.startswith("_") for m in sent for k in m)


def test_openai_takes_it_in_a_user_message_after_all_results() -> None:
    sent = OpenAICompatProvider._messages_for_openai([*TURN, {"role": "system", "content": "s"}])
    assert [m["role"] for m in sent] == ["user", "assistant", "tool", "tool", "user", "system"]
    assert sent[4]["content"][1]["image_url"]["url"] == f"data:image/jpeg;base64,{B64}"
    assert not any(k.startswith("_") for m in sent for k in m)


def test_without_a_picture_nothing_changes() -> None:
    plain = [TURN[0], TURN[3]]
    assert OpenAICompatProvider._messages_for_openai(plain) == wire_messages(plain) == plain


@pytest.mark.parametrize(("ollama", "show", "sees"), [
    (True, {"capabilities": ["tools", "vision"]}, True),
    (True, {"capabilities": ["tools"]}, False),
    (True, None, None),
    (False, {"capabilities": []}, None),
])
async def test_what_the_server_says_about_vision(ollama, show, sees) -> None:
    provider = OpenAICompatProvider("http://localhost:11434/v1", "m", None, 30)
    provider._detect_ollama = AsyncMock(return_value=ollama)
    with patch(
        "custom_components.ai_plugin.providers.openai_compat.async_show_model",
        AsyncMock(return_value=show),
    ):
        assert await provider.async_sees_pictures() is sees


# ── in a whole turn ──────────────────────────────────────────────────────────

CALL = ChatResponse(content=None, tool_calls=[
    ToolCall(id="c", name="look_at_camera", arguments={"camera": "Printer camera"})
])


def _orch(*responses):
    from .test_scheduler import _wired

    orch, _ = _wired()
    sent = []

    async def _chat(messages, *_a, **_kw):
        sent.append([dict(m) for m in messages])
        out = next(answers)
        if isinstance(out, Exception):
            raise out
        return out

    answers = iter(responses)
    orch._provider.async_chat = AsyncMock(side_effect=_chat)
    orch._provider.async_sees_pictures = AsyncMock(return_value=True)
    orch._hass = MagicMock()
    orch._hass.services.async_call = AsyncMock()
    orch._hass.states.async_all = _hass(PRINTER).states.async_all
    orch._ha_local = MagicMock()
    orch._ha_local.tool_names = set()
    orch._ha_local.get_schemas.return_value = []
    orch._ha_local._is_exposed = _yes
    return orch, sent


def _pictures(messages) -> int:
    return sum(IMAGE_KEY in m for m in messages)


async def test_the_model_sees_it_in_this_turn_and_the_history_keeps_a_line() -> None:
    orch, sent = _orch(
        CALL, ChatResponse(content="It looks fine."), ChatResponse(content="You're welcome.")
    )
    with _image(return_value=JPEG):
        assert await orch.async_process("How does the print look?", "p1", "en") == "It looks fine."
        await orch.async_process("Thanks for having a look", "p1", "en")
    assert [_pictures(m) for m in sent] == [0, 1, 0]
    assert any("It is not kept" in str(m.get("content")) for m in sent[2])
    assert B64 not in str(sent[2])


async def test_a_server_that_refuses_the_picture_still_answers() -> None:
    orch, sent = _orch(
        CALL, OrchestratorError("HTTP error: 400"), ChatResponse(content="I can't see pictures."),
        ChatResponse(content="Sorry."),
    )
    with _image(return_value=JPEG):
        reply = await orch.async_process("How does the print look?", "p2", "en")
        assert reply == "I can't see pictures."
        await orch.async_process("Thanks anyway for that", "p2", "en")
    assert [_pictures(m) for m in sent] == [0, 1, 0, 0]
    assert any(m.get("content") == PICTURE_REFUSED for m in sent[2])
    assert any(m.get("content") == PICTURE_REFUSED for m in sent[3])


@pytest.mark.parametrize("error", [OrchestratorError("x"), BackendUnreachable("x")])
async def test_other_failures_still_fail(error) -> None:
    orch, _ = _orch(error)
    with pytest.raises(type(error)):
        await orch.async_process("How does the print look?", "p3", "en")


def test_offered_only_with_a_camera_and_the_switch_on() -> None:
    orch, _ = _orch()

    def names():
        return [s["function"]["name"] for s in orch._tool_schemas_for("hi", False, None)]

    assert names()[-1] == "look_at_camera"
    orch._entry.options = {**orch._entry.options, c.CONF_TOOL_CAMERA: False}
    assert "look_at_camera" not in names()
    orch._entry.options = {}
    orch._ha_local._is_exposed = lambda _e: False
    assert "look_at_camera" not in names()
