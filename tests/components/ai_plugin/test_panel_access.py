"""The panel opens for every user; its controls stay with the admins."""

from __future__ import annotations

import re
from pathlib import Path

from custom_components.ai_plugin.panel.logic import for_non_admin

_PANEL = Path(__file__).parents[3] / "custom_components" / "ai_plugin" / "panel"
# Commands a user who is not an admin may send: the status page and its feed,
# their own facts, diary notes and scheduled items (checked per entry), and
# the voice timers, which belong to a satellite rather than a person.
_OPEN = {
    "ai_plugin/entries", "ai_plugin/status", "ai_plugin/activity/delete", "ai_plugin/timer",
    "ai_plugin/memory", "ai_plugin/memory/forget", "ai_plugin/memory/edit",
    "ai_plugin/diary/edit", "ai_plugin/diary/delete", "ai_plugin/schedule/cancel",
}
# Of those, the ones that change one entry, and must check whose it is.
_OWNER_CHECKED = {
    "ai_plugin/memory/forget": "owns_fact_key", "ai_plugin/memory/edit": "owns_fact_key",
    "ai_plugin/diary/edit": "_may_change_note", "ai_plugin/diary/delete": "_may_change_note",
    "ai_plugin/schedule/cancel": "owns_job",
}


def _commands() -> dict[str, bool]:
    """Every websocket command in api.py -> whether it requires an admin."""
    src = (_PANEL / "api.py").read_text()
    out = {}
    for block in re.split(r"\n(?=@websocket_api\.websocket_command)", src)[1:]:
        name = re.search(r'"type"\): "([^"]+)"', block).group(1)
        head = block.split("\ndef ", 1)[0].split("\nasync def ", 1)[0]
        out[name] = "@websocket_api.require_admin" in head
    return out


def test_only_the_status_page_is_open_to_everyone() -> None:
    commands = _commands()
    assert len(commands) > 10
    for name, admin_only in commands.items():
        assert admin_only == (name not in _OPEN), name


def test_every_open_change_checks_the_owner() -> None:
    src = (_PANEL / "api.py").read_text()
    blocks = re.split(r"\n(?=@websocket_api\.websocket_command)", src)[1:]
    for block in blocks:
        name = re.search(r'"type"\): "([^"]+)"', block).group(1)
        if name in _OWNER_CHECKED:
            assert _OWNER_CHECKED[name] in block and "_refuse(connection, msg)" in block, name


def test_the_sidebar_page_is_registered_for_everyone() -> None:
    src = (_PANEL / "__init__.py").read_text()
    assert "require_admin=False" in src and "require_admin=True" not in src


def test_a_non_admin_gets_no_server_or_error_texts() -> None:
    status = {
        "server": "192.0.2.7:11434",
        "model": "some-model",
        "health": {"reachable": False, "error": "Cannot connect to host 192.0.2.7:11434", "history": []},
        "voice": {"enabled": True, "people": 2, "error": "model file /config/x missing"},
        "activity": {"last_error": "timeout at http://192.0.2.7", "turns": [{"text": "hi"}]},
        "admin": False,
    }
    out = for_non_admin(status)
    assert "server" not in out and "error" not in out["health"]
    assert out["activity"]["last_error"] is None and out["voice"]["error"] is None
    assert out["activity"]["turns"] == [{"text": "hi"}] and out["model"] == "some-model"
    # The admin's copy is untouched.
    assert status["server"] and status["health"]["error"]


def test_the_page_hides_the_admin_tabs_and_buttons() -> None:
    js = (_PANEL / "frontend" / "ai-plugin-panel.js").read_text()
    assert 'TABS.filter((t) => t.id === "core" || t.id === "memory")' in js
    assert "this._isAdmin() ? `<button class=\"btn ghost sm\" data-act=\"recheck\">" in js


# --- whose entry is it ------------------------------------------------------

from types import SimpleNamespace  # noqa: E402

from custom_components.ai_plugin.panel.logic import (  # noqa: E402
    own_persons,
    owns_fact_key,
    owns_job,
    owns_note,
)

_PERSONS = {
    "person.mira": {"name": "Mira", "user_id": "u_mira"},
    "person.tom": {"name": "Tom", "user_id": "u_tom"},
    "person.guest": {"name": "Guest", "user_id": None},
}


def test_a_login_owns_its_linked_person() -> None:
    assert own_persons("u_mira", _PERSONS) == {"person.mira"}
    assert own_persons(None, _PERSONS) == set()
    assert own_persons("u_nobody", _PERSONS) == set()


def test_facts_under_the_login_or_the_person_are_the_users() -> None:
    assert owns_fact_key("u_mira", "u_mira", _PERSONS)
    assert owns_fact_key("person_mira", "u_mira", _PERSONS)
    assert not owns_fact_key("u_tom", "u_mira", _PERSONS)
    assert not owns_fact_key("person_tom", "u_mira", _PERSONS)
    assert not owns_fact_key("anonymous", "u_mira", _PERSONS)
    assert not owns_fact_key("person_guest", "u_mira", _PERSONS)
    assert not owns_fact_key("../u_mira", "u_mira", _PERSONS)
    assert not owns_fact_key("u_mira", None, _PERSONS)


def test_diary_notes_are_owned_by_their_person() -> None:
    assert owns_note({"owner": "person.mira"}, "u_mira", _PERSONS)
    assert not owns_note({"owner": "person.tom"}, "u_mira", _PERSONS)
    # A conversation with several people, or an unknown voice: nobody's.
    assert not owns_note({"owner": None}, "u_mira", _PERSONS)


def test_scheduled_items_by_person_or_by_login() -> None:
    assert owns_job(SimpleNamespace(user_id=None, person_id="person.mira"), "u_mira", _PERSONS)
    assert owns_job(SimpleNamespace(user_id="u_mira", person_id="person.tom"), "u_mira", _PERSONS)
    assert not owns_job(SimpleNamespace(user_id=None, person_id="person.tom"), "u_mira", _PERSONS)
    assert not owns_job(SimpleNamespace(user_id=None, person_id=None), "u_mira", _PERSONS)
    assert not owns_job(SimpleNamespace(user_id=None, person_id="person.mira"), None, _PERSONS)
