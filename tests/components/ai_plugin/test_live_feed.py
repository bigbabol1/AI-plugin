"""The live feed: levels, redaction, caps, replay and listener isolation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import custom_components.ai_plugin as integration
from custom_components.ai_plugin import live_feed
from custom_components.ai_plugin.const import CONF_LIVE_FEED, DEFAULT_LIVE_FEED
from custom_components.ai_plugin.live_feed import (
    MAX_EVENT_BYTES,
    MAX_REPLAY,
    MAX_TURN_DELTA_CHARS,
    MAX_TURN_EVENTS,
    RING_SIZE,
    LiveFeed,
    redact,
    speaker_claim,
)


def _feed(level: str = "full") -> tuple[LiveFeed, list[dict]]:
    feed = LiveFeed(level)
    seen: list[dict] = []
    feed.subscribe(seen.append)
    return feed, seen


def _turn(feed: LiveFeed, device: str | None = "sat1", text: str = "turn on the light") -> str:
    turn = feed.start_turn(conversation_id="c1", device_id=device, text=text)
    assert turn
    return turn


def test_off_builds_and_stores_nothing() -> None:
    feed, seen = _feed("off")
    assert not feed.enabled
    assert feed.start_turn(conversation_id="c", device_id="d", text="hi") is None
    feed.emit("x", "tool_call", name="light")
    assert seen == [] and len(feed._ring) == 0 and feed.seq == 0


def test_unknown_level_is_off() -> None:
    assert not LiveFeed("verbose").enabled


def test_summary_keeps_names_and_drops_speech_and_data() -> None:
    feed, seen = _feed("summary")
    turn = _turn(feed)
    feed.emit(turn, "tool_call", name="HassTurnOn", arguments={"entity_id": "light.x"})
    feed.emit(turn, "tool_result", name="HassTurnOn", ok=True, seconds=0.2, result="done")
    feed.emit(turn, "turn_finished", reply="Okay", seconds=1.2)
    started, call, result, finished = seen
    assert "text" not in started
    assert call["name"] == "HassTurnOn" and "arguments" not in call
    assert result["ok"] is True and result["seconds"] == 0.2 and "result" not in result
    assert "reply" not in finished and finished["seconds"] == 1.2


def test_full_redacts_secret_keys_and_patterns() -> None:
    out = redact(
        {"arguments": {"api_key": "abc", "nested": {"Authorization": "Bearer xyz"}, "ok": "fine"}},
        "full",
    )
    assert out["arguments"]["api_key"] == "[redacted]"
    assert out["arguments"]["nested"]["Authorization"] == "[redacted]"
    assert out["arguments"]["ok"] == "fine"
    text = "see https://u:p@host/x and " + "a1b2c3d4" * 5 + " and Bearer abc.def"
    cleaned = redact({"result": text}, "full")["result"]
    assert "u:p@" not in cleaned and "a1b2c3d4a1b2c3d4" not in cleaned
    assert "abc.def" not in cleaned and "host/x" in cleaned
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.c2lnbmF0dXJl"
    assert jwt not in redact({"result": f"t={jwt}"})["result"]


def test_plain_words_and_entity_ids_are_not_redacted() -> None:
    cleaned = redact({"result": "sensor.living_room_temperature_in_celsius_now is 21 degrees"})
    assert cleaned["result"].startswith("sensor.living_room_temperature_in_celsius_now")


def test_strings_are_capped() -> None:
    cleaned = redact({"result": "x " * 10_000, "text": "y " * 1000})
    assert len(cleaned["result"]) <= 2000
    assert len(cleaned["text"]) <= 400


def test_reasoning_keys_dropped_at_every_level() -> None:
    for level in ("summary", "full"):
        feed, seen = _feed(level)
        turn = _turn(feed)
        feed.emit(
            turn,
            "model_done",
            ok=True,
            reasoning="secret plan",
            thinking="hmm",
            reasoning_content="x",
            nested={"Thinking": "y", "keep": "z"},
        )
        done = seen[-1]
        blob = json.dumps(done).lower()
        assert "secret plan" not in blob and "hmm" not in blob
        assert not any("reason" in k or "think" in k for k in done)


def test_reply_delta_only_at_full_and_capped() -> None:
    feed, seen = _feed("summary")
    turn = _turn(feed)
    feed.emit(turn, "reply_delta", text="Hello there.")
    assert [e["type"] for e in seen] == ["turn_started"]

    feed, seen = _feed("full")
    turn = _turn(feed)
    sentence = ("word " * 78)[:390] + " ok."
    for _ in range(20):
        feed.emit(turn, "reply_delta", text=sentence)
    deltas = [e for e in seen if e["type"] == "reply_delta"]
    assert 1 <= len(deltas) <= MAX_TURN_DELTA_CHARS // 300
    assert sum(len(e["text"]) for e in deltas) <= MAX_TURN_DELTA_CHARS
    truncated = [e for e in seen if e["type"] == "truncated"]
    assert len(truncated) == 1 and truncated[0]["reason"] == "reply_delta"


def test_speaker_is_never_verified() -> None:
    feed, seen = _feed("full")
    turn = _turn(feed)
    feed.emit(turn, "speaker", speaker_verified=True, speaker_name="Mira", speaker_basis="voice_match")
    assert seen[-1]["speaker_verified"] is False
    feed.emit(turn, "turn_finished", reply="hi", speaker_name="Mira", speaker_verified=True)
    assert seen[-1]["speaker_verified"] is False
    feed.emit(turn, "speaker", speaker_basis="trusted")  # not a known basis
    # the turn is closed by turn_finished: nothing more is emitted
    assert seen[-1]["type"] == "turn_finished"


def test_unknown_speaker_basis_is_dropped() -> None:
    feed, seen = _feed("full")
    turn = _turn(feed)
    feed.emit(turn, "speaker", speaker_basis="trusted", speaker_name="X")
    assert seen[-1]["speaker_basis"] is None and seen[-1]["speaker_verified"] is False


def test_speaker_claim_basis_and_score() -> None:
    voice = speaker_claim(
        checked=True, identity_name="Mira", identity_person_id="person.mira", identity_score=0.81234
    )
    assert voice["speaker_basis"] == "voice_match" and voice["speaker_score"] == 0.812
    assert voice["speaker_verified"] is False and voice["speaker_checked"] is True
    login = speaker_claim(checked=False, login_name="Sam", login_person_id="person.sam")
    assert login["speaker_basis"] == "ha_login" and login["speaker_name"] == "Sam"
    assert "speaker_score" not in login and login["speaker_checked"] is False
    # voice match takes precedence over the login
    both = speaker_claim(checked=True, identity_name="Mira", login_name="Sam")
    assert both["speaker_basis"] == "voice_match" and both["speaker_name"] == "Mira"
    # voice ID ran but recognised nobody
    nobody = speaker_claim(checked=True)
    assert nobody["speaker_name"] is None and nobody["speaker_basis"] is None
    assert nobody["speaker_checked"] is True


def test_speaker_score_absent_in_summary() -> None:
    feed, seen = _feed("summary")
    turn = _turn(feed)
    feed.emit(turn, "speaker", **speaker_claim(checked=True, identity_name="Mira", identity_score=0.9))
    assert "speaker_score" not in seen[-1] and seen[-1]["speaker_name"] == "Mira"


def test_seq_strictly_increases_and_replay_is_bounded() -> None:
    feed = LiveFeed("summary")
    turn = _turn(feed)
    for i in range(60):
        feed.emit(turn, "tool_call", name=f"t{i}")
    replay: list[dict] = []
    feed.subscribe(replay.append, since_seq=10)
    seqs = [e["seq"] for e in replay]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    assert min(seqs) > 10 and len(replay) <= MAX_REPLAY
    fresh: list[dict] = []
    feed.subscribe(fresh.append)
    feed.emit(turn, "tool_call", name="later")
    assert fresh[0]["seq"] == feed.seq and fresh[0]["seq"] > seqs[-1]
    # no since_seq: no backlog
    nothing: list[dict] = []
    feed.subscribe(nothing.append)
    assert nothing == []


def test_replay_never_exceeds_the_ring_or_the_replay_cap() -> None:
    feed = LiveFeed("summary")
    for _ in range(RING_SIZE // 100 + 4):
        turn = _turn(feed)
        for i in range(99):
            feed.emit(turn, "tool_call", name=f"t{i}")
        feed.emit(turn, "turn_finished", seconds=0)
    assert len(feed._ring) == RING_SIZE
    replay: list[dict] = []
    feed.subscribe(replay.append, since_seq=0)
    assert len(replay) == MAX_REPLAY
    assert replay[-1]["seq"] == feed.seq


def test_device_filter() -> None:
    feed = LiveFeed("summary")
    a: list[dict] = []
    b: list[dict] = []
    feed.subscribe(a.append, device_id="kitchen")
    feed.subscribe(b.append)
    t1 = _turn(feed, device="kitchen")
    t2 = _turn(feed, device="office")
    feed.emit(t1, "tool_call", name="x")
    feed.emit(t2, "tool_call", name="y")
    assert {e["device"] for e in a} == {"kitchen"} and len(a) == 2
    assert {e["device"] for e in b} == {"kitchen", "office"}
    replay: list[dict] = []
    feed.subscribe(replay.append, device_id="office", since_seq=0)
    assert {e["device"] for e in replay} == {"office"}


def test_turn_event_cap_emits_one_truncated() -> None:
    feed, seen = _feed("summary")
    turn = _turn(feed)
    for i in range(MAX_TURN_EVENTS + 20):
        feed.emit(turn, "tool_call", name=f"t{i}")
    assert [e["type"] for e in seen].count("truncated") == 1
    assert len(seen) == MAX_TURN_EVENTS + 1
    feed.emit(turn, "turn_finished", seconds=1)
    assert seen[-1]["type"] == "turn_finished"


def test_a_raising_listener_is_isolated() -> None:
    feed = LiveFeed("summary")
    good: list[dict] = []

    def boom(_event: dict) -> None:
        raise RuntimeError("listener broke")

    feed.subscribe(boom)
    feed.subscribe(good.append)
    turn = _turn(feed)
    feed.emit(turn, "tool_call", name="x")
    assert [e["type"] for e in good] == ["turn_started", "tool_call"]


def test_unsubscribe_and_close() -> None:
    feed = LiveFeed("summary")
    seen: list[dict] = []
    unsub = feed.subscribe(seen.append)
    turn = _turn(feed)
    unsub()
    unsub()  # harmless twice
    feed.emit(turn, "tool_call", name="x")
    assert [e["type"] for e in seen] == ["turn_started"]
    other: list[dict] = []
    feed.subscribe(other.append)
    feed.close()
    feed.close()
    assert [e["type"] for e in other] == ["closed"]
    assert feed._listeners == [] and not feed.enabled
    feed.emit(turn, "tool_call", name="after")
    assert len(other) == 1


def test_close_of_an_off_feed_sends_nothing() -> None:
    feed, seen = _feed("off")
    feed.close()
    assert seen == []


def test_events_are_json_and_bounded() -> None:
    feed, seen = _feed("full")
    turn = _turn(feed)
    big = {f"k{i}": "v" * 390 for i in range(30)}
    feed.emit(turn, "tool_call", name="x", arguments=big)
    feed.emit(turn, "tool_result", name="x", ok=False, result=object())
    for event in seen:
        assert len(json.dumps(event).encode()) <= MAX_EVENT_BYTES
    assert seen[-2].get("clipped") is True


def test_events_carry_the_envelope() -> None:
    feed, seen = _feed("summary")
    turn = _turn(feed)
    event = seen[0]
    assert event["turn"] == turn and event["device"] == "sat1" and event["conversation"] == "c1"
    assert event["type"] == "turn_started" and event["seq"] == 1 and event["time"].endswith("+00:00")


def test_finished_turn_is_forgotten() -> None:
    feed, seen = _feed("summary")
    turn = _turn(feed)
    feed.emit(turn, "turn_finished", seconds=1)
    feed.emit(turn, "tool_call", name="late")
    assert seen[-1]["type"] == "turn_finished"


def test_emit_with_unknown_type_or_turn_is_ignored() -> None:
    feed, seen = _feed("summary")
    feed.emit(None, "tool_call", name="x")
    feed.emit("nope", "tool_call", name="x")
    turn = _turn(feed)
    feed.emit(turn, "reasoning_dump", text="x")
    assert [e["type"] for e in seen] == ["turn_started"]


def test_module_never_touches_disk_or_storage() -> None:
    src = Path(live_feed.__file__).read_text()
    assert "homeassistant" not in src
    assert "open(" not in src and "Store" not in src and "write_text" not in src


def test_the_option_is_off_by_default_and_the_levels_are_known() -> None:
    assert CONF_LIVE_FEED == "live_feed" and DEFAULT_LIVE_FEED == "off"
    assert live_feed.LIVE_LEVELS == ("off", "summary", "full")


@pytest.mark.parametrize("name", ["strings.json", "translations/en.json"])
def test_the_option_has_a_label_and_a_privacy_description(name: str) -> None:
    strings = json.loads((Path(integration.__file__).parent / name).read_text(encoding="utf-8"))
    for flow in ("config", "options"):
        step = strings[flow]["step"]["advanced"]
        assert step["data"][CONF_LIVE_FEED]
        description = step["data_description"][CONF_LIVE_FEED]
        assert "Off by default" in description and "memory only" in description
        assert "not a verified identity" in description


def test_the_option_is_a_dropdown_in_the_advanced_form() -> None:
    src = (Path(integration.__file__).parent / "config_flow" / "schemas.py").read_text()
    block = src.split("CONF_LIVE_FEED,\n                default=", 1)[1].split("CONF_TIMER_ANNOUNCE", 1)[0]
    assert "DEFAULT_LIVE_FEED" in block
    for level in live_feed.LIVE_LEVELS:
        assert f'"value": "{level}"' in block


# ── Epoch: a reloaded feed numbers its events from 1 again ───────────────────


def test_every_event_carries_the_feed_epoch_and_feeds_differ() -> None:
    a, seen_a = _feed("summary")
    b, seen_b = _feed("summary")
    _turn(a)
    _turn(b)
    assert seen_a[0]["epoch"] == a.epoch and seen_b[0]["epoch"] == b.epoch
    assert a.epoch and a.epoch != b.epoch
    a.close()
    assert seen_a[-1]["type"] == "closed" and seen_a[-1]["epoch"] == a.epoch


def test_a_resume_from_another_epoch_replays_this_feed_from_its_start() -> None:
    """After a reload the new feed's first events were emitted before the
    client could resubscribe; its old numbers must not hide them."""
    feed = LiveFeed("summary")
    turn = _turn(feed)
    feed.emit(turn, "tool_call", name="x")
    mine: list[dict] = []
    feed.subscribe(mine.append, since_seq=0, epoch=feed.epoch)
    assert [e["seq"] for e in mine] == [1, 2]
    # The old feed ended at seq 50; its number says nothing about this one.
    stale: list[dict] = []
    feed.subscribe(stale.append, since_seq=50, epoch="some-older-feed")
    assert [e["seq"] for e in stale] == [1, 2]
    assert {e["epoch"] for e in stale} == {feed.epoch}
    no_epoch: list[dict] = []
    feed.subscribe(no_epoch.append, since_seq=1)  # a client that sends none
    assert [e["seq"] for e in no_epoch] == [2]
    none: list[dict] = []
    feed.subscribe(none.append, epoch="some-older-feed")  # no since_seq: nothing
    assert none == []


def test_the_replay_for_another_epoch_is_bounded_and_filtered_by_device() -> None:
    feed = LiveFeed("summary")
    for i in range(live_feed.MAX_REPLAY + 50):
        turn = feed.start_turn(
            conversation_id=None, device_id="kitchen" if i % 2 else "office", text=None
        )
        feed.emit(turn, "turn_finished", ok=True, seconds=0.1)
    everything: list[dict] = []
    feed.subscribe(everything.append, since_seq=9999, epoch="old")
    assert len(everything) == live_feed.MAX_REPLAY
    seqs = [e["seq"] for e in everything]
    assert seqs == sorted(seqs) and seqs[-1] == feed.seq  # the most recent, in order
    office: list[dict] = []
    feed.subscribe(office.append, device_id="office", since_seq=9999, epoch="old")
    assert office and {e["device"] for e in office} == {"office"}
    assert len(office) <= live_feed.MAX_REPLAY


def test_events_between_a_close_and_the_resubscribe_are_replayed_once_listening() -> None:
    old = LiveFeed("summary")
    old.close()
    new = LiveFeed("summary")
    turn = _turn(new)
    new.emit(turn, "tool_call", name="x")  # the gap: nobody subscribed yet
    got: list[dict] = []
    unsub = new.subscribe(got.append, since_seq=old.seq, epoch=old.epoch)
    new.emit(turn, "tool_call", name="y")
    assert [e["seq"] for e in got] == [1, 2, 3]
    unsub()


# ── Secrets inside strings: JSON text and key=value text ─────────────────────

_SECRETS = ["hunter2-pw", "sk-live-9f8e7d", "s3cr3tvalue", "tok_abc_123", "dXNlcjpwYXNzd29yZA"]


def _no_secret(text: str) -> None:
    for secret in _SECRETS:
        assert secret not in text, (secret, text)


def test_stringified_json_is_parsed_and_its_secret_keys_masked() -> None:
    payload = json.dumps(
        {"user": "anna", "password": "hunter2-pw", "nested": {"apiKey": "sk-live-9f8e7d"}, "rows": [{"token": "tok_abc_123"}]}
    )
    out = redact({"result": payload})["result"]
    _no_secret(out)
    assert "anna" in out and "[redacted]" in out


def test_json_inside_json_inside_a_string_is_masked() -> None:
    inner = json.dumps({"client_secret": "s3cr3tvalue"})
    outer = json.dumps({"body": inner, "ok": True})
    _no_secret(redact({"result": outer})["result"])
    _no_secret(redact({"result": json.dumps([{"payload": outer}])})["result"])


def test_a_truncated_or_broken_json_string_still_has_its_pairs_masked() -> None:
    broken = '{"password": "hunter2-pw", "name": "x", "pad": "' + "y" * 5000
    _no_secret(redact({"result": broken})["result"])
    _no_secret(redact({"result": "{'password': 'hunter2-pw', 'a': 1"})["result"])


@pytest.mark.parametrize(
    "text",
    [
        "password=hunter2-pw",
        "password = hunter2-pw",
        "password: hunter2-pw",
        'login ok, "password": "hunter2-pw", next',
        "GET /x?user=anna&password=hunter2-pw&x=1",
        "api_key=sk-live-9f8e7d;other=1",
        "client_secret: 's3cr3tvalue'",
        "access_token=tok_abc_123",
        "Authorization: Basic dXNlcjpwYXNzd29yZA",
        "authorization=Bearer tok_abc_123",
        "curl -H 'Authorization: Basic dXNlcjpwYXNzd29yZA' http://x",
        "X-Api-Key: sk-live-9f8e7d",
        "wifiPassword=hunter2-pw",
    ],
)
def test_key_value_text_is_masked(text: str) -> None:
    out = redact({"result": text})["result"]
    _no_secret(out)
    assert "[redacted]" in out


def test_key_value_masking_keeps_the_rest_of_the_text() -> None:
    out = redact({"result": "user=anna&password=hunter2-pw&room=kitchen"})["result"]
    assert "user=anna" in out and "room=kitchen" in out and "hunter2-pw" not in out


def test_summary_level_still_drops_the_data_keys() -> None:
    out = redact({"result": '{"password": "hunter2-pw"}', "name": "x"}, "summary")
    assert out == {"name": "x"}


# ── Over-redaction: ordinary keys are not secrets ────────────────────────────


@pytest.mark.parametrize(
    "key",
    ["max_tokens", "tokens_used", "shopping_list", "mapping", "spinning", "passenger", "bypass",
     "author", "authority", "status_code", "zip_code", "country_code", "language_code",
     "sessions", "keyboard", "monkey", "turkey", "compass", "pinned", "encoded", "unicode"],
)
def test_ordinary_keys_are_not_redacted(key: str) -> None:
    assert redact({"arguments": {key: "plain value"}})["arguments"][key] == "plain value"


@pytest.mark.parametrize(
    "key",
    ["password", "Password", "passwd", "pwd", "user_password", "wifiPassword", "secret", "client_secret",
     "token", "access_token", "accessToken", "refresh-token", "api_key", "apiKey", "API_KEY", "x-api-key",
     "private_key", "secret_key", "Authorization", "auth", "auth_token", "bearer", "cookie", "Set-Cookie",
     "session_id", "pin", "pin_code", "user_pin", "alarm_code", "access_code", "code", "otp", "credentials",
     "passphrase", "passcode"],
)
def test_secret_keys_are_still_redacted(key: str) -> None:
    assert redact({"arguments": {key: "hunter2-pw"}})["arguments"][key] == "[redacted]"


def test_an_empty_or_boolean_secret_value_hides_nothing() -> None:
    out = redact({"arguments": {"password": "", "token": None, "pin": False, "code": "1234"}})["arguments"]
    assert out == {"password": "", "token": None, "pin": False, "code": "[redacted]"}


def test_text_that_only_mentions_the_words_is_left_alone() -> None:
    text = "The password manager is open and a token was not needed; status_code=200 for the author."
    assert redact({"result": text})["result"] == text
