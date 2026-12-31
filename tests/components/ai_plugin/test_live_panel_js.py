"""The panel's live subscription, run for real under Node with a fake connection.

The panel is one plain web component with no build step, so these tests load
the shipped file into Node with a few browser stubs and drive its live-feed
methods the way the page does. They are skipped when Node is not installed;
the static checks in ``test_live_events.py`` still run.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

_PANEL = (
    Path(__file__).parents[3]
    / "custom_components"
    / "ai_plugin"
    / "panel"
    / "frontend"
    / "ai-plugin-panel.js"
)

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")

_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
let Panel;
class HTMLElement {
  attachShadow() { this.shadowRoot = { getElementById() { return null; } }; return this.shadowRoot; }
  toggleAttribute() {}
  dispatchEvent() {}
  get isConnected() { return this._on !== false; }
}
Object.assign(globalThis, {
  HTMLElement,
  customElements: { get() {}, define(_n, c) { Panel = c; } },
  document: { visibilityState: "visible", addEventListener() {}, removeEventListener() {} },
  localStorage: { getItem() { return null; }, setItem() {} },
});
vm.runInThisContext(fs.readFileSync(process.argv[2], "utf8"));

// Like home-assistant-js-websocket: after a reconnect it sends the very same
// message object again and keeps the same callback; the callback never sees
// the result. conn.reconnect(sub) returns what goes over the wire that time.
function makeConn(onSubscribe) {
  const conn = { subs: [], wire: [] };
  conn.reconnect = (sub) => { const sent = JSON.parse(JSON.stringify(sub.msg)); conn.wire.push(sent); return sent; };
  conn.subscribeMessage = async (cb, msg) => {
    const sub = { cb, msg, sent: JSON.parse(JSON.stringify(msg)), unsubbed: 0 };
    conn.subs.push(sub);
    if (onSubscribe) onSubscribe(sub);
    return () => { sub.unsubbed++; return Promise.resolve(); };
  };
  return conn;
}
function makePanel(conn) {
  const p = new Panel();
  p._hass = { user: { is_admin: true }, connection: conn };
  p._entryId = "e1";
  p._status = { live_feed: "summary" };
  p._loadAll = async () => {};
  return p;
}
const ev = (seq, type, extra = {}) => ({ seq, type, turn: "t" + seq, epoch: "A", ...extra });
const switchEntry = (p, id) => p._onInput({ target: { dataset: { act: "entry" }, value: id } }, true);
const out = {};

(async () => {
  // 1. The feed reloads: a new feed numbers its events from 1 again.
  {
    const conn = makeConn();
    const p = makePanel(conn);
    await p._liveStart();
    const [s1] = conn.subs;
    s1.cb(ev(1, "turn_started", { text: "before" }));
    s1.cb(ev(2, "tool_call", { turn: "t1", name: "x" }));
    s1.cb({ seq: 3, type: "closed", epoch: "A" });
    await p._liveStart(); // what the 5 s tick does
    const s2 = conn.subs[1];
    s2.cb(ev(1, "turn_started", { epoch: "B", turn: "n1", text: "after reload" }));
    out.reload = {
      subs: conn.subs.length,
      closedUnsubbed: s1.unsubbed,
      texts: (p._liveTurns || []).map((t) => t.text),
      resumeMsg: s2 ? s2.sent : null,
    };
  }
  // 2. Same feed, reconnected: events already shown are not shown twice.
  {
    const conn = makeConn();
    const p = makePanel(conn);
    await p._liveStart();
    const [s1] = conn.subs;
    s1.cb(ev(1, "turn_started", { text: "one" }));
    s1.cb(ev(2, "tool_call", { turn: "t1", name: "x" }));
    p._liveStop();
    await p._liveStart();
    const s2 = conn.subs[1];
    s2.cb(ev(2, "tool_call", { turn: "t1", name: "x" }));
    s2.cb(ev(3, "tool_call", { turn: "t1", name: "y" }));
    out.resume = {
      unsubbed: s1.unsubbed,
      msg: s2.sent,
      lines: p._liveTurns[0].lines.map((l) => l.name),
    };
  }
  // 3. Switching entries drops the old subscription and everything it showed.
  {
    const conn = makeConn();
    const p = makePanel(conn);
    await p._liveStart();
    const [s] = conn.subs;
    s.cb(ev(5, "turn_started", { text: "old entry" }));
    switchEntry(p, "e2");
    s.cb(ev(6, "turn_started", { text: "late from old entry" }));
    out.entry = {
      unsubbed: s.unsubbed,
      seq: p._liveSeq || 0,
      turns: (p._liveTurns || []).length,
      id: p._entryId,
    };
    await p._liveStart();
    out.entry.next = conn.subs[1] ? conn.subs[1].sent : null;
  }
  // 4. Switching while the subscribe call is still in flight.
  {
    let release;
    const conn = { subs: [] };
    conn.subscribeMessage = (cb, msg) =>
      new Promise((resolve) => {
        const sub = { cb, msg, unsubbed: 0 };
        conn.subs.push(sub);
        release = () => resolve(() => { sub.unsubbed++; return Promise.resolve(); });
      });
    const p = makePanel(conn);
    const started = p._liveStart();
    switchEntry(p, "e2");
    release();
    await started;
    out.inflight = { unsubbed: conn.subs[0].unsubbed, holds: !!p._liveUnsub };
  }
  // 5. "closed" arrives before the subscribe call returns.
  {
    const conn = makeConn((sub) => sub.cb({ seq: 9, type: "closed", epoch: "A" }));
    const p = makePanel(conn);
    await p._liveStart();
    out.early = { unsubbed: conn.subs[0].unsubbed, holds: !!p._liveUnsub };
  }
  // 6. Leaving the page and coming back keeps one subscription at a time.
  {
    const conn = makeConn();
    const p = makePanel(conn);
    await p._liveStart();
    await p._liveStart();
    p._liveStop();
    p._liveStop();
    out.stop = { subs: conn.subs.length, unsubbed: conn.subs[0].unsubbed };
  }
  // 7. The socket drops and the library resubscribes with the original message.
  {
    const conn = makeConn();
    const p = makePanel(conn);
    await p._liveStart();
    const [s] = conn.subs;
    out.first = s.sent;
    s.cb(ev(1, "turn_started", { text: "one" }));
    s.cb(ev(2, "tool_call", { turn: "t1", name: "x" }));
    const again = conn.reconnect(s); // events 3..4 happen while it is down
    s.cb(ev(2, "tool_call", { turn: "t1", name: "x" })); // replay overlaps: no repeat
    s.cb(ev(3, "tool_call", { turn: "t1", name: "y" }));
    s.cb(ev(4, "tool_call", { turn: "t1", name: "z" }));
    const third = conn.reconnect(s);
    out.reconnect = { again, third, lines: p._liveTurns[0].lines.map((l) => l.name), subs: conn.subs.length };
  }
  // 8. The feed was reloaded while the socket was down: the replay of the new
  //    feed starts at 1 and replaces what was shown.
  {
    const conn = makeConn();
    const p = makePanel(conn);
    await p._liveStart();
    const [s] = conn.subs;
    s.cb(ev(7, "turn_started", { text: "old feed" }));
    conn.reconnect(s);
    s.cb(ev(1, "turn_started", { epoch: "B", turn: "n1", text: "gap event" }));
    s.cb(ev(2, "turn_finished", { epoch: "B", turn: "n1", ok: true }));
    const next = conn.reconnect(s);
    out.newfeed = { texts: p._liveTurns.map((t) => t.text), next };
  }
  // 9. A late event of a released subscription does not touch the next one.
  {
    const conn = makeConn();
    const p = makePanel(conn);
    await p._liveStart();
    const [s1] = conn.subs;
    s1.cb(ev(1, "turn_started", { text: "one" }));
    p._liveStop();
    await p._liveStart();
    s1.cb(ev(2, "turn_started", { turn: "late", text: "late" })); // was on the wire
    const s2 = conn.subs[1];
    s2.cb(ev(2, "turn_started", { turn: "real", text: "real" }));
    out.late = { texts: p._liveTurns.map((t) => t.text), seq: p._liveSeq };
  }
  // 10. Stopped (the feed went off) while the subscribe is in flight.
  {
    let release;
    const conn = { subs: [] };
    conn.subscribeMessage = (cb, msg) =>
      new Promise((resolve) => {
        const sub = { cb, msg, unsubbed: 0 };
        conn.subs.push(sub);
        release = () => resolve(() => { sub.unsubbed++; return Promise.resolve(); });
      });
    const p = makePanel(conn);
    const started = p._liveStart();
    p._liveStop();
    // Events already on the wire for the stopped subscribe must not be shown.
    conn.subs[0].cb(ev(1, "turn_started", { text: "after stop" }));
    release();
    await started;
    conn.subs[0].cb(ev(2, "turn_started", { text: "after release" }));
    out.stopinflight = {
      unsubbed: conn.subs[0].unsubbed,
      holds: !!p._liveUnsub,
      turns: (p._liveTurns || []).length,
      seq: p._liveSeq || 0,
    };
  }
  // 11. A closed feed is reopened by the refresh tick on any tab, not only Core.
  {
    const conn = makeConn();
    const p = makePanel(conn);
    p._tab = "voice";
    await p._liveStart();
    conn.subs[0].cb({ seq: 1, type: "closed", epoch: "A" });
    await p._tick();
    const s2 = conn.subs[1];
    if (s2) s2.cb(ev(1, "turn_started", { epoch: "B", text: "after reload" }));
    await p._tick(); // already connected: no third subscription
    out.othertab = {
      subs: conn.subs.length,
      closedUnsubbed: conn.subs[0].unsubbed,
      texts: (p._liveTurns || []).map((t) => t.text),
    };
  }
  // 12. The tick on another tab does not subscribe when the feed is off.
  {
    const conn = makeConn();
    const p = makePanel(conn);
    p._tab = "voice";
    p._status = { live_feed: "off" };
    await p._tick();
    out.offtab = { subs: conn.subs.length };
  }
  console.log(JSON.stringify(out));
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> dict:
    script = tmp_path_factory.mktemp("panel") / "harness.js"
    script.write_text(_HARNESS, encoding="utf-8")
    done = subprocess.run(
        ["node", str(script), str(_PANEL)], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_a_reloaded_feed_restarts_the_numbering_and_is_shown(run) -> None:
    got = run["reload"]
    assert got["texts"][0] == "after reload", got
    assert got["subs"] == 2


def test_a_closed_feed_releases_its_subscription(run) -> None:
    assert run["reload"]["closedUnsubbed"] == 1


def test_a_reconnect_to_the_same_feed_resumes_without_repeats(run) -> None:
    got = run["resume"]
    assert got["unsubbed"] == 1
    assert got["msg"]["since_seq"] == 2 and got["msg"]["epoch"] == "A"
    assert got["lines"] == ["x", "y"]


def test_switching_entries_unsubscribes_and_forgets_the_old_one(run) -> None:
    got = run["entry"]
    assert got["unsubbed"] == 1
    assert got["id"] == "e2"
    assert got["seq"] == 0 and got["turns"] == 0
    assert got["next"]["entry_id"] == "e2"
    assert got["next"]["since_seq"] == 0 and "epoch" not in got["next"]


def test_switching_during_a_subscribe_still_releases_it(run) -> None:
    assert run["inflight"] == {"unsubbed": 1, "holds": False}


def test_a_closed_before_the_subscribe_returned_is_released(run) -> None:
    assert run["early"] == {"unsubbed": 1, "holds": False}


def test_stopping_twice_unsubscribes_once(run) -> None:
    assert run["stop"] == {"subs": 1, "unsubbed": 1}


def test_the_first_subscribe_asks_for_the_bounded_replay_from_the_start(run) -> None:
    assert run["first"] == {"type": "ai_plugin/live/subscribe", "entry_id": "e1", "since_seq": 0}


def test_the_message_the_library_resends_carries_the_latest_cursor(run) -> None:
    got = run["reconnect"]
    assert got["again"]["since_seq"] == 2 and got["again"]["epoch"] == "A"
    assert got["third"]["since_seq"] == 4 and got["third"]["epoch"] == "A"
    assert got["lines"] == ["x", "y", "z"]
    assert got["subs"] == 1  # the panel never subscribes twice for a reconnect


def test_a_feed_reloaded_during_an_outage_replaces_what_was_shown(run) -> None:
    got = run["newfeed"]
    assert got["texts"] == ["gap event"]
    assert got["next"]["since_seq"] == 2 and got["next"]["epoch"] == "B"


def test_a_late_event_of_a_released_subscription_is_ignored(run) -> None:
    assert run["late"] == {"texts": ["real", "one"], "seq": 2}


def test_stopping_during_a_subscribe_still_releases_it(run) -> None:
    assert run["stopinflight"]["unsubbed"] == 1 and run["stopinflight"]["holds"] is False


def test_events_of_a_stopped_pending_subscribe_are_not_accepted(run) -> None:
    assert run["stopinflight"] == {"unsubbed": 1, "holds": False, "turns": 0, "seq": 0}


def test_a_closed_feed_is_reopened_on_any_tab(run) -> None:
    got = run["othertab"]
    assert got["subs"] == 2 and got["closedUnsubbed"] == 1
    assert got["texts"] == ["after reload"]


def test_the_tick_on_another_tab_respects_the_feed_being_off(run) -> None:
    assert run["offtab"] == {"subs": 0}
