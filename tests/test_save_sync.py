"""The annotation page sends the collector only the sentences a visit changed (save-sync-v1).

Why this exists: until 2026-12-30 the first save of every visit sent ALL of the annotator's
earlier sentences again (EXP-091: bursts of up to 100 saves, 28 seconds, in the pilot's event
trail), and a second tab holding an older copy would have written it over newer answers.

The page tests render the real gold_standard/app.py in COLLECTOR mode against a collector
that lives in this file's memory: `requests.Session.request` and `requests.get` are replaced for the
length of a test, the address ends in ".invalid", the sentences and ids are invented, and
the token is the word "test-token". Nothing is sent anywhere and
DATA/gold_standard/annotations/ must not change.

Since 2026-12-31 (page-speed-v1) they also hold that the page asks who the token belongs to
once per visit, not on every click, and keeps one connection open. That one test uses a real
server on 127.0.0.1.

Run:  .venv-ml\\Scripts\\python.exe tests\\test_save_sync.py
"""
from __future__ import annotations

import copy
import os
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gold_standard import save_sync as S                                    # noqa: E402

APP = ROOT / "gold_standard" / "app.py"
ANN_DIR = ROOT / "DATA" / "gold_standard" / "annotations"
URL = "http://collector.test.invalid"
TEXTS = ["Develop web applications with a small team.",
         "Write unit tests for every new feature.",
         "We offer a friendly office and free lunch.",
         "Menguasai dasar basis data relasional.",
         "Mampu bekerja sama dengan tim lintas fungsi.",
         "Maintain the build pipeline of the product.",
         "Apply before the end of the month."]
IDS = [f"u-0123456789abcd{n:02x}#{n + 1:03d}" for n in range(len(TEXTS))]


class Skip(Exception):
    pass


def _span(text: str, label: str = "SH") -> dict:
    return {"span_text": text, "start_char": 0, "end_char": len(text), "label": label,
            "confidence": 4, "flag": "", "parent_span_id": "", "note": ""}


def _record(k: int, has5: str = "YA") -> dict:
    """A record as the page itself stores it: all five keys."""
    spans = [_span(TEXTS[k].split()[0])] if has5 == "YA" else []
    return {"relevance": "RELEVANT", "has_5tag": has5, "flag": "", "note": "", "spans": spans}


# ------------------------------------------------------------------ the two functions
def test_nothing_is_sent_right_after_the_visit_loads():
    ann = {IDS[k]: _record(k) for k in range(5)}
    synced = S.snapshot(ann)
    assert S.changed(ann, synced) == []
    assert synced == ann and all(synced[s] is not ann[s] for s in ann)       # a copy, not the same


def test_only_the_sentence_that_changed_is_sent():
    ann = {IDS[k]: _record(k) for k in range(5)}
    synced = S.snapshot(ann)
    ann[IDS[1]]["has_5tag"] = "TIDAK"                       # an answer changed in place
    assert S.changed(ann, synced) == [IDS[1]]
    ann[IDS[3]]["spans"].append(_span("dasar", "KN"))       # a span added in place
    assert S.changed(ann, synced) == [IDS[1], IDS[3]]
    ann[IDS[0]]["spans"].pop()                              # a span removed
    ann[IDS[5]] = _record(5)                                # a sentence judged for the first time
    assert S.changed(ann, synced) == [IDS[0], IDS[1], IDS[3], IDS[5]]
    for sid in S.changed(ann, synced):                      # ... and once sent, nothing is left
        synced[sid] = S.copy_of(ann[sid])
    assert S.changed(ann, synced) == []


def test_an_empty_copy_sends_everything_and_meta_is_never_sent():
    ann = {IDS[k]: _record(k) for k in range(3)}
    ann["_meta"] = {"annotator": "AV"}
    assert S.changed(ann, {}) == IDS[:3] and S.changed(ann, None) == IDS[:3]
    assert "_meta" not in S.snapshot(ann)
    assert S.changed({}, {}) == [] and S.snapshot(None) == {}


def test_the_same_answers_in_another_key_order_are_not_a_change():
    rec = _record(0)
    again = {k: rec[k] for k in reversed(list(rec))}
    assert S.changed({IDS[0]: again}, S.snapshot({IDS[0]: rec})) == []


def test_the_page_takes_the_copy_at_load_and_marks_a_sentence_only_after_it_was_sent():
    src = APP.read_text(encoding="utf-8")
    assert "from gold_standard import save_sync" in src
    load = src.index("st.session_state.ann = load_ann(split, code)")
    assert "save_sync.snapshot(st.session_state.ann)" in src[load:load + 600]
    body = src[src.index("def save_ann("):src.index("ANN_DIR.mkdir(parents=True")]
    assert "save_sync.changed(data, synced)" in body
    assert body.index('_api("PUT"') < body.index("synced[sid] = save_sync.copy_of(rec)")
    # the old test for a change, which compared with a copy that started empty, is gone
    assert 'st.session_state.get("_synced", {}).get(sid) != rec' not in src


# ------------------------------------------------------------------ the page itself
class _Answer:
    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        return None

    def json(self):
        return copy.deepcopy(self._body)


class _Collector:
    """What the page needs of the collector, in memory. `puts` is the trail of saves."""

    def __init__(self, stored: dict):
        self.store = copy.deepcopy(stored)
        self.puts: list[str] = []
        self.calls: list[str] = []
        self.fail_next_put = False
        self.refuse_token = False

    def rows(self) -> list[dict]:
        return [{"sample_order": n + 1, "sentence_id": IDS[n], "posting_id": IDS[n].split("#")[0],
                 "country_iso": "ID", "site": "contoh", "posting_language": "en",
                 "quarter": "2026Q4", "previous_sentence": "", "sentence_text": TEXTS[n],
                 "next_sentence": ""} for n in range(len(TEXTS))]

    def request(self, method, url, **kw):
        assert url.startswith(URL), url
        assert kw.get("headers", {}).get("Authorization") == "Bearer test-token"
        path = url[len(URL):]
        self.calls.append(f"{method} /{path.split('/')[1]}")
        if self.refuse_token:
            raise ConnectionError("401 unknown token (made up by the test)")
        if method == "GET" and path == "/me":
            return _Answer({"annotator": "AV", "split": "practice_10", "admin": False})
        if method == "GET" and path == "/annotations":
            return _Answer(self.store)
        if method == "PUT" and path.startswith("/annotations/"):
            if self.fail_next_put:
                self.fail_next_put = False
                raise ConnectionError("the collector did not answer (made up by the test)")
            sid = unquote(path[len("/annotations/"):])
            assert sid in IDS, sid
            self.store[sid] = copy.deepcopy(kw["json"])
            self.puts.append(sid)
            return _Answer({"ok": True})
        raise AssertionError(f"unexpected request {method} {path}")

    def get(self, url, **kw):
        assert url == f"{URL}/sentences", url
        return _Answer({"rows": self.rows()})


class _Visit:
    """Collector mode for the length of a `with`: the patched `requests`, the environment."""

    def __init__(self, stored: dict):
        self.collector = _Collector(stored)

    def __enter__(self):
        try:
            import requests
            from streamlit.testing.v1 import AppTest                         # noqa: F401
        except ImportError as e:
            raise Skip(f"needs streamlit and requests: {e}")
        if os.environ.get("GS_API_TOKEN"):
            raise Skip("GS_API_TOKEN is set: never run the page with it")
        self._requests = requests
        self._old = (requests.Session.request, requests.get, os.environ.get("GS_API_URL"))
        self._before = _snapshot()
        requests.Session.request = lambda _s, method, url, **kw: self.collector.request(
            method, url, **kw)
        requests.get = self.collector.get
        os.environ["GS_API_URL"] = URL
        return self

    def __exit__(self, *exc):
        self._requests.Session.request, self._requests.get = self._old[0], self._old[1]
        if self._old[2] is None:
            os.environ.pop("GS_API_URL", None)
        else:
            os.environ["GS_API_URL"] = self._old[2]
        assert _snapshot() == self._before, "the page test changed DATA/gold_standard/annotations/"
        return False

    def tab(self, go_to_first: bool = True):
        """A new visit: the page loads the annotator's answers from the collector."""
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(APP), default_timeout=60)
        at.query_params["token"] = "test-token"
        at.run()
        assert not at.exception, at.exception
        last = max((n for n, s in enumerate(IDS) if s in self.collector.store), default=0)
        assert _on(at, last + 1), [h.value for h in at.subheader]    # where the work stopped
        if go_to_first and last:
            at.number_input[0].set_value(1).run()
            assert _on(at, 1) and not at.exception
        return at


def _on(at, n: int) -> bool:
    return any(h.value == f"Kalimat {n} dari {len(TEXTS)}" for h in at.subheader)


def _snapshot() -> dict:
    if not ANN_DIR.is_dir():
        return {}
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in ANN_DIR.iterdir()}


def _click(at, label: str):
    """Press a button of the page. The test harness (not a browser) can keep buttons of the
    sentence shown before when the new sentence has fewer elements; they are the same widget,
    and an unpressed copy would cancel the press, so every copy is pressed."""
    found = [b for b in at.button if b.label == label]
    assert found, [b.label for b in at.button]
    for b in found:
        b.click()
    at.run()
    return at


def _stored_five() -> dict:
    return {IDS[k]: _record(k, "TIDAK" if k == 2 else "YA") for k in range(5)}


def test_walking_past_answered_sentences_sends_nothing():
    with _Visit(_stored_five()) as v:
        at = v.tab()
        for n in range(3):                               # sentences 1, 2 and 3 are left unchanged
            _click(at, "Berikutnya ⟶")
            assert not at.exception, at.exception
            assert any(h.value == f"Kalimat {n + 2} dari {len(TEXTS)}" for h in at.subheader)
        _click(at, "💾 Simpan kalimat")                   # sentence 4, unchanged too
        assert not at.exception, at.exception
        assert v.collector.puts == [], v.collector.puts
        assert v.collector.store == _stored_five()


def test_a_changed_answer_sends_that_one_sentence():
    with _Visit(_stored_five()) as v:
        at = v.tab()
        _click(at, "Berikutnya ⟶")                       # to sentence 2
        at.radio(key=f"has5::AV::{IDS[1]}").set_value("TIDAK").run()
        _click(at, "💾 Simpan kalimat")
        assert not at.exception, at.exception
        assert v.collector.puts == [IDS[1]], v.collector.puts
        want = _stored_five()
        want[IDS[1]]["has_5tag"] = "TIDAK"
        assert v.collector.store == want
        _click(at, "💾 Simpan kalimat")                   # saving again sends nothing more
        assert v.collector.puts == [IDS[1]], v.collector.puts


def test_a_first_answer_on_a_new_sentence_sends_only_that_sentence():
    with _Visit(_stored_five()) as v:
        at = v.tab()
        for _ in range(5):
            _click(at, "Berikutnya ⟶")                   # to sentence 6, not judged yet
        assert any(h.value == f"Kalimat 6 dari {len(TEXTS)}" for h in at.subheader)
        at.radio(key=f"rel::AV::{IDS[5]}").set_value("NON_RELEVANT").run()
        at.radio(key=f"has5::AV::{IDS[5]}").set_value("TIDAK").run()
        _click(at, "Berikutnya ⟶")
        assert not at.exception, at.exception
        assert v.collector.puts == [IDS[5]], v.collector.puts
        assert v.collector.store[IDS[5]] == {"relevance": "NON_RELEVANT", "has_5tag": "TIDAK",
                                             "flag": "", "note": ""}
        assert {s: v.collector.store[s] for s in IDS[:5]} == _stored_five()


def test_a_second_tab_with_an_older_copy_does_not_undo_newer_answers():
    with _Visit(_stored_five()) as v:
        old_tab, new_tab = v.tab(), v.tab()              # both hold the same five answers
        new_tab.radio(key=f"has5::AV::{IDS[0]}").set_value("TIDAK").run()
        _click(new_tab, "💾 Simpan kalimat")              # sentence 1 changed in the new tab
        assert v.collector.puts == [IDS[0]] and v.collector.store[IDS[0]]["has_5tag"] == "TIDAK"
        _click(old_tab, "Berikutnya ⟶")                  # the old tab still shows YA on sentence 1
        old_tab.radio(key=f"has5::AV::{IDS[1]}").set_value("TIDAK").run()
        _click(old_tab, "💾 Simpan kalimat")              # ... and changes sentence 2
        assert not old_tab.exception, old_tab.exception
        assert v.collector.puts == [IDS[0], IDS[1]], v.collector.puts
        assert v.collector.store[IDS[0]]["has_5tag"] == "TIDAK", "the old tab undid sentence 1"
        assert v.collector.store[IDS[1]]["has_5tag"] == "TIDAK"


def test_a_save_that_failed_goes_again_with_the_next_save():
    with _Visit(_stored_five()) as v:
        at = v.tab()
        at.radio(key=f"has5::AV::{IDS[0]}").set_value("TIDAK").run()
        v.collector.fail_next_put = True
        _click(at, "💾 Simpan kalimat")
        assert not at.exception, at.exception             # a message, not a stack trace
        assert _not_saved(at), "the page hid a save that did not arrive"
        assert not at.success, [s.value for s in at.success]
        assert v.collector.puts == [] and v.collector.store[IDS[0]]["has_5tag"] == "YA"
        _click(at, "💾 Simpan kalimat")                   # the collector answers again
        assert not at.exception, at.exception
        assert v.collector.puts == [IDS[0]], v.collector.puts
        assert v.collector.store[IDS[0]]["has_5tag"] == "TIDAK"


def _not_saved(at) -> bool:
    return any("belum tersimpan" in e.value for e in at.error)


def test_a_failed_save_keeps_the_sentence_open_and_the_answers_on_screen():
    for leave in ("next", "jump"):
        with _Visit(_stored_five()) as v:
            at = v.tab()
            at.radio(key=f"has5::AV::{IDS[0]}").set_value("TIDAK").run()
            v.collector.fail_next_put = True
            if leave == "next":
                _click(at, "Berikutnya ⟶")
            else:
                at.number_input[0].set_value(3).run()
            assert _not_saved(at) and at.session_state["idx"] == 0
            assert at.session_state["ann"][IDS[0]]["has_5tag"] == "TIDAK"
            _click(at, "Coba lagi")
            assert not at.exception and not _not_saved(at)
            if leave == "next":                          # still here, with the answer as given
                assert at.radio(key=f"has5::AV::{IDS[0]}").value == "TIDAK"
                _click(at, "Berikutnya ⟶")
            assert v.collector.puts == [IDS[0]], v.collector.puts
            assert v.collector.store[IDS[0]]["has_5tag"] == "TIDAK"
            assert at.session_state["idx"] == (1 if leave == "next" else 2)


def test_a_span_whose_save_failed_is_not_added_twice():
    with _Visit(_stored_five()) as v:
        at = v.tab()
        n = at.session_state["pills_nonce"]
        at.session_state[f"pills::{IDS[0]}::{n}"] = [1, 2]
        at.selectbox(key=f"label::{n}").set_value("KN")
        at.selectbox(key=f"conf::{n}").set_value(4).run()
        v.collector.fail_next_put = True
        _click(at, "➕ Tambah span")
        assert _not_saved(at)
        _click(at, "Coba lagi")
        assert not at.session_state[f"pills::{IDS[0]}::{n + 1}"]        # nothing left selected
        _click(at, "💾 Simpan kalimat")
        assert not at.exception, at.exception
        assert [s["label"] for s in v.collector.store[IDS[0]]["spans"]] == ["SH", "KN"]


def test_a_visit_opens_on_the_last_sentence_that_has_an_answer():
    with _Visit(_stored_five()) as v:
        at = v.tab(go_to_first=False)
        assert _on(at, 5) and at.number_input[0].value == 5
        assert at.radio(key=f"has5::AV::{IDS[4]}").value == "YA"       # with the stored answer
        _click(at, "Berikutnya ⟶")
        assert _on(at, 6)
        _click(at, "⟵ Sebelumnya")
        _click(at, "⟵ Sebelumnya")
        assert _on(at, 4) and v.collector.puts == []       # moving about is free afterwards
    with _Visit({}) as v:
        assert _on(v.tab(), 1)                             # nothing answered yet: sentence 1
    with _Visit({IDS[-1]: _record(6)}) as v:
        assert _on(v.tab(go_to_first=False), len(IDS))     # the last one of all


# ------------------------------------------------------------------ page-speed-v1
def test_the_page_asks_who_the_token_is_once_per_visit():
    with _Visit(_stored_five()) as v:
        at = v.tab()
        assert v.collector.calls == ["GET /me", "GET /annotations"], v.collector.calls
        v.collector.calls.clear()
        at.radio(key=f"has5::AV::{IDS[0]}").set_value("TIDAK").run()
        assert v.collector.calls == [], v.collector.calls       # an answer: no call at all
        _click(at, "Berikutnya ⟶")
        assert v.collector.calls == ["PUT /annotations"], v.collector.calls
        v.tab()                                                  # another visit asks for itself
        assert v.collector.calls.count("GET /me") == 1


def test_an_access_check_that_failed_is_asked_again_and_a_new_token_too():
    from streamlit.testing.v1 import AppTest
    with _Visit(_stored_five()) as v:
        v.collector.refuse_token = True
        at = AppTest.from_file(str(APP), default_timeout=60)
        at.query_params["token"] = "test-token"
        at.run()
        assert at.error and not at.subheader                     # refused: no sentence is shown
        v.collector.refuse_token = False
        at.run()
        assert not at.error and at.subheader
        at.session_state["_who"] = ("another-token", {"annotator": "AI", "split": "pilot_100"})
        at.run()                                                 # kept for another token: not used
        assert v.collector.calls.count("GET /me") == 3
        assert at.session_state["ann_code"] == "AV"


def test_one_connection_is_kept_and_a_dropped_one_loses_no_save():
    """The real `requests` against a real server on this computer, which closes the
    connection in the middle of the first save without an answer."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError as e:
        raise Skip(str(e))
    if os.environ.get("GS_API_TOKEN"):
        raise Skip("GS_API_TOKEN is set: never run the page with it")
    col, peers, drop = _Collector(_stored_five()), [], [True]

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _do(self):
            peers.append((self.command, self.path.split("/")[1], self.client_address[1]))
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.command == "PUT" and drop:
                drop.pop()
                self.close_connection = True
                return
            if self.path == "/sentences":
                out = {"rows": col.rows()}
            else:
                out = col.request(self.command, URL + self.path, json=json.loads(body or "null"),
                                  headers={"Authorization": self.headers["Authorization"]}).json()
            raw = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        do_GET = do_PUT = _do

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    old, before = os.environ.get("GS_API_URL"), _snapshot()
    os.environ["GS_API_URL"] = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        at = AppTest.from_file(str(APP), default_timeout=60)
        at.query_params["token"] = "test-token"
        at.run()
        assert not at.exception and not at.error, (at.exception, at.error)
        for k in (0, 1, 3):
            at.number_input[0].set_value(k + 1).run()
            at.radio(key=f"has5::AV::{IDS[k]}").set_value("TIDAK").run()
            _click(at, "💾 Simpan kalimat")
            assert not at.exception and not at.error, (at.exception, at.error)
        assert col.puts == [IDS[0], IDS[1], IDS[3]], col.puts
        me, first = [p for c, w, p in peers if w == "me"], [p for c, w, p in peers if c == "PUT"]
        assert len(me) == 1 and first[0] == me[0], peers          # the kept connection ...
        assert len(first) == 4 and len(set(first[1:])) == 1, peers    # ... and one new one after
    finally:
        srv.shutdown()
        srv.server_close()
        os.environ.pop("GS_API_URL", None)
        if old is not None:
            os.environ["GS_API_URL"] = old
    assert _snapshot() == before


def _run_standalone() -> None:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed, skipped = [], []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Skip as e:
            skipped.append(name)
            print(f"SKIP  {name}: {e}")
        except Exception as e:                                    # noqa: BLE001
            failed.append(name)
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - len(failed) - len(skipped)}/{len(tests)} passed"
          + (f", {len(skipped)} skipped" if skipped else ""))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    _run_standalone()
