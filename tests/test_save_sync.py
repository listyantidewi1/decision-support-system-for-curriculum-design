"""The annotation page sends the collector only the sentences a visit changed (save-sync-v1).

Why this exists: until 2026-12-30 the first save of every visit sent ALL of the annotator's
earlier sentences again (EXP-091: bursts of up to 100 saves, 28 seconds, in the pilot's event
trail), and a second tab holding an older copy would have written it over newer answers.

The page tests render the real gold_standard/app.py in COLLECTOR mode against a collector
that lives in this file's memory: `requests.request` and `requests.get` are replaced for the
length of a test, the address ends in ".invalid", the sentences and ids are invented, and
the token is the word "test-token". Nothing is sent anywhere and
DATA/gold_standard/annotations/ must not change.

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
        self.fail_next_put = False

    def rows(self) -> list[dict]:
        return [{"sample_order": n + 1, "sentence_id": IDS[n], "posting_id": IDS[n].split("#")[0],
                 "country_iso": "ID", "site": "contoh", "posting_language": "en",
                 "quarter": "2026Q4", "previous_sentence": "", "sentence_text": TEXTS[n],
                 "next_sentence": ""} for n in range(len(TEXTS))]

    def request(self, method, url, **kw):
        assert url.startswith(URL), url
        assert kw.get("headers", {}).get("Authorization") == "Bearer test-token"
        path = url[len(URL):]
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
        self._old = (requests.request, requests.get, os.environ.get("GS_API_URL"))
        self._before = _snapshot()
        requests.request, requests.get = self.collector.request, self.collector.get
        os.environ["GS_API_URL"] = URL
        return self

    def __exit__(self, *exc):
        self._requests.request, self._requests.get = self._old[0], self._old[1]
        if self._old[2] is None:
            os.environ.pop("GS_API_URL", None)
        else:
            os.environ["GS_API_URL"] = self._old[2]
        assert _snapshot() == self._before, "the page test changed DATA/gold_standard/annotations/"
        return False

    def tab(self):
        """A new visit: the page loads the annotator's answers from the collector."""
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(APP), default_timeout=60)
        at.query_params["token"] = "test-token"
        at.run()
        assert not at.exception, at.exception
        assert any(h.value == f"Kalimat 1 dari {len(TEXTS)}" for h in at.subheader), \
            [h.value for h in at.subheader]
        return at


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
        assert at.exception, "the page hid a save that did not arrive"
        assert v.collector.puts == [] and v.collector.store[IDS[0]]["has_5tag"] == "YA"
        _click(at, "💾 Simpan kalimat")                   # the collector answers again
        assert not at.exception, at.exception
        assert v.collector.puts == [IDS[0]], v.collector.puts
        assert v.collector.store[IDS[0]]["has_5tag"] == "TIDAK"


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
