"""has5-consistency-v1: the annotation page lists every sentence whose relevance, has_5tag
and spans contradict each other, and never changes an answer.

The researcher approved it on 2026-12-11 after the practice round showed both directions:
has_5tag YA with no span (annotator AI, EXP-063) and spans with has_5tag left blank
(annotator AV, EXP-067).

The page tests render gold_standard/app.py in LOCAL mode with answers placed in the
session only. They click only where nothing is saved, and they fail if any file under
DATA/gold_standard/annotations/ changes (that folder is evidence; nothing may be
hand-placed there). They are skipped when the practice sample is not on this computer.

Run: .venv-ml\\Scripts\\python.exe tests\\test_annotation_consistency.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gold_standard import consistency as C                                  # noqa: E402

APP = ROOT / "gold_standard" / "app.py"
SAMPLE = ROOT / "DATA" / "gold_standard" / "practice_10.parquet"
ANN_DIR = ROOT / "DATA" / "gold_standard" / "annotations"
SPAN = {"span_text": "x", "start_char": 0, "end_char": 1, "label": "SH", "confidence": 4,
        "flag": "", "parent_span_id": "", "note": ""}


class Skip(Exception):
    pass


def test_the_two_practice_patterns():
    # AI (EXP-063): YA, no span
    assert C.problems({"relevance": "RELEVANT", "has_5tag": "YA"}) == ["ya_without_spans"]
    # AV (EXP-067): spans, has_5tag blank
    assert C.problems({"relevance": "RELEVANT", "has_5tag": "", "spans": [SPAN]}) == \
        ["has5_blank_with_spans"]


def test_every_contradiction_and_no_false_alarm():
    assert C.problems({"relevance": "RELEVANT", "has_5tag": "TIDAK", "spans": [SPAN]}) == \
        ["tidak_with_spans"]
    assert C.problems({"relevance": "NON_RELEVANT", "has_5tag": ""}) == ["has5_blank_nonrel"]
    assert C.problems({"relevance": "RELEVANT", "has_5tag": ""}) == ["has5_blank"]
    assert C.problems({"relevance": "NON_RELEVANT", "has_5tag": "YA", "spans": [SPAN]}) == \
        ["nonrel_with_spans", "nonrel_ya"]
    for ok in ({"relevance": "RELEVANT", "has_5tag": "YA", "spans": [SPAN]},
               {"relevance": "RELEVANT", "has_5tag": "TIDAK"},
               {"relevance": "NON_RELEVANT", "has_5tag": "TIDAK"},
               {"relevance": "UNCERTAIN", "has_5tag": "TIDAK"},
               {"relevance": "UNCERTAIN", "has_5tag": "YA"},   # spans cannot be added there
               {}, None, {"has_5tag": "YA"}):                  # not judged: progress only
        assert C.problems(ok) == [], ok


def test_issues_are_numbered_in_sample_order_and_read_the_screen():
    ids = ["a", "b", "c", "d"]
    ann = {"b": {"relevance": "RELEVANT", "has_5tag": "", "spans": [SPAN]},
           "d": {"relevance": "RELEVANT", "has_5tag": "YA"}}
    before = {k: dict(v) for k, v in ann.items()}
    assert C.issues(ids, ann) == [(2, "b", ["has5_blank_with_spans"]),
                                  (4, "d", ["ya_without_spans"])]
    # the answer on screen, not yet saved, takes the place of the saved one
    assert C.issues(ids, ann, {"b": {"has_5tag": "YA"}}) == [(4, "d", ["ya_without_spans"])]
    assert C.issues(ids, ann, {"a": {"relevance": "RELEVANT", "has_5tag": ""}})[0] == \
        (1, "a", ["has5_blank"])
    assert ann == before                                   # it reports, never changes


def test_messages_cover_every_code():
    codes = {"has5_blank_with_spans", "has5_blank_nonrel", "has5_blank", "nonrel_with_spans",
             "nonrel_ya", "tidak_with_spans", "ya_without_spans"}
    assert set(C.MESSAGES) == codes
    assert C.describe(["nonrel_with_spans", "nonrel_ya"]) == \
        "NON_RELEVANT, tetapi sudah ada span; NON_RELEVANT, tetapi has_5tag YA"


def test_the_page_uses_the_check_and_warns_on_yes_without_spans():
    src = APP.read_text(encoding="utf-8")
    assert "from gold_standard import consistency as has5_check" in src
    assert "has5_check.issues(" in src and "has5_check.describe(" in src
    assert "Perlu diperiksa kembali" in src
    # the YA-without-span prompt is a warning now, not a grey caption
    assert 'st.caption("Anda menjawab has_5tag YA' not in src
    assert "Anda menjawab has_5tag YA, tetapi kalimat ini belum memiliki span" in src


# ------------------------------------------------------------------ the page itself
def _snapshot() -> dict:
    if not ANN_DIR.is_dir():
        return {}
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in ANN_DIR.iterdir()}


def _page(idx: int):
    if not SAMPLE.is_file():
        raise Skip("practice sample not on this computer")
    if os.environ.get("GS_API_URL"):
        raise Skip("GS_API_URL is set: the page would talk to a collector")
    import pandas as pd
    from streamlit.testing.v1 import AppTest
    s = pd.read_parquet(SAMPLE).sort_values("sample_order")
    ids, texts = list(s["sentence_id"]), list(s["sentence_text"])
    first = lambda k: dict(SPAN, span_text=texts[k].split()[0], end_char=len(texts[k].split()[0]))
    ann = {ids[0]: {"relevance": "RELEVANT", "has_5tag": "YA", "spans": [first(0)]},
           ids[2]: {"relevance": "RELEVANT", "has_5tag": "", "spans": [first(2)]},
           ids[3]: {"relevance": "RELEVANT", "has_5tag": "YA"},
           ids[4]: {"relevance": "NON_RELEVANT", "has_5tag": ""}}
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.query_params["annotator"] = "AV"
    os.environ["GS_SPLIT"] = "practice_10"
    at.session_state["ann"] = ann
    at.session_state["ann_code"] = "AV"
    at.session_state["idx"] = idx
    at.run()
    assert not at.exception, at.exception
    return at


def test_the_page_lists_the_sentences_and_opens_one():
    before = _snapshot()
    try:
        at = _page(idx=1)                               # sentence 2: not judged, saves nothing
        labels = [b.label for b in at.sidebar.button]
        assert "Kalimat 3: has_5tag belum dijawab, padahal sudah ada span" in labels, labels
        assert "Kalimat 4: has_5tag YA, tetapi belum ada span" in labels, labels
        assert "Kalimat 5: has_5tag belum dijawab (kalimat NON_RELEVANT dijawab TIDAK)" in labels
        assert not any(l.startswith("Kalimat 1:") for l in labels)   # consistent: not listed
        btn = next(b for b in at.sidebar.button if b.label.startswith("Kalimat 4:"))
        btn.click().run()
        assert not at.exception, at.exception
        assert any(h.value == "Kalimat 4 dari 10" for h in at.subheader), \
            [h.value for h in at.subheader]
        assert any("belum memiliki span" in w.value for w in at.warning)
    finally:
        os.environ.pop("GS_SPLIT", None)
        assert _snapshot() == before, "the page test changed DATA/gold_standard/annotations/"


def test_the_last_sentence_reminds_of_what_is_left():
    before = _snapshot()
    try:
        at = _page(idx=9)
        assert any("Masih ada 3 kalimat yang perlu diperiksa kembali" in w.value
                   for w in at.warning), [w.value for w in at.warning]
    finally:
        os.environ.pop("GS_SPLIT", None)
        assert _snapshot() == before, "the page test changed DATA/gold_standard/annotations/"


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
