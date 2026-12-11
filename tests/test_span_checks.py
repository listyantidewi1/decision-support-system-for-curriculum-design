"""span-form-checks-v1: reminders about the form of a span, never a block, never a label.

The researcher asked on 2026-12-11 for a way to tell an annotator live when a rule is broken
(the annotators were still on the practice split). The reminders cover rules 6.3, 6.5, 6.8
and 6.9 and Adendum 1. The tests hold them to three things:
- every quotation is in guideline B v3.0 or Adendum 1 word for word (skipped where the
  documents, which are gitignored, are absent);
- the guideline's own CORRECT annotations raise no reminder at all, and the versions the
  guideline calls wrong ("bukan") raise the matching one;
- a reminder never disables the add button and never speaks about the label.

The page test renders gold_standard/app.py in LOCAL mode with answers placed in the session
only, clicks nothing, and fails if any file under DATA/gold_standard/annotations/ changes.

Run: .venv-ml\\Scripts\\python.exe tests\\test_span_checks.py
"""
from __future__ import annotations

import copy
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from gold_standard import span_checks as SC                                 # noqa: E402
from gold_standard import visual_guide as VG                                # noqa: E402
from test_visual_guide import Skip, in_doc                                  # noqa: E402

APP = ROOT / "gold_standard" / "app.py"
SAMPLE = ROOT / "DATA" / "gold_standard" / "practice_10.parquet"
ANN_DIR = ROOT / "DATA" / "gold_standard" / "annotations"
FORM_CODES = {"opening", "list", "tool_in_action", "overlap", "duplicate", "op_no_parent"}


def span(sentence: str, text: str, label: str, flag: str = "", parent="") -> dict:
    start = sentence.index(text)
    return {"span_text": text, "start_char": start, "end_char": start + len(text),
            "label": label, "flag": flag, "parent_span_id": parent}


def codes(sp: dict, others=None) -> list[str]:
    return [r["code"] for r in SC.check(sp, others)]


def _every_reminder() -> list[dict]:
    s = "Configure Kubernetes clusters."
    outer = span(s, "Configure Kubernetes clusters", "SH")
    cases = [span("Must have experience in automated testing.",
                  "Must have experience in automated testing", "SH"),
             span("Mampu merancang dan mengembangkan aplikasi web.",
                  "Mampu merancang dan mengembangkan aplikasi web", "SH"),
             span("Experience with Docker and Kubernetes.", "Experience with Docker", "TT"),
             span("Python, Java, and Go.", "Python, Java, and Go", "TT"),
             span("Build web applications using React.", "Build web applications using React", "SH"),
             span(s, "Kubernetes", "TT", flag="OP")]
    found = [r for c in cases for r in SC.check(c)]
    found += SC.check(span(s, "Kubernetes", "TT"), [outer])
    found += SC.check(dict(outer), [outer])
    return found


def test_every_reminder_quotes_the_documents_word_for_word():
    found = _every_reminder()
    assert {r["code"] for r in found} == FORM_CODES, {r["code"] for r in found}
    missing = []
    for r in found:
        for q in re.findall(r"«([^»]+)»", r["text"]):
            if not (in_doc("B", q) or in_doc("A1", q)):
                missing.append(q)
    assert not missing, f"not word for word in the guideline or Adendum 1: {missing}"
    for r in found:                                   # the cited rule is the rule quoted
        assert r["rule"] in ("", "6.3", "6.5", "6.8", "6.9"), r
        assert r["short"] and r["text"]


def test_the_guideline_s_correct_annotations_raise_no_reminder():
    for ex in VG.all_examples():
        placed: list[dict] = []
        for s, e, tag in sorted(VG.locate(ex), key=lambda t: (t[0], -t[1])):
            parent = next((k for k, p in enumerate(placed, 1)
                           if p["start_char"] <= s and e <= p["end_char"]), "")
            sp = {"span_text": ex.sentence[s:e], "start_char": s, "end_char": e, "label": tag,
                  "flag": "OP" if parent else "", "parent_span_id": parent}
            assert SC.check(sp, placed) == [], (ex.sentence, sp["span_text"], SC.check(sp, placed))
            placed.append(sp)
        assert SC.check_saved(placed) == {}, ex.sentence


def test_the_versions_the_guideline_calls_wrong_raise_the_matching_reminder():
    # rule 6.5 with §12 examples 2, 4 and 5: a list kept as one span
    for s, t, lab in (("Python, Java, and Go.", "Python, Java, and Go", "TT"),
                      ("Experience with Python, Django, Docker, and AWS.",
                       "Python, Django, Docker, and AWS", "TT"),
                      ("Must be proactive, detail-oriented, and willing to learn.",
                       "proactive, detail-oriented, and willing to learn", "WB"),
                      ("Strong understanding of object-oriented programming and software "
                       "architecture.", "object-oriented programming and software architecture",
                       "KN")):
        assert codes(span(s, t, lab)) == ["list"], (t, codes(span(s, t, lab)))
    # rule 6.8, §12 example 1 and Adendum 1 example 4 ("seluruh kalimat sebagai satu span")
    for s, t in (("Mengembangkan REST API menggunakan Laravel dan PostgreSQL.",
                  "Mengembangkan REST API menggunakan Laravel dan PostgreSQL"),
                 ("Build and deploy web applications using React.",
                  "Build and deploy web applications using React")):
        assert codes(span(s, t, "SH")) == ["tool_in_action"], t
    # rule 6.3: 6.1's "bukan seluruh kalimat", Adendum 1 examples 2 and 3, §4.4
    for s, t, lab in (("Must have experience in automated testing.",
                       "Must have experience in automated testing", "SH"),
                      ("Experience creating, compiling, and debugging programs.",
                       "Experience creating, compiling, and debugging programs", "SH"),
                      ("Mampu merancang dan mengembangkan aplikasi web.",
                       "Mampu merancang dan mengembangkan aplikasi web", "SH"),
                      ("Experience with Docker and Kubernetes.", "Experience with Docker", "TT")):
        assert codes(span(s, t, lab)) == ["opening"], (t, codes(span(s, t, lab)))
    # rule 6.9: the inner span without the flag, with the flag but no parent, then right
    s = "Configure Kubernetes clusters."
    outer = span(s, "Configure Kubernetes clusters", "SH")
    assert codes(span(s, "Kubernetes", "TT"), [outer]) == ["overlap"]
    assert codes(span(s, "Kubernetes", "TT", flag="OP"), [outer]) == ["op_no_parent"]
    assert codes(span(s, "Kubernetes", "TT", flag="OP", parent=1), [outer]) == []
    assert codes(dict(outer), [outer]) == ["duplicate"]
    assert codes(dict(outer, label="KN"), [outer]) == ["overlap"]   # same words, other label


def test_what_is_not_checked():
    # SH and SS may hold "and" or commas (rule 6.11; §12 example 3); a word that merely
    # starts like an opening word is not one; "using" at the very end has nothing after it
    s = "Collaborate effectively with product, QA, and design teams."
    assert codes(span(s, "Collaborate effectively with product, QA, and design teams", "SS")) == []
    assert codes(span("Write and maintain technical documentation.",
                      "Write and maintain technical documentation", "SH")) == []
    assert codes(span("Mustache templates.", "Mustache", "TT")) == []
    assert codes(span("Tools we are using", "Tools we are using", "SH")) == []
    assert SC.check({"span_text": "  ", "label": "TT"}) == []
    # the label is never judged: one wording, every label, only form codes
    s = "Build web applications using React."
    for lab in ("", *VG.TAG_NAME):
        assert set(codes(span(s, "Build web applications using React", lab))) <= FORM_CODES


def test_check_changes_nothing():
    s = "Configure Kubernetes clusters."
    spans = [span(s, "Configure Kubernetes clusters", "SH"), span(s, "Kubernetes", "TT")]
    before = copy.deepcopy(spans)
    SC.check(spans[1], spans[:1])
    assert SC.check_saved(spans) == {1: SC.check(spans[1], spans[:1])}
    assert spans == before


def test_the_add_button_never_waits_for_a_reminder():
    src = APP.read_text(encoding="utf-8")
    block = src[src.index("add_disabled = ("):src.index('if st.button("➕ Tambah span"')]
    assert "reminder" not in block and "span_checks" not in block, block
    assert "span_checks.check(" in src and "span_checks.check_saved(" in src


def _snapshot() -> dict:
    if not ANN_DIR.is_dir():
        return {}
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in ANN_DIR.iterdir()}


def test_the_page_shows_the_reminder_while_marking_and_on_a_saved_span():
    if not SAMPLE.is_file():
        raise Skip("practice sample not on this computer")
    if os.environ.get("GS_API_URL"):
        raise Skip("GS_API_URL is set: the page would talk to a collector")
    import pandas as pd
    from streamlit.testing.v1 import AppTest
    s = pd.read_parquet(SAMPLE).sort_values("sample_order").reset_index(drop=True)
    pick = None                                       # a sentence with "word," then a word
    for k, text in enumerate(s["sentence_text"]):
        toks = [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        for j in range(len(toks) - 1):
            if toks[j][0].endswith(",") and len(toks[j][0]) > 1:
                pick = (k, j, toks)
                break
        if pick:
            break
    if pick is None:
        raise Skip("no practice sentence with a comma inside")
    k, j, toks = pick
    sid = s.loc[k, "sentence_id"]
    a, b = toks[j][1], toks[j + 1][2]                 # two overlapping saved spans
    saved = [{"span_text": s.loc[k, "sentence_text"][a:b], "start_char": a, "end_char": b,
              "label": "TT", "confidence": 4, "flag": "", "parent_span_id": "", "note": ""},
             {"span_text": toks[j + 1][0], "start_char": toks[j + 1][1], "end_char": b,
              "label": "TT", "confidence": 4, "flag": "", "parent_span_id": "", "note": ""}]
    before = _snapshot()
    try:
        at = AppTest.from_file(str(APP), default_timeout=60)
        at.query_params["annotator"] = "AV"
        os.environ["GS_SPLIT"] = "practice_10"
        at.session_state["ann"] = {sid: {"relevance": "RELEVANT", "has_5tag": "YA",
                                         "spans": saved}}
        at.session_state["ann_code"] = "AV"
        at.session_state["idx"] = k
        at.session_state[f"rel::AV::{sid}"] = "RELEVANT"
        at.session_state[f"pills::{sid}::0"] = [j, j + 1]
        at.session_state["label::0"] = "TT"
        at.run()
        assert not at.exception, at.exception
        warnings = [w.value for w in at.warning]
        assert any("**Aturan 6.5.**" in w and "hanya pengingat" in w for w in warnings), warnings
        add = next(b for b in at.button if b.label == "➕ Tambah span")
        assert add.disabled                           # only because confidence is still empty
        captions = [c.value for c in at.caption]
        assert any(c.startswith("⚠️ Pengingat: aturan 6.5") for c in captions), captions
        assert any("aturan 6.9, bertumpang tindih dengan span nomor 1" in c for c in captions)
    finally:
        os.environ.pop("GS_SPLIT", None)
        assert _snapshot() == before, "the page test changed DATA/gold_standard/annotations/"


def _run_standalone() -> None:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed = skipped = 0
    failed = []
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"PASS  {name}")
        except Skip as e:
            skipped += 1
            print(f"SKIP  {name}: {e}")
        except Exception as e:                                    # noqa: BLE001
            failed.append(name)
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(tests)} passed, {skipped} skipped")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    _run_standalone()
