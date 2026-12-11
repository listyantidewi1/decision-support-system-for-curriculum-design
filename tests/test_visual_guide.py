"""visual-guide-v1: the illustrated guide on the annotation page quotes only the guideline.

The researcher asked on 2026-12-11 for "a visualizer or infographic" so that the annotators
understand the guideline more easily, and to "keep the UI clean and user-friendly". Every
quotation, example sentence, annotation and "bukan" version in gold_standard/visual_guide.py
must be in guideline B v3.0 or its Adendum 1 word for word (both documents are kept locally
and gitignored; the tests that read them are skipped where they are absent). Every marked
span must be in its sentence, and the marked sentence must read exactly as the sentence.

The page test renders gold_standard/app.py in LOCAL mode, clicks nothing, and fails if any
file under DATA/gold_standard/annotations/ changes.

Run: .venv-ml\\Scripts\\python.exe tests\\test_visual_guide.py
"""
from __future__ import annotations

import os
import re
import sys
import zipfile
from html import unescape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gold_standard import span_checks as SC                                 # noqa: E402
from gold_standard import visual_guide as VG                                # noqa: E402

INSTR = ROOT / "docs" / "proposal" / "PDF" / "proposal_coworking" / "instruments"
DOCS = {"B": INSTR / "B_Paket_Design_Korpus_dan_Anotasi_v3.0.docx",
        "A1": INSTR / "B_Adendum_1_Aturan_6.11_v3.0.docx"}
APP = ROOT / "gold_standard" / "app.py"
SAMPLE = ROOT / "DATA" / "gold_standard" / "practice_10.parquet"
ANN_DIR = ROOT / "DATA" / "gold_standard" / "annotations"


class Skip(Exception):
    pass


def _norm(s: str) -> str:
    s = (s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
         .replace(" ", " "))
    return re.sub(r"\s+", " ", s).strip()


_CACHE: dict[str, list[str]] = {}


def paragraphs(src: str) -> list[str]:
    if src not in _CACHE:
        path = DOCS[src]
        if not path.exists():
            raise Skip(f"not present here: {path.relative_to(ROOT)}")
        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml").decode("utf-8")
        _CACHE[src] = [_norm(unescape(re.sub(r"<[^>]+>", "", p)))
                       for p in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S)]
        _CACHE[src] = [p for p in _CACHE[src] if p]
    return _CACHE[src]


def in_doc(src: str, text: str) -> bool:
    return any(_norm(text) in p for p in paragraphs(src))


def test_every_quotation_is_in_its_document():
    missing = [(s, q) for s, q in VG.all_quotes() if not in_doc(s, q)]
    assert not missing, f"not word for word in the guideline or Adendum 1: {missing}"


def test_every_example_and_its_wording_is_in_its_document():
    missing = []
    for ex in VG.all_examples():
        for text in (ex.sentence, ex.basis, *ex.wrong):
            if text and not in_doc(ex.src, text):
                missing.append((ex.src, text))
    assert not missing, f"not word for word in the guideline or Adendum 1: {missing}"


def test_every_span_is_in_its_sentence_and_spans_nest_or_stay_apart():
    for ex in VG.all_examples():
        spans = sorted(VG.locate(ex))
        for (s0, e0, _), (s1, e1, _) in zip(spans, spans[1:]):
            assert s1 >= e0 or e1 <= e0, f"crossing spans in {ex.sentence!r}"
        for s, e, tag in spans:
            assert tag in VG.TAG_NAME, tag
            assert ex.sentence[s:e] == ex.sentence[s:e].strip(), "span with outer blanks"


def test_the_marked_sentence_reads_as_the_sentence_and_names_every_tag():
    for ex in VG.all_examples():
        html = VG.sentence_html(ex)
        chips = re.findall(r"<span class='vg-chip'[^>]*>(\w+)</span>", html)
        assert sorted(chips) == sorted(sp[1] for sp in ex.spans), (ex.sentence, chips)
        text = unescape(re.sub(r"<[^>]+>", "", re.sub(
            r"<span class='vg-chip'[^>]*>\w+</span>", "", html)))
        assert text == ex.sentence, (text, ex.sentence)


def test_decision_order_is_the_guideline_s_in_its_order():
    paras = paragraphs("B")
    for n, (question, tag) in enumerate(VG.DECISION, 1):
        i = paras.index(_norm(question))
        assert paras[i - 1] == str(n), (n, paras[i - 1])
        assert paras[i + 1] == VG.TAG_NAME[tag], (question, paras[i + 1])


def test_worked_examples_keep_the_guideline_s_numbers():
    paras = paragraphs("B")
    for n, ex in enumerate(VG.WORKED, 1):
        i = paras.index(_norm(ex.sentence))
        assert paras[i - 1] == str(n), (n, paras[i - 1])


def test_rule_numbers_match_their_rule_text():
    for r in VG.RULES:
        paras = paragraphs(r.get("src", "B"))
        if r["no"] == "6.11":                        # the Adendum states it in its own section
            assert any(_norm(r["rule"]) in p for p in paras)
            continue
        i = next(k for k, p in enumerate(paras) if p.startswith(_norm(r["rule"])[:40]))
        assert paras[i - 1] == r["no"], (r["no"], paras[i - 1])


def test_opening_words_are_the_rule_6_3_list():
    words = tuple(VG.OPENING_LIST.replace(", dan ", ", ").split(", "))
    assert words == SC.OPENING_WORDS, (words, SC.OPENING_WORDS)


def _luminance(hex_colour: str) -> float:
    rgb = [int(hex_colour[k:k + 2], 16) / 255 for k in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast(a: str, b: str) -> float:
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def test_tag_colours_are_readable_and_distinct():
    for tag, (light, dark) in VG.TAG_COLOR.items():
        assert _contrast("#FFFFFF", dark) >= 4.5, (tag, dark)      # chip text
        assert _contrast("#111111", light) >= 7, (tag, light)     # marked words
    assert len({d for _, d in VG.TAG_COLOR.values()}) == 5


def _snapshot() -> dict:
    if not ANN_DIR.is_dir():
        return {}
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in ANN_DIR.iterdir()}


def test_the_page_shows_one_panel_with_the_tabs():
    if not SAMPLE.is_file():
        raise Skip("practice sample not on this computer")
    if os.environ.get("GS_API_URL"):
        raise Skip("GS_API_URL is set: the page would talk to a collector")
    from streamlit.testing.v1 import AppTest
    before = _snapshot()
    try:
        at = AppTest.from_file(str(APP), default_timeout=60)
        at.query_params["annotator"] = "AV"
        os.environ["GS_SPLIT"] = "practice_10"
        at.session_state["ann"] = {}
        at.session_state["ann_code"] = "AV"
        at.session_state["idx"] = 0
        at.run()
        assert not at.exception, at.exception
        labels = [e.label for e in at.expander]
        assert labels == ["📖 Panduan anotasi bergambar: alur kerja, lima tag, batas span, "
                          "contoh, dan SS atau WB"], labels
        assert [t.label for t in at.tabs] == ["Alur kerja", "Lima tag", "Urutan keputusan",
                                              "Batas span", "Contoh pedoman", "SS atau WB?"]
        shown = " ".join(m.value for m in at.markdown)
        for n, ex in enumerate(VG.WORKED, 1):        # every worked example is on the page
            assert VG.worked_html(n, ex) in shown, n
        assert all(VG.rule_card_html(r) in shown for r in VG.RULES)
        assert VG.workflow_html() in shown and VG.decision_html() in shown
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
