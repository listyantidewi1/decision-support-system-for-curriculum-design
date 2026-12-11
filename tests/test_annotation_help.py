"""The SS/WB help on the annotation page quotes only the guideline.

The researcher asked (2026-12-09) for a fuller explanation of SKILL_SOFT versus
WORK_BEHAVIOR on the annotation page, with edge cases, and "Do not hallucinate".
The help (`SS_WB_HELP` in gold_standard/app.py) puts every quotation from the
guideline inside «...». These tests read the guideline itself (B v3.0, the
validated instrument, kept locally and gitignored) and fail when a quotation is
not in it word for word, or when a section number the help cites does not exist.

The page is not imported (importing it would run the Streamlit page); the constant
is read from the source with `ast`.

Run: .venv-ml\\Scripts\\python.exe tests\\test_annotation_help.py
"""
from __future__ import annotations

import ast
import re
import zipfile
from html import unescape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "gold_standard" / "app.py"
GUIDELINE = (ROOT / "docs" / "proposal" / "PDF" / "proposal_coworking" / "instruments"
             / "B_Paket_Design_Korpus_dan_Anotasi_v3.0.docx")


class Skip(Exception):
    pass


def _help_blocks() -> tuple[str, ...]:
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "SS_WB_HELP" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("SS_WB_HELP not found in gold_standard/app.py")


def _norm(s: str) -> str:
    s = (s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
         .replace(" ", " "))
    return re.sub(r"\s+", " ", s).strip()


def _guideline_paragraphs() -> list[str]:
    if not GUIDELINE.exists():
        raise Skip(f"guideline not present here: {GUIDELINE.relative_to(ROOT)}")
    with zipfile.ZipFile(GUIDELINE) as z:
        xml = z.read("word/document.xml").decode("utf-8")
    paras = []
    for p in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
        text = unescape(re.sub(r"<[^>]+>", "", p))
        if text.strip():
            paras.append(_norm(text))
    return paras


def _quotes(text: str) -> list[str]:
    return re.findall(r"«([^»]+)»", text)


def test_help_has_quotes():
    quotes = [q for b in _help_blocks() for q in _quotes(b)]
    assert len(quotes) >= 30, len(quotes)


def test_every_quote_is_in_the_guideline():
    paras = _guideline_paragraphs()
    missing = [q for b in _help_blocks() for q in _quotes(b)
               if not any(_norm(q) in p for p in paras)]
    assert not missing, f"not in the guideline word for word: {missing}"


def test_every_cited_section_exists():
    paras = _guideline_paragraphs()
    cited = set()
    for b in _help_blocks():
        cited |= set(re.findall(r"§(\d+(?:\.\d+)?)", b))
        cited |= set(re.findall(r"aturan (\d+\.\d+)", b))
    assert cited, "the help cites no section"
    # A section is a heading ("4.2 SKILL_SOFT (SS)", "5. Urutan ...") or a rule
    # number alone in its table cell ("6.3", "7.15").
    missing = [n for n in sorted(cited) if not any(
        p == n or p.startswith(f"{n} ") or p.startswith(f"{n}. ") for p in paras)]
    assert not missing, f"cited sections not found in the guideline: {missing}"


def test_worked_examples_cited_are_the_ones_quoted():
    """§12 contoh 3 and 4 are the two SS/WB worked examples; check the numbering."""
    paras = _guideline_paragraphs()
    for number, sentence in (("3", "Collaborate effectively with product, QA, and design teams."),
                             ("4", "Must be proactive, detail-oriented, and willing to learn.")):
        i = paras.index(sentence)
        assert paras[i - 1] == number, (number, paras[i - 1])


def test_decision_order_names_all_ss_abilities():
    """The decision order on the page (since 2026-12-11 in the illustrated guide,
    gold_standard/visual_guide.py) asks question 4 with every ability the guideline lists,
    and its answers are SS and WB. tests/test_visual_guide.py holds all five questions to
    the guideline's §5 table."""
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from gold_standard import visual_guide
    q4, q5 = visual_guide.DECISION[3], visual_guide.DECISION[4]
    assert q4 == ("Apakah frasa menggambarkan kemampuan berkomunikasi, bekerja sama, memimpin, "
                  "berkoordinasi, atau mengelola diri?", "SS"), q4
    assert q5 == ("Apakah frasa menggambarkan sifat atau cara seseorang berperilaku?", "WB"), q5
    assert "visual_guide.show(st, SS_WB_HELP)" in APP.read_text(encoding="utf-8")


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
