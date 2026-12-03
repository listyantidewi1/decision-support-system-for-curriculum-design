"""Span ends (guideline rule 6.7): `gold_standard.spans.trim_span`, span-trim-v2.

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_spans.py

Background. In her practice session of 2026-12-03 the researcher noted that a selected
word can carry a bracket or a quotation mark with it ("(Java", "Python)"); the page cut
only commas, colons and the like. The rule now lives in one module that the annotation
page, the agreement measure and the model-span verifier all import, so the same
judgement can never score differently by route.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gold_standard.spans import TRIM_LEADING, TRIM_TRAILING, TRIM_VERSION, trim_span  # noqa: E402


def _cut(s: str, brackets: bool = True) -> str:
    a, b = trim_span(s, 0, len(s), brackets=brackets)
    return s[a:b]


def _v1(text: str, start: int, end: int) -> tuple[int, int]:
    """span-trim-v1 as committed before 2026-12-03 (app.py and iaa.py, identical)."""
    while start < end and text[start] in TRIM_LEADING:
        start += 1
    while end > start and text[end - 1] in TRIM_TRAILING:
        end -= 1
    return start, end


CASES_V1_KEPT = [("programs,", "programs"), ("  Python.", "Python"), (".NET", ".NET"),
                 ("; SQL:", "SQL"), ("• Git", "Git"), ("*Docker*", "Docker")]


def test_version_name():
    assert TRIM_VERSION == "span-trim-v2"


def test_separators_still_cut():
    for raw, want in CASES_V1_KEPT:
        assert _cut(raw) == want, (raw, _cut(raw))


def test_unpartnered_bracket_cut():
    for raw, want in [("(Java", "Java"), ("Python)", "Python"), ("[Docker", "Docker"),
                      ("REST APIs}", "REST APIs"), ("C++)", "C++"), ("(AKS", "AKS")]:
        assert _cut(raw) == want, (raw, _cut(raw))


def test_wrapping_pair_cut():
    for raw, want in [("(Java)", "Java"), ("[Docker]", "Docker"), ("((Go))", "Go"),
                      ("(Java),", "Java"), ("(REST APIs).", "REST APIs")]:
        assert _cut(raw) == want, (raw, _cut(raw))


def test_quotes_cut():
    for raw, want in [('"clean code"', "clean code"), ("“clean code”", "clean code"),
                      ("‘agile’", "agile"), ("«Scrum»", "Scrum"), ('"Java', "Java"),
                      ("developers'", "developers"), ("teamwork”,", "teamwork"),
                      ("\"Write 'clean' code\"", "Write 'clean' code")]:
        assert _cut(raw) == want, (raw, _cut(raw))


def test_bullet_dash_cut():
    for raw, want in [("- Develop APIs", "Develop APIs"), ("– Git", "Git"),
                      ("Python -", "Python"), ("—", "")]:
        assert _cut(raw) == want, (raw, _cut(raw))


def test_marks_that_belong_to_the_name_stay():
    for raw in ["Azure Kubernetes Service (AKS)", "C++", "C#", ".NET", "Node.js", "CI/CD",
                "(a) and (b)", "e-commerce", "-O3", "'clean' and 'neat'", "don't",
                "Java (Spring"]:
        assert _cut(raw) == raw, (raw, _cut(raw))


def test_all_punctuation_span_becomes_empty():
    for raw in ["()", ",", '""', "( )", "-", "[ , ]"]:
        a, b = trim_span(raw, 0, len(raw))
        assert a == b, (raw, a, b)


def test_idempotent():
    samples = [r for r, _ in CASES_V1_KEPT] + ["(Java),", '"clean code"', "- Git", "C++)",
                                                "Azure Kubernetes Service (AKS)", "((Go))"]
    for raw in samples:
        once = _cut(raw)
        assert _cut(once) == once, (raw, once, _cut(once))


def test_offsets_inside_a_sentence():
    sent = "Experience with (Java) and Python), plus “clean code”."
    for word, want in [("(Java)", "Java"), ("Python),", "Python"), ("“clean code”.", "clean code")]:
        i = sent.index(word)
        a, b = trim_span(sent, i, i + len(word))
        assert sent[a:b] == want and i <= a <= b <= i + len(word), (word, sent[a:b])


def test_brackets_false_is_v1_exactly():
    texts = ["(Java),", '"clean code"', "- Git", "programs,", ".NET.", "  (AKS) ", "C++)",
             "• Python;", "", "()", "Azure Kubernetes Service (AKS)"]
    for t in texts:
        for i in range(len(t) + 1):
            for j in range(i, len(t) + 1):
                assert trim_span(t, i, j, brackets=False) == _v1(t, i, j), (t, i, j)


def test_one_definition_for_page_measure_and_verifier():
    from gold_standard import iaa, spans
    from labeling import verify
    assert iaa._trim_offsets is spans.trim_span
    assert verify._trim_offsets is spans.trim_span
    page = (ROOT / "gold_standard" / "app.py").read_text(encoding="utf-8")
    assert "from gold_standard.spans import trim_span" in page
    assert "def trim_span" not in page and "_TRIM_LEADING" not in page


def test_page_can_import_the_rule_when_run_by_streamlit():
    """`streamlit run gold_standard/app.py` puts only gold_standard/ on the path; the page
    must add the project root itself before importing the package (also on Streamlit
    Community Cloud)."""
    page = (ROOT / "gold_standard" / "app.py").read_text(encoding="utf-8")
    insert = page.index("sys.path.insert(0, str(REPO_ROOT))")
    assert insert < page.index("from gold_standard.spans import trim_span")


def _run_standalone() -> int:
    """Plain-python runner (the repo has no pytest). Pytest-compatible too."""
    fns = {n: f for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)}
    passed, failed = 0, []
    for name, fn in fns.items():
        try:
            fn()
            passed += 1
            print(f"  PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(fns)} passed"
          + (f", {len(failed)} FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
