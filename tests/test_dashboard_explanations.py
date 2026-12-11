"""The explanation button beside every result of the dashboards (dashboard_v3/explanations.py).

The researcher, 2026-12-09: "we do not want our pipeline too blackbox, so each result in the
dashboard should have some view explanation feature as well". These tests hold that:

  * every key a dashboard draws exists in explanations.EXPLAIN, and no entry is unused;
  * every entry says what, how, where from, and its limits;
  * every file of the list draws at least one explanation;
  * every function or page branch that draws a result (a metric, chart, image, table or
    editor) also draws an explanation (read from the source with `ast`, so a new result
    without one fails here);
  * the texts keep the words the dashboards may not use, and render in Streamlit.

Run: .venv-ml\\Scripts\\python.exe tests\\test_dashboard_explanations.py
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard_v3 import explanations as EX                                # noqa: E402

DASH = ROOT / "dashboard_v3"
FILES = ("public.py", "admin.py", "classes_view.py", "termmap_view.py", "reference_view.py",
         "framework_view.py")
# a call of one of these methods draws a result
DRAW = {"metric", "bar_chart", "line_chart", "dataframe", "table", "image", "pyplot",
        "altair_chart", "data_editor", "json"}
# helpers that draw results for their caller (the caller must explain them), by file
DRAW_HELPERS = {"framework_view.py": {"_metrics"}}
KEY_RE = re.compile(r"^[a-z_]+\.[a-z0-9_.]+$")
# what the dashboard tests forbid in a dashboard source (tests/test_dashboard_v3.py), and what
# the project's wording rules forbid in any text a reader sees
BANNED = ("capped_caller", "run_llm", "call_model", "gold_standard", "legacy", '"--go"',
          "'--go'", "requests.", "pipeline_orchestrator")
BANNED_WORDING = ("seluruh korpus", "whole corpus", "usang", "(draf,", "nilai 0.",
                  "rujukan belum diperiksa peneliti")
# entries drawn only when the profile carries the Spektrum/CP coverage
CP_ONLY = {"public.cakupan_cp", "public.ringkasan_cakupan_cp"}


def _is_explain(node: ast.AST) -> bool:
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "explain" and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "EX")


def _is_draw(node: ast.AST, helpers: set[str]) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if isinstance(node.func, ast.Attribute) and node.func.attr in DRAW:
        return True
    return isinstance(node.func, ast.Name) and node.func.id in helpers


class _Unit:
    """A block that draws on its own: a function body, one branch of an if/elif/else, a
    `with` body, or the module. Loops and try blocks belong to the unit around them."""

    def __init__(self, kind: str, name: str, line: int, parent: "_Unit | None"):
        self.kind, self.name, self.line, self.parent = kind, name, line, parent
        self.draws: list[int] = []
        self.explains = 0


def _units(tree: ast.Module, helpers: set[str]) -> list[_Unit]:
    units: list[_Unit] = []

    def count(node: ast.AST, unit: _Unit) -> None:
        for sub in ast.walk(node):
            if _is_explain(sub):
                unit.explains += 1
            elif _is_draw(sub, helpers):
                unit.draws.append(getattr(sub, "lineno", 0))

    def visit_if(node: ast.If, unit: _Unit) -> None:
        count(node.test, unit)
        body = _Unit("if", f"if (line {node.lineno})", node.lineno, unit)
        units.append(body)
        block(node.body, body)
        if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            visit_if(node.orelse[0], unit)          # elif: a sibling branch
        elif node.orelse:
            other = _Unit("if", f"else (line {node.orelse[0].lineno})", node.orelse[0].lineno,
                          unit)
            units.append(other)
            block(node.orelse, other)

    def block(stmts, unit: _Unit) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if st.name in helpers:
                    continue
                fn = _Unit("function", st.name, st.lineno, unit)
                units.append(fn)
                block(st.body, fn)
            elif isinstance(st, ast.ClassDef):
                block(st.body, unit)
            elif isinstance(st, ast.If):
                visit_if(st, unit)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    count(item.context_expr, unit)
                w = _Unit("with", f"with (line {st.lineno})", st.lineno, unit)
                units.append(w)
                block(st.body, w)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                count(st.iter, unit)
                block(st.body, unit)
                block(st.orelse, unit)
            elif isinstance(st, ast.While):
                count(st.test, unit)
                block(st.body, unit)
                block(st.orelse, unit)
            elif isinstance(st, ast.Try):
                block(st.body, unit)
                for h in st.handlers:
                    block(h.body, unit)
                block(st.orelse, unit)
                block(st.finalbody, unit)
            else:
                count(st, unit)

    top = _Unit("module", "<module>", 1, None)
    units.append(top)
    block(tree.body, top)
    return units


def _tree(name: str) -> ast.Module:
    return ast.parse((DASH / name).read_text(encoding="utf-8"), filename=name)


def _used_keys() -> dict[str, set[str]]:
    """key -> files that draw it: every string constant of the second argument of an
    EX.explain call that looks like a key ("a" if x else "b" gives both)."""
    used: dict[str, set[str]] = {}
    for name in FILES:
        for node in ast.walk(_tree(name)):
            if _is_explain(node):
                assert len(node.args) >= 2, f"{name}:{node.lineno}: EX.explain(where, key)"
                for sub in ast.walk(node.args[1]):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str) \
                            and KEY_RE.match(sub.value):
                        used.setdefault(sub.value, set()).add(name)
    return used


# --------------------------------------------------------------------------- tests
def test_every_key_drawn_exists():
    missing = {k: sorted(v) for k, v in _used_keys().items() if k not in EX.EXPLAIN}
    assert not missing, f"keys drawn but not in EXPLAIN: {missing}"


def test_no_entry_is_unused():
    unused = sorted(set(EX.EXPLAIN) - set(_used_keys()))
    assert not unused, f"entries no dashboard draws: {unused}"


def test_every_entry_says_what_how_source_and_limits():
    for key, entry in EX.EXPLAIN.items():
        assert KEY_RE.match(key), key
        for part in ("what", "how", "source", "limits"):
            assert isinstance(entry.get(part), str) and entry[part].strip(), (key, part)
        assert set(entry) <= {"what", "how", "source", "limits"}, (key, sorted(entry))


def test_every_listed_file_draws_an_explanation():
    for name in FILES:
        n = sum(1 for node in ast.walk(_tree(name)) if _is_explain(node))
        assert n >= 1, f"{name} draws no explanation"


def test_every_block_that_draws_a_result_also_draws_an_explanation():
    """A unit with a draw call must hold an EX.explain call itself. The one allowance: a
    branch of an if inside another if or with block may lean on that enclosing block's
    explanation (a table that only appears under a condition of the result it belongs to)."""
    problems = []
    for name in FILES:
        for u in _units(_tree(name), DRAW_HELPERS.get(name, set())):
            if not u.draws or u.explains:
                continue
            if (u.kind == "if" and u.parent is not None and u.parent.kind in ("if", "with")
                    and u.parent.explains):
                continue
            problems.append(f"{name}: {u.name} draws at lines {u.draws} with no explanation")
    assert not problems, "\n".join(problems)


def test_the_block_check_would_catch_a_result_without_an_explanation():
    src = ("import streamlit as st\n"
           "def f(x):\n"
           "    st.dataframe(x)\n"
           "def g(x):\n"
           "    st.metric('a', 1)\n"
           "    EX.explain(st, 'admin.run.angka')\n"
           "    if x:\n"
           "        st.bar_chart(x)\n")
    bad = [u.name for u in _units(ast.parse(src), set()) if u.draws and not u.explains]
    # f has no explanation; the if inside g leans on nothing (its parent is a function)
    assert bad == ["f", "if (line 7)"], bad


def test_the_texts_keep_the_dashboard_rules():
    src = (DASH / "explanations.py").read_text(encoding="utf-8")
    for banned in BANNED:
        assert banned not in src, banned
    for key, entry in EX.EXPLAIN.items():
        text = " ".join(entry.values())
        for word in BANNED_WORDING:
            assert word not in text.lower() if word.islower() else word not in text, (key, word)
        # no posting id of the corpus's shape (tests/test_public_repo_hygiene.py)
        assert not re.search(r"\bu-[0-9a-f]{16}\b", text), key


def test_public_entries_shown_without_a_second_reference_do_not_name_it():
    """A profile with SKKNI alone names no Spektrum Keahlian anywhere (test_dashboard_v3)."""
    for key, entry in EX.EXPLAIN.items():
        if key in CP_ONLY or key.startswith(("cp.", "admin.", "ablasi.", "register.")):
            continue
        assert "Spektrum Keahlian" not in " ".join(entry.values()), key


def test_explain_refuses_an_unknown_key():
    try:
        EX.explain(None, "public.tidak_ada")
    except KeyError:
        return
    raise AssertionError("an unknown key was drawn")


def test_every_entry_renders_in_a_page_and_in_a_column():
    from streamlit.testing.v1 import AppTest
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import streamlit as st\n"
        "from dashboard_v3 import explanations as EX\n"
        "for k in EX.EXPLAIN:\n"
        "    EX.explain(st, k)\n"
        "a, b = st.columns(2)\n"
        "EX.explain(a, 'public.ringkasan_status', suffix='kolom')\n"
        "with st.expander('x'):\n"
        "    EX.explain(st, 'public.masa_depan_dasar', suffix='dalam')\n")
    at = AppTest.from_string(script).run(timeout=60)
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert text.count("**Apa yang ditampilkan.**") == len(EX.EXPLAIN) + 2
    assert text.count("**Batasan.**") == len(EX.EXPLAIN) + 2
    for entry in EX.EXPLAIN.values():
        assert entry["what"] in text


def _run_standalone() -> None:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:                                       # noqa: BLE001
            failed.append(name)
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    _run_standalone()
