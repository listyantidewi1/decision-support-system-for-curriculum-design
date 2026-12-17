"""Tests for the admin page "Peta permintaan dan cakupan" (dashboard_v3/quadrant_view.py).

Run:  .venv-ml\\Scripts\\python.exe tests\\test_quadrant_view.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from competency import delta as DL                                          # noqa: E402
from competency import reference_coverage as RC                             # noqa: E402
from dashboard_v3 import quadrant_view as Q                                 # noqa: E402

WAIT = "eksploratif_menunggu_korpus"
# id, postings of 1000, similarity, coverage, status
ROWS = [("a", 200, 0.30, "belum_tercakup", WAIT), ("b", 100, 0.70, "tercakup_jelas", WAIT),
        ("c", 10, 0.44, "belum_tercakup", WAIT), ("d", 5, 0.45, "tercakup_sebagian", WAIT),
        ("e", 900, 0.10, "belum_tercakup", "eksploratif")]


def _comps():
    return [{"competency_id": i, "n_postings": n, "share_of_postings": n / 1000,
             "statement": {"text": f"Do {i}"}, "cognitive": {"code": "C3"},
             "contract": {"status": s}} for i, n, _, _, s in ROWS]


def _side():
    return {"config": {"partial_at": 0.45}, "reference": {"verified": False},
            "competencies": {i: {"proposed": p, "best_similarity": x, "matches": [
                {"title": "Elemen", "matched_text": "bagian"}]} for i, _, x, p, _ in ROWS}}


def _strata():
    return {"denominators": {"indonesia": 100, "all": 1000},
            "competencies": {"a": {"indonesia": {"n_postings": 4, "share": 0.04}},
                             "b": {"indonesia": {"n_postings": 0, "share": 0.0}}}}


def test_the_boxes_follow_the_two_lines_and_only_the_working_list_is_drawn():
    d = Q.build(_comps(), _side(), None)
    assert [r["id"] for r in d["rows"]] == ["a", "b", "c", "d"]      # e is held back
    assert d["cut_x"] == 0.45 and abs(d["cut_y"] - 0.055) < 1e-9     # the median
    box = {r["id"]: r["Kotak"] for r in d["rows"]}
    assert box == {"a": Q.BOXES[(True, False)][0], "b": Q.BOXES[(True, True)][0],
                   "c": Q.BOXES[(False, False)][0], "d": Q.BOXES[(False, True)][0]}
    assert {r["id"] for r in d["rows"] if r["Dekat garis"]} == {"c", "d"}


def test_a_competency_without_a_posting_in_the_group_is_counted_and_not_drawn():
    d = Q.build(_comps(), _side(), _strata(), "indonesia")
    assert [(r["id"], r["Lowongan"], r["share"]) for r in d["rows"]] == [("a", 4, 0.04)]
    assert d["n_without_posting"] == 3


def test_the_written_statement_is_shown_where_there_is_one():
    d = Q.build(_comps(), _side(), None, statements={"a": "Melakukan a"})
    assert [r["Kompetensi"] for r in d["rows"]][:2] == ["Melakukan a", "Do b"]


def test_a_box_is_never_one_of_the_five_recommendations():
    for name, question in Q.BOXES.values():
        assert question.endswith("?")
        for kind in DL.DELTA_TYPES:
            assert kind not in name.lower().replace(" ", "_"), (name, kind)


def _page(run_dir):
    from streamlit.testing.v1 import AppTest

    def app(run_dir):
        import streamlit as st
        from pathlib import Path
        from dashboard_v3 import quadrant_view
        quadrant_view.render(st, Path(run_dir))
    at = AppTest.from_function(app, args=(str(run_dir),), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_the_page_renders_every_box_warns_and_writes_nothing():
    with tempfile.TemporaryDirectory() as d:
        run = Path(d)
        (run / "competencies.json").write_text(json.dumps(_comps()), encoding="utf-8")
        (run / "by_stratum.json").write_text(json.dumps(_strata()), encoding="utf-8")
        old = RC.load_current
        RC.load_current = lambda _: (_side(), None)
        try:
            at = _page(run)
            assert any("DRAF" in w.value and "belum diperiksa" in w.value for w in at.warning)
            for name, _ in Q.BOXES.values():
                at.selectbox(key="quadrant::box").set_value(name).run()
                assert not at.exception, [e.value for e in at.exception]
                assert len(at.dataframe) == 1
            at.selectbox(key="quadrant::group").set_value("indonesia").run()
            assert not at.exception, [e.value for e in at.exception]
        finally:
            RC.load_current = old
        assert sorted(p.name for p in run.iterdir()) == ["by_stratum.json", "competencies.json"]


def test_a_missing_or_stale_coverage_file_is_refused():
    with tempfile.TemporaryDirectory() as d:
        at = _page(d)
        assert any("belum memiliki berkas cakupan" in i.value for i in at.info)
        assert not at.dataframe
        old = RC.load_current
        RC.load_current = lambda _: (None, "berubah")
        try:
            at = _page(d)
        finally:
            RC.load_current = old
        assert any("tidak sesuai" in i.value for i in at.info) and not at.dataframe


def test_the_page_only_reads_and_explains_every_result():
    src = (PROJECT_ROOT / "dashboard_v3" / "quadrant_view.py").read_text(encoding="utf-8")
    for banned in ("gold_" + "standard", "leg" + "acy", "subprocess", "requests.", ".write_text",
                   "to_parquet", "seluruh korpus", "whole corpus", "run_llm"):
        assert banned not in src, banned
    for name, entry in Q.EXPLAIN.items():
        assert all(entry.get(k, "").strip() for k in ("what", "how", "source", "limits")), name
        assert f'EXPLAIN["{name}"]' in src
    public = (PROJECT_ROOT / "dashboard_v3" / "public.py").read_text(encoding="utf-8")
    assert "quadrant_view" not in public          # a draft: not on the public page


def _run_standalone() -> int:
    fns = {n: f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)}
    failed = 0
    for name, fn in fns.items():
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
