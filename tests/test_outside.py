"""Tests for `competency.outside` (outside-the-list-v1) and the admin page "Di luar daftar":
where every hard-skill unit and every posting of a run ended up, and why. Every id, phrase
and posting here is invented.

Run:  .venv-ml\\Scripts\\python.exe tests\\test_outside.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd                                                          # noqa: E402

from competency import WORKING_STATUSES                                      # noqa: E402
from competency import outside as O                                          # noqa: E402

P = [f"u-{n:016x}" for n in range(1, 9)]                 # eight invented postings


def _unit(n: int, posting: str, text: str) -> dict:
    return {"evidence_id": f"{posting}#000:{n}-{n + 5}:SH", "posting_id": posting, "text": text}


def _comp(cid: str, units, status: str, blockers=(), n_postings: int = 6) -> dict:
    return {"competency_id": cid, "n_postings": n_postings,
            "statement": {"text": cid.replace("comp-", "").replace("-", " ")},
            "cognitive": {"code": "C3"}, "family": {"id": cid.split("@")[0][5:]},
            "evidence": {"group_id": cid[5:], "evidence_ids": [u["evidence_id"] for u in units]},
            "contract": {"status": status, "blockers": list(blockers)}}


def _fixture():
    u = {"a": _unit(1, P[0], "build web applications"),        # in the list
         "b": _unit(2, P[0], "perform programming"),           # held back (too general)
         "c": _unit(3, P[1], "perform programming"),           # held back only
         "d": _unit(4, P[2], "improve things"),                # family without a competency
         "e": _unit(5, P[3], "calibrate tape robots"),         # no family
         "f": _unit(6, P[1], "calibrate tape libraries"),      # no family
         "g": _unit(7, P[4], "build and test web applications"),   # two competencies
         "h": _unit(8, P[2], "review designs")}                # valid family, level too small
    comps = [_comp("comp-web@C6", [u["a"], u["g"]], WORKING_STATUSES[0]),
             _comp("comp-programming@C3", [u["b"], u["c"]], "eksploratif",
                   ["statement_too_general"], n_postings=40),
             _comp("comp-testweb@C5", [u["g"]], "eksploratif", ["postings<5"], n_postings=2)]
    groups = [{"group_id": "web", "status_code": "valid_cluster",
               "evidence_ids": [u["a"]["evidence_id"], u["g"]["evidence_id"],
                                u["h"]["evidence_id"]]},
              {"group_id": "programming", "status_code": "valid_cluster",
               "evidence_ids": [u["b"]["evidence_id"], u["c"]["evidence_id"]]},
              {"group_id": "mixed", "status_code": "split_required",
               "evidence_ids": [u["d"]["evidence_id"]]}]
    return u, groups, comps


def test_a_unit_takes_the_place_it_reached_with_the_reasons_of_the_method():
    u, groups, comps = _fixture()
    rows = {r["evidence_id"]: r for r in O.unit_fates(list(u.values()), groups, comps)}
    fate = {k: rows[v["evidence_id"]]["fate"] for k, v in u.items()}
    assert fate == {"a": O.IN_LIST, "b": O.HELD_BACK, "c": O.HELD_BACK, "d": O.FAMILY_ONLY,
                    "e": O.NO_FAMILY, "f": O.NO_FAMILY, "g": O.IN_LIST, "h": O.FAMILY_ONLY}
    assert rows[u["b"]["evidence_id"]]["reasons"] == "statement_too_general"
    assert rows[u["d"]["evidence_id"]]["reasons"] == "family_status=split_required"
    assert rows[u["h"]["evidence_id"]]["reasons"] == O.REASON_LEVEL_TOO_SMALL
    # a unit credited to two competencies counts with the one that went furthest
    assert rows[u["g"]["evidence_id"]]["competency_id"] == "comp-web@C6"
    assert rows[u["e"]["evidence_id"]]["group_id"] == ""


def test_a_posting_takes_the_furthest_step_and_the_fates_add_up_to_the_pool():
    u, groups, comps = _fixture()
    urows = O.unit_fates(list(u.values()), groups, comps)
    tags = {P[0]: Counter(SH=2), P[1]: Counter(SH=2, TT=1), P[2]: Counter(SH=2),
            P[3]: Counter(SH=1), P[4]: Counter(SH=1), P[5]: Counter(TT=3, KN=1)}
    rows = O.posting_fates(urows, tags, P)                 # P[6], P[7]: no evidence at all
    fate = {r["posting_id"]: r["fate"] for r in rows}
    assert fate == {P[0]: O.IN_LIST, P[1]: O.HELD_BACK, P[2]: O.FAMILY_ONLY, P[3]: O.NO_FAMILY,
                    P[4]: O.IN_LIST, P[5]: O.OTHER_EVIDENCE_ONLY, P[6]: O.NO_EVIDENCE,
                    P[7]: O.NO_EVIDENCE}
    assert len(rows) == len(P) and set(fate.values()) <= set(O.POSTING_FATES)
    by = {r["posting_id"]: r for r in rows}
    assert by[P[1]][f"n_{O.HELD_BACK}"] == 1 and by[P[1]][f"n_{O.NO_FAMILY}"] == 1
    assert by[P[5]]["n_other_evidence_units"] == 4 and by[P[5]]["n_hard_skill_units"] == 0


def test_held_back_lists_count_the_postings_that_have_nothing_in_the_list():
    u, groups, comps = _fixture()
    urows = O.unit_fates(list(u.values()), groups, comps)
    fate_of = {P[0]: O.IN_LIST, P[1]: O.HELD_BACK}
    hb = O.held_back_lists(urows, comps, fate_of, O.OutsideConfig())
    row = {b["blocker"]: b for b in hb["by_blocker"]}["statement_too_general"]
    assert (row["n_units"], row["n_postings"], row["n_postings_outside_the_list"]) == (2, 2, 1)
    top = hb["largest_held_back_competencies"][0]
    assert top["competency_id"] == "comp-programming@C3" and top["n_postings_outside_the_list"] == 1
    assert "postings" not in {b["blocker"] for b in hb["by_blocker"]}, \
        "the unit of the small competency counts with the working-list competency it is also in"


def _run_folder(tmp: Path) -> Path:
    u, groups, comps = _fixture()
    run = tmp / "run_invented"
    run.mkdir()
    ev = []
    for x in u.values():
        ev.append({**x, "sentence_id": x["posting_id"] + "#000", "tag": "SH", "start": 0,
                   "end": len(x["text"]), "key": x["text"], "score": 1.0, "source": "E0",
                   "sentence_text": x["text"].capitalize() + "."})
    ev.append({"evidence_id": f"{P[5]}#000:0-6:TT", "sentence_id": P[5] + "#000",
               "posting_id": P[5], "tag": "TT", "start": 0, "end": 6, "text": "Python",
               "key": "python", "score": 1.0, "source": "E0", "sentence_text": "Python."})
    pd.DataFrame(ev).to_parquet(run / "evidence.parquet", index=False)
    (run / "groups.json").write_text(json.dumps(groups), encoding="utf-8")
    (run / "competencies.json").write_text(json.dumps(comps), encoding="utf-8")
    (run / "report.json").write_text(json.dumps({
        "denominators": {"n_postings": len(P)}, "grouping": {"grouping_version": "grouping-v2.4"},
        "zone_filter": {"zoning_version": "zoning-v2", "n_sentences": 20, "n_kept": 15,
                        "n_dropped": 5, "evidence_before": {"SH": 10},
                        "evidence_after": {"SH": 8}, "evidence_dropped_share": {"SH": 0.2}}}),
        encoding="utf-8")
    return run


def _build(tmp: Path, pool):
    saved = O._pool_postings
    O._pool_postings = lambda report, ids: pool
    try:
        return O.build(_run_folder(tmp), works=False, log=lambda *_: None)
    finally:
        O._pool_postings = saved


def test_build_writes_three_side_files_whose_counts_add_up():
    with tempfile.TemporaryDirectory() as d:
        out = _build(Path(d), (list(P), {"matches_the_run": True, "n_postings": len(P)}))
        run = Path(d) / "run_invented"
        assert all((run / f).is_file() for f in (O.FILE, O.UNITS_FILE, O.POSTINGS_FILE))
        p, un = out["postings"], out["units"]
        assert sum(p["by_fate"].values()) == p["n_postings"] == len(P)
        assert p["n_in_working_list"] + p["n_outside_the_list"] == len(P)
        assert p["by_fate"] == {O.IN_LIST: 2, O.HELD_BACK: 1, O.FAMILY_ONLY: 1, O.NO_FAMILY: 1,
                                O.OTHER_EVIDENCE_ONLY: 1, O.NO_EVIDENCE: 2}
        assert sum(un["by_fate"].values()) == un["n_hard_skill_units"] == 8
        assert un["n_units_credited_to_more_than_one_competency"] == 1
        assert out["sentence_filter"]["trace"] is None and "rare_wording" not in out
        assert len(pd.read_parquet(run / O.POSTINGS_FILE)) == len(P)
        assert len(pd.read_parquet(run / O.UNITS_FILE)) == 8
        assert set(out["sample"]) == set(O.OUTSIDE_FATES)
        assert "not findings" in out["notice"]


def test_a_changed_pool_is_said_and_the_postings_without_evidence_are_still_counted():
    with tempfile.TemporaryDirectory() as d:
        out = _build(Path(d), (None, {"matches_the_run": False, "why": "pool changed"}))
        p = out["postings"]
        assert out["pool"]["matches_the_run"] is False
        assert p["by_fate"][O.NO_EVIDENCE] == 2 and sum(p["by_fate"].values()) == len(P)


def test_a_side_file_older_than_its_run_is_stale():
    with tempfile.TemporaryDirectory() as d:
        _build(Path(d), (list(P), {"matches_the_run": True}))
        run = Path(d) / "run_invented"
        assert O.is_stale(run) == []
        (run / "competencies.json").write_text("[]", encoding="utf-8")
        assert O.is_stale(run) == ["competencies.json"]


def test_the_works_named_in_rare_wording_are_read_with_the_groupings_own_reader():
    from competency import stability as ST
    from competency.evidence import Evidence
    u, groups, comps = _fixture()
    urows = O.unit_fates(list(u.values()), groups, comps)
    evidence = [Evidence(x["evidence_id"], x["posting_id"] + "#000", x["posting_id"], "SH", 0,
                         len(x["text"]), x["text"], x["text"], 1.0, "E0", x["text"])
                for x in u.values()]
    fate_of = {P[0]: O.IN_LIST, P[1]: O.HELD_BACK, P[3]: O.NO_FAMILY}
    rw = O.works_in_rare_wording(urows, evidence, {}, fate_of,
                                 O.OutsideConfig(min_work_postings=1), log=lambda *_: None)
    assert rw["n_units_in_no_family"] == 2
    assert sum(rw["n_units_by_what_the_phrase_names"].values()) == 2
    for w in rw["most_named_works"]:
        assert w["n_postings_outside_the_list"] <= w["n_postings"] and w["phrases"]
    assert ST.grouping_of({}).steady_first_stage is False     # a run that says nothing used none


def test_nothing_in_the_chain_reads_the_side_files_and_the_module_decides_nothing():
    src = (PROJECT_ROOT / "competency" / "outside.py").read_text(encoding="utf-8")
    for banned in ("StudyFacts", "stability_validated", "priority_order", "capped_caller",
                   "run_llm", "call_model"):
        assert banned not in src, banned
    assert '"competencies.json").write' not in src and "'competencies.json').write" not in src
    names = ("outside_the_list", "outside_units", "outside_postings", "competency.outside",
             "import outside")
    for folder in ("competency", "governance", "fivetag", "clustering", "labeling"):
        for path in (PROJECT_ROOT / folder).glob("*.py"):
            if path.name == "outside.py":
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for n in names:
                # the registry lists the report's version; it may import the module for that
                # constant, and still may not read a side file
                if path.name == "config_registry.py" and n == "import outside":
                    continue
                assert n not in text, (path.name, n)


def test_the_page_cannot_collect_or_pay_and_explains_every_result():
    from dashboard_v3 import outside_view as V
    src = (PROJECT_ROOT / "dashboard_v3" / "outside_view.py").read_text(encoding="utf-8")
    for banned in ("capped_caller", "run_llm", "call_model", "gold_" + "standard", "leg" + "acy",
                   '"--go"', "'--go'", "requests.", "pipeline_orchestrator", "subprocess",
                   "seluruh korpus", "whole corpus", ".write_text", "to_parquet"):
        assert banned not in src, banned
    for name, entry in V.EXPLAIN.items():
        for part in ("what", "how", "source", "limits"):
            assert entry.get(part, "").strip(), (name, part)
        assert f'_exp(st, "{name}")' in src, f"the explanation {name} is never drawn"
    assert set(V.FATE_TEXT) == set(O.POSTING_FATES) == set(V.FATE_SHORT)


def test_the_page_renders_every_tab_on_an_invented_run():
    from streamlit.testing.v1 import AppTest
    with tempfile.TemporaryDirectory() as d:
        _build(Path(d), (list(P), {"matches_the_run": True, "n_postings": len(P)}))

        def app(run_dir):
            import streamlit as st
            from pathlib import Path
            from dashboard_v3 import outside_view
            outside_view.render(st, Path(run_dir))
        at = AppTest.from_function(app, args=(str(Path(d) / "run_invented"),),
                                   default_timeout=120).run()
        assert not at.exception, [e.value for e in at.exception]
        labels = {m.label: m.value for m in at.metric}
        assert labels["Lowongan yang dibaca run"] == "8"
        assert labels["Memiliki frasa di daftar kerja"] == "2"
        assert labels["Di luar daftar"] == "6"
        assert len(at.tabs) == 6
        at.selectbox(key="outside::fate").set_value(O.NO_FAMILY).run()
        assert not at.exception, [e.value for e in at.exception]


def test_the_page_says_how_to_build_the_side_file_when_there_is_none():
    from streamlit.testing.v1 import AppTest
    with tempfile.TemporaryDirectory() as d:
        def app(run_dir):
            import streamlit as st
            from pathlib import Path
            from dashboard_v3 import outside_view
            outside_view.render(st, Path(run_dir))
        at = AppTest.from_function(app, args=(d,), default_timeout=120).run()
        assert not at.exception, [e.value for e in at.exception]
        assert any("competency.outside build" in i.value for i in at.info)


def _run_standalone() -> int:
    fns = {n: f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)}
    passed, failed = 0, []
    for name, fn in fns.items():
        try:
            fn()
            passed += 1
            print(f"  PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
    print(f"{passed}/{len(fns)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run_standalone())
