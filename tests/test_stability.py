"""Tests for competency.stability (`stability-v1`, EXP-072): what is left out of the
evidence, and how a perturbed run is compared with its base. Every phrase, posting
and competency here is invented; no test runs the chain or reads the corpus.

Run:  .venv-ml\\Scripts\\python.exe tests\\test_stability.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from competency import stability as ST                                      # noqa: E402
from competency.evidence import Evidence                                    # noqa: E402


def _evidence(n_postings=50, per_posting=4):
    out = []
    for p in range(n_postings):
        pid = f"u-{p:016x}"
        for i in range(per_posting):
            sid = f"{pid}#{i:03d}"
            for tag, text in (("SH", f"build thing {p} {i}"), ("TT", f"tool {i}")):
                out.append(Evidence(f"{sid}:0-5:{tag}", sid, pid, tag, 0, 5, text, text, 1.0,
                                    "E0", f"sentence {p} {i}"))
    return out


def _comp(cid, statement, n, status="eksploratif_menunggu_korpus", code="C6"):
    return {"competency_id": cid, "statement": {"text": statement}, "n_postings": n,
            "share_of_postings": n / 1000, "contract": {"status": status},
            "cognitive": {"code": code}, "evidence": {"members": [{"text": statement}]}}


def test_config_refuses_unknown_kinds_and_shares_out_of_range():
    for bad in (dict(kind="sentences"), dict(share=0.0), dict(share=0.5), dict(share=-0.1),
                dict(kind="none", share=0.002)):
        try:
            ST.StabilityConfig(**bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    assert ST.StabilityConfig("none", 0.0).name == "none"
    assert ST.StabilityConfig("units", 0.002, 3).name == "units_0.002_seed3"


def test_units_leave_out_takes_the_exact_share_of_hard_skill_units_only():
    ev = _evidence()                                    # 200 SH, 200 TT
    kept, info = ST.leave_out(ev, ST.StabilityConfig("units", 0.05, 1))
    assert info["n_pool"] == 200 and info["n_removed_units"] == 10
    assert len(kept) == len(ev) - 10
    assert all(i.endswith(":SH") for i in info["removed_ids"])
    assert sum(1 for e in kept if e.tag == "TT") == 200          # no other tag is touched
    assert [e.evidence_id for e in kept] == [e.evidence_id for e in ev
                                             if e.evidence_id not in set(info["removed_ids"])]


def test_the_draw_depends_on_the_seed_and_not_on_the_order_of_the_table():
    ev = _evidence()
    cfg = ST.StabilityConfig("units", 0.05, 1)
    a = ST.leave_out(ev, cfg)[1]["removed_ids"]
    assert a == ST.leave_out(ev, cfg)[1]["removed_ids"]                    # same seed, same draw
    assert a == ST.leave_out(list(reversed(ev)), cfg)[1]["removed_ids"]    # order of the table
    assert a != ST.leave_out(ev, ST.StabilityConfig("units", 0.05, 2))[1]["removed_ids"]
    assert a != ST.leave_out(ev, ST.StabilityConfig("postings", 0.05, 1))[1]["removed_ids"]


def test_postings_leave_out_takes_whole_postings_with_every_tag():
    ev = _evidence()
    kept, info = ST.leave_out(ev, ST.StabilityConfig("postings", 0.1, 1))
    gone = set(info["removed_postings"])
    assert len(gone) == 5 and info["n_removed_units"] == 5 * 4
    assert not any(e.posting_id in gone for e in kept)
    assert len(kept) == len(ev) - 5 * 4 * 2


def _evidence_with_core():
    """30 phrases seen in one posting each (the tail) and 6 seen in 4 postings (the core)."""
    out = []
    def add(pid, i, text):
        sid = f"{pid}#{i:03d}"
        out.append(Evidence(f"{sid}:0-5:SH", sid, pid, "SH", 0, 5, text, text, 1.0, "E0", "s"))
    for p in range(30):
        add(f"u-{p:016x}", 0, f"rare work {p}")
    for c in range(6):
        for p in range(4):
            add(f"u-{100 + p:016x}", c, f"common work {c}")
    return out                                          # 30 tail units, 24 core units


def test_tail_units_leave_the_clustered_phrases_exactly_as_they_were():
    ev = _evidence_with_core()
    kept, info = ST.leave_out(ev, ST.StabilityConfig("tail_units", 0.1, 1))
    assert info["n_core_phrases"] == 6 and info["n_pool"] == 30
    assert info["n_removed_units"] == round(0.1 * 54)   # a share of ALL hard-skill units
    gone = set(info["removed_ids"])
    assert all(e.key.startswith("rare") for e in ev if e.evidence_id in gone)
    assert sum(1 for e in kept if e.key.startswith("common")) == 24


def test_core_phrases_are_left_out_whole():
    ev = _evidence_with_core()
    kept, info = ST.leave_out(ev, ST.StabilityConfig("core_phrases", 0.34, 1))
    assert info["n_pool"] == 6 and info["n_removed_phrases"] == 2
    assert info["n_removed_units"] == 8
    left = {e.key for e in kept if e.key.startswith("common")}
    assert len(left) == 4 and sum(1 for e in kept if e.key.startswith("rare")) == 30
    assert all(sum(1 for e in kept if e.key == k) == 4 for k in left)


def test_nothing_left_out_returns_the_table_unchanged():
    ev = _evidence(5)
    kept, info = ST.leave_out(ev, ST.StabilityConfig("none", 0.0))
    assert kept == ev and info["removed_ids"] == []


def test_adjusted_rand_is_one_for_the_same_grouping_under_other_names_and_near_zero_at_random():
    a = ["g1"] * 5 + ["g2"] * 5
    assert ST._adjusted_rand(a, ["x"] * 5 + ["y"] * 5) == 1.0
    assert abs(ST._adjusted_rand(a, ["x", "y"] * 5)) < 0.2
    assert ST._adjusted_rand(["g"], ["x"]) is None
    try:                                              # the same value as the usual library
        from sklearn.metrics import adjusted_rand_score
    except ImportError:
        return
    b = ["x", "x", "y", "y", "y", "z", "z", "x", "y", "z"]
    assert abs(ST._adjusted_rand(a, b) - adjusted_rand_score(a, b)) < 1e-12


def test_grouping_agreement_counts_units_that_stay_with_most_of_their_old_group():
    base = {f"e{i}": "A" for i in range(6)} | {f"e{i}": "B" for i in range(6, 10)}
    # group A splits 4 + 2, group B stays whole, e10 and e11 are grouped in one run only
    other = ({f"e{i}": "P" for i in range(4)} | {"e4": "Q", "e5": "Q"}
             | {f"e{i}": "R" for i in range(6, 10)} | {"e10": "R"})
    base["e11"] = "B"
    units = [f"e{i}" for i in range(13)]                # e12 is grouped in neither run
    g = ST.grouping_agreement(base, other, units)
    assert g["n_units"] == 13 and g["n_grouped_in_both"] == 10
    assert g["n_grouped_in_base_only"] == 1 and g["n_grouped_in_other_only"] == 1
    assert g["n_grouped_in_neither"] == 1
    assert g["stays_with_most"] == 0.8                  # (4 of A + 4 of B) / 10
    assert g["same_state"] == round(11 / 13, 6)
    assert 0 < g["adjusted_rand"] < 1
    same = ST.grouping_agreement(base, {k: v + "'" for k, v in base.items()}, units)
    assert same["adjusted_rand"] == 1.0 and same["stays_with_most"] == 1.0


def test_working_list_keeps_working_statuses_only_and_joins_one_line():
    comps = [_comp("a", "Build  APIs", 100), _comp("b", "build apis", 20),
             _comp("c", "Build APIs", 7, code="C3"),
             _comp("d", "Develop solutions", 500, status="eksploratif")]
    lines = ST.working_list(comps)
    assert lines == {("build apis", "C6"): 120, ("build apis", "C3"): 7}


def test_list_agreement_reads_kept_demand_jaccard_and_top_k():
    base = {(f"s{i}", "C6"): 100 - i for i in range(10)}
    other = {k: v for k, v in base.items() if k[0] not in ("s1", "s9")}
    other[("new line", "C3")] = 99
    r = ST.list_agreement(base, other, top_ks=(3, 5))
    assert r["n_lines"] == [10, 9] and r["n_shared"] == 8 and r["kept"] == 0.8
    assert r["demand_kept"] == round((sum(base.values()) - 99 - 91) / sum(base.values()), 6)
    assert r["jaccard"] == round(8 / 11, 6)
    # top 3 of the base: s0 s1 s2; of the other: s0, new line, s2
    assert r["top_k"]["3"] == {"shared": 2, "jaccard": 0.5}
    assert r["largest_lines_gone"][0] == {"statement": "s1", "level": "C6", "postings": 99}
    assert r["largest_lines_new"] == [{"statement": "new line", "level": "C3", "postings": 99}]
    same = ST.list_agreement(base, dict(base), top_ks=(3,))
    assert same["kept"] == 1.0 and same["jaccard"] == 1.0 and same["top_k"]["3"]["jaccard"] == 1.0


def test_self_check_is_identical_only_when_every_competency_is_the_same():
    a = [_comp("a", "Build APIs", 100), _comp("b", "Test software", 50, code="C5")]
    assert ST.identical(a, [dict(c) for c in reversed(a)])["identical"] is True
    for change in (dict(n_postings=99), dict(statement={"text": "Build API"}),
                   dict(contract={"status": "eksploratif"}), dict(cognitive={"code": "C3"})):
        b = [dict(a[0], **change), a[1]]
        assert ST.identical(a, b)["identical"] is False, change
    assert ST.identical(a, a[:1])["identical"] is False


def test_summary_gives_mean_and_range_per_kind_and_share_and_reports_the_self_check():
    def m(kind, share, seed, kept):
        return {"base_run": "r", "config": {"kind": kind, "share": share, "seed": seed},
                "left_out": {"n_removed_units": 10},
                "grouping": {"stays_with_most": kept, "adjusted_rand": kept, "same_state": kept},
                "list": {"kept": kept, "demand_kept": kept, "jaccard": kept,
                         "spearman_demand_shared": None,
                         "top_k": {"10": {"shared": 9, "jaccard": kept}}},
                "self_check": {"identical": kind == "none", "n_same": 1, "n": [1, 1]}}
    s = ST.summarise([m("units", 0.002, 2, 0.6), m("units", 0.002, 1, 0.8),
                      m("units", 0.01, 1, 0.5), m("none", 0.0, 1, 1.0)])
    assert s["self_check"]["identical"] is True
    assert [(r["kind"], r["share"], r["seeds"]) for r in s["rows"]] == [
        ("units", 0.002, [1, 2]), ("units", 0.01, [1])]
    assert s["rows"][0]["list_kept"] == {"mean": 0.7, "min": 0.6, "max": 0.8}
    assert s["rows"][0]["spearman_demand_shared"] is None
    text = ST.summary_text(s)
    assert "units 0.002" in text and "True" in text
    assert "NOT RUN" in ST.summary_text(ST.summarise([m("units", 0.002, 1, 0.8)]))


def test_core_lines_are_those_that_return_in_every_run():
    base = {("a", "C6"): 60, ("b", "C6"): 30, ("c", "C3"): 10}
    runs = [{("a", "C6"): 58, ("b", "C6"): 30}, {("a", "C6"): 61, ("z", "C6"): 5}]
    core = ST.core_lines(base, runs)
    assert core == {"n_runs": 2, "n_lines": 3, "n_in_every_run": 1,
                    "share_in_every_run": round(1 / 3, 6), "demand_in_every_run": 0.6,
                    "n_in_no_run": 1, "demand_in_no_run": 0.1}
    assert ST.core_lines(base, []) is None


def test_a_stored_list_gives_the_same_lines_as_the_competencies_it_was_written_from():
    comps = [_comp("a", "Build  APIs", 100), _comp("b", "build apis", 20),
             _comp("d", "Develop solutions", 500, status="eksploratif")]
    rows = [{"competency_id": c["competency_id"], "statement": c["statement"]["text"],
             "level": c["cognitive"]["code"], "n_postings": c["n_postings"],
             "status": c["contract"]["status"]} for c in comps]
    assert ST.lines_of_list(rows) == ST.working_list(comps) == {("build apis", "C6"): 120}


def test_no_pass_mark_and_no_study_fact_is_set_by_this_module():
    src = (PROJECT_ROOT / "competency" / "stability.py").read_text(encoding="utf-8")
    code = src.split('"""', 2)[2]                       # everything after the module text
    for word in ("StudyFacts", "stability_validated", "pass_mark", "min_stability", "facts="):
        assert word not in code, word
    assert "DATA\" / \"competency\" / \"stability\"" in code     # output stays in the ignored folder


def test_output_under_the_gold_standard_is_refused():
    try:
        ST._guard(PROJECT_ROOT / "DATA" / "gold_standard" / "x")
        raise AssertionError("accepted")
    except SystemExit:
        pass


def _run_standalone() -> int:
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS {name}")
        except Exception as exc:                                            # noqa: BLE001
            failed.append(name)
            print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed"
          + (f", {len(failed)} FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
