"""Tests for competency/rank_metrics.py and competency/ranking_ablation.py
(ranking-ablation-v1).

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_ranking_ablation.py

The measures are tested on lists made by hand; the ablation on invented competencies in a
temporary folder. No run under DATA/ is read or written, and no model or network is used.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from competency import rank_metrics as M                                   # noqa: E402
from competency import ranking_ablation as RA                              # noqa: E402

AWAIT = "eksploratif_menunggu_korpus"


def _close(a, b, eps=1e-9):
    return a is not None and abs(a - b) < eps


# ------------------------------------------------------------------ the measures
def test_ndcg_of_the_best_order_is_one_and_of_the_reversed_order_is_known():
    rel = {"a": 3, "b": 2, "c": 1}
    assert _close(M.ndcg_at_k(["a", "b", "c"], rel, 3)["ndcg"], 1.0)
    dcg = 1 / math.log2(2) + 2 / math.log2(3) + 3 / math.log2(4)
    idcg = 3 / math.log2(2) + 2 / math.log2(3) + 1 / math.log2(4)
    r = M.ndcg_at_k(["c", "b", "a"], rel, 3)
    assert _close(r["ndcg"], dcg / idcg) and _close(r["ndcg"], 0.789998, 1e-6)
    ex = M.ndcg_at_k(["c", "b", "a"], rel, 3, "exponential")
    assert _close(ex["dcg"], 1 + 3 / math.log2(3) + 7 / 2)


def test_ndcg_with_ties_unjudged_items_and_k_beyond_the_list():
    assert _close(M.ndcg_at_k(["b", "a", "c"], {"a": 2, "b": 2, "c": 0}, 3)["ndcg"], 1.0)
    r = M.ndcg_at_k(["x", "a"], {"a": 3}, 2)
    assert r["n_unjudged"] == 1 and _close(r["ndcg"], (3 / math.log2(3)) / 3)
    short = M.ndcg_at_k(["a"], {"a": 3, "b": 3}, 3)
    assert short["too_small"] and short["n_items"] == 1
    assert _close(short["ndcg"], 3 / (3 + 3 / math.log2(3)))


def test_ndcg_is_undefined_when_the_reference_finds_nothing_relevant():
    r = M.ndcg_at_k(["a", "b"], {"a": 0, "b": 0}, 2)
    assert r["ndcg"] is None and r["ideal_dcg"] == 0
    try:
        M.gain(2, "cubic")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown gain was accepted")


def test_precision_at_k():
    r = M.precision_at_k(["a", "b", "c", "d"], {"a": 3, "b": 1, "c": 2}, 3, cut=2)
    assert r["hits"] == 2 and _close(r["precision"], 2 / 3) and r["n_unjudged"] == 0
    r = M.precision_at_k(["d", "a"], {"a": 3}, 5, cut=2)
    assert r["too_small"] and _close(r["precision"], 0.5) and r["n_unjudged"] == 1
    assert M.precision_at_k([], {"a": 3}, 5, cut=2)["precision"] is None


def test_jaccard_entries_exits_rank_shift_and_kendall_tau():
    a = ["a", "b", "c", "d"]
    assert M.jaccard_at_k(a, a, 3) == 1.0
    assert M.jaccard_at_k(["a", "b"], ["c", "d"], 2) == 0.0
    assert M.jaccard_at_k([], [], 10) is None
    assert _close(M.jaccard_at_k(a, ["a", "c", "e", "b"], 3), 2 / 4)
    ee = M.entries_exits(a, ["a", "c", "e", "b"], 3)
    assert ee == {"entries": ["e"], "exits": ["b"]}
    rs = M.rank_shift(a, ["d", "b", "c", "a"])
    assert rs["max_shift"] == 3 and rs["max_shift_item"] == "a" and rs["n_moved"] == 2
    assert _close(rs["mean_abs_shift"], 1.5)
    assert M.kendall_tau(a, a) == 1.0 and M.kendall_tau(a, a[::-1]) == -1.0
    assert M.kendall_tau(["a"], ["a"]) is None
    c = M.compare(a, a[::-1], ks=(2, 10))
    assert c["at_k"]["2"]["jaccard"] == 0.0 and c["at_k"]["10"]["too_small"]


def test_the_reviewers_are_read_alone_and_as_their_mean_and_one_can_be_left_out():
    by = {"R1": {"a": 3, "b": 0}, "R2": {"a": 1, "b": 2}}
    assert M.mean_relevance(by) == {"a": 2.0, "b": 1.0}
    assert M.mean_relevance(by, leave_out="R1") == {"a": 1.0, "b": 2.0}
    ev = M.evaluate(["a", "b"], by, 2)
    assert ev["n_reviewers"] == 2 and set(ev["by_reviewer"]) == {"R1", "R2"}
    assert _close(ev["by_reviewer"]["R1"]["ndcg"]["ndcg"], 1.0)
    assert ev["by_reviewer"]["R2"]["ndcg"]["ndcg"] < 1.0
    seen = []

    def order_without(r):
        seen.append(r)
        return ["b", "a"] if r == "R2" else ["a", "b"]
    lo = M.leave_one_reviewer_out(order_without, by, 2)
    assert seen == ["R1", "R2"]
    assert _close(lo["by_reviewer"]["R2"]["ndcg"], 1.0)


# ------------------------------------------------------------------ the ablation
def _comp(cid, n, groups, cohesion, status=AWAIT, okupasi=("Backend Developer",)):
    return {"competency_id": cid, "n_postings": n, "n_posting_groups": groups,
            "share_of_postings": n / 1000,
            "statement": {"text": f"Develop thing {cid}", "grounding": 1.0},
            "evidence": {"cohesion_own": cohesion}, "contract": {"status": status, "blockers": []},
            "kkni": {"level": 4}, "temporal": {"persistence_weight": None},
            "okupasi": [{"occupation_en": o, "is_official": o == "Programmer"}
                        for o in okupasi]}


def _comps(n=14):
    out = []
    for i in range(n):
        out.append(_comp(f"c{i:02d}", 10 + (i * 7) % 23, 3 + (i * 5) % 11, ((i * 3) % 10) / 10,
                         okupasi=("Backend Developer", "Programmer") if i % 2 else
                         ("Backend Developer",)))
    out.append(_comp("p1", 30, 12, 0.5))
    out.append(_comp("p2", 12, 9, 0.8))
    out.append(_comp("x9", 50, 20, 0.9, status="eksploratif"))
    return out


def _classes(comps):
    return {"version": "classes-v1",
            "competencies": {c["competency_id"]: {
                "class": "proses_rekayasa" if c["competency_id"].startswith("p") else "teknis_inti",
                "would_change_with": ({"review=off": {"class": "teknis_inti"}}
                                      if c["competency_id"] == "p1" else {})}
                for c in comps},
            "pendukung": {"terms": [{"key": "communication"}]},
            "sinyal_lain": {"general_duties": {"items": []}}}


def test_a_constant_or_absent_component_is_reported_inert_with_no_jaccard():
    comps = _comps()
    out = RA.run_ablation(comps, _classes(comps), None, None)
    loo = out["main_cells"]["teknis_inti"]["leave_one_out"]
    for comp in ("grounding", "future", "expert_acceptance"):
        assert loo[comp]["inert"] is True and "at_k" not in loo[comp], comp
    assert "constant" in loo["grounding"]["reason"]
    assert "not available" in loo["future"]["reason"]
    assert loo["prevalence"]["inert"] is False and "10" in loo["prevalence"]["at_k"]
    assert set(out["inert_components"]["main_cells"]) == {"grounding", "future",
                                                          "expert_acceptance"}
    # the exploratory competency is not on the working list, so not in any cell
    assert "x9" not in out["main_cells"]["teknis_inti"]["top"]


def test_without_a_reference_ndcg_and_p_at_k_are_not_available():
    comps = _comps()
    out = RA.run_ablation(comps, _classes(comps), None, None)
    assert out["reference"] == {"available": False, "reason": RA.NOT_AVAILABLE}
    assert out["run_level"]["tanpa taxonomy linking"]["computed"] is False
    assert out["run_level"]["P3-tanpa-persistensi"]["computed"] is False


def test_a_small_cell_is_flagged_and_its_jaccard_is_not_read_in_the_digest():
    comps = _comps()
    out = RA.run_ablation(comps, _classes(comps), None, None)
    cell = out["main_cells"]["proses_rekayasa"]
    assert cell["n"] == 2 and cell["too_small_for"] == [10, 20]
    d = RA.digest(out)["proses_rekayasa"]["leave_one_out"]
    assert d["prevalence"]["jaccard@10"] == "too small (n < K)"
    big = out["main_cells"]["teknis_inti"]
    assert big["n"] == 14 and big["too_small_for"] == [20]
    sizes = out["cell_sizes"]
    labels = {r["okupasi"]: r["label"] for r in sizes["cells"]}
    assert labels == {"Backend Developer": "komunitas", "Programmer": "resmi"}
    assert out["class_switches"]["switches"]["review=off"]["n_moved_in_the_working_list"] == 1


def test_the_reference_is_read_per_reviewer_and_as_their_mean():
    comps = _comps()
    rows = [{"reviewer": r, "class": "teknis_inti", "okupasi": None, "k": 10,
             "competency_id": c["competency_id"], "relevance": (i + j) % 4}
            for j, r in enumerate(("R1", "R2", "R3")) for i, c in enumerate(comps[:10])]
    f = Path(tempfile.mkdtemp(prefix="ref_")) / "c4.json"
    f.write_text(json.dumps({"format": RA.REFERENCE_FORMAT, "rows": rows, "provenance": {
        "kind": "expert", "instrument": "INS-C-DEVELOP v3.0 C-4", "created": "2027-01-01"}}),
        encoding="utf-8")
    ref = RA.load_reference(f, {c["competency_id"] for c in comps})
    out = RA.run_ablation(comps, _classes(comps), None, None, reference=ref)
    cell = out["reference"]["cells"]["teknis_inti|*|K=10"]
    assert out["reference"]["available"] and out["reference"]["synthetic"] is False
    assert set(cell["full"]["by_reviewer"]) == {"R1", "R2", "R3"}
    assert cell["full"]["mean_of_reviewers"]["ndcg"]["ndcg"] is not None
    assert "without coherence" in cell and "without expert_acceptance" not in cell


def test_the_reference_loader_refuses_what_it_cannot_trust():
    good_row = {"reviewer": "R1", "class": "teknis_inti", "k": 10, "competency_id": "c00",
                "relevance": 2}
    prov = {"kind": "expert", "instrument": "C-4", "created": "2027-01-01"}
    cases = {
        "format": {"format": "other", "rows": [good_row], "provenance": prov},
        "provenance": {"format": RA.REFERENCE_FORMAT, "rows": [good_row]},
        "kind": {"format": RA.REFERENCE_FORMAT, "rows": [good_row],
                 "provenance": {**prov, "kind": "guess"}},
        "relevance": {"format": RA.REFERENCE_FORMAT, "rows": [{**good_row, "relevance": 4}],
                      "provenance": prov},
        "class": {"format": RA.REFERENCE_FORMAT, "rows": [{**good_row, "class": "lainnya"}],
                  "provenance": prov},
        "K must": {"format": RA.REFERENCE_FORMAT, "rows": [{**good_row, "k": 15}],
                   "provenance": prov},
        "twice": {"format": RA.REFERENCE_FORMAT, "rows": [good_row, good_row],
                  "provenance": prov},
        "not a competency": {"format": RA.REFERENCE_FORMAT,
                             "rows": [{**good_row, "competency_id": "zz"}], "provenance": prov},
    }
    for why, data in cases.items():
        f = Path(tempfile.mkdtemp(prefix="ref_bad_")) / "c4.json"
        f.write_text(json.dumps(data), encoding="utf-8")
        try:
            RA.load_reference(f, {"c00"})
        except RA.ReferenceError as e:
            assert why in str(e), (why, str(e))
        else:
            raise AssertionError(f"accepted a reference that should be refused ({why})")


def test_a_synthetic_reference_is_refused_beside_a_run():
    synth = RA.Reference({"kind": "synthetic", "instrument": "C-4", "created": "x"}, (),
                         str(Path(tempfile.mkdtemp()) / "fake.json"))
    run = RA.RUNS_DIR / "an_invented_run"                 # only a path; nothing is written
    for out_dir in (None, RA.RUNS_DIR / "rehearsal", run / "sub"):
        try:
            RA.guard_output(run, out_dir, synth)
        except RA.ReferenceError as e:
            assert "SYNTHETIC" in str(e)
        else:
            raise AssertionError(f"a synthetic reference was allowed into {out_dir}")
    elsewhere = Path(tempfile.mkdtemp(prefix="rehearsal_"))
    assert RA.guard_output(run, elsewhere, synth) == elsewhere
    beside = RA.Reference(synth.provenance, (), str(RA.RUNS_DIR / "x" / "fake.json"))
    try:
        RA.guard_output(run, elsewhere, beside)
    except RA.ReferenceError as e:
        assert "beside the evidence" in str(e)
    else:
        raise AssertionError("a synthetic file lying under the runs folder was used")
    try:
        RA.guard_output(run, RA.GS_DIR / "iaa", None)
    except RA.ReferenceError:
        pass
    else:
        raise AssertionError("an ablation was allowed under DATA/gold_standard/")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_writing_the_ablation_changes_none_of_the_run_files():
    from competency import classes as K
    from competency import priority as P
    run = Path(tempfile.mkdtemp(prefix="abl_run_"))
    comps = _comps()
    (run / "competencies.json").write_text(json.dumps(comps), encoding="utf-8")
    (run / "groups.json").write_text("[]", encoding="utf-8")
    cls = _classes(comps)
    cls["computed_from"] = K._hashes(run)
    (run / "classes.json").write_text(json.dumps(cls), encoding="utf-8")
    P.write(run)
    before = {p.name: _sha(p) for p in run.iterdir()}
    out = RA.write(run)
    after = {p.name: _sha(p) for p in run.iterdir()}
    assert set(after) - set(before) == {RA.FILE_NAME}
    assert all(after[k] == v for k, v in before.items())
    assert out["computed_from"]["competencies.json"] == K.file_sha256(run / "competencies.json")
    assert RA.load(run)["version"] == RA.ABLATION_VERSION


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
