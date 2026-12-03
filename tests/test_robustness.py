"""Tests for competency.robustness (EXP-036): comparing two competency runs and
the time check of the persistence weight. Every competency and posting here is
invented.

Run:  .venv-ml\\Scripts\\python.exe tests\\test_robustness.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from competency import robustness as RB                                     # noqa: E402


def _comp(cid, statement, n, share, status="kandidat_tinjauan", code="C6", members=None):
    return {"competency_id": cid, "statement": {"text": statement}, "n_postings": n,
            "share_of_postings": share, "contract": {"status": status},
            "cognitive": {"code": code},
            "evidence": {"members": [{"text": m} for m in (members or [statement])]}}


def test_spearman_handles_ties_and_refuses_too_few_pairs():
    assert RB.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert RB.spearman([1, 2, 3, 4], [40, 30, 20, 10]) == -1.0
    assert RB.spearman([1, 1, 2], [5, 5, 9]) == 1.0                  # ties take average ranks
    assert RB.spearman([1, 2], [1, 2]) is None and RB.spearman([1, 1, 1], [1, 2, 3]) is None
    try:                                                             # unequal lengths: an error,
        RB.spearman([1, 2, 3], [1, 2])                               # not a silent None
        raise AssertionError("unequal lengths accepted")
    except ValueError:
        pass


def test_level_mix_counts_competencies_and_weights_postings_per_level():
    mix = RB.level_mix([_comp("a", "Develop apps", 30, 0.3, code="C6"),
                        _comp("b", "Apply tests", 10, 0.1, code="C3"),
                        {**_comp("c", "Perform x", 10, 0.1), "cognitive": {}}])
    assert mix["competencies"] == {"C3": 1, "C6": 1, "none": 1}
    assert mix["posting_weighted_share"] == {"C3": 0.2, "C6": 0.6, "none": 0.2}


def test_compare_pairs_competencies_by_their_phrases_and_reads_shares_not_counts():
    base = [_comp("b1", "Develop web applications", 100, 0.10),
            _comp("b2", "Review code", 80, 0.08),
            _comp("b3", "Write tests", 60, 0.06),
            _comp("b4", "Build pipelines", 5, 0.005, status="eksploratif")]
    # another corpus, ten times smaller: the same work, other ids and counts
    other = [_comp("o1", "Develop web applications", 10, 0.10),
             _comp("o2", "Write tests", 7, 0.07),
             _comp("o3", "Review code", 5, 0.05, status="eksploratif"),
             _comp("o4", "Design databases", 3, 0.03)]
    r = RB.compare(base, other, top_ks=(1, 3))
    assert r["n_candidates"] == [3, 3] and r["n_paired"] == 3
    assert r["n_paired_by_statement_only"] == 0
    p = r["paired_by_phrases_or_unique_statement"]
    assert p == r["paired_by_phrases_only"]
    assert p["base_candidates_found"] == 1.0                 # all three found ...
    assert round(p["base_candidates_found_as_candidates"], 2) == 0.67   # ... one only as exploratory
    assert p["top_k_overlap"] == {"1": 1.0, "3": round(2 / 3, 4)}
    # both sides candidates: b1-o1 and b3-o2 (review code is exploratory in `other`)
    assert p["n_candidate_pairs"] == 2 and p["spearman_shares_candidate_pairs"] is None
    assert r["level_mix"][0]["posting_weighted_share"]["C6"] == 1.0
    # "siap ditelaah formal" counts as a candidate too
    assert RB.compare([_comp("b", "Review code", 9, 0.1, status="siap_ditelaah_formal")],
                      [_comp("o", "Review code", 9, 0.1)])["n_candidates"] == [1, 1]


def test_an_identical_generic_statement_does_not_pair_families_without_a_shared_phrase():
    from competency.profile import match_detail
    # "Develop applications" twice in each run (generic): never paired by the statement
    base = [_comp("b1", "Develop applications", 50, 0.05, members=["php development"]),
            _comp("b2", "Develop applications", 40, 0.04, members=["build chatbots"]),
            _comp("b3", "Design databases", 30, 0.03, members=["design schemas", "model data"])]
    other = [_comp("o1", "Develop applications", 50, 0.05, members=["plugin development"]),
             _comp("o2", "Develop applications", 40, 0.04, members=["animation"]),
             # a unique statement, one phrase shared but Jaccard below 0.5: paired by statement
             _comp("o3", "Design databases", 30, 0.03,
                   members=["design schemas", "normalise tables", "index tables"])]
    d = match_detail(base, other)
    assert set(d) == {"o3"} and d["o3"][0] == "b3" and d["o3"][2] == "statement"
    # and ties go to the larger phrase overlap, not to the id order
    base2 = [_comp("a", "X", 1, 0.1, members=["p", "q"]),
             _comp("b", "Y", 1, 0.1, members=["p", "q", "r", "s"])]
    other2 = [_comp("z", "Z", 1, 0.1, members=["p", "q", "r", "s", "t", "u", "v", "w"])]
    assert match_detail(base2, other2)["z"][0] == "b"


def test_pairing_by_evidence_sentences_survives_renaming():
    b = {**_comp("b1", "Develop applications", 10, 0.1, members=["php development"]),
         "evidence": {"members": [{"text": "php development"}],
                      "evidence_ids": ["p1#001:0-5:SH", "p2#003:4-9:SH", "p3#002:0-4:SH"]}}
    o = {**_comp("o1", "Develop web backends", 10, 0.1, members=["develop php backends"]),
         "evidence": {"members": [{"text": "develop php backends"}],
                      "evidence_ids": ["p1#001:0-9:SH", "p2#003:0-9:SH", "p4#001:0-3:SH"]}}
    assert RB.match_by_sentences([b], [o]) == {"o1": "b1"}          # 2 of 4 sentences shared
    r = RB.compare([b], [o], top_ks=(1,))
    assert r["paired_by_evidence_sentences"]["base_candidates_found"] == 1.0
    assert r["paired_by_phrases_only"]["base_candidates_found"] == 0.0


def test_a_country_group_run_is_compared_within_its_own_postings():
    """A part family's sentences are a subset of a whole-run family's: Jaccard would be
    about the part's share of the corpus and pair nothing; containment pairs them, and
    the whole run's shares are recomputed within the part's postings."""
    def comp(cid, sids, status="kandidat_tinjauan", share=0.1):
        return {**_comp(cid, cid, 1, share, status=status),
                "evidence": {"members": [{"text": cid}],
                             "evidence_ids": [f"{s}:0-3:SH" for s in sids]}}
    # whole run: A in postings p1-p8 (two of them Indonesian), B in p9-p11 (all Indonesian)
    base = [comp("A", [f"p{i}#001" for i in range(1, 9)]),
            comp("B", ["p9#002", "p10#002", "p11#002"])]
    indonesia = {"p1", "p2", "p9", "p10", "p11"}
    part = [comp("a", ["p1#001", "p2#001"], share=0.4),
            comp("b", ["p9#002", "p10#002", "p11#002", "p11#004"], share=0.6)]
    r = RB.compare_within(base, part, indonesia, top_ks=(1, 2))
    assert r["n_paired"] == 2 and r["part_candidates_inside_a_whole_run_competency"] == 1.0
    assert r["top_k_overlap_within_the_part"] == {"1": 1.0, "2": 1.0}   # B first in both
    # the Jaccard of `compare` pairs only b (a holds 2 of A's 8 sentences)
    assert RB.compare(base, part)["paired_by_evidence_sentences"]["base_candidates_found"] == 0.5
    # between the parts: Indonesia asks most for B, OECD (p3-p8) only for A
    b = RB.between_parts(base, {"indonesia": indonesia, "oecd": {f"p{i}" for i in range(3, 9)}},
                         top_k=1)
    assert b["pairs"]["indonesia vs oecd"]["top_1_overlap"] == 0.0


def test_the_time_check_scores_the_weight_and_the_current_share_on_the_window_cut_off():
    from competency.temporal import TemporalConfig
    # four six-month windows of 200 postings; item i is in i*10 postings of each window, so
    # the current share predicts the last window perfectly, and no item has a trend
    cfg = TemporalConfig(min_postings_per_window=200, min_item_postings=5)
    months, items = {}, {}
    for w, base in enumerate((2025 * 12, 2025 * 12 + 6, 2026 * 12, 2026 * 12 + 6)):
        for k in range(200):
            months[f"w{w}p{k}"] = base
    for i in range(1, 11):
        items[f"item{i}"] = {f"w{w}p{k}" for w in range(4) for k in range(i * 10)}
    r = RB.time_check(items, months, cfg, top_ks=(3,), n_null=5)
    assert r["evaluable"] and r["n_items"] == 10
    assert r["window_predicted"] == {"start": "2026-07", "n_postings": 200}
    assert [w["start"] for w in r["windows_used_to_predict"]] == ["2025-01", "2025-07", "2026-01"]
    assert r["spearman_with_the_next_share"]["current_share"] == 1.0
    assert r["top_k_precision"]["3"]["current_share"] == 1.0
    assert "spearman_trend_with_the_next_change" in r
    # the no-change null: shares constant, postings drawn at random; the current share
    # still ranks the next window well, and the band is reported
    null = r["no_change_null"]
    assert null["n_sims"] == 5 and null["current_share"]["mean"] > 0.8
    # too few windows: said so, not computed
    short = {p: m for p, m in months.items() if m < 2026 * 12}
    assert RB.time_check(items, short, cfg)["evaluable"] is False
    # an excluded (too small) window between the included ones: refused
    gap = {p: m for p, m in months.items() if not (p.startswith("w2") and int(p[3:]) >= 50)}
    assert RB.time_check(items, gap, cfg)["evaluable"] is False
    # overlapping windows: refused
    assert RB.time_check(items, months, TemporalConfig(min_postings_per_window=200,
                                                       min_item_postings=5, step_months=3)
                         )["evaluable"] is False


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
