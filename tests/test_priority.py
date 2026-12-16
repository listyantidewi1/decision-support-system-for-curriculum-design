"""Tests for competency/priority.py (class-priority-v1) and the `order` argument of
competency.delta.priority_order.

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_priority.py

Every competency here is invented; no run, model or network is used.
"""
from __future__ import annotations

import copy
import inspect
import re
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from competency import delta as DL                                         # noqa: E402
from competency import priority as P                                       # noqa: E402

AWAIT, CAND, EXPL = "eksploratif_menunggu_korpus", "kandidat_tinjauan", "eksploratif"
DRAFT = PROJECT_ROOT / "docs" / "experiments" / "drafts" / "PREREG_priority_score_DRAFT.md"
PROPOSAL_TEXT = (PROJECT_ROOT / "DATA" / "competency" / "method_scripts_2026-11" /
                 "reviews_2026-12-02" / "source_texts" / "proposal_text.txt")


def _comp(cid, n, *, status=AWAIT, groups=None, grounding=1.0, cohesion=0.5, kkni=4,
          tools=("Docker",), weight=None, okupasi=("Backend Developer",)):
    return {"competency_id": cid, "n_postings": n,
            "n_posting_groups": groups if groups is not None else n,
            "share_of_postings": n / 1000,
            "statement": {"text": f"Develop thing {cid}", "grounding": grounding},
            "evidence": {"cohesion_own": cohesion,
                         "technologies": [{"text": t, "n_postings": 1} for t in tools]},
            "contract": {"status": status, "blockers": []},
            "kkni": {"level": kkni, "confident": True},
            "temporal": {"persistence_weight": weight},
            "okupasi": [{"occupation_en": o, "is_official": False} for o in okupasi]}


def _classes(comps, cls="teknis_inti", **over):
    return {"version": "classes-v1",
            "competencies": {c["competency_id"]: {"class": over.get(c["competency_id"], cls)}
                             for c in comps}}


def _five():
    return [_comp("a", 50, groups=10, cohesion=0.9), _comp("b", 40, groups=35, cohesion=0.2),
            _comp("c", 30, groups=30, cohesion=0.7), _comp("d", 20, groups=5, cohesion=0.4),
            _comp("e", 10, groups=10, cohesion=0.6)]


def _ids(comps, cfg=None, **side):
    items = P.items_from(comps, side.get("classes"), side.get("by_stratum"),
                         side.get("future"), cfg or P.ClassPriorityConfig())
    return P.order(items, cfg or P.ClassPriorityConfig())


def test_status_always_decides_first():
    comps = _five()
    comps[4]["contract"]["status"] = CAND           # the smallest one, but a higher status
    order = _ids(comps, classes=_classes(comps))["teknis_inti"]
    assert order[0] == "e"
    # an exploratory competency never comes before a working one, whatever its score
    comps2 = _five()
    comps2[0]["contract"]["status"] = EXPL
    assert _ids(comps2, classes=_classes(comps2))["teknis_inti"][-1] == "a"


def test_two_inputs_that_differ_only_in_kkni_give_the_same_order():
    a = _five()
    b = copy.deepcopy(a)
    for i, c in enumerate(b):
        c["kkni"] = {"level": 9 - i, "confident": i % 2 == 0, "similarity": 0.1 * i}
    for cfg in (P.ClassPriorityConfig(), P.ClassPriorityConfig(form="weighted_sum")):
        assert _ids(a, cfg, classes=_classes(a)) == _ids(b, cfg, classes=_classes(b))
    ra = P.compute(a, _classes(a), None, None)
    rb = P.compute(b, _classes(b), None, None)
    assert ra["orders"] == rb["orders"] and ra["competencies"] == rb["competencies"]
    oa = DL.priority_order(a, order=P.CLASS_PRIORITY_VERSION, classes=_classes(a))
    ob = DL.priority_order(b, order=P.CLASS_PRIORITY_VERSION, classes=_classes(b))
    assert [c["competency_id"] for c in oa] == [c["competency_id"] for c in ob]
    src = inspect.getsource(P)
    assert '"kkni"' not in src and "'kkni'" not in src


def test_tools_and_the_statement_words_never_change_a_score():
    a = _five()
    b = copy.deepcopy(a)
    for c in b:
        c["evidence"]["technologies"] = [{"text": "Kubernetes", "n_postings": 99},
                                         {"text": "Python", "n_postings": 99}]
        c["statement"]["text"] = "Develop services using Python"
    sa = P.compute(a, _classes(a), None, None)["competencies"]
    sb = P.compute(b, _classes(b), None, None)["competencies"]
    assert sa == sb


def test_a_missing_component_is_left_out_of_that_score_and_flagged_never_the_worst():
    comps = _five()
    comps[0]["evidence"]["cohesion_own"] = None
    items = P.items_from(comps, _classes(comps), None, None, P.ClassPriorityConfig())
    scores, _ = P.score_cells(items, P.ClassPriorityConfig())
    assert scores["a"]["missing"] == ["coherence"]
    assert "coherence" not in scores["a"]["parts"]
    assert scores["b"]["missing"] == []
    # counted as the worst value instead, "a" would score lower than it does
    worst = copy.deepcopy(comps)
    worst[0]["evidence"]["cohesion_own"] = -1.0
    wi = P.items_from(worst, _classes(worst), None, None, P.ClassPriorityConfig())
    assert P.score_cells(wi, P.ClassPriorityConfig())[0]["a"]["score"] < scores["a"]["score"]


def test_a_component_constant_in_its_cell_is_left_out_and_named():
    comps = _five()                                   # every grounding 1.0
    items = P.items_from(comps, _classes(comps), None, None, P.ClassPriorityConfig())
    scores, notes = P.score_cells(items, P.ClassPriorityConfig())
    assert notes[f"teknis_inti|{AWAIT}"]["constant"] == ["grounding"]
    assert all("grounding" not in s["parts"] for s in scores.values())
    assert all(s["missing"] == [] for s in scores.values())


def test_a_model_suggestion_and_an_unlisted_competency_count_zero_and_are_labelled():
    comps = _five()
    future = {"version": "future-v1", "competencies": {
        "a": {"lift": 0.8, "decided_by": {"source": "WEF_FutureOfJobs_2025"}},
        "b": {"lift": 0.9, "decided_by": {"source": "model_suggestion"}},
        "c": {"lift": None, "label": "tidak tercantum", "decided_by": None}}}
    items = {it["competency_id"]: it for it in P.items_from(
        comps, _classes(comps), None, future, P.ClassPriorityConfig())}
    assert items["a"]["raw"]["future"] == 0.8 and items["a"]["labels"]["future"] == "tercantum"
    assert items["b"]["raw"]["future"] == 0.0 and items["b"]["labels"]["future"] == P.MODEL_SUGGESTION
    assert items["c"]["raw"]["future"] == 0.0 and items["c"]["labels"]["future"] == "tidak tercantum"
    assert items["d"]["raw"]["future"] == 0.0           # absent from the file: not listed
    # without the side file the component is absent, not zero
    none = P.items_from(comps, _classes(comps), None, None, P.ClassPriorityConfig())
    assert all(it["raw"]["future"] is None for it in none)


def test_prevalence_follows_the_country_group_and_says_when_it_falls_back():
    comps = _five()
    strata = {"version": "strata-v1", "competencies": {
        "a": {"indonesia": {"share": 0.01}}, "b": {"indonesia": {"share": 0.30}}}}
    cfg = P.ClassPriorityConfig()
    items = {it["competency_id"]: it for it in P.items_from(comps, _classes(comps), strata,
                                                            None, cfg)}
    assert items["b"]["raw"]["prevalence"] == 0.30 and items["b"]["labels"]["prevalence"] == "indonesia"
    assert items["c"]["raw"]["prevalence"] == 0.03
    assert items["c"]["labels"]["prevalence"] == "pooled (no figure of the group)"
    pooled = P.items_from(comps, _classes(comps), strata, None,
                          replace(cfg, country_group="pooled"))
    assert pooled[1]["raw"]["prevalence"] == 0.04 and pooled[1]["labels"]["prevalence"] == "pooled"


def test_expert_acceptance_never_enters_the_model_only_score():
    comps = _five()
    expert = {"a": 1.0, "b": 0.0, "c": 0.5, "d": 0.2, "e": 0.9}
    cfg = P.ClassPriorityConfig()
    with_e = P.items_from(comps, _classes(comps), None, None, cfg, expert)
    without = P.items_from(comps, _classes(comps), None, None, cfg)
    m1, _ = P.score_cells(with_e, cfg)
    m2, _ = P.score_cells(without, cfg)
    assert m1 == m2
    e1, _ = P.score_cells(with_e, cfg, with_experts=True)
    assert e1 != m1 and all("expert_acceptance" in s["parts"] for s in e1.values())
    rec = P.compute(comps, _classes(comps), None, None, cfg, expert)["competencies"]["a"]
    assert rec["forms"]["demand_product"]["model_only"] == rec["score"]
    assert rec["components"]["expert_acceptance"]["takes_part"] is False


def test_removing_a_component_renormalises_the_others():
    cfg = P.ClassPriorityConfig(form="weighted_sum")
    p = {"prevalence": 1.0, "source_support": 0.0}
    assert P._score(p, cfg, "weighted_sum") == 0.5
    assert P._score({"prevalence": 1.0}, cfg, "weighted_sum") == 1.0
    comps = _five()
    items = P.items_from(comps, _classes(comps), None, None, cfg)
    full, _ = P.score_cells(items, cfg)
    cut, notes = P.score_cells(items, cfg, remove=("coherence",))
    assert notes[f"teknis_inti|{AWAIT}"]["removed"] == ["coherence"]
    assert all("coherence" not in s["parts"] for s in cut.values()) and cut != full


def test_the_demand_product_form_is_demand_times_the_mixed_mean():
    cfg = P.ClassPriorityConfig()
    assert cfg.form == "demand_product" and "demand_led" not in P.FORMS
    p = {"prevalence": 0.8, "source_support": 0.5, "coherence": 1.0}
    only = P.ClassPriorityConfig(weights=tuple(
        (c, 1.0 if c == "prevalence" else 0.0) for c in P.COMPONENTS))
    assert P._score(p, only, "demand_product") == 0.8          # no other weight: demand alone
    assert abs(P._score(p, cfg, "demand_product") - 0.8 * 0.75) < 1e-12
    half = replace(cfg, adjust_share=0.5)
    assert abs(P._score(p, half, "demand_product") - 0.8 * (0.5 + 0.5 * 0.75)) < 1e-12
    # the score never exceeds the demand percentile, and a < 1 bounds how far it can fall
    assert P._score({"prevalence": 0.8, "coherence": 0.0}, half, "demand_product") == 0.4
    # without a demand anchor (removed or constant for the whole cell) the weighted mean
    assert abs(P._score({"source_support": 0.5, "coherence": 1.0}, cfg, "demand_product") - 0.75) < 1e-12
    # the rule says plainly that at 1.0 the others weigh as much as demand
    assert "weigh as much as demand" in P.rule_text(cfg)
    assert "weigh as much as demand" not in P.rule_text(half)


def _with_unknown_demand():
    """The reviewers' probe: five invented competencies, the smallest without a demand figure
    but middling on the other components."""
    def comp(cid, n, groups, coh, share):
        c = _comp(cid, n, groups=groups, cohesion=coh)
        c["share_of_postings"] = share
        return c
    return [comp("big1", 900, 600, 0.80, 0.30), comp("big2", 800, 500, 0.70, 0.25),
            comp("mid", 400, 300, 0.60, 0.10), comp("small", 50, 40, 0.50, 0.01),
            comp("nodemand", 20, 15, 0.65, None)]


def test_a_competency_without_its_own_demand_never_overtakes_known_higher_demand():
    comps = _with_unknown_demand()
    cfg = P.ClassPriorityConfig()
    items = P.items_from(comps, _classes(comps), None, None, cfg)
    scores, notes = P.score_cells(items, cfg)
    s = scores["nodemand"]
    assert s["score"] is None and "prevalence" in s["missing"] and "unscored_last" in s["unscored"]
    assert all(scores[c]["score"] is not None for c in ("big1", "big2", "mid", "small"))
    order = P.order(items, cfg)["teknis_inti"]
    assert order[-1] == "nodemand", order          # after every scored one, never second
    assert not any(v.get("demand_anchor") for v in notes.values())
    rec = P.compute(comps, _classes(comps), None, None, cfg)
    assert rec["competencies"]["nodemand"]["unscored"] and rec["summary"]["n_unscored"] == 1
    # "neutral": the demand percentile 0.5 is used and recorded; it still cannot rise above a
    # competency with a known higher demand and a better mean of the others
    neutral = replace(cfg, missing_demand="neutral")
    sn, _ = P.score_cells(items, neutral)
    assert sn["nodemand"]["imputed"] == {"prevalence": 0.5} and sn["nodemand"]["score"] is not None
    assert sn["nodemand"]["score"] <= 0.5
    assert P.order(items, neutral)["teknis_inti"].index("nodemand") > 0
    # the weighted sum keeps the general rule: a missing component is left out and flagged
    ws, _ = P.score_cells(items, cfg, form="weighted_sum")
    assert ws["nodemand"]["score"] is not None and ws["nodemand"]["missing"] == ["prevalence"]


def test_a_cell_without_any_demand_takes_the_weighted_mean_and_says_so():
    comps = _with_unknown_demand()
    for c in comps:
        c["share_of_postings"] = None                   # no demand anywhere in the cell
    cfg = P.ClassPriorityConfig()
    items = P.items_from(comps, _classes(comps), None, None, cfg)
    scores, notes = P.score_cells(items, cfg)
    assert all(s["score"] is not None and s["unscored"] is None for s in scores.values())
    assert "absent" in notes[f"teknis_inti|{AWAIT}"]["demand_anchor"]
    # the ablation "without prevalence" is the same case, said as "removed"
    items2 = P.items_from(_five(), _classes(_five()), None, None, cfg)
    _, n2 = P.score_cells(items2, cfg, remove=("prevalence",))
    assert "removed" in n2[f"teknis_inti|{AWAIT}"]["demand_anchor"]


def test_a_competency_with_no_component_is_unscored_and_never_a_silent_zero():
    comps = [_comp("a", 30, groups=20, cohesion=0.9), _comp("b", 10, groups=2, cohesion=0.1),
             _comp("c", 20, groups=10, cohesion=0.5), _comp("empty", 99)]
    e = comps[3]
    e["share_of_postings"], e["n_posting_groups"] = None, None
    e["statement"]["grounding"], e["evidence"]["cohesion_own"] = None, None
    cfg = P.ClassPriorityConfig()
    items = P.items_from(comps, _classes(comps), None, None, cfg)
    scores, _ = P.score_cells(items, cfg)
    assert scores["empty"]["score"] is None and scores["empty"]["unscored"]
    zero = [cid for cid, s in scores.items() if s["score"] == 0.0]
    assert zero, "the lowest demand of the cell scores a real 0"
    order = P.order(items, cfg)["teknis_inti"]
    assert order[-1] == "empty" and order.index(zero[0]) < order.index("empty")
    # 99 postings would have put it first among equal scores if None were read as 0
    for form in P.FORMS:
        assert P.order(items, cfg, form=form)["teknis_inti"][-1] == "empty"


def test_ties_go_to_postings_then_to_the_id():
    # every component the same (or absent) for the three: the scores tie
    comps = [_comp("z", 10, groups=0), _comp("y", 10, groups=0), _comp("x", 20, groups=0)]
    for c in comps:
        c["evidence"]["cohesion_own"] = 0.5
        c["share_of_postings"] = 0.01
    items = P.items_from(comps, _classes(comps), None, None, P.ClassPriorityConfig())
    scores, _ = P.score_cells(items, P.ClassPriorityConfig())
    assert len({s["score"] for s in scores.values()}) == 1
    order = _ids(comps, classes=_classes(comps))["teknis_inti"]
    assert order == ["x", "y", "z"]


def test_the_weights_must_add_to_one_and_name_known_components():
    P.ClassPriorityConfig().check()
    assert abs(sum(w for _c, w in P.ClassPriorityConfig().weights) - 1.0) < 1e-12
    for bad in (replace(P.ClassPriorityConfig(), weights=(("prevalence", 0.5),)),
                replace(P.ClassPriorityConfig(), weights=(("prevalence", 1.2), ("future", -0.2))),
                replace(P.ClassPriorityConfig(), weights=(("kkni", 1.0),)),
                replace(P.ClassPriorityConfig(), form="kkni_first"),
                replace(P.ClassPriorityConfig(), country_group="mars")):
        try:
            bad.check()
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
    w = P.config_with_weights(P.ClassPriorityConfig(), prevalence=0.4, expert_acceptance=0.0)
    w.check()
    assert w.weight("prevalence") == 0.4 and abs(w.weight("coherence") - 0.12) < 1e-12


def test_the_contract_takes_no_score_and_no_class():
    from competency import contract
    params = set(inspect.signature(contract.decide).parameters)
    assert not params & {"score", "priority", "class_priority", "golongan", "competency_class"}


def _old_order(comps):
    rank = {EXPL: 0, AWAIT: 1, CAND: 2, "siap_ditelaah_formal": 3}

    def key(c):
        status = (c.get("delta") or {}).get("effective_status") or c["contract"]["status"]
        w = (c.get("temporal") or {}).get("persistence_weight")
        return (-rank.get(status, 0), -(w if w is not None else -1.0), -c.get("n_postings", 0),
                c["competency_id"])
    return [c["competency_id"] for c in sorted(comps, key=key)]


def test_the_default_order_is_exactly_the_old_one_and_the_score_order_is_only_by_name():
    comps = _five()
    for i, c in enumerate(comps):
        c["temporal"]["persistence_weight"] = [0.3, None, 0.9, 0.3, 0.5][i]
    comps[3]["contract"]["status"] = CAND
    assert [c["competency_id"] for c in DL.priority_order(comps)] == _old_order(comps)
    assert ([c["competency_id"] for c in DL.priority_order(comps, order="persistence")]
            == _old_order(comps))
    assert inspect.signature(DL.priority_order).parameters["order"].default == "persistence"
    try:
        DL.priority_order(comps, order="by_kkni")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown order was accepted")
    # the score order: STATUS FIRST across the whole list; inside a status the ranked classes
    # one after the other, then the rest in today's order
    cls = _classes(comps, a="proses_rekayasa", e="sinyal_lain")
    flat = DL.priority_order(comps, order=P.CLASS_PRIORITY_VERSION, classes=cls)
    got = [c["competency_id"] for c in flat]
    assert got[0] == "d"                              # the one kandidat_tinjauan, of teknis inti
    ranks = [P.STATUS_RANK[P.status_of(c)] for c in flat]
    assert ranks == sorted(ranks, reverse=True), got
    items = P.items_from(comps, cls, None, None, P.ClassPriorityConfig())
    by_cls = P.order(items)
    expect = []
    for st in sorted({P.status_of(c) for c in comps}, key=lambda s: -P.STATUS_RANK[s]):
        for k in ("teknis_inti", "proses_rekayasa"):
            expect += [cid for cid in by_cls[k] if P.status_of(_by_id(comps, cid)) == st]
        expect += [cid for cid in _old_order(comps) if cid == "e" and
                   P.status_of(_by_id(comps, cid)) == st]
    assert got == expect, (got, expect)
    # a process competency of the working list comes before every exploratory one
    mixed = _five()
    mixed[0]["contract"]["status"] = EXPL             # teknis inti, exploratory
    flat2 = DL.priority_order(mixed, order=P.CLASS_PRIORITY_VERSION,
                              classes=_classes(mixed, e="proses_rekayasa"))
    ids2 = [c["competency_id"] for c in flat2]
    assert ids2.index("e") < ids2.index("a"), ids2
    # the profile keeps the default: its build orders with the bare call
    from competency import profile
    assert "ordered = priority_order(comps)" in inspect.getsource(profile.build)


def _by_id(comps, cid):
    return next(c for c in comps if c["competency_id"] == cid)


def test_the_values_of_the_draft_preregistration_equal_the_code():
    from competency import classes as K
    from competency import ranking_ablation as RA
    text = DRAFT.read_text(encoding="utf-8")
    assert "DRAFT, NOT REGISTERED" in text and "As a step of the framework" in text
    block = text.split("<!-- values:begin -->")[1].split("<!-- values:end -->")[0]
    vals = dict(re.findall(r"^- `([\w.]+)`: `([^`]*)`$", block, flags=re.M))
    cfgs = {"classes": K.ClassConfig(), "priority": P.ClassPriorityConfig(),
            "ablation": RA.AblationConfig()}

    def show(v):
        return ", ".join(repr(x) if x == "" else str(x) for x in v) if isinstance(v, tuple) else str(v)
    assert len(vals) >= 30
    for key, written in vals.items():
        part, name = key.split(".", 1)
        v = getattr(cfgs[part], name)
        if name == "weights":
            assert written == "equal" and len({w for _c, w in v}) == 1 and len(v) == 7
            continue
        assert show(v) == written, (key, show(v), written)
    # every setting of the three configurations is in the block (except the long word list,
    # which has its own row) ...
    from dataclasses import fields
    for part, cfg in cfgs.items():
        for f in fields(cfg):
            if (part, f.name) in {("classes", "ambiguous_words"), ("ablation", "statuses")}:
                continue
            assert f"{part}.{f.name}" in vals, f"{part}.{f.name} is missing from the draft"
    # ... and every value of the block has a [TO DECIDE] row with a recommendation
    table = text.split("## 3. This study's values")[1].split("## 4.")[0].split("<!-- values:end -->")[1]
    named = set(re.findall(r"`((?:classes|priority|ablation)\.\w+)`", table))
    assert set(vals) <= named, sorted(set(vals) - named)
    assert "[TO DECIDE]" in table


def test_the_quotations_of_the_draft_are_in_the_proposal_at_the_line_given():
    """Section 1 of the draft quotes the proposal with a line number (counted as an editor and
    Python count them). Checked when the local, gitignored extraction is present."""
    text = DRAFT.read_text(encoding="utf-8")
    sec = text.split("## 1. What the proposal requires")[1].split("## 2.")[0]
    if not PROPOSAL_TEXT.is_file():
        print("    (the local proposal text is absent: not checked)")
        return
    lines = PROPOSAL_TEXT.read_text(encoding="utf-8").splitlines()
    checked = 0
    for m in re.finditer(r"lines? (\d+)(?:-(\d+))?\):\n\n((?:>.*\n)+)", sec):
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        where = _collapse(" ".join(lines[a - 1:b]))
        paragraphs = re.split(r"^>\s*$", m.group(3), flags=re.M)
        for par in paragraphs:
            quote = _collapse(re.sub(r"^>\s?", "", par, flags=re.M))
            if not quote:
                continue
            assert quote.startswith('"') and quote.endswith('"'), quote[:60]
            for piece in (p for p in quote[1:-1].split(" | ") if len(p) > 8):
                assert _collapse(piece) in where, (a, piece[:70])
        checked += 1
    assert checked >= 7, checked


def _collapse(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def test_a_side_file_of_another_configuration_is_not_current():
    run = Path(tempfile.mkdtemp(prefix="pri_stale_"))
    (run / "competencies.json").write_text("[]", encoding="utf-8")
    import json
    from dataclasses import asdict
    side = {"computed_from": P._hashes(run), "config": json.loads(json.dumps(asdict(
        P.ClassPriorityConfig())))}
    assert P.staleness(side, run) is None
    other = dict(side, config={**side["config"], "adjust_share": 0.5})
    assert "adjust_share" in P.staleness(other, run)
    (run / "competencies.json").write_text("[ ]", encoding="utf-8")
    assert "competencies.json" in P.staleness(side, run)


def test_a_basis_or_tie_rule_that_is_not_built_is_refused():
    for bad in (dict(grounding_basis="llm_judge"), dict(expert_basis="mean_k"),
                dict(missing_demand="zero"), dict(tie_break=("competency_id", "n_postings")),
                dict(tie_break=("kkni", "competency_id")), dict(neutral_demand=2.0)):
        try:
            replace(P.ClassPriorityConfig(), **bad).check()
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_the_side_file_needs_a_current_class_file_and_never_goes_under_the_gold_standard():
    try:
        P.write(P.GS_DIR / "x")
    except ValueError as e:
        assert "gold_standard" in str(e)
    else:
        raise AssertionError("wrote under DATA/gold_standard/")
    run = Path(tempfile.mkdtemp(prefix="pri_run_"))
    (run / "competencies.json").write_text("[]", encoding="utf-8")
    try:
        P.write(run)
    except FileNotFoundError as e:
        assert "classes.json" in str(e)
    else:
        raise AssertionError("scored without a class file")
    import json
    (run / "classes.json").write_text(json.dumps({"computed_from": {"competencies.json": "0"}}),
                                      encoding="utf-8")
    try:
        P.write(run)
    except ValueError as e:
        assert "not current" in str(e)
    else:
        raise AssertionError("scored with a stale class file")


def test_the_score_never_reads_the_reviewers_reference():
    src = inspect.getsource(P)
    for banned in ("ranking_ablation", "c4-reference", "load_reference", "by_reviewer",
                   "rank_metrics"):
        assert banned not in src, banned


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
