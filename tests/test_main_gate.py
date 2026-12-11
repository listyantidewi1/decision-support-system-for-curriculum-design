"""Tests for Gate 2's reliability rule (`main-gate-v1`,
docs/experiments/PREREG_gate2_reliability.md §9), the shared interval code it
reads in gold_standard/iaa.py, and the middle-band procedure in
gold_standard/main_gate.py.

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_main_gate.py

Everything runs on invented annotators and invented sentence ids (s01, s02, ...)
in temporary directories. Nothing under DATA/ is read or written, except that the
registration documents are read to compare their numbers with the code.
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np                                                        # noqa: E402

from gold_standard import after_annotation, calibration, iaa              # noqa: E402
from gold_standard import gate as G                                       # noqa: E402
from gold_standard import main_gate as MG                                 # noqa: E402

DOC = (PROJECT_ROOT / "docs" / "experiments" / "PREREG_gate2_reliability.md"
       ).read_text(encoding="utf-8")
FLAT = " ".join(DOC.split())
NAN = float("nan")


def _raises(exc, fn, *a, **k) -> str:
    try:
        fn(*a, **k)
    except exc as e:
        return str(e)
    except SystemExit as e:
        if exc is SystemExit:
            return str(e)
        raise
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def _report(rel=0.8, tag=0.8, tok=0.8, n=1200, complete=1200, annotators=3,
            split="main_1200", per_tag=None, batches=None, **boot):
    """An agreement report as gold_standard.iaa writes it, reduced to what the rule
    reads. rel/tag/tok are the LOWER bounds; the observed value sits 0.04 above."""
    def entry(lo):
        return {"pabak": lo + 0.04, "pabak_ci95": [lo, min(1.0, lo + 0.08)],
                "fleiss_kappa": 0.5, "fleiss_ci95": [0.4, 0.6], "krippendorff_alpha": 0.5,
                "krippendorff_alpha_ci95": [0.4, 0.6], "observed_agreement": 0.9,
                "marginal_share": {"RELEVANT": 0.8}, "n_complete_cases": complete,
                "n_sentences_any": n}
    rep = {"split": split, "annotators": ["AV", "AI", "AD"][:annotators],
           "bootstrap": {**iaa.bootstrap_settings(), **boot},
           "sentence_level": {"relevance": entry(rel), "has_5tag": entry(tag)},
           "token_level": {"fleiss_kappa": tok + 0.04, "fleiss_kappa_ci95": [tok, tok + 0.08],
                           "n_sentences_used": complete, "n_tokens": 9000,
                           "fleiss_kappa_per_tag": per_tag or
                           {"SH": 0.7, "SS": 0.65, "KN": 0.62, "TT": 0.8, "WB": 0.61}},
           "span_level": {"modes": {"exact": {"micro": {"f1": 0.5}},
                                    "overlap_iou50": {"micro": {"f1": 0.7}}},
                          "per_tag_exact_f1": {"SH": {"f1": 0.5}},
                          "per_tag_overlap_f1": {"SH": {"f1": 0.7}}},
           "provenance": {"ids_verified_against_sample": True, "input_quarantined": None}}
    if batches is not None:
        rep["per_batch"] = {"batch_size": 300, "batches": batches,
                            "sentence_ids": {b: [f"{b}-s{i}" for i in range(3)]
                                             for b in batches}}
    return rep


def _main(rep, n=1200, cfg=None, reading=G.FIRST):
    return G.evaluate(rep, n, rule="main", config=cfg, reading=reading)


# ----------------------------------------------------------- the verdicts (§3, §9)
def test_verdict_at_lower_bounds_060_05999_040_03999_and_undefined():
    assert _main(_report(rel=0.60, tag=0.60, tok=0.60))["verdict"] == G.MET
    assert _main(_report(tok=0.5999))["verdict"] == G.MIDDLE
    assert _main(_report(rel=0.40))["verdict"] == G.MIDDLE
    assert _main(_report(tag=0.3999))["verdict"] == G.NOT_MET
    assert _main(_report(tok=NAN))["verdict"] == G.NOT_MET          # undefined: fail closed
    r = _main(_report(rel=0.60, tag=0.60, tok=0.60))
    assert r["gerbang_2"] == "met" and all(c["band"] == G.ABOVE for c in r["checks"])
    assert _main(_report(rel=0.95, tag=0.95, tok=0.10))["gerbang_2"] == "not met"
    assert _main(_report(rel=0.5))["gerbang_2"] == "not yet met"
    # the second reading's names
    assert _main(_report(), reading=G.SECOND)["verdict"] == G.MET_AFTER_REANNOTATION
    second = _main(_report(rel=0.45), reading=G.SECOND)
    assert second["verdict"] == G.MET_WITH_LIMITS and second["gerbang_2"] == "met"
    assert _main(_report(rel=0.39), reading=G.SECOND)["verdict"] == G.NOT_MET
    assert _main(_report(tok=NAN), reading=G.SECOND)["verdict"] == G.NOT_MET
    assert G.REANNOTATION_CAVEAT in G.to_text(second)


def test_undefined_policy_is_a_parameter():
    cfg = G.MainGateConfig(undefined_reads_as=G.MIDDLE)
    assert _main(_report(tok=NAN), cfg=cfg)["verdict"] == G.MIDDLE
    _raises(G.GateRefusal, G.MainGateConfig, undefined_reads_as="GO")


def test_reliability_limited_tags_only_under_met_with_limits():
    per_tag = {"SH": 0.7, "SS": 0.59, "KN": 0.62, "TT": 0.8, "WB": NAN}
    r = _main(_report(rel=0.45, per_tag=per_tag), reading=G.SECOND)
    assert r["verdict"] == G.MET_WITH_LIMITS
    assert r["reliability_limited_tags"] == ["SS", "WB"]           # WB: no kappa, listed
    r1 = _main(_report(per_tag=per_tag))
    assert r1["verdict"] == G.MET and r1["reliability_limited_tags"] == []
    assert r1["tags_below_upper_line_observed"] == ["SS", "WB"]


def test_always_reported_figures_sit_beside_every_verdict():
    r = _main(_report(rel=0.2))
    a = r["always_reported"]
    for f in ("relevance", "has_5tag"):
        assert set(a["sentence_level"][f]) >= {"fleiss_kappa", "krippendorff_alpha",
                                               "fleiss_ci95", "krippendorff_alpha_ci95",
                                               "marginal_share", "n_complete_cases"}
    assert a["span_f1"]["exact"]["micro_f1"] == 0.5
    assert a["span_f1"]["overlap_iou50"]["per_tag"]["SH"] == 0.7
    assert "SH" in a["token_level_kappa_per_tag"]
    assert all("n_sentences" in c for c in r["checks"])


def test_not_ready_reads_no_figure_and_is_raised_not_returned():
    e = None
    try:
        _main(_report(complete=1199))
    except G.GateNotReady as x:
        e = x
    assert e is not None and e.result["verdict"] == G.NOT_READY
    assert e.result["checks"] == [] and e.result["gerbang_2"] == "not read"
    assert "1199 of 1200" in str(e)
    _raises(G.GateNotReady, _main, _report(annotators=2))


def test_missing_or_foreign_input_is_refused():
    assert "unknown" in _raises(G.GateRefusal, G.evaluate, _report(), None, rule="main")
    bare = _report()
    del bare["sentence_level"]["relevance"]["pabak_ci95"]
    assert "re-run" in _raises(G.GateRefusal, _main, bare)
    no_tok = _report()
    no_tok["token_level"] = {"skipped": "no sentence text"}
    _raises(G.GateRefusal, _main, no_tok)
    assert "computed with" in _raises(G.GateRefusal, _main, _report(iters=500))
    assert "computed with" in _raises(G.GateRefusal, _main, _report(confidence=0.9))
    nob = _report()
    del nob["bootstrap"]
    _raises(G.GateRefusal, _main, nob)
    assert "split has 1000" in _raises(G.GateRefusal, _main, _report(), n=1000)
    _raises(G.GateRefusal, G.evaluate, _report(), 1200, rule="other")


# ----------------------------------------------------------- the lines (§3)
def test_a_raised_line_is_accepted_and_a_lowered_line_is_refused():
    cfg = G.MAIN_DEFAULT.raise_line("upper", 0.65, "2026-12-20", "after calibration")
    assert (cfg.lower_line, cfg.upper_line) == (0.40, 0.65)
    assert _main(_report(rel=0.62), cfg=cfg)["verdict"] == G.MIDDLE      # stricter now
    cfg2 = cfg.raise_line("lower", 0.45, "2026-12-20", "after calibration")
    assert cfg2.batch_warning == 0.45 and cfg2.lower_line == 0.45
    assert "never fall" in _raises(G.GateRefusal, G.MAIN_DEFAULT.raise_line, "lower", 0.35,
                                   "2026-12-20", "x")
    assert "never fall" in _raises(G.GateRefusal, cfg.raise_line, "upper", 0.62,
                                   "2026-12-21", "x")
    _raises(G.GateRefusal, G.MAIN_DEFAULT.raise_line, "upper", 0.60, "2026-12-20", "x")
    assert "reason" in _raises(G.GateRefusal, G.MAIN_DEFAULT.raise_line, "upper", 0.7,
                               "2026-12-20", " ")
    _raises(G.GateRefusal, G.MAIN_DEFAULT.raise_line, "upper", 0.7, "soon", "x")
    _raises(G.GateRefusal, G.MAIN_DEFAULT.raise_line, "middle", 0.7, "2026-12-20", "x")
    # the lower line never exceeds the upper
    assert "never exceed" in _raises(G.GateRefusal, G.MAIN_DEFAULT.raise_line, "lower", 0.61,
                                     "2026-12-20", "x")
    # a raise is made before the first main sentence is saved
    started = G.MainGateConfig(main_annotation_started_on="2027-01-10")
    assert "before the main annotation" in _raises(
        G.GateRefusal, started.raise_line, "upper", 0.7, "2027-01-10", "x")
    assert started.raise_line("upper", 0.7, "2027-01-09", "x").upper_line == 0.7
    # this study's registration cannot be given other lines; an institution's can
    assert "only be raised" in _raises(G.GateRefusal, G.MainGateConfig, registered_lower=0.3)
    other = G.MainGateConfig(registration="docs/their_own.md", registered_lower=0.5,
                             registered_upper=0.7)
    assert (other.lower_line, other.upper_line) == (0.5, 0.7)


# ----------------------------------------------------------- code = registration
def test_the_numbers_in_the_code_and_the_registration_are_identical():
    d = G.MAIN_DEFAULT
    assert f"(`{G.MAIN_RULE_VERSION}`)" in DOC.splitlines()[0]
    lower_row = next(x for x in DOC.splitlines() if x.startswith("| **Lower line**"))
    upper_row = next(x for x in DOC.splitlines() if x.startswith("| **Upper line**"))
    assert f"**{G.MAIN_REGISTERED_LOWER:.2f}**" in lower_row
    assert f"**{G.MAIN_REGISTERED_UPPER:.2f}**" in upper_row
    assert (d.registered_lower, d.registered_upper) == (0.40, 0.60)
    assert (f"**lower bound of its {d.confidence:.0%} bootstrap interval** "
            f"({d.bootstrap_resamples:,} resamples of sentences") in FLAT
    assert d.bootstrap_resamples == iaa.BOOTSTRAP_ITERS and d.confidence == iaa.CI_CONFIDENCE
    assert f"batches of {d.batch_size} sentences" in FLAT
    assert f"| Sentences judged by all three before the gate is read | " \
           f"{d.min_complete_share:.0%} |" in DOC
    assert f"observed value below {d.batch_warning:.2f} on any of the three measures" in FLAT
    assert "a tag's own token-level kappa, observed value, below the upper line" in DOC
    assert d.max_reannotations == 1 and "There is no second re-annotation." in DOC
    for v in (G.NOT_READY, G.MET, G.MIDDLE, G.NOT_MET, G.MET_AFTER_REANNOTATION,
              G.MET_WITH_LIMITS):
        assert f"**{v}**" in DOC or f"| {v} |" in DOC, v
    # no raise recorded in the code <=> none in the registration's approval table
    assert G.MAIN_LINE_RAISES == () and "| Lines raised after calibration | — |" in DOC
    assert [m for m, _ in G.MAIN_MEASURES] == ["relevance (PABAK)", "has_5tag (PABAK)",
                                               "spans, token level (Fleiss kappa)"]


def test_the_pilot_rule_is_unchanged():
    assert (G.RULE_VERSION, G.GO_AT, G.STOP_BELOW, G.MIN_COMPLETE_SHARE) == (
        "pilot-gate-v1", 0.60, 0.40, 0.95)
    pilot = _report(split="pilot_100", n=100, complete=100)
    r = G.evaluate(pilot)
    assert r["rule_version"] == "pilot-gate-v1" and r["verdict"] == G.GO
    assert r == {**G._evaluate_pilot(pilot), "evaluated_utc": r["evaluated_utc"]}


def test_the_main_split_never_receives_the_pilot_verdict():
    assert "never receives the pilot verdict" in _raises(G.GateRefusal, G.evaluate, _report())
    _raises(G.GateRefusal, G.evaluate, _report(split="main_1200__reannot_b02"))
    assert G.rule_for_split("pilot_100") == "pilot"
    assert G.rule_for_split("main_1200") == "main"
    assert G.rule_for_split("main_2400") == "main"
    _raises(G.GateRefusal, G.rule_for_split, "main_1200__reannot_b03")
    _raises(G.GateRefusal, G.rule_for_split, "practice_10")
    _raises(G.GateRefusal, G.rule_for_split, "testsplit")
    assert G.rule_for_split("testsplit", strict=False) is None
    # after_annotation refuses before running anything
    for split, rule in (("practice_10", "auto"), ("main_1200", "pilot"),
                        ("main_1200__reannot_b01", "auto"), ("whatever", "auto")):
        assert "REFUSED" in _raises(SystemExit, after_annotation.run, split, rule=rule,
                                    log=lambda *_: None)
    # the calibration page of a main split shows no pilot card
    rep = {"split": "main_1200", "annotators": ["AV", "AI", "AD"], "guideline": "G",
           "created_utc": "T", "sentence_level": {}, "span_level": {}, "token_level": {},
           "provenance": {"ids_verified_against_sample": True, "input_quarantined": None},
           "adjudication_queue": []}
    page = calibration.build(rep, {}, {})
    assert "Go/no-go check" not in page and "Gate 2 check" in page
    page = calibration.build(rep, {}, {}, None, _main(_report()))
    assert "Gate 2 check: <span class='ok'>MET" in page


# ----------------------------------------------------------- batches (§3)
def test_batch_warning_and_the_weakest_batch():
    batches = {"b01": {"relevance_pabak": 0.9, "has_5tag_pabak": 0.95, "token_fleiss_kappa": 0.7},
               "b02": {"relevance_pabak": 0.5, "has_5tag_pabak": 0.39, "token_fleiss_kappa": 0.7},
               "b03": {"relevance_pabak": 0.45, "has_5tag_pabak": 0.9, "token_fleiss_kappa": 0.6},
               "b04": {"relevance_pabak": 0.45, "has_5tag_pabak": 0.9, "token_fleiss_kappa": 0.6}}
    r = _main(_report(rel=0.5, batches=batches))
    assert r["verdict"] == G.MIDDLE
    # only relevance fell below the upper line: has_5tag's 0.39 in b02 does not count;
    # b03 and b04 tie on relevance -> the earlier
    assert r["weakest_batch"]["batch"] == "b03" and r["weakest_batch"]["measure"] == "relevance"
    assert [w["batch"] for w in r["batch_warnings"]] == ["b02"]     # 0.39 < 0.40
    r = _main(_report(rel=0.5, tag=0.5, batches=batches))
    assert r["weakest_batch"]["batch"] == "b02" and r["weakest_batch"]["observed"] == 0.39
    # a batch figure never moves the verdict
    assert _main(_report(batches=batches))["verdict"] == G.MET
    # no per-batch figures: the middle band cannot name a batch
    r = _main(_report(rel=0.5))
    assert r["weakest_batch"] is None and r["problems"]
    bad = _report(batches=batches)
    bad["per_batch"]["batch_size"] = 250
    assert "batches are of 250" in _raises(G.GateRefusal, _main, bad)


# ----------------------------------------------------------- the shared interval code
def test_token_bootstrap_decomposition_equals_fleiss_on_the_full_table():
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(200):
        v = rng.multinomial(3, [0.7, 0.1, 0.1, 0.05, 0.03, 0.02])
        rows.append(v)
    table = np.asarray(rows, dtype=float)
    sents = np.repeat(np.arange(40), 5)
    assert math.isclose(iaa.token_kappa_from_parts(table, sents), iaa.fleiss_kappa(table),
                        rel_tol=1e-12)
    lo, hi, n = iaa.bootstrap_token_fleiss_ci(table, sents)
    assert lo <= iaa.fleiss_kappa(table) <= hi and n == iaa.BOOTSTRAP_ITERS
    # resampling whole sentences: a sentence drawn twice counts its tokens twice
    w = np.zeros(40)
    w[:20] = 2
    assert math.isclose(iaa.token_kappa_from_parts(table, sents, w),
                        iaa.fleiss_kappa(np.vstack([table[:100], table[:100]])), rel_tol=1e-12)


def test_pabak_interval_and_per_tag_kappa():
    table = np.asarray([[3, 0, 0]] * 50 + [[2, 1, 0]] * 10, dtype=float)
    lo, hi, n = iaa.bootstrap_pabak_ci(table, 3)
    po = (50 + 10 / 3) / 60
    assert lo <= iaa.pabak(po, 3) <= hi and n == iaa.BOOTSTRAP_ITERS
    assert iaa.bootstrap_pabak_ci(np.asarray([[3, 0]] * 30, dtype=float), 2)[:2] == (1.0, 1.0)
    assert iaa.bootstrap_pabak_ci(np.zeros((1, 2)), 2)[2] == 0
    tok = np.zeros((4, len(iaa.TOKEN_LABELS)))
    sh, o = iaa.TOKEN_LABELS.index("SH"), iaa.TOKEN_LABELS.index("O")
    tok[0, sh], tok[1, sh], tok[2, o], tok[3, o] = 3, 3, 3, 3
    k = iaa.per_tag_token_kappa(tok)
    assert k["SH"] == 1.0 and math.isnan(k["WB"])


# ----------------------------------------------------------- end to end on invented data
TEXT = {f"s{i:02d}": f"Build APIs with Python {i}" for i in range(1, 61)}


def _ann(disagree_in_b02: bool) -> iaa.AnnSet:
    S, sp = iaa.SentAnn, iaa.Span
    out: iaa.AnnSet = {}
    for c in ("AV", "AI", "AD"):
        out[c] = {}
        for i in range(1, 61):
            sid = f"s{i:02d}"
            rel = "RELEVANT"
            if disagree_in_b02 and c == "AD" and 31 <= i <= 40:
                rel = "NON_RELEVANT"
            out[c][sid] = S(rel, "YA", [sp(0, 10, "SH"), sp(16, 22, "TT")])
    return out


def _batches(size=30):
    return {"b01": [f"s{i:02d}" for i in range(1, 31)],
            "b02": [f"s{i:02d}" for i in range(31, 61)]}


def _cfg_around(report):
    """An institution's own lines put just around this data's weakest lower bound, so
    the first reading lands in the middle band (a rehearsal of the procedure)."""
    lbs = [report["sentence_level"][f]["pabak_ci95"][0] for f in ("relevance", "has_5tag")]
    lbs.append(report["token_level"]["fleiss_kappa_ci95"][0])
    low = min(lbs)
    return G.MainGateConfig(registration="docs/rehearsal_only.md",
                            registered_lower=round(low - 0.05, 4),
                            registered_upper=round(low + 0.01, 4), batch_size=30)


def test_end_to_end_first_reading_plan_and_second_reading():
    first_set = _ann(True)
    report = iaa.compute_iaa(first_set, TEXT, _batches(), 30)
    report["split"] = "main_rehearsal"
    report["provenance"] = {"ids_verified_against_sample": True,
                            "input_quarantined": "x/_synthetic"}
    assert report["per_batch"]["sentence_ids"]["b02"][0] == "s31"
    cfg = _cfg_around(report)
    first = G.evaluate_main(report, 60, cfg)
    assert first["verdict"] == G.MIDDLE and first["weakest_batch"]["batch"] == "b02"
    assert first["input_is_synthetic"] is True
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "gate2_log.jsonl"
        plan = MG.plan_reannotation(first, report, cfg, MG.read_log(log))
        assert plan["reannotation_split"] == "main_rehearsal__reannot_b02"
        assert plan["sentence_ids"] == _batches()["b02"]
        MG.record_plan(plan, log)
        # at most one re-annotation
        assert "already been re-annotated" in _raises(
            MG.Gate2Refusal, MG.plan_reannotation, first, report, cfg, MG.read_log(log))
        assert "no second re-annotation" in _raises(MG.Gate2Refusal, MG.record_plan, plan, log)
        # the re-annotation's own split name: a name in use is refused
        assert "already in use" in _raises(
            MG.Gate2Refusal, MG.plan_reannotation, first, report, cfg, [],
            {"main_rehearsal__reannot_b02"})
        second_set = {c: {s: iaa.SentAnn("RELEVANT", "YA", list(first_set[c][s].spans))
                          for s in _batches()["b02"]} for c in first_set}
        before = {c: dict(v) for c, v in first_set.items()}
        res = MG.second_reading(first, plan, first_set, second_set, TEXT, 60, cfg,
                                MG.read_log(log), _batches())
        assert res["reading"] == G.SECOND
        assert res["verdict"] in (G.MET_AFTER_REANNOTATION, G.MET_WITH_LIMITS)
        # the first reading is kept beside the second, and the first annotations intact
        assert res["first_reading"]["verdict"] == G.MIDDLE and res["first_reading_kept"]
        assert first_set == before and first_set["AD"]["s31"].relevance == "NON_RELEVANT"
        assert res["caveat"] == G.REANNOTATION_CAVEAT
        assert res["input_is_synthetic"]
        MG.record_second_reading(res, log)
        assert "already recorded" in _raises(MG.Gate2Refusal, MG.second_reading, first, plan,
                                             first_set, second_set, TEXT, 60, cfg,
                                             MG.read_log(log), _batches())
        assert "already recorded" in _raises(MG.Gate2Refusal, MG.record_second_reading,
                                             res, log)
        # synthetic readings never enter the real log
        assert "synthetic" in _raises(MG.Gate2Refusal, MG.record_plan, plan, MG.LOG_PATH)


def test_reannotation_must_be_complete_and_inside_the_batch():
    first_set = _ann(True)
    b02 = _batches()["b02"]
    full = {c: {s: iaa.SentAnn("RELEVANT", "YA", []) for s in b02} for c in first_set}
    missing = {c: dict(v) for c, v in full.items()}
    del missing["AI"]["s35"]
    assert "has not judged" in _raises(MG.Gate2Refusal, MG.substitute_batch, first_set,
                                       missing, b02)
    empty = {c: dict(v) for c, v in full.items()}
    empty["AV"]["s33"] = iaa.SentAnn("", "YA", [])
    _raises(MG.Gate2Refusal, MG.substitute_batch, first_set, empty, b02)
    foreign = {c: dict(v) for c, v in full.items()}
    foreign["AD"]["s01"] = iaa.SentAnn("RELEVANT", "YA", [])
    assert "outside the batch" in _raises(MG.Gate2Refusal, MG.substitute_batch, first_set,
                                          foreign, b02)
    two = {c: v for c, v in full.items() if c != "AD"}
    _raises(MG.Gate2Refusal, MG.substitute_batch, first_set, two, b02)
    merged = MG.substitute_batch(first_set, full, b02)
    assert merged["AD"]["s31"].relevance == "RELEVANT"
    assert merged["AD"]["s01"] is first_set["AD"]["s01"]


def test_only_a_middle_first_reading_leads_to_a_reannotation():
    for rep in (_report(), _report(rel=0.2)):
        r = _main(rep)
        assert "only 'MIDDLE'" in _raises(MG.Gate2Refusal, MG.plan_reannotation, r, rep)
    second = _main(_report(rel=0.5), reading=G.SECOND)
    assert "no second re-annotation" in _raises(MG.Gate2Refusal, MG.plan_reannotation,
                                                second, _report(rel=0.5))
    _raises(MG.Gate2Refusal, MG.reannotation_split_name, "pilot_100", "b01")
    _raises(MG.Gate2Refusal, MG.reannotation_split_name, "main_1200", "batch1")
    assert MG.reannotation_split_name("main_1200", "b07") == "main_1200__reannot_b07"


# ----------------------------------------------------------- an added 1,200 (§4)
def test_an_added_1200_is_read_on_its_own_sentences():
    added = _report(split="main_1200_added", rel=0.62)
    whole = _report(split="main_2400", rel=0.3, n=2400, complete=2400)
    r = MG.read_added(added, 1200, "main_1200", G.MAIN_DEFAULT, whole,
                      {"s1", "s2"}, {"s3", "s4"})
    assert r["verdict"] == G.MET                                     # whole 0.3 decides nothing
    assert r["whole_sample_not_deciding"]["relevance"]["pabak_ci95"][0] == 0.3
    assert r["caveat_added"] == MG.ADDED_CAVEAT
    assert "on their own" in _raises(MG.Gate2Refusal, MG.read_added, added, 1200,
                                     "main_1200", G.MAIN_DEFAULT, None, {"s1", "s3"}, {"s3"})
    assert "own split" in _raises(MG.Gate2Refusal, MG.read_added, _report(), 1200, "main_1200")


def test_the_merged_version_carries_the_lower_verdict():
    m = MG.merged_version(G.MET, G.MET_WITH_LIMITS)
    assert m["merged"] and m["verdict"] == G.MET_WITH_LIMITS
    assert MG.merged_version(G.MET_WITH_LIMITS, G.MET)["verdict"] == G.MET_WITH_LIMITS
    assert MG.merged_version(G.MET_AFTER_REANNOTATION, G.MET)["verdict"] == \
        G.MET_AFTER_REANNOTATION
    m = MG.merged_version(G.MET, G.NOT_MET, ["WB", "SS"])
    assert not m["merged"] and m["verdict"] == G.MET and m["support_limited_tags"] == ["SS", "WB"]
    _raises(MG.Gate2Refusal, MG.merged_version, G.MET, G.MIDDLE)
    _raises(MG.Gate2Refusal, MG.merged_version, G.NOT_MET, G.MET)
    assert G.lower_verdict(G.MET, G.NOT_MET) == G.NOT_MET


def test_rehearsals_never_write_into_the_evidence_directory():
    assert "--out-dir" in _raises(MG.Gate2Refusal, MG._guard_out, None, True, iaa.OUT_DIR)
    with tempfile.TemporaryDirectory() as td:
        assert MG._guard_out(Path(td), True, iaa.OUT_DIR) == Path(td).resolve()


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
