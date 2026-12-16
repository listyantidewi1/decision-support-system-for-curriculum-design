"""Go/no-go checks — read an agreement report and apply a written rule.

    .venv-ml\\Scripts\\python.exe -m gold_standard.gate <iaa_report.json> [--rule auto|pilot|main]

Two rules live here, each with its own version and constants:

  * `pilot-gate-v1` (docs/experiments/PREREG_pilot_gate.md): the pilot's
    GO / RECALIBRATE / STOP. Unchanged by the second rule.
  * `main-gate-v1` (docs/experiments/PREREG_gate2_reliability.md): the reliability
    part of Gerbang 2 on the main sample, read on the LOWER BOUND of each measure's
    95% bootstrap interval: MET / MIDDLE / NOT MET, and after the one re-annotation
    of the weakest batch MET, after re-annotation / MET WITH LIMITS / NOT MET. Its
    lines are parameters (`MainGateConfig`) with this study's registered values as
    defaults; they may be raised, never lowered. The re-annotation procedure itself
    is `gold_standard.main_gate`.

`--rule auto` (the default) chooses by split, and the main sample never receives a
pilot verdict.

The pilot rule lives in docs/experiments/PREREG_pilot_gate.md. It has to be fixed
BEFORE any expert saves a pilot annotation, so the decision to go on to the main
1,200 sentences cannot be shaped by having seen the result.

**Status of the rule: see `RULE_STATUS` below.** It was registered on 2026-11-19,
before any pilot annotation existed, and may not change once one does.

What the rule looks at, and why these three measures:

  * relevance and has_5tag are judged per sentence. Their kappa is sensitive to
    prevalence — the pilot sample is deliberately skewed, and at fixed annotator
    accuracy kappa falls as one category dominates — so the gate reads PABAK
    (prevalence- and bias-adjusted kappa), which is a function of observed
    agreement only. Kappa is still reported beside it.
  * the token-level Fleiss kappa is the span-level counterpart with a chance
    baseline, and is the figure comparable to SkillSpan's published 0.70-0.75.

What the gate deliberately does not do: it makes no reliability CLAIM. With 100
sentences the 95% interval on these figures is about 0.3 wide, so the pilot can
tell "broadly fine" from "something is wrong", not more. The reliability figure
the dissertation reports comes from the main 1,200.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timezone
from pathlib import Path

# ---- the rule (mirror of docs/experiments/PREREG_pilot_gate.md) ---------------
RULE_VERSION = "pilot-gate-v1"
RULE_STATUS = "registered 2026-11-19, approved by the researcher"
GO_AT = 0.60            # at or above: fine
STOP_BELOW = 0.40       # below: the guideline or the training needs rework
MIN_COMPLETE_SHARE = 0.95

GO = "GO"
RECALIBRATE = "RECALIBRATE"
STOP = "STOP"
NOT_READY = "NOT READY"

MEANING = {
    GO: "Hold the calibration session, freeze the guideline, and go on to the main "
        "1,200 sentences.",
    RECALIBRATE: "Hold the calibration session and revise the guideline wording where "
                 "the disagreements cluster. Then have the three annotators do a fresh "
                 "set of 30 sentences and run this check again before the main 1,200.",
    STOP: "Do not start the main 1,200. Agreement is low enough that the guideline or "
          "the annotator training needs rework first; discuss with your promotor.",
    NOT_READY: "The pilot is not complete. Finish the annotation before reading any "
               "agreement figure.",
}


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def _band(value: float) -> str:
    if value != value:
        return "undefined"
    if value >= GO_AT:
        return "ok"
    if value >= STOP_BELOW:
        return "borderline"
    return "low"


def evaluate(report: dict, n_expected: int | None = None, rule: str = "pilot",
             config: "MainGateConfig | None" = None, reading: str = "first") -> dict:
    """Apply a rule to an agreement report (the JSON `gold_standard.iaa` writes).

    rule="pilot" (the default, unchanged since pilot-gate-v1) refuses a report of a
    main split: the main sample never receives a pilot verdict. rule="main" applies
    main-gate-v1; see `evaluate_main`."""
    if rule == "main":
        return evaluate_main(report, n_expected, config or MAIN_DEFAULT, reading)
    if rule != "pilot":
        raise GateRefusal(f"unknown rule {rule!r}; the rules are 'pilot' and 'main'")
    kind = rule_for_split(str(report.get("split") or ""), strict=False)
    if kind in ("main", "reannotation"):
        raise GateRefusal(
            f"refusing: {report.get('split')!r} is a main-sample split, and the main "
            f"sample never receives the pilot verdict (PREREG_gate2_reliability.md §9). "
            f"Use rule='main' ({MAIN_RULE_VERSION}).")
    return _evaluate_pilot(report, n_expected)


def _evaluate_pilot(report: dict, n_expected: int | None = None) -> dict:
    """The pilot rule, pilot-gate-v1, exactly as registered on 2026-11-19."""
    sl = report.get("sentence_level", {})
    rel, tag = sl.get("relevance", {}), sl.get("has_5tag", {})
    tok = report.get("token_level", {})
    n_annotators = len(report.get("annotators", []))

    n_complete = min(int(rel.get("n_complete_cases", 0) or 0),
                     int(tag.get("n_complete_cases", 0) or 0))
    n_any = int(rel.get("n_sentences_any", 0) or 0)
    n_expected = int(n_expected) if n_expected else n_any
    complete_share = (n_complete / n_expected) if n_expected else 0.0

    checks = []
    for name, value, kappa in (
            ("relevance (PABAK)", _num(rel.get("pabak")), _num(rel.get("fleiss_kappa"))),
            ("has_5tag (PABAK)", _num(tag.get("pabak")), _num(tag.get("fleiss_kappa"))),
            ("spans, token level (Fleiss kappa)", _num(tok.get("fleiss_kappa")), None)):
        checks.append({"measure": name, "value": value, "band": _band(value),
                       "kappa_for_reference": kappa})

    problems = []
    if n_annotators < 3:
        problems.append(f"only {n_annotators} annotator(s) in the report; the design needs 3")
    if complete_share < MIN_COMPLETE_SHARE:
        problems.append(f"{n_complete} of {n_expected} sentences were judged by all "
                        f"annotators ({complete_share:.0%}); the rule needs "
                        f"{MIN_COMPLETE_SHARE:.0%}")

    bands = [c["band"] for c in checks]
    if problems:
        verdict = NOT_READY
    elif "low" in bands:
        verdict = STOP
    elif "borderline" in bands or "undefined" in bands:
        verdict = RECALIBRATE
    else:
        verdict = GO

    prov = report.get("provenance") or {}
    synthetic = bool(prov.get("input_quarantined")) or not prov.get(
        "ids_verified_against_sample", True)
    span = report.get("span_level", {}).get("modes", {})
    return {
        "rule_version": RULE_VERSION,
        "rule_status": RULE_STATUS,
        "thresholds": {"go_at": GO_AT, "stop_below": STOP_BELOW,
                       "min_complete_share": MIN_COMPLETE_SHARE},
        "split": report.get("split"),
        "verdict": verdict,
        "meaning": MEANING[verdict],
        "checks": checks,
        "problems": problems,
        "n_complete": n_complete, "n_expected": n_expected,
        "complete_share": complete_share,
        # reported for context, not part of the rule: there is no agreed
        # benchmark for inter-annotator span F1 under a five-tag scheme
        "context_not_gating": {
            "span_exact_f1": _num((span.get("exact", {}).get("micro", {}) or {}).get("f1")),
            "span_overlap_f1": _num((span.get("overlap_iou50", {}).get("micro", {})
                                     or {}).get("f1")),
        },
        "input_is_synthetic": synthetic,
        "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def to_text(result: dict) -> str:
    if result.get("rule_version") == MAIN_RULE_VERSION:
        return _main_text(result)
    return _pilot_text(result)


def _pilot_text(result: dict) -> str:
    lines = [f"PILOT GO/NO-GO CHECK   rule {result['rule_version']}  "
             f"({result['rule_status']})"]
    if result["input_is_synthetic"]:
        lines.append("*** SYNTHETIC OR UNVERIFIED INPUT - this is a rehearsal, "
                     "not a decision ***")
    lines.append("")
    lines.append(f"  sentences judged by all annotators: {result['n_complete']} of "
                 f"{result['n_expected']}")
    for c in result["checks"]:
        v = "n/a" if c["value"] != c["value"] else f"{c['value']:.2f}"
        lines.append(f"  {c['measure']:36} {v:>5}   {c['band']}")
    ctx = result["context_not_gating"]
    lines.append(f"  (for context, not part of the rule: exact span F1 "
                 f"{ctx['span_exact_f1']:.2f}, overlap span F1 {ctx['span_overlap_f1']:.2f})")
    for p in result["problems"]:
        lines.append(f"  PROBLEM: {p}")
    lines += ["", f"VERDICT: {result['verdict']}", result["meaning"]]
    return "\n".join(lines)


# =============================================================================
# The main-sample rule (mirror of docs/experiments/PREREG_gate2_reliability.md)
# =============================================================================
class GateRefusal(RuntimeError):
    """The rule refuses to be read: the input is missing or of the wrong kind, or
    the request breaks the registration. A refusal is never a verdict."""


class GateNotReady(GateRefusal):
    """main-gate-v1's NOT READY: a sentence of the split lacks a judgement from one
    of the three annotators, so no figure is read. Raised, never returned, so no
    caller can mistake it for a reading; `.result` is the record to write."""

    def __init__(self, message: str, result: dict):
        super().__init__(message)
        self.result = result


MAIN_RULE_VERSION = "main-gate-v1"
MAIN_RULE_STATUS = ("registered 2026-12-03, values chosen by the researcher; the lines "
                    "may rise after the pilot's calibration, never fall")
MAIN_REGISTRATION = "docs/experiments/PREREG_gate2_reliability.md"
# The two lines as registered (§3). Read on the LOWER BOUND of the 95% interval.
MAIN_REGISTERED_LOWER = 0.40
MAIN_REGISTERED_UPPER = 0.60

MET = "MET"
MIDDLE = "MIDDLE"
NOT_MET = "NOT MET"
MET_AFTER_REANNOTATION = "MET, after re-annotation"
MET_WITH_LIMITS = "MET WITH LIMITS"
FIRST, SECOND = "first", "second"

# Gerbang 2 (proposal line 822) under each verdict (§3)
GERBANG_2 = {MET: "met", MET_AFTER_REANNOTATION: "met", MET_WITH_LIMITS: "met",
             MIDDLE: "not yet met", NOT_MET: "not met", NOT_READY: "not read"}
# order used when two verdicts are combined (§4: the merged version carries the
# LOWER of the two)
VERDICT_RANK = {MET: 3, MET_AFTER_REANNOTATION: 2, MET_WITH_LIMITS: 1, MIDDLE: 0,
                NOT_MET: -1, NOT_READY: -2}

MAIN_MEANING = {
    MET: "Gerbang 2 (reliability) is met. Adjudicate, apply "
         "PREREG_gold_enlargement_order.md, and freeze.",
    MIDDLE: "Gerbang 2 is not yet met. Hold and record a calibration session (the "
            "guideline stays frozen), then have all three annotators annotate the "
            "weakest batch again, each on their own, and read the rule a second time "
            "(python -m gold_standard.main_gate). There is only one re-annotation.",
    NOT_MET: "Gerbang 2 is not met. The data are not frozen and no benchmark starts; "
             "the guideline or the training is reworked with the promotors, and a new "
             "annotation is a new gold-standard version.",
    MET_AFTER_REANNOTATION: "Gerbang 2 is met after the one re-annotation. Adjudicate "
                            "the re-annotated batch on its second annotations, then "
                            "freeze. Report the first reading beside this one.",
    MET_WITH_LIMITS: "Gerbang 2 counts as met, with a stated limitation. Adjudicate and "
                     "freeze; report this verdict, and mark every tag listed as "
                     "reliability-limited wherever a score of that tag is shown. Report "
                     "the first reading beside this one.",
    NOT_READY: "The annotation is not complete. Every sentence needs a judgement from "
               "all three annotators before any agreement figure is read.",
}
REANNOTATION_CAVEAT = (
    "The re-annotated sentences are no longer independent of the first round: the "
    "annotators label sentences they have already seen, after a calibration session "
    "about them (PREREG_gate2_reliability.md §3, point 7).")

# (label in the result, sentence-level field or "token")
MAIN_MEASURES = (("relevance (PABAK)", "relevance"),
                 ("has_5tag (PABAK)", "has_5tag"),
                 ("spans, token level (Fleiss kappa)", "token"))

ABOVE, BETWEEN, BELOW, UNDEFINED = ("at or above the upper line", "between the lines",
                                    "below the lower line", "undefined")


@dataclass(frozen=True)
class LineRaise:
    """One raise of a line, decided by the researcher after the pilot's calibration
    session and BEFORE the first main sentence is saved (§3). Recorded, dated and
    with its reason, in the evidence section of the registration as well."""
    line: str            # "lower" or "upper"
    value: float
    decided_on: str      # ISO date, YYYY-MM-DD
    reason: str


# Raises the researcher has made. Empty at registration; the approval table of
# PREREG_gate2_reliability.md says "Lines raised after calibration | —", and
# tests/test_main_gate.py keeps the two in step.
MAIN_LINE_RAISES: tuple[LineRaise, ...] = ()


@dataclass(frozen=True)
class MainGateConfig:
    """main-gate-v1 as parameters. The defaults are this study's registered values;
    an institution adopting the framework names its own registration and its own
    lines (`registration`, `registered_lower`, `registered_upper`). Changing the
    lines of THIS study's registration is refused: they can only be raised, through
    `raises` (or `raise_line`)."""
    version: str = MAIN_RULE_VERSION
    registration: str = MAIN_REGISTRATION
    registered_lower: float = MAIN_REGISTERED_LOWER
    registered_upper: float = MAIN_REGISTERED_UPPER
    raises: tuple[LineRaise, ...] = MAIN_LINE_RAISES
    # the date the first sentence of the main sample was saved, once it is known; a
    # raise dated on or after it is refused (§3: "before the first sentence of the
    # main sample is saved")
    main_annotation_started_on: str | None = None
    confidence: float = 0.95              # read on the lower bound of this interval
    bootstrap_resamples: int = 2000       # resamples of SENTENCES
    resample_unit: str = "sentence"
    batch_size: int = 300                 # monitoring batches (guideline §10.3)
    min_complete_share: float = 1.0       # 100% judged by all three before reading
    n_annotators: int = 3
    batch_warning_below: float | None = None   # None: the lower line (0.40)
    # a measure whose lower bound cannot be computed is read as this verdict. The
    # registration names no verdict for it; NOT MET is the reading under which
    # Gerbang 2 can never be met on a figure that does not exist (§3, "the lowest
    # agreement with which Gerbang 2 can ever be met is a lower bound of 0.40").
    undefined_reads_as: str = NOT_MET
    max_reannotations: int = 1
    pilot_split: str = "pilot_100"
    practice_split: str = "practice_10"
    main_split_prefix: str = "main_"
    reannotation_marker: str = "__reannot_"

    def __post_init__(self):
        if self.registration == MAIN_REGISTRATION and (
                self.registered_lower, self.registered_upper) != (
                MAIN_REGISTERED_LOWER, MAIN_REGISTERED_UPPER):
            raise GateRefusal(
                f"refusing: {MAIN_REGISTRATION} registers the lines "
                f"{MAIN_REGISTERED_LOWER:.2f} and {MAIN_REGISTERED_UPPER:.2f}; they may "
                f"only be raised (LineRaise), never set to other values. An institution "
                f"with its own lines names its own registration.")
        for name in ("registered_lower", "registered_upper"):
            v = getattr(self, name)
            if not (isinstance(v, (int, float)) and -1.0 <= v <= 1.0):
                raise GateRefusal(f"{name} must be a number in [-1, 1], got {v!r}")
        lower, upper = self._replay()
        if lower > upper:
            raise GateRefusal(f"the lower line ({lower:.2f}) may never exceed the upper "
                              f"({upper:.2f})")
        if not 0.0 < self.confidence < 1.0:
            raise GateRefusal(f"confidence must be in (0, 1), got {self.confidence}")
        if self.bootstrap_resamples < 1 or self.batch_size < 1:
            raise GateRefusal("bootstrap_resamples and batch_size must be positive")
        if not 0.0 < self.min_complete_share <= 1.0:
            raise GateRefusal("min_complete_share must be in (0, 1]")
        if self.n_annotators < 2:
            raise GateRefusal("n_annotators must be 2 or more")
        if self.undefined_reads_as not in (NOT_MET, MIDDLE):
            raise GateRefusal(f"undefined_reads_as must be {NOT_MET!r} or {MIDDLE!r}")
        if self.max_reannotations < 0:
            raise GateRefusal("max_reannotations must be 0 or more")
        if self.batch_warning_below is not None and not (
                -1.0 <= self.batch_warning_below <= 1.0):
            raise GateRefusal("batch_warning_below must be in [-1, 1]")

    def _replay(self) -> tuple[float, float]:
        lines = {"lower": float(self.registered_lower), "upper": float(self.registered_upper)}
        started = _iso_date(self.main_annotation_started_on, "main_annotation_started_on") \
            if self.main_annotation_started_on else None
        for r in self.raises:
            if r.line not in lines:
                raise GateRefusal(f"a raise names the line {r.line!r}; the lines are "
                                  f"'lower' and 'upper'")
            if not str(r.reason or "").strip():
                raise GateRefusal("a raise needs its reason (it is recorded in the "
                                  "evidence section of the registration)")
            decided = _iso_date(r.decided_on, "a raise's decided_on")
            if started and decided >= started:
                raise GateRefusal(
                    f"refusing: the raise of the {r.line} line decided on {r.decided_on} "
                    f"is not before the first main sentence was saved "
                    f"({self.main_annotation_started_on}); a line may be raised only "
                    f"before the main annotation starts")
            if not float(r.value) > lines[r.line]:
                raise GateRefusal(
                    f"refusing: the {r.line} line may rise, never fall "
                    f"({lines[r.line]:.4g} -> {float(r.value):.4g})")
            lines[r.line] = float(r.value)
        return lines["lower"], lines["upper"]

    @property
    def lower_line(self) -> float:
        return self._replay()[0]

    @property
    def upper_line(self) -> float:
        return self._replay()[1]

    @property
    def batch_warning(self) -> float:
        return self.lower_line if self.batch_warning_below is None else self.batch_warning_below

    def raise_line(self, line: str, value: float, decided_on: str, reason: str
                   ) -> "MainGateConfig":
        """A new configuration with one more raise. Refuses a lowering, an unchanged
        value, a missing reason or date, and a raise after the main annotation began."""
        return replace(self, raises=tuple(self.raises) + (
            LineRaise(line, float(value), decided_on, reason),))

    def as_dict(self) -> dict:
        d = asdict(self)
        d["raises"] = [asdict(r) for r in self.raises]
        d["lower_line"], d["upper_line"] = self.lower_line, self.upper_line
        d["batch_warning"] = self.batch_warning
        return d


def _iso_date(s: str, what: str) -> date:
    try:
        return date.fromisoformat(str(s)[:10])
    except (TypeError, ValueError):
        raise GateRefusal(f"{what} must be an ISO date (YYYY-MM-DD), got {s!r}") from None


MAIN_DEFAULT = MainGateConfig()


def rule_for_split(split: str, config: MainGateConfig | None = None,
                   strict: bool = True) -> str | None:
    """Which rule a split is read by: 'pilot' or 'main'. A re-annotation split is
    read only through `gold_standard.main_gate` (its own figures decide nothing on
    their own) and the practice split by no rule. With strict=True anything else is
    refused; with strict=False it returns 'reannotation', 'practice' or None."""
    cfg = config or MAIN_DEFAULT
    split = str(split or "")
    if split == cfg.pilot_split:
        return "pilot"
    if cfg.reannotation_marker in split:
        if strict:
            raise GateRefusal(
                f"refusing: {split!r} is a re-annotation split; it is read only through "
                f"python -m gold_standard.main_gate second-reading, on the whole sample "
                f"with the re-annotated batch in place of the first")
        return "reannotation"
    if split.startswith(cfg.main_split_prefix):
        return "main"
    if split == cfg.practice_split:
        if strict:
            raise GateRefusal(f"refusing: {split!r} is the practice split; no rule reads it")
        return "practice"
    if strict:
        raise GateRefusal(
            f"refusing: no rule is registered for the split {split!r}. The pilot rule "
            f"reads {cfg.pilot_split!r}; the main rule reads splits named "
            f"'{cfg.main_split_prefix}*'. Name the rule explicitly (--rule) for a "
            f"rehearsal.")
    return None


def _band_main(lower_bound: float, cfg: MainGateConfig) -> str:
    if lower_bound != lower_bound:
        return UNDEFINED
    if lower_bound >= cfg.upper_line:
        return ABOVE
    if lower_bound >= cfg.lower_line:
        return BETWEEN
    return BELOW


def verdict_from_bands(bands: list[str], cfg: MainGateConfig, reading: str = FIRST) -> str:
    """§3. First reading: MET / MIDDLE / NOT MET. Second reading (after the one
    re-annotation): MET, after re-annotation / MET WITH LIMITS / NOT MET."""
    if reading not in (FIRST, SECOND):
        raise GateRefusal(f"reading must be {FIRST!r} or {SECOND!r}, got {reading!r}")
    if BELOW in bands:
        first = NOT_MET
    elif UNDEFINED in bands and cfg.undefined_reads_as == NOT_MET:
        first = NOT_MET
    elif BETWEEN in bands or UNDEFINED in bands:
        first = MIDDLE
    else:
        first = MET
    if reading == FIRST:
        return first
    return {MET: MET_AFTER_REANNOTATION, MIDDLE: MET_WITH_LIMITS, NOT_MET: NOT_MET}[first]


def _ci(entry: dict, key: str) -> tuple[float, float]:
    v = entry.get(key)
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        return float("nan"), float("nan")
    return _num(v[0]), _num(v[1])


def _check_report_shape(report: dict, cfg: MainGateConfig) -> None:
    sl = report.get("sentence_level")
    tok = report.get("token_level")
    if not isinstance(sl, dict) or not isinstance(tok, dict):
        raise GateRefusal("refusing: the report has no sentence_level or token_level "
                          "section; it is not an agreement report from gold_standard.iaa")
    for f in ("relevance", "has_5tag"):
        if not isinstance(sl.get(f), dict) or "pabak_ci95" not in sl[f]:
            raise GateRefusal(
                f"refusing: the report has no PABAK interval for {f}. It was written "
                f"before {MAIN_RULE_VERSION} existed; re-run python -m gold_standard.iaa.")
    if "skipped" in tok:
        raise GateRefusal(f"refusing: the token level was not computed ({tok['skipped']}); "
                          f"the rule cannot be read without it")
    if "fleiss_kappa_ci95" not in tok:
        raise GateRefusal(
            f"refusing: the report has no interval for the token-level kappa. It was "
            f"written before {MAIN_RULE_VERSION} existed; re-run python -m gold_standard.iaa.")
    boot = report.get("bootstrap")
    if not isinstance(boot, dict):
        raise GateRefusal("refusing: the report does not say how its intervals were "
                          "computed (no 'bootstrap' block); re-run python -m gold_standard.iaa")
    want = {"iters": cfg.bootstrap_resamples, "confidence": cfg.confidence,
            "unit": cfg.resample_unit}
    got = {k: boot.get(k) for k in want}
    if (int(got["iters"] or 0) != want["iters"]
            or not math.isclose(_num(got["confidence"]), want["confidence"])
            or got["unit"] != want["unit"]):
        raise GateRefusal(f"refusing: the report's intervals were computed with {got}; "
                          f"the rule reads intervals computed with {want}")
    pb = report.get("per_batch")
    if isinstance(pb, dict) and pb.get("batch_size") not in (None, cfg.batch_size):
        raise GateRefusal(f"refusing: the report's batches are of {pb.get('batch_size')} "
                          f"sentences; the rule's are {cfg.batch_size}")


def batch_warnings(report: dict, cfg: MainGateConfig) -> list[dict]:
    """§3 'Per batch': a batch whose OBSERVED value of any of the three measures is
    below the warning line calls for a recorded calibration session before the next
    batch. Monitoring only; never part of a verdict."""
    out = []
    for b, v in sorted(((report.get("per_batch") or {}).get("batches") or {}).items()):
        low = {m: _num(v.get(k)) for m, k in (("relevance", "relevance_pabak"),
                                               ("has_5tag", "has_5tag_pabak"),
                                               ("token", "token_fleiss_kappa"))
               if _num(v.get(k)) < cfg.batch_warning}
        if low:
            out.append({"batch": b, "below_warning_line": low,
                        "action": "hold and record a calibration session before the next "
                                  "batch; the guideline stays frozen"})
    return out


BATCH_KEYS = {"relevance": "relevance_pabak", "has_5tag": "has_5tag_pabak",
              "token": "token_fleiss_kappa"}


def weakest_batch(report: dict, checks: list[dict], cfg: MainGateConfig) -> dict:
    """§3 point 2: the batch with the lowest OBSERVED value on any measure whose
    lower bound fell below the upper line on the whole sample; on a tie, the earlier
    batch. Refuses when the report carries no per-batch figures."""
    batches = (report.get("per_batch") or {}).get("batches") or {}
    if not batches:
        raise GateRefusal("refusing: the report carries no per-batch figures, so the "
                          "weakest batch cannot be found; re-run python -m gold_standard.iaa "
                          "with the split's sample on disk")
    measures = [c["key"] for c in checks if c["band"] != ABOVE]
    if not measures:
        raise GateRefusal("no measure fell below the upper line; there is no weakest batch")
    best = None
    for b in sorted(batches):
        for m in measures:
            v = _num(batches[b].get(BATCH_KEYS[m]))
            if v != v:
                continue
            if best is None or v < best[0]:
                best = (v, b, m)
    if best is None:
        raise GateRefusal("refusing: no batch has a defined value on the measures that "
                          "fell below the upper line")
    return {"batch": best[1], "measure": best[2], "observed": best[0],
            "measures_considered": measures,
            "sentence_ids_from": "the report's per_batch section (sample_order, "
                                 f"batches of {cfg.batch_size})"}


def evaluate_main(report: dict, n_expected: int | None, config: MainGateConfig | None = None,
                  reading: str = FIRST) -> dict:
    """Apply main-gate-v1 to an agreement report.

    Refuses (GateRefusal): a report without the intervals the rule reads, intervals
    computed with other settings, an unknown split size, more judged sentences than
    the split holds. Raises GateNotReady when any sentence lacks a judgement from one
    of the three annotators: no figure is read then."""
    cfg = config or MAIN_DEFAULT
    if reading not in (FIRST, SECOND):
        raise GateRefusal(f"reading must be {FIRST!r} or {SECOND!r}, got {reading!r}")
    if not n_expected or int(n_expected) <= 0:
        raise GateRefusal(
            "refusing: the number of sentences in the split is unknown. The main rule "
            "needs every sentence judged by all three annotators, which cannot be "
            "checked without the split's sample (give n_expected).")
    n_expected = int(n_expected)
    _check_report_shape(report, cfg)
    sl, tok = report["sentence_level"], report["token_level"]
    rel, tag = sl["relevance"], sl["has_5tag"]
    annotators = list(report.get("annotators", []))
    n_complete = min(int(rel.get("n_complete_cases", 0) or 0),
                     int(tag.get("n_complete_cases", 0) or 0))
    n_any = max(int(rel.get("n_sentences_any", 0) or 0),
                int(tag.get("n_sentences_any", 0) or 0))
    if n_any > n_expected or n_complete > n_expected:
        raise GateRefusal(f"refusing: the report holds judgements on {max(n_any, n_complete)} "
                          f"sentences but the split has {n_expected}")
    prov = report.get("provenance") or {}
    synthetic = bool(prov.get("input_quarantined")) or not prov.get(
        "ids_verified_against_sample", True)
    base = {
        "rule_version": cfg.version, "rule_status": MAIN_RULE_STATUS,
        "registration": cfg.registration,
        "config": cfg.as_dict(),
        "lines": {"lower": cfg.lower_line, "upper": cfg.upper_line,
                  "registered_lower": cfg.registered_lower,
                  "registered_upper": cfg.registered_upper,
                  "raised": [asdict(r) for r in cfg.raises],
                  "read_on": f"lower bound of the {cfg.confidence:.0%} interval "
                             f"({cfg.bootstrap_resamples} resamples of sentences)"},
        "split": report.get("split"), "reading": reading,
        "n_complete": n_complete, "n_expected": n_expected,
        "complete_share": n_complete / n_expected,
        "input_is_synthetic": synthetic,
        "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    problems = []
    if len(annotators) < cfg.n_annotators:
        problems.append(f"only {len(annotators)} annotator(s) in the report; the design "
                        f"needs {cfg.n_annotators}")
    need = math.ceil(cfg.min_complete_share * n_expected - 1e-9)
    if n_complete < need:
        problems.append(f"{n_complete} of {n_expected} sentences were judged by all "
                        f"annotators; the rule needs {cfg.min_complete_share:.0%} "
                        f"(guideline B v3.0 §10.7: no judgement left empty)")
    if problems:
        result = {**base, "verdict": NOT_READY, "gerbang_2": GERBANG_2[NOT_READY],
                  "meaning": MAIN_MEANING[NOT_READY], "problems": problems, "checks": []}
        raise GateNotReady("NOT READY: " + "; ".join(problems), result)

    checks = []
    for label, key in MAIN_MEASURES:
        if key == "token":
            obs, (lo, hi), n = _num(tok.get("fleiss_kappa")), _ci(tok, "fleiss_kappa_ci95"), \
                int(tok.get("n_sentences_used", 0) or 0)
        else:
            e = sl[key]
            obs, (lo, hi), n = _num(e.get("pabak")), _ci(e, "pabak_ci95"), \
                int(e.get("n_complete_cases", 0) or 0)
        checks.append({"measure": label, "key": key, "observed": obs, "ci95": [lo, hi],
                       "lower_bound": lo, "band": _band_main(lo, cfg), "n_sentences": n})
    verdict = verdict_from_bands([c["band"] for c in checks], cfg, reading)

    per_tag = {t: _num(v) for t, v in (tok.get("fleiss_kappa_per_tag") or {}).items()}
    below_upper = sorted(t for t, v in per_tag.items() if not (v >= cfg.upper_line))
    span = (report.get("span_level") or {})
    modes = span.get("modes", {}) or {}
    always = {
        "note": "reported beside every verdict; these do not decide (§2)",
        "sentence_level": {
            f: {k: sl[f].get(k) for k in ("fleiss_kappa", "fleiss_ci95", "krippendorff_alpha",
                                          "krippendorff_alpha_ci95", "observed_agreement",
                                          "marginal_share", "n_complete_cases",
                                          "n_sentences_any")}
            for f in ("relevance", "has_5tag")},
        "span_f1": {
            "exact": {"micro_f1": _num((modes.get("exact", {}).get("micro") or {}).get("f1")),
                      "ci95": (modes.get("exact") or {}).get("micro_f1_ci95"),
                      "n_sentences": (modes.get("exact") or {}).get("n_sentences"),
                      "per_tag": {t: _num((v or {}).get("f1")) for t, v in
                                  (span.get("per_tag_exact_f1") or {}).items()}},
            "overlap_iou50": {
                "micro_f1": _num((modes.get("overlap_iou50", {}).get("micro") or {}).get("f1")),
                "ci95": (modes.get("overlap_iou50") or {}).get("micro_f1_ci95"),
                "n_sentences": (modes.get("overlap_iou50") or {}).get("n_sentences"),
                "per_tag": {t: _num((v or {}).get("f1")) for t, v in
                            (span.get("per_tag_overlap_f1") or {}).items()}}},
        "token_level_kappa_per_tag": per_tag,
        "token_level_n_tokens": tok.get("n_tokens"),
        "token_level_n_sentences": tok.get("n_sentences_used"),
    }
    result = {
        **base,
        "verdict": verdict, "gerbang_2": GERBANG_2[verdict], "meaning": MAIN_MEANING[verdict],
        "checks": checks, "problems": [],
        # §3 point 4: under MET WITH LIMITS, every tag whose own token-level kappa
        # (observed) is below the upper line is reported as reliability-limited. A tag
        # nobody used has no kappa; it is listed too (fail closed).
        "reliability_limited_tags": below_upper if verdict == MET_WITH_LIMITS else [],
        "tags_below_upper_line_observed": below_upper,
        "always_reported": always,
        "batch_warnings": batch_warnings(report, cfg),
        "caveat": REANNOTATION_CAVEAT if reading == SECOND else None,
    }
    if verdict == MIDDLE:
        try:
            result["weakest_batch"] = weakest_batch(report, checks, cfg)
        except GateRefusal as e:
            result["weakest_batch"] = None
            result["problems"].append(str(e))
    return result


def lower_verdict(a: str, b: str) -> str:
    """The lower of two verdicts (§4: a merged version carries the lower)."""
    for v in (a, b):
        if v not in VERDICT_RANK:
            raise GateRefusal(f"unknown verdict {v!r}")
    return a if VERDICT_RANK[a] <= VERDICT_RANK[b] else b


def _main_text(result: dict) -> str:
    lines = [f"GATE 2 RELIABILITY CHECK   rule {result['rule_version']}  "
             f"({result['rule_status']})"]
    if result.get("input_is_synthetic"):
        lines.append("*** SYNTHETIC OR UNVERIFIED INPUT - this is a rehearsal, "
                     "not a decision ***")
    ln = result["lines"]
    lines += ["", f"  split {result['split']}, {result['reading']} reading; lines "
                  f"{ln['lower']:.2f} / {ln['upper']:.2f}, read on the {ln['read_on']}",
              f"  sentences judged by all annotators: {result['n_complete']} of "
              f"{result['n_expected']}"]
    for c in result.get("checks", []):
        f = (lambda x: "n/a" if x != x else f"{x:.3f}")
        lines.append(f"  {c['measure']:36} observed {f(c['observed'])}  95% CI "
                     f"[{f(c['ci95'][0])}, {f(c['ci95'][1])}]  -> {c['band']}")
    for w in result.get("batch_warnings", []):
        lines.append(f"  BATCH WARNING {w['batch']}: {w['below_warning_line']}")
    if result.get("weakest_batch"):
        wb = result["weakest_batch"]
        lines.append(f"  weakest batch: {wb['batch']} ({wb['measure']} observed "
                     f"{wb['observed']:.3f})")
    for p in result.get("problems", []):
        lines.append(f"  PROBLEM: {p}")
    if result.get("reliability_limited_tags"):
        lines.append("  reliability-limited tags: "
                     + ", ".join(result["reliability_limited_tags"]))
    lines += ["", f"VERDICT: {result['verdict']}   (Gerbang 2: {result['gerbang_2']})",
              result["meaning"]]
    if result.get("caveat"):
        lines.append(result["caveat"])
    return "\n".join(lines)


def main() -> None:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("report", help="the iaa_<split>_<stamp>.json file")
    ap.add_argument("--n-expected", type=int, default=None,
                    help="how many sentences the split holds (default: read the sample)")
    ap.add_argument("--rule", choices=["auto", "pilot", "main"], default="auto",
                    help="auto (default): chosen by split; the main sample never gets "
                         "the pilot verdict")
    args = ap.parse_args()
    path = Path(args.report)
    if not path.is_file():
        raise SystemExit(f"REFUSED: no report at {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    n_expected = args.n_expected
    if n_expected is None:
        from .iaa import _text_by_sid
        n_expected = len(_text_by_sid(report.get("split", ""))) or None
    out = path.with_name(path.name.replace("iaa_", "gate_", 1))
    if out == path:                     # a report without "iaa_" in its name: never overwrite it
        out = path.with_name(f"gate_{path.name}")
    try:
        rule = (rule_for_split(report.get("split", "")) if args.rule == "auto"
                else args.rule)
        result = evaluate(report, n_expected, rule=rule)
    except GateNotReady as e:
        out.write_text(json.dumps(e.result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(to_text(e.result))
        raise SystemExit(f"\n-> {out}\n{e}") from None
    except GateRefusal as e:
        raise SystemExit(f"REFUSED: {e}") from None
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(to_text(result))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
