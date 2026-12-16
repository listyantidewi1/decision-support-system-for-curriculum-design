"""The registered minimum stability of the competency list, read on a finished series.

    .venv-ml\\Scripts\\python.exe -m competency.stability_gate --base <run>

The rule lives in docs/experiments/PREREG_minimum_stability.md (`minimum-stability-v1`,
registered 2026-12-13 with the researcher's approval). This module reads the measures a
`competency.stability` series wrote for a base run and says MET, NOT MET or NOT READY.
A test keeps the values below identical to section 3 of the registration.

The procedure is general (leave a share of the postings out, rerun, compare the top K of
the working list by Jaccard); the values are this study's and are parameters
(`MinimumStability`). They may be raised by a dated amendment before the confirmatory run,
never lowered after a run has been judged.

What this module does NOT do: it does not set `StudyFacts.stability_validated`. A verdict
of MET says the researcher MAY set that fact for the named run; setting it is her act.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

from . import stability as ST

RULE_ID = "minimum-stability-v1"
RULE_STATUS = "REGISTERED 2026-12-13"
PREREG = "docs/experiments/PREREG_minimum_stability.md"

MET, NOT_MET, NOT_READY = "MET", "NOT MET", "NOT READY"


@dataclass(frozen=True)
class MinimumStability:
    """This study's registered values (PREREG_minimum_stability.md, section 3)."""
    kind: str = "postings"          # what is left out
    share: float = 0.01             # 1% of the postings
    seeds: tuple[int, ...] = tuple(range(1, 11))        # 10 draws
    ks: tuple[int, ...] = (25, 50, 100)                 # the top 10 is reported, not judged
    min_mean_jaccard: float = 0.75  # mean over the draws, at each K
    min_draw_jaccard: float = 0.60  # every single draw, at each K


def judge(measures: Sequence[Mapping], rule: MinimumStability | None = None) -> dict:
    """The verdict for one base run from its series' measures (`stability.collect`).

    NOT READY: the self-check was not run or failed, a registered draw is missing, or a
    draw was made on another first grouping stage than its base (the series never does
    that; the measures say which stage they ran with). Nothing is read then.
    NOT MET: a mean under the registered mean, or one draw under the registered floor, at
    any registered K. MET otherwise."""
    rule = rule or MinimumStability()
    out = {"rule": RULE_ID, "rule_status": RULE_STATUS, "registration": PREREG,
           "values": asdict(rule),
           "base_run": measures[0]["base_run"] if measures else None,
           "note": "MET means the researcher may set stability_validated for this run; "
                   "this module never sets it"}
    self_check = next((m["self_check"] for m in measures
                       if m["config"]["kind"] == "none"), None)
    draws = {m["config"]["seed"]: m for m in measures
             if m["config"]["kind"] == rule.kind
             and abs(float(m["config"]["share"]) - rule.share) < 1e-12}
    missing = [s for s in rule.seeds if s not in draws]
    reasons = []
    if self_check is None:
        reasons.append("the self-check (a rerun with nothing left out) was not run")
    elif not self_check.get("identical"):
        reasons.append("the self-check failed: a rerun with nothing left out did not give "
                       "the base run back")
    if missing:
        reasons.append(f"registered draws missing: seeds {missing}")
    if reasons:
        return {**out, "verdict": NOT_READY, "reasons": reasons}
    rows, failed = [], []
    for k in rule.ks:
        values = [float(draws[s]["list"]["top_k"][str(k)]["jaccard"]) for s in rule.seeds]
        mean, low = sum(values) / len(values), min(values)
        ok_mean = mean >= rule.min_mean_jaccard - 1e-12
        ok_draw = low >= rule.min_draw_jaccard - 1e-12
        rows.append({"k": k, "mean": round(mean, 4), "lowest_draw": round(low, 4),
                     "draws": [round(v, 4) for v in values],
                     "mean_met": ok_mean, "every_draw_met": ok_draw})
        if not ok_mean:
            failed.append(f"top {k}: mean Jaccard {mean:.3f} is under {rule.min_mean_jaccard}")
        if not ok_draw:
            failed.append(f"top {k}: a draw at {low:.3f} is under {rule.min_draw_jaccard}")
    # reported beside the verdict, never judged (section 4 of the registration)
    ten = [float(draws[s]["list"]["top_k"]["10"]["jaccard"]) for s in rule.seeds
           if "10" in draws[s]["list"]["top_k"]]
    beside = {"top_10_jaccard_mean": round(sum(ten) / len(ten), 4) if ten else None,
              "lines_that_return_mean": round(
                  sum(float(draws[s]["list"]["kept"]) for s in rule.seeds) / len(rule.seeds), 4),
              "demand_they_carry_mean": round(
                  sum(float(draws[s]["list"]["demand_kept"]) for s in rule.seeds)
                  / len(rule.seeds), 4)}
    return {**out, "verdict": NOT_MET if failed else MET, "reasons": failed, "rows": rows,
            "reported_beside": beside}


def to_text(v: Mapping) -> str:
    lines = [f"{v['rule']} ({v['rule_status']}) on run {v['base_run']}: {v['verdict']}"]
    for r in v.get("rows", []):
        lines.append(f"  top {r['k']:>3}: mean Jaccard {r['mean']} (lowest draw "
                     f"{r['lowest_draw']})")
    for reason in v.get("reasons", []):
        lines.append(f"  - {reason}")
    b = v.get("reported_beside")
    if b:
        lines.append(f"  beside it: top 10 mean Jaccard {b['top_10_jaccard_mean']}; lines that "
                     f"return {b['lines_that_return_mean']}; demand they carry "
                     f"{b['demand_they_carry_mean']}")
    lines.append(f"  {v['note']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the run whose stability series is read")
    ap.add_argument("--out-dir", default=str(ST.OUT_DIR))
    args = ap.parse_args(argv)
    measures = ST.collect(args.base, Path(args.out_dir))
    verdict = judge(measures)
    if verdict["base_run"] is None:
        verdict["base_run"] = args.base
    out = Path(args.out_dir) / args.base / "minimum_stability.json"
    if out.parent.exists():
        out.write_text(json.dumps(verdict, indent=1, ensure_ascii=False), encoding="utf-8")
    print(to_text(verdict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
