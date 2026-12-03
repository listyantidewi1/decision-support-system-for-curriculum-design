"""Demand per country group, beside the pooled figure.

The researcher's decision of 2026-12-03, after the proposal-alignment audit (EXP-051) found
that every competency run pools the Indonesia, ASEAN and OECD postings (43 of 468 review
candidates of run v16 had no Indonesian posting at all): "it's better to have separate
indonesian figures because i'm not sure how to set the minimum scientifically". So no
minimum of Indonesian evidence is set and no status depends on it; every competency carries,
per country group, the number of its postings and their share OF THAT GROUP'S postings in
the run, with a 95% Wilson interval. The pooled figure stays as it was.

The country group of a posting is the `stratum` column of the sentence pool
(`gold_standard/sentence_pool.parquet`; indonesia | asean | oecd), i.e. the group the
posting was collected for. It is read here, by the run, never by a dashboard.

    python -m competency.strata --run DATA/competency/runs/<tag>

writes `<run>/by_stratum.json` (a side file: a finished run's own files are not changed).
`competency.pipeline` writes it for every run on the pool; `competency.profile.build`
carries it into the profile.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Mapping

from . import WORKING_STATUSES
from .smoothing import demand

STRATA_VERSION = "strata-v1"
STRATA = ("indonesia", "asean", "oecd")
FILE_NAME = "by_stratum.json"
REPO_ROOT = Path(__file__).resolve().parents[1]
GS_DIR = REPO_ROOT / "DATA" / "gold_standard"


def posting_strata(gs_dir: Path = GS_DIR) -> dict[str, str]:
    """posting id -> country group, from the sentence pool."""
    import pandas as pd
    df = pd.read_parquet(Path(gs_dir) / "sentence_pool.parquet",
                         columns=["posting_id", "stratum"]).drop_duplicates("posting_id")
    return {str(p): str(s) for p, s in zip(df["posting_id"], df["stratum"])}


def figures(postings: Iterable[str], strata: Mapping[str, str],
            totals: Mapping[str, int]) -> dict:
    """Per country group: the postings among `postings`, their share of the group's
    `totals` and its 95% interval. A posting the pool does not know is counted under
    "unknown" (no share)."""
    counts = {s: 0 for s in STRATA}
    unknown = 0
    for p in set(map(str, postings)):
        s = strata.get(p)
        if s in counts:
            counts[s] += 1
        else:
            unknown += 1
    out = {s: demand(counts[s], int(totals.get(s, 0))) for s in STRATA}
    if unknown:
        out["unknown"] = {"n_postings": unknown}
    return out


def compute(competency_postings: Mapping[str, Iterable[str]], run_postings: Iterable[str],
            strata: Mapping[str, str], statuses: Mapping[str, str] | None = None) -> dict:
    """{"version", "denominators", "competencies": {id: figures}, "summary"}.
    `run_postings`: every posting of the run (the denominators are its postings per group).
    `statuses`: competency id -> contract status, for the summary of the review candidates."""
    run_postings = set(map(str, run_postings))
    totals = {s: 0 for s in STRATA}
    unknown = 0
    for p in run_postings:
        s = strata.get(p)
        if s in totals:
            totals[s] += 1
        else:
            unknown += 1
    comps = {cid: figures(ps, strata, totals) for cid, ps in competency_postings.items()}
    cand = [cid for cid in comps if (statuses or {}).get(cid) in WORKING_STATUSES]
    idn = sorted(comps[c]["indonesia"]["n_postings"] for c in cand)
    summary = {
        "n_review_candidates": len(cand),
        "candidates_with_no_indonesian_posting": sum(1 for k in idn if k == 0),
        "candidates_with_fewer_than_5_indonesian_postings": sum(1 for k in idn if k < 5),
        "median_indonesian_postings_of_a_candidate": idn[len(idn) // 2] if idn else None}
    return {"version": STRATA_VERSION,
            "rule": "per country group: postings of the competency and their share of that "
                    "group's postings in the run (95% Wilson interval); no minimum is set and "
                    "no status depends on it (the researcher, 2026-12-03)",
            "denominators": {**totals, **({"unknown": unknown} if unknown else {}),
                             "all": len(run_postings)},
            "competencies": comps, "summary": summary}


def write(run_dir: Path, gs_dir: Path = GS_DIR) -> dict:
    """Compute the figures of a finished run and write `<run>/by_stratum.json`."""
    import pandas as pd
    run_dir = Path(run_dir)
    comps = json.loads((run_dir / "competencies.json").read_text(encoding="utf-8"))
    ev = pd.read_parquet(run_dir / "evidence.parquet", columns=["evidence_id", "posting_id"])
    posting_of = dict(zip(ev["evidence_id"], ev["posting_id"].astype(str)))
    strata = posting_strata(gs_dir)
    # the run's postings: those of the pool when the run covers it (a run on all postings
    # collected so far counts postings without any evidence too), else those with evidence
    with_evidence = set(posting_of.values())
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    n_run = (report.get("denominators") or {}).get("n_postings")
    run_postings = set(strata) if n_run == len(strata) else with_evidence
    by_comp = {c["competency_id"]: {posting_of[i] for i in c["evidence"]["evidence_ids"]
                                    if i in posting_of} for c in comps}
    out = compute(by_comp, run_postings, strata,
                  {c["competency_id"]: c["contract"]["status"] for c in comps})
    out["run"] = run_dir.name
    out["denominator_basis"] = ("every posting of the sentence pool" if run_postings is not
                                with_evidence else "postings with at least one evidence unit")
    out["n_competencies_whose_count_differs_from_the_run"] = sum(
        1 for c in comps
        if sum(v["n_postings"] for v in out["competencies"][c["competency_id"]].values())
        != c["n_postings"])
    (run_dir / FILE_NAME).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    return out


def load(run_dir: Path) -> dict | None:
    f = Path(run_dir) / FILE_NAME
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    out = write(Path(a.run))
    print(json.dumps({k: out[k] for k in ("version", "run", "denominators", "denominator_basis",
                                           "summary",
                                           "n_competencies_whose_count_differs_from_the_run")},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
