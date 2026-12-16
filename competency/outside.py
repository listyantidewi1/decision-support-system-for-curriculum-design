"""What is NOT in the working list of a run, and why (`outside-the-list-v1`).

The researcher, 2026-12-13: "if there are postings that does not make into any top
recommended competencies, we might still want to display it on a separate page in the
dashboard with some reasoning/explanations and statistics to make everything clear".

A run turns hard-skill phrases (SKILL_HARD units) into families, families into competencies,
and gives each competency a status. Most of what the postings say does not end in the working
list, and until now the run only said so in scattered counts. This module reads a FINISHED
run and writes, beside it, where every hard-skill unit and every posting ended up:

    unit     in the working list / in a competency that is held back (with the contract's own
             blockers) / in a family that gave no competency for it / in no family (rare
             wording)
    posting  the furthest step any of its units reached, and two more steps for postings
             that have no hard-skill unit at all after the sentence filter

It also lists what the postings outside the list ask for: the held-back competencies they
sit in, and the works their rare wording names (read with the grouping's own
`WorkReader`, so "the work a phrase names" means here what it means in the grouping).

What it is not. It computes no status, changes no order, and nothing in the chain reads its
files (a test holds that). The counts describe an ENGINEERING run on the postings collected
so far; they are not findings. "Outside the list" is not "wrong" or "unimportant": a posting
is outside when the method could not place its wording, and the reasons are the method's.

The optional trace of the sentence filter (`--trace-filter`) repeats the run's own
extraction and filter on the sentence pool to say, for postings without a hard-skill unit,
whether the extractor found none or the filter dropped the sentences that had them. It
refuses when its result does not reproduce the run's evidence table unit for unit (a rebuilt
pool, another dictionary).

Output, beside the run (all local, under the gitignored DATA/competency/):
    outside_the_list.json      counts, reasons, top lists, a seeded sample, input hashes
    outside_units.parquet      one row per hard-skill unit
    outside_postings.parquet   one row per posting of the pool the run read

    python -m competency.outside build --run e0_pool_all_v20_steady [--trace-filter]
    python -m competency.outside show  --run e0_pool_all_v20_steady
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

from competency import WORKING_STATUSES

OUTSIDE_VERSION = "outside-the-list-v1"
FILE = "outside_the_list.json"
UNITS_FILE = "outside_units.parquet"
POSTINGS_FILE = "outside_postings.parquet"
HARD = "SH"

# the fates of a hard-skill unit, in the order "furthest reached first"
IN_LIST = "in_working_list"
HELD_BACK = "in_a_competency_held_back"
FAMILY_ONLY = "in_a_family_without_a_competency"
NO_FAMILY = "rare_wording_in_no_family"
UNIT_FATES = (IN_LIST, HELD_BACK, FAMILY_ONLY, NO_FAMILY)
# a posting takes the furthest fate any of its units reached; two more for postings with
# no hard-skill unit after the sentence filter
OTHER_EVIDENCE_ONLY = "no_hard_skill_unit_other_evidence_only"
NO_EVIDENCE = "no_evidence_after_the_sentence_filter"
POSTING_FATES = UNIT_FATES + (OTHER_EVIDENCE_ONLY, NO_EVIDENCE)
OUTSIDE_FATES = POSTING_FATES[1:]

# why a unit that is in a family is in no competency
REASON_FAMILY_STATUS = "family_status"            # followed by "=<status code>"
REASON_LEVEL_TOO_SMALL = "level_asked_by_too_few_postings_of_the_family"

# the sentence-filter trace (optional): what happened before the evidence table
TRACE_NO_UNIT_FOUND = "extractor_found_no_hard_skill_unit"
TRACE_ALL_DROPPED = "hard_skill_units_only_in_dropped_sentences"


@dataclass(frozen=True)
class OutsideConfig:
    """Display sizes only: none of them changes a count of fates."""
    top_held_back: int = 40          # held-back competencies listed
    top_works: int = 60              # works named in rare wording, listed
    min_work_postings: int = 5       # a work is listed from this many postings
    sample_per_fate: int = 25        # postings sampled per fate, for reading
    sample_units_per_posting: int = 12
    seed: int = 20261213


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _base_code(blocker: str) -> str:
    """'postings<5' -> 'postings'; 'group_status=split_required' stays whole (the status
    is the reason)."""
    return blocker.split("<", 1)[0] if "<" in blocker else blocker


# ------------------------------------------------------------------ the fates
def unit_fates(sh_units: Sequence[Mapping], groups: Sequence[Mapping],
               competencies: Sequence[Mapping]) -> list[dict]:
    """One row per hard-skill unit: `fate`, the competency and family it sits in, and the
    reasons. A unit credited to several competencies (a coordinated object) takes the one
    that went furthest; among equals the one asked by more postings."""
    of_comp: dict[str, list[Mapping]] = defaultdict(list)
    for c in competencies:
        for i in (c.get("evidence") or {}).get("evidence_ids") or ():
            of_comp[i].append(c)
    of_group: dict[str, Mapping] = {}
    for g in groups:
        for i in g.get("evidence_ids") or ():
            of_group.setdefault(i, g)

    def rank(c):
        working = c["contract"]["status"] in WORKING_STATUSES
        return (0 if working else 1, -int(c.get("n_postings") or 0), c["competency_id"])

    rows = []
    for u in sh_units:
        i = u["evidence_id"]
        comps, g = of_comp.get(i), of_group.get(i)
        row = {"evidence_id": i, "posting_id": u["posting_id"], "text": u["text"],
               "competency_id": "", "group_id": g["group_id"] if g else "", "reasons": ""}
        if comps:
            c = min(comps, key=rank)
            row["competency_id"] = c["competency_id"]
            if not row["group_id"]:
                row["group_id"] = ((c.get("family") or {}).get("id")
                                   or str(c["evidence"]["group_id"]).split("@")[0])
            if c["contract"]["status"] in WORKING_STATUSES:
                row["fate"] = IN_LIST
            else:
                row["fate"] = HELD_BACK
                row["reasons"] = ";".join(c["contract"].get("blockers") or ())
        elif g:
            row["fate"] = FAMILY_ONLY
            valid = g.get("status_code") in (None, "", "valid_cluster")
            row["reasons"] = (REASON_LEVEL_TOO_SMALL if valid
                              else f"{REASON_FAMILY_STATUS}={g.get('status_code')}")
        else:
            row["fate"] = NO_FAMILY
        rows.append(row)
    return rows


def posting_fates(unit_rows: Sequence[Mapping], evidence_postings: Mapping[str, Counter],
                  pool_postings: Sequence[str] | None) -> list[dict]:
    """One row per posting. `evidence_postings` gives, per posting, its evidence units by
    tag after the sentence filter; `pool_postings` the postings the run read (None when the
    pool on disk is not the run's: postings without evidence then have no row)."""
    order = {f: n for n, f in enumerate(UNIT_FATES)}
    per: dict[str, Counter] = defaultdict(Counter)
    for r in unit_rows:
        per[r["posting_id"]][r["fate"]] += 1
    ids = list(dict.fromkeys(list(pool_postings or ()) + list(evidence_postings) + list(per)))
    rows = []
    for p in ids:
        n, tags = per.get(p) or Counter(), evidence_postings.get(p) or Counter()
        if n:
            fate = min(n, key=order.__getitem__)
        elif sum(tags.values()):
            fate = OTHER_EVIDENCE_ONLY
        else:
            fate = NO_EVIDENCE
        rows.append({"posting_id": p, "fate": fate, "n_hard_skill_units": sum(n.values()),
                     **{f"n_{f}": int(n.get(f, 0)) for f in UNIT_FATES},
                     "n_other_evidence_units": int(sum(v for t, v in tags.items()
                                                       if t != HARD))})
    return rows


# ------------------------------------------------------------------ what the outside asks
def held_back_lists(unit_rows: Sequence[Mapping], competencies: Sequence[Mapping],
                    fate_of_posting: Mapping[str, str], cfg: OutsideConfig) -> dict:
    """The blockers behind the held-back units, and the largest held-back competencies with
    the number of their postings that have nothing in the working list."""
    by_id = {c["competency_id"]: c for c in competencies}
    units, postings, outside = Counter(), defaultdict(set), defaultdict(set)
    per_comp, per_comp_out = defaultdict(set), defaultdict(set)
    for r in unit_rows:
        if r["fate"] != HELD_BACK:
            continue
        out = fate_of_posting.get(r["posting_id"]) != IN_LIST
        per_comp[r["competency_id"]].add(r["posting_id"])
        if out:
            per_comp_out[r["competency_id"]].add(r["posting_id"])
        for b in filter(None, r["reasons"].split(";")):
            k = _base_code(b)
            units[k] += 1
            postings[k].add(r["posting_id"])
            if out:
                outside[k].add(r["posting_id"])
    blockers = [{"blocker": k, "n_units": units[k], "n_postings": len(postings[k]),
                 "n_postings_outside_the_list": len(outside[k])}
                for k in sorted(units, key=lambda k: (-len(outside[k]), k))]
    top = sorted(per_comp, key=lambda i: (-len(per_comp_out[i]), -len(per_comp[i]), i))
    comps = []
    for i in top[:cfg.top_held_back]:
        c = by_id[i]
        comps.append({"competency_id": i, "statement": (c.get("statement") or {}).get("text"),
                      "level": (c.get("cognitive") or {}).get("code"),
                      "n_postings": int(c.get("n_postings") or 0),
                      "n_postings_outside_the_list": len(per_comp_out[i]),
                      "blockers": list(c["contract"].get("blockers") or ())})
    return {"note": ("a unit can carry several blockers and a posting several units, so the "
                     "rows are not exclusive and do not add up"),
            "by_blocker": blockers, "n_held_back_competencies": len(per_comp),
            "largest_held_back_competencies": comps}


def works_in_rare_wording(unit_rows: Sequence[Mapping], evidence, report: Mapping,
                          fate_of_posting: Mapping[str, str], cfg: OutsideConfig,
                          log=print) -> dict:
    """The works named by units that are in no family, read with the grouping's own
    `WorkReader` (the run's grouping settings). Listed: the works named in the most
    postings that have nothing in the working list."""
    from competency import grouping as G
    from competency import stability as ST
    gcfg = ST.grouping_of(report)
    reader = G.WorkReader(evidence, gcfg, None)
    by_id = {e.evidence_id: e for e in evidence if e.tag == HARD}
    kinds, postings, outside, phrases = Counter(), defaultdict(set), defaultdict(set), {}
    loose = [r for r in unit_rows if r["fate"] == NO_FAMILY]
    log(f"  reading the work of {len(loose):,} units in no family ...")
    for r in loose:
        k = reader.unit_key(by_id[r["evidence_id"]])
        kinds[k.kind] += 1
        if k.kind not in ("object", "work", "area") or not k.value:
            continue
        key = (k.kind, k.value)
        postings[key].add(r["posting_id"])
        if fate_of_posting.get(r["posting_id"]) != IN_LIST:
            outside[key].add(r["posting_id"])
        phrases.setdefault(key, Counter())[re.sub(r"\s+", " ", r["text"].strip().lower())] += 1
    big = [k for k in postings if len(postings[k]) >= cfg.min_work_postings]
    top = sorted(big, key=lambda k: (-len(outside[k]), -len(postings[k]), k))[:cfg.top_works]
    return {"reader": "competency.grouping.WorkReader with the run's grouping settings",
            "n_units_in_no_family": len(loose),
            "n_units_by_what_the_phrase_names": dict(kinds.most_common()),
            "min_work_postings": cfg.min_work_postings,
            "n_works_named": len(postings), "n_works_named_in_min_postings": len(big),
            "note": ("a posting that names two works is counted under both; a work listed "
                     "here is not a competency: nobody has read these phrases as a group"),
            "most_named_works": [
                {"kind": k[0], "work": k[1], "n_postings": len(postings[k]),
                 "n_postings_outside_the_list": len(outside[k]),
                 "phrases": [p for p, _ in phrases[k].most_common(4)]} for k in top]}


def composition(posting_rows: Sequence[Mapping], dims: Sequence[str] = ("site", "stratum",
                                                                        "pool_language")
                ) -> dict:
    """Postings per fate by portal, country group and language, from the corpus profile
    (one row per collected posting, no text). Empty with a note when the profile is not
    built."""
    try:
        from governance import corpus_profile as CP
        prof = CP.load_postings()
    except Exception as exc:                                  # no profile on this machine
        return {"available": False, "why": f"{type(exc).__name__}: {exc}"}
    if prof is None:
        return {"available": False, "why": "no corpus profile on this machine"}
    have = [d for d in dims if d in prof.columns]
    prof = prof.set_index("posting_id")[have]
    fate = {r["posting_id"]: r["fate"] for r in posting_rows}
    known = prof[prof.index.isin(fate)]
    out = {"available": True, "source": "governance.corpus_profile (postings.parquet)",
           "n_postings_found_in_the_profile": int(len(known)), "n_postings": len(fate),
           "by": {}}
    fates = known.index.map(fate)
    for d in have:
        table: dict[str, Counter] = defaultdict(Counter)
        for v, f in zip(known[d].astype(str), fates):
            table[v or "(empty)"][f] += 1
        out["by"][d] = [{"value": v, "n_postings": sum(c.values()),
                         "n_in_working_list": c.get(IN_LIST, 0),
                         **{f: c.get(f, 0) for f in OUTSIDE_FATES}}
                        for v, c in sorted(table.items(), key=lambda kv: -sum(kv[1].values()))]
    return out


def sample(posting_rows: Sequence[Mapping], unit_rows: Sequence[Mapping],
           cfg: OutsideConfig) -> dict:
    """A seeded sample of postings per outside fate, each with its hard-skill units and
    what became of them. For reading on the dashboard; no count depends on it."""
    units = defaultdict(list)
    for r in unit_rows:
        units[r["posting_id"]].append(r)
    rng = random.Random(cfg.seed)
    out = {}
    for f in OUTSIDE_FATES:
        ids = sorted(r["posting_id"] for r in posting_rows if r["fate"] == f)
        pick = rng.sample(ids, min(cfg.sample_per_fate, len(ids)))
        out[f] = [{"posting_id": p,
                   "units": [{"text": u["text"], "fate": u["fate"], "reasons": u["reasons"],
                              "competency_id": u["competency_id"]}
                             for u in units[p][:cfg.sample_units_per_posting]],
                   "n_units": len(units[p])} for p in pick]
    return out


# ------------------------------------------------------------------ the filter trace
def trace_filter(run_dir: Path, report: Mapping, evidence_ids: set[str], log=print) -> dict:
    """Repeats the run's extraction and sentence filter on the pool, per posting. Refuses
    unless the units it keeps are exactly the run's evidence table."""
    from competency import pipeline as P
    from competency.evidence import from_extractor
    from fivetag.e0_rules import E0Rules
    from governance import zoning as Z
    from governance import holdback as HB
    src = str(report.get("evidence_source") or "")
    m = re.search(r"lexicon (v\d+)", src)
    if not src.startswith("E0 rules") or not m or "all postings collected so far" not in src:
        raise ValueError(f"the filter trace knows only an `e0 --all` run; this run says: {src!r}")
    if "duty and requirement sentences only" not in src:
        raise ValueError("this run was made without the sentence filter: nothing to trace")
    log(f"  repeating the extraction with lexicon {m.group(1)} ...")
    sentences = P.pool_sentences(None)
    before = from_extractor(E0Rules(version=m.group(1)), sentences)
    pool = HB.read_pool(["sentence_id", "posting_id", "sent_index", "sentence_text"],
                        where="competency.outside.trace_filter")
    log(f"  repeating the sentence filter on {len(pool):,} sentences ...")
    res = Z.fit(pool["posting_id"].tolist(), pool["sent_index"].tolist(),
                pool["sentence_text"].tolist())
    keep = dict(zip(pool["sentence_id"], res["keep"]))
    kept_ids = {e.evidence_id for e in before if keep.get(e.sentence_id, True)}
    if kept_ids != evidence_ids:
        raise ValueError(
            f"the repeated extraction and filter give {len(kept_ids):,} units, the run has "
            f"{len(evidence_ids):,} ({len(kept_ids ^ evidence_ids):,} differ): the sentence "
            f"pool or a rule changed since the run; no trace is written")
    per = defaultdict(lambda: {"n_sentences": 0, "n_sentences_dropped": 0,
                               "n_hard_skill_units_before_the_filter": 0,
                               "n_hard_skill_units_dropped_by_the_filter": 0})
    for p, s in zip(pool["posting_id"], pool["sentence_id"]):
        per[p]["n_sentences"] += 1
        per[p]["n_sentences_dropped"] += 0 if keep.get(s, True) else 1
    for e in before:
        if e.tag != HARD:
            continue
        per[e.posting_id]["n_hard_skill_units_before_the_filter"] += 1
        if not keep.get(e.sentence_id, True):
            per[e.posting_id]["n_hard_skill_units_dropped_by_the_filter"] += 1
    return {"per_posting": dict(per), "reproduces_the_run": True,
            "n_units_before_the_filter": len(before), "n_units_kept": len(kept_ids)}


# ------------------------------------------------------------------ build
def _pool_postings(report: Mapping, evidence_postings: set[str]) -> tuple[list[str] | None, dict]:
    """The postings the run read, through the hold-back guard; None when the pool on disk
    is not the run's (another number of postings, or evidence from a posting not in it)."""
    try:
        from governance import holdback as HB
        pool = HB.read_pool(["posting_id"], where="competency.outside")
        ids = list(dict.fromkeys(pool["posting_id"].tolist()))
    except Exception as exc:
        return None, {"matches_the_run": False, "why": f"{type(exc).__name__}: {exc}"}
    want = int((report.get("denominators") or {}).get("n_postings") or 0)
    if len(ids) != want or not evidence_postings <= set(ids):
        return None, {"matches_the_run": False, "n_postings_on_disk": len(ids),
                      "n_postings_of_the_run": want,
                      "why": "the sentence pool changed since the run: postings without "
                             "evidence are counted, but not listed"}
    return ids, {"matches_the_run": True, "n_postings": len(ids)}


def build(run_dir: Path | str, cfg: OutsideConfig | None = None, *, trace: bool = False,
          works: bool = True, log=print) -> dict:
    import pandas as pd
    from competency import stability as ST
    from competency.grouping import version_of
    run_dir, cfg = Path(run_dir), cfg or OutsideConfig()
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    groups = json.loads((run_dir / "groups.json").read_text(encoding="utf-8"))
    comps = json.loads((run_dir / "competencies.json").read_text(encoding="utf-8"))
    evidence = ST.load_evidence(run_dir)
    log(f"{run_dir.name}: {len(evidence):,} evidence units, {len(groups):,} families, "
        f"{len(comps):,} competencies")

    tags: dict[str, Counter] = defaultdict(Counter)
    for e in evidence:
        tags[e.posting_id][e.tag] += 1
    sh = [{"evidence_id": e.evidence_id, "posting_id": e.posting_id, "text": e.text}
          for e in evidence if e.tag == HARD]
    urows = unit_fates(sh, groups, comps)
    pool_ids, pool = _pool_postings(report, set(tags))
    prows = posting_fates(urows, tags, pool_ids)
    n_run = int((report.get("denominators") or {}).get("n_postings") or len(prows))
    fate_of = {r["posting_id"]: r["fate"] for r in prows}

    units = Counter(r["fate"] for r in urows)
    postings = Counter(fate_of.values())
    if pool_ids is None:                       # postings without evidence have no row
        postings[NO_EVIDENCE] = n_run - sum(v for f, v in postings.items() if f != NO_EVIDENCE)
    family_only = Counter(r["reasons"] for r in urows if r["fate"] == FAMILY_ONLY)

    out = {
        "version": OUTSIDE_VERSION,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run": run_dir.name,
        "notice": ("ENGINEERING run on the postings collected so far: these counts describe "
                   "how the method placed the wording of the postings, they are not findings. "
                   "'Outside the list' means the method could not place a posting's wording "
                   "in a working-list competency; it does not mean the posting asks for "
                   "nothing."),
        "inputs": {f: _sha(run_dir / f) for f in
                   ("evidence.parquet", "groups.json", "competencies.json")},
        "settings": asdict(cfg),
        "working_statuses": list(WORKING_STATUSES),
        # read through `stability`: the first steady trial run was made before a run
        # reported its later switches, and its report still says "grouping-v2.4"
        "grouping_version": version_of(ST.grouping_of(report)),
        "grouping_version_in_the_report": (report.get("grouping") or {}).get("grouping_version"),
        "later_switches": ST.later_switches_of(report),
        "pool": pool,
        "units": {"n_hard_skill_units": len(urows),
                  "by_fate": {f: units.get(f, 0) for f in UNIT_FATES},
                  "in_a_family_without_a_competency_by_reason": dict(family_only.most_common()),
                  "n_units_credited_to_more_than_one_competency": sum(
                      1 for n in Counter(i for c in comps for i in
                                         c["evidence"]["evidence_ids"]).values() if n > 1)},
        "postings": {"n_postings": n_run,
                     "by_fate": {f: postings.get(f, 0) for f in POSTING_FATES},
                     "n_in_working_list": postings.get(IN_LIST, 0),
                     "n_outside_the_list": n_run - postings.get(IN_LIST, 0),
                     "rule": ("a posting takes the furthest step any of its hard-skill units "
                              "reached, in the order of `by_fate`")},
        "sentence_filter": {k: (report.get("zone_filter") or {}).get(k) for k in
                            ("zoning_version", "n_sentences", "n_kept", "n_dropped",
                             "evidence_before", "evidence_after", "evidence_dropped_share")},
        "held_back": held_back_lists(urows, comps, fate_of, cfg),
    }
    if works:
        out["rare_wording"] = works_in_rare_wording(urows, evidence, report, fate_of, cfg, log)
    out["composition"] = composition(prows)
    out["sample"] = sample(prows, urows, cfg)

    pdf = pd.DataFrame(prows)
    if trace:
        tr = trace_filter(run_dir, report, {e.evidence_id for e in evidence}, log)
        per = tr.pop("per_posting")
        for col in ("n_sentences", "n_sentences_dropped", "n_hard_skill_units_before_the_filter",
                    "n_hard_skill_units_dropped_by_the_filter"):
            pdf[col] = [int((per.get(p) or {}).get(col, 0)) for p in pdf["posting_id"]]
        none = pdf[pdf["n_hard_skill_units"] == 0]
        found = none["n_hard_skill_units_before_the_filter"] > 0
        tr["postings_without_a_hard_skill_unit"] = {
            "n": int(len(none)), TRACE_ALL_DROPPED: int(found.sum()),
            TRACE_NO_UNIT_FOUND: int((~found).sum()),
            "n_whose_every_sentence_was_dropped": int(
                (none["n_sentences_dropped"] >= none["n_sentences"]).sum())}
        kept = pdf[pdf["n_hard_skill_units"] > 0]
        tr["postings_with_a_hard_skill_unit"] = {
            "n": int(len(kept)), "n_that_lost_units_to_the_filter": int(
                (kept["n_hard_skill_units_dropped_by_the_filter"] > 0).sum())}
        out["sentence_filter"]["trace"] = tr
    else:
        out["sentence_filter"]["trace"] = None

    pd.DataFrame(urows).to_parquet(run_dir / UNITS_FILE, index=False)
    pdf.to_parquet(run_dir / POSTINGS_FILE, index=False)
    (run_dir / FILE).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(to_text(out))
    return out


def is_stale(run_dir: Path | str, side: Mapping | None = None) -> list[str]:
    """The run files that changed since the side file was written (empty = current)."""
    run_dir = Path(run_dir)
    side = side or json.loads((run_dir / FILE).read_text(encoding="utf-8"))
    return [f for f, h in (side.get("inputs") or {}).items()
            if not (run_dir / f).is_file() or _sha(run_dir / f) != h]


def to_text(out: Mapping) -> str:
    p, u = out["postings"], out["units"]
    n = p["n_postings"] or 1
    lines = [f"{out['run']} ({out['version']}): {p['n_postings']:,} postings read, "
             f"{p['n_in_working_list']:,} ({p['n_in_working_list'] / n:.1%}) with something in "
             f"the working list, {p['n_outside_the_list']:,} "
             f"({p['n_outside_the_list'] / n:.1%}) outside it",
             "  postings by the furthest step reached:"]
    lines += [f"    {f:<45} {v:>7,}  {v / n:6.1%}" for f, v in p["by_fate"].items()]
    lines.append(f"  hard-skill units ({u['n_hard_skill_units']:,}):")
    m = u["n_hard_skill_units"] or 1
    lines += [f"    {f:<45} {v:>7,}  {v / m:6.1%}" for f, v in u["by_fate"].items()]
    tr = (out.get("sentence_filter") or {}).get("trace")
    if tr:
        w = tr["postings_without_a_hard_skill_unit"]
        lines.append(f"  postings without a hard-skill unit ({w['n']:,}): the extractor found "
                     f"none in {w[TRACE_NO_UNIT_FOUND]:,}; the filter dropped every sentence "
                     f"that had one in {w[TRACE_ALL_DROPPED]:,}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    from competency.stability import RUNS_DIR
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the three side files beside a finished run")
    b.add_argument("--run", required=True)
    b.add_argument("--trace-filter", action="store_true",
                   help="repeat the extraction and the sentence filter (minutes, memory)")
    b.add_argument("--no-works", action="store_true",
                   help="skip reading the works named in rare wording")
    s = sub.add_parser("show", help="print the counts of a side file")
    s.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    run_dir = Path(RUNS_DIR) / args.run
    if args.cmd == "build":
        build(run_dir, trace=args.trace_filter, works=not args.no_works)
    else:
        print(to_text(json.loads((run_dir / FILE).read_text(encoding="utf-8"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
