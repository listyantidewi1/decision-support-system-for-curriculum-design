"""How much of the list comes back when a small part of the evidence is left out
(`stability-v1`).

Why this exists. Run v20 differed from run v19 in 0.19% of the hard-skill evidence
units and about a fifth of the working list changed (EXP-070). A difference between
two runs can only be read as the effect of a setting when it is known how much the
list moves when nothing but a little evidence changes. This module measures that:

1. take the evidence table of a finished run (`<run>/evidence.parquet`, the table
   the chain grouped, after the sentence filter);
2. leave a small random part out, by a fixed seed (`StabilityConfig`);
3. run the same chain on the rest, with the settings of the base run;
4. compare the result with the base run, stage by stage: the grouping (do the same
   phrases stay together?) and the list (do the same statements return, on the same
   levels, at the top?).

The general procedure is the four steps; the values of this study (which share, how
many seeds, which K) are parameters and STARTING VALUES. The proposal (Tabel 3.14)
names the measure "Jaccard stability: kemiripan dua daftar Top-K pada dua kali
proses" and says "stabilitas minimum ditetapkan dahulu": the minimum is the
researcher's to set, in advance. NOTHING HERE HAS A PASS MARK and nothing here sets
`StudyFacts.stability_validated`.

A leave-out of share 0 (`kind="none"`) is the self-check of the harness: it must
give the base run back exactly, otherwise no perturbed run is read.

    python -m competency.stability run --base e0_pool_all_v20 --kind none
    python -m competency.stability series --base e0_pool_all_v20 --kind units \
        --share 0.002 --seeds 1 2 3 4 5
    python -m competency.stability summarise --base e0_pool_all_v20

Output goes to the gitignored `DATA/competency/stability/<base>/`. Every run is an
ENGINEERING run: the extractor behind the evidence has not been measured.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from . import WORKING_STATUSES
from .evidence import Evidence

STABILITY_VERSION = "stability-v1"
REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "DATA" / "competency" / "runs"
OUT_DIR = REPO_ROOT / "DATA" / "competency" / "stability"
GS_DIR = REPO_ROOT / "DATA" / "gold_standard"
TOP_KS = (10, 25, 50, 100)
KINDS = ("none", "units", "postings", "tail_units", "core_phrases")
COMPETENCY_TAG = "SH"          # competencies are built from hard-skill phrases only
CORE_MIN_POSTINGS = 3          # the grouping's own setting in a run on all postings: a
#                                phrase seen in this many postings is clustered (the core),
#                                a rarer one is attached afterwards (the tail)
NOTICE = ("ENGINEERING: a stability check of the chain on an evidence table whose extractor "
          "has not been measured against the gold standard. No pass mark is set here; the "
          "minimum stability is the researcher's to register in advance.")


@dataclass(frozen=True)
class StabilityConfig:
    """What is left out. Every field is a parameter; the defaults are starting values.

    kind      "units": a random share of the hard-skill evidence units is left out,
              everything else stays (the smallest change of the evidence);
              "postings": every unit and every sentence of a random share of the
              postings is left out (a slightly smaller corpus);
              "none": nothing is left out (the self-check).
              Two kinds that say WHERE the list is sensitive, by touching one stage of
              the grouping only:
              "tail_units": as "units" (the same number of units), but drawn only from
              phrases seen in fewer than `CORE_MIN_POSTINGS` postings, so the phrases
              that are clustered stay exactly the same;
              "core_phrases": a random share of the phrases that ARE clustered is
              left out whole (every unit of the phrase), so the clustering gets a few
              points fewer.
    share     the part left out: of the hard-skill units ("units", "tail_units"), of
              the postings, or of the clustered phrases ("core_phrases").
    seed      the draw. The same kind, share and seed always leave the same part out.
    """
    kind: str = "units"
    share: float = 0.002
    seed: int = 1

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {self.kind!r}")
        if self.kind == "none":
            if self.share != 0.0:
                raise ValueError("kind 'none' leaves nothing out: share must be 0")
        elif not (0.0 < self.share < 0.5):
            raise ValueError("share must be above 0 and below 0.5")

    @property
    def name(self) -> str:
        if self.kind == "none":
            return "none"
        return f"{self.kind}_{self.share:g}_seed{self.seed}"


# ---------------------------------------------------------------- leaving out

def _rng(cfg: StabilityConfig) -> random.Random:
    # a text seed is hashed by the standard library the same way on every machine
    return random.Random(f"{STABILITY_VERSION}|{cfg.kind}|{cfg.share:g}|{cfg.seed}")


def leave_out(evidence: Sequence[Evidence], cfg: StabilityConfig
              ) -> tuple[list[Evidence], dict]:
    """The evidence that stays, in its old order, and what was left out.

    The draw is made over the SORTED ids, so it does not depend on the order of the
    table. `info["removed_ids"]` / `info["removed_postings"]` name what went."""
    info: dict = {"kind": cfg.kind, "share": cfg.share, "seed": cfg.seed,
                  "n_evidence": len(evidence), "removed_ids": [], "removed_postings": []}
    if cfg.kind == "none":
        return list(evidence), info
    if cfg.kind == "units":
        pool = sorted(e.evidence_id for e in evidence if e.tag == COMPETENCY_TAG)
        k = round(cfg.share * len(pool))
        gone = set(_rng(cfg).sample(pool, k))
        kept = [e for e in evidence if e.evidence_id not in gone]
        info.update(n_pool=len(pool), n_removed_units=len(gone), removed_ids=sorted(gone))
        return kept, info
    if cfg.kind in ("tail_units", "core_phrases"):
        seen: dict[str, set] = defaultdict(set)
        for e in evidence:
            if e.tag == COMPETENCY_TAG:
                seen[e.key].add(e.posting_id)
        core = {k for k, v in seen.items() if len(v) >= CORE_MIN_POSTINGS}
        n_units = sum(1 for e in evidence if e.tag == COMPETENCY_TAG)
        if cfg.kind == "tail_units":
            pool = sorted(e.evidence_id for e in evidence
                          if e.tag == COMPETENCY_TAG and e.key not in core)
            gone = set(_rng(cfg).sample(pool, round(cfg.share * n_units)))
            info.update(n_pool=len(pool))
        else:
            keys = sorted(core)
            gone_k = set(_rng(cfg).sample(keys, round(cfg.share * len(keys))))
            gone = {e.evidence_id for e in evidence
                    if e.tag == COMPETENCY_TAG and e.key in gone_k}
            info.update(n_pool=len(keys), n_removed_phrases=len(gone_k))
        kept = [e for e in evidence if e.evidence_id not in gone]
        info.update(n_core_phrases=len(core), n_removed_units=len(gone),
                    removed_ids=sorted(gone))
        return kept, info
    pool = sorted({e.posting_id for e in evidence})
    k = round(cfg.share * len(pool))
    gone_p = set(_rng(cfg).sample(pool, k))
    kept = [e for e in evidence if e.posting_id not in gone_p]
    info.update(n_pool=len(pool), n_removed_postings=len(gone_p),
                n_removed_units=sum(1 for e in evidence
                                    if e.posting_id in gone_p and e.tag == COMPETENCY_TAG),
                removed_ids=sorted(e.evidence_id for e in evidence if e.posting_id in gone_p),
                removed_postings=sorted(gone_p))
    return kept, info


# ---------------------------------------------------------------- measures

def partition(groups: Iterable[Mapping]) -> dict[str, str]:
    """evidence id -> the group that holds it (`groups.json`)."""
    out: dict[str, str] = {}
    for g in groups:
        for eid in g["evidence_ids"]:
            out[eid] = g["group_id"]
    return out


def _adjusted_rand(a: Sequence[str], b: Sequence[str]) -> float | None:
    """The adjusted Rand index of two groupings of the same units: 1 when they are the
    same grouping, about 0 when they agree no more than chance. Computed from the
    counts, so it needs no other library."""
    n = len(a)
    if n < 2:
        return None
    pair = Counter(zip(a, b))
    ca, cb = Counter(a), Counter(b)

    def c2(x: int) -> int:
        return x * (x - 1) // 2
    s_pair = sum(c2(v) for v in pair.values())
    s_a, s_b = sum(c2(v) for v in ca.values()), sum(c2(v) for v in cb.values())
    total = c2(n)
    expected = s_a * s_b / total
    maximum = (s_a + s_b) / 2
    if maximum == expected:
        return 1.0
    return (s_pair - expected) / (maximum - expected)


def grouping_agreement(base: Mapping[str, str], other: Mapping[str, str],
                       units: Iterable[str]) -> dict:
    """Do the same phrases stay together? `units`: the evidence units present in BOTH
    runs (the base's hard-skill units minus what was left out).

    same_state         share of units that are grouped in both runs or in neither;
    adjusted_rand      over the units grouped in both runs;
    stays_with_most    over the units grouped in both runs: the share that is still
                       together with the largest part of its old group (for each old
                       group, the new group that holds most of it)."""
    units = sorted(set(units))
    both = [u for u in units if u in base and u in other]
    n_base_only = sum(1 for u in units if u in base and u not in other)
    n_other_only = sum(1 for u in units if u not in base and u in other)
    n_neither = len(units) - len(both) - n_base_only - n_other_only
    by_old: dict[str, Counter] = defaultdict(Counter)
    for u in both:
        by_old[base[u]][other[u]] += 1
    stays = sum(c.most_common(1)[0][1] for c in by_old.values())
    return {
        "n_units": len(units), "n_grouped_in_both": len(both),
        "n_grouped_in_base_only": n_base_only, "n_grouped_in_other_only": n_other_only,
        "n_grouped_in_neither": n_neither,
        "same_state": round((len(both) + n_neither) / len(units), 6) if units else None,
        "adjusted_rand": (lambda v: None if v is None else round(v, 6))(
            _adjusted_rand([base[u] for u in both], [other[u] for u in both])),
        "stays_with_most": round(stays / len(both), 6) if both else None,
        "n_groups": [len(set(base[u] for u in units if u in base)),
                     len(set(other[u] for u in units if u in other))],
    }


def statement_key(c: Mapping) -> tuple[str, str]:
    """One line of the list as a reader sees it: the statement and its cognitive level."""
    return (" ".join(str(c["statement"]["text"]).split()).casefold(), _level(c))


def _level(c: Mapping) -> str:
    cog = c.get("cognitive") or {}
    return str(cog.get("code") or cog.get("level") or "")


def working_list(competencies: Iterable[Mapping]) -> dict[tuple[str, str], int]:
    """statement + level -> its demand (postings), for the working list. Two
    competencies with the same statement on one level count as one line; their
    postings are added, as the summed demand of the list adds them."""
    out: dict[tuple[str, str], int] = defaultdict(int)
    for c in competencies:
        if c["contract"]["status"] in WORKING_STATUSES:
            out[statement_key(c)] += int(c["n_postings"])
    return dict(out)


def _top(lines: Mapping[tuple[str, str], int], k: int) -> list[tuple[str, str]]:
    return [key for key, _n in sorted(lines.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def list_agreement(base: Mapping[tuple[str, str], int], other: Mapping[tuple[str, str], int],
                   top_ks: Sequence[int] = TOP_KS, show: int = 10) -> dict:
    """Does the same list return? Both lists are statement + level -> demand.

    kept            share of the base's lines that are on the other list;
    demand_kept     share of the base's summed demand that those lines carry;
    jaccard         lines on both lists / lines on either list;
    top_k           for each K, the lines among the K most demanded of both lists:
                    their number and their Jaccard (Tabel 3.14 of the proposal);
    spearman        rank correlation of the demand of the lines on both lists."""
    from .robustness import spearman
    shared = sorted(set(base) & set(other))
    union = set(base) | set(other)
    total = sum(base.values())
    out = {
        "n_lines": [len(base), len(other)], "n_shared": len(shared),
        "kept": round(len(shared) / len(base), 6) if base else None,
        "demand_kept": round(sum(base[k] for k in shared) / total, 6) if total else None,
        "jaccard": round(len(shared) / len(union), 6) if union else None,
        "top_k": {},
        "spearman_demand_shared": spearman([base[k] for k in shared],
                                           [other[k] for k in shared]),
    }
    for k in top_ks:
        a, b = set(_top(base, k)), set(_top(other, k))
        out["top_k"][str(k)] = {"shared": len(a & b),
                                "jaccard": round(len(a & b) / len(a | b), 6) if a | b else None}
    gone = sorted(((base[k], k) for k in set(base) - set(other)), reverse=True)[:show]
    new = sorted(((other[k], k) for k in set(other) - set(base)), reverse=True)[:show]
    out["largest_lines_gone"] = [{"statement": k[0], "level": k[1], "postings": n}
                                 for n, k in gone]
    out["largest_lines_new"] = [{"statement": k[0], "level": k[1], "postings": n}
                                for n, k in new]
    return out


def lines_of_list(rows: Iterable[Mapping]) -> dict[tuple[str, str], int]:
    """The working list out of a stored `list.json` (the flat rows `run_one` keeps)."""
    out: dict[tuple[str, str], int] = defaultdict(int)
    for r in rows:
        if r["status"] in WORKING_STATUSES:
            out[(" ".join(str(r["statement"]).split()).casefold(), str(r["level"] or ""))] += \
                int(r["n_postings"])
    return dict(out)


def core_lines(base: Mapping[tuple[str, str], int],
               others: Sequence[Mapping[tuple[str, str], int]]) -> dict | None:
    """The part of the base list that comes back in EVERY one of several leave-out
    runs, and the part that comes back in none: what a reader can lean on, and what
    is an accident of one grouping."""
    if not others:
        return None
    every = set(base)
    some: set = set()
    for o in others:
        every &= set(o)
        some |= set(base) & set(o)
    total = sum(base.values())
    return {"n_runs": len(others), "n_lines": len(base),
            "n_in_every_run": len(every),
            "share_in_every_run": round(len(every) / len(base), 6) if base else None,
            "demand_in_every_run": round(sum(base[k] for k in every) / total, 6)
            if total else None,
            "n_in_no_run": len(set(base) - some),
            "demand_in_no_run": round(sum(base[k] for k in set(base) - some) / total, 6)
            if total else None}


def identical(base: Sequence[Mapping], other: Sequence[Mapping]) -> dict:
    """The self-check: the same competencies, one by one (id, statement, level,
    postings, status)."""
    def row(c):
        return (c["competency_id"], c["statement"]["text"], _level(c), c["n_postings"],
                c["contract"]["status"])
    a, b = {row(c) for c in base}, {row(c) for c in other}
    return {"n": [len(base), len(other)], "n_same": len(a & b),
            "identical": len(base) == len(other) and a == b}


def measure(base_comps: Sequence[Mapping], base_groups: Sequence[Mapping],
            other_comps: Sequence[Mapping], other_groups: Sequence[Mapping],
            base_units: Iterable[str], removed_ids: Iterable[str],
            top_ks: Sequence[int] = TOP_KS) -> dict:
    """Everything that is read of one perturbed run against its base."""
    from . import robustness
    removed = set(removed_ids)
    units = [u for u in base_units if u not in removed]
    return {
        "grouping": grouping_agreement(partition(base_groups), partition(other_groups), units),
        "list": list_agreement(working_list(base_comps), working_list(other_comps), top_ks),
        "robustness": robustness.compare(base_comps, other_comps),
        "self_check": identical(base_comps, other_comps),
    }


# ---------------------------------------------------------------- running

def load_evidence(run_dir: Path) -> list[Evidence]:
    """The evidence table of a finished run, in its stored order."""
    import pandas as pd
    df = pd.read_parquet(Path(run_dir) / "evidence.parquet")
    cols = list(Evidence.__dataclass_fields__)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{run_dir}: evidence.parquet lacks {missing}")
    return [Evidence(str(r.evidence_id), str(r.sentence_id), str(r.posting_id), str(r.tag),
                     int(r.start), int(r.end), str(r.text), str(r.key), float(r.score),
                     str(r.source), str(r.sentence_text))
            for r in df[cols].itertuples(index=False)]


def first_stage_of(report: Mapping) -> bool:
    """Whether a run's grouping used the steady first stage (`GroupingConfig.
    steady_first_stage`); a run from before the switch existed did not."""
    clusterer = ((report.get("grouping") or {}).get("clusterer") or {})
    return bool((clusterer.get("first_stage") or {}).get("steady", False))


def later_switches_of(report: Mapping) -> dict[str, bool]:
    """The grouping switches added after grouping-v2.4 that a run used (`grouping.
    LATER_SWITCHES`); a run from before a switch existed did not use it."""
    from .grouping import LATER_SWITCHES
    said = (report.get("grouping") or {}).get("later_switches") or {}
    out = {s: bool(said.get(s, False)) for s in LATER_SWITCHES}
    out["steady_first_stage"] = out["steady_first_stage"] or first_stage_of(report)
    return out


def grouping_of(report: Mapping, steady: bool | None = None, **switches: bool):
    """The grouping settings of a run on all postings (`competency.pipeline e0 --all`),
    with the switches the base run used unless `steady` or `switches` say otherwise."""
    from .grouping import GroupingConfig
    on = later_switches_of(report)
    if steady is not None:
        on["steady_first_stage"] = bool(steady)
    for name, value in switches.items():
        if name not in on:
            raise ValueError(f"not a grouping switch: {name}")
        if value is not None:
            on[name] = bool(value)
    return GroupingConfig(core_min_postings=CORE_MIN_POSTINGS,
                          attach_threshold=GroupingConfig.attach_threshold,
                          merge_threshold=0.90, **on)


def _load(run_dir: Path, name: str):
    return json.loads((Path(run_dir) / name).read_text(encoding="utf-8"))


def _guard(out: Path) -> Path:
    out = Path(out).resolve()
    if "gold_standard" in out.parts:
        raise SystemExit("refusing to write stability output under DATA/gold_standard/")
    return out


def free_memory_mb() -> tuple[float, float] | None:
    """(free physical, free commit) in MB on Windows; None where it cannot be read."""
    if sys.platform != "win32":
        return None
    import ctypes

    class _Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    st = _Status()
    st.dwLength = ctypes.sizeof(_Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return None
    return st.ullAvailPhys / 2**20, st.ullAvailPageFile / 2**20


def _pool_of(base: str, base_report: Mapping, removed_postings: Sequence[str] = ()):
    """The sentence pool the base run read (refused when it has changed since), without
    the postings left out, and the employer or template group of every posting."""
    import pandas as pd
    from . import pipeline as P
    holdback: dict = {}
    sentences = P.pool_sentences(None, 7, False, holdback_report=holdback)
    den = base_report["denominators"]
    if len(sentences) != den["n_sentences"]:
        raise SystemExit(f"the sentence pool has changed since run {base} "
                         f"({len(sentences)} sentences now, {den['n_sentences']} then): "
                         "a stability check needs the pool the base run read")
    if removed_postings:
        gone_p = set(removed_postings)
        sentences = {sid: s for sid, s in sentences.items() if s["posting_id"] not in gone_p}
    posting_group = None
    lg_path = GS_DIR / "leakage_groups.parquet"
    if lg_path.is_file():
        lg = pd.read_parquet(lg_path, columns=["posting_id", "group_id"])
        lg = lg[lg["posting_id"].isin({s["posting_id"] for s in sentences.values()})]
        posting_group = dict(zip(lg["posting_id"].astype(str), lg["group_id"].astype(str)))
    return sentences, posting_group, holdback


def rerun(base: str, tag: str, *, steady: bool, runs_dir: Path = RUNS_DIR, log=print,
          **switches: bool) -> dict:
    """The chain once more on the base run's own evidence table, nothing left out, with
    the first stage of the grouping switched: a whole run folder `<runs>/<tag>` that can
    itself be the base of a stability check. This is how two versions of the grouping are
    compared on exactly the same evidence."""
    from . import pipeline as P
    from .contract import ContractConfig
    from .temporal import posting_months
    base_dir, out = Path(runs_dir) / base, _guard(Path(runs_dir) / tag)
    if out.exists():
        raise SystemExit(f"{out} exists: choose another tag")
    base_report = _load(base_dir, "report.json")
    sentences, posting_group, holdback = _pool_of(base, base_report)
    return P.run(load_evidence(base_dir), sentences, out,
                 evidence_source=f"{base_report['evidence_source']} | the evidence table of "
                                 f"run {base}, first stage of the grouping "
                                 f"{'steady' if steady else 'as before'}"
                                 + "".join(f", {k}" for k, v in sorted(switches.items()) if v),
                 contract_cfg=ContractConfig(min_postings=ContractConfig.min_postings),
                 grouping_cfg=grouping_of(base_report, steady, **switches),
                 mapping=True, posting_group=posting_group,
                 prefilter=base_report.get("zone_filter"), holdback=holdback or None,
                 posting_month=posting_months(), pipeline_name="P1", log=log)


def run_one(base: str, cfg: StabilityConfig, *, runs_dir: Path = RUNS_DIR,
            out_dir: Path = OUT_DIR, keep_run: bool = False, log=print) -> dict:
    """One leave-out run of the chain and its measures against the base run.

    The chain is called with the settings `competency.pipeline e0 --all` uses, on the
    base run's own evidence table, so nothing is extracted or filtered again. The run
    folder is removed after measuring (it is 70 MB); the list, the grouping of every
    unit and the report stay."""
    import pandas as pd
    from . import pipeline as P
    from .contract import ContractConfig
    from .temporal import posting_months

    base_dir = Path(runs_dir) / base
    target = _guard(Path(out_dir) / base / cfg.name)
    if (target / "measures.json").is_file():
        log(f"{cfg.name}: already measured, nothing to do")
        return _load(target, "measures.json")
    base_report = _load(base_dir, "report.json")
    evidence = load_evidence(base_dir)
    kept, info = leave_out(evidence, cfg)
    log(f"{cfg.name}: {len(evidence)} evidence units in the base run, "
        f"{len(evidence) - len(kept)} left out")

    sentences, posting_group, holdback = _pool_of(base, base_report, info["removed_postings"])

    run_dir = target / "run"
    if run_dir.exists():
        shutil.rmtree(run_dir)                     # a half-written earlier attempt
    t0 = time.perf_counter()
    P.run(kept, sentences, run_dir,
          evidence_source=f"{base_report['evidence_source']} | {STABILITY_VERSION} "
                          f"leave-out {cfg.name} of run {base}",
          contract_cfg=ContractConfig(min_postings=ContractConfig.min_postings),
          grouping_cfg=grouping_of(base_report),
          mapping=True, posting_group=posting_group, prefilter=base_report.get("zone_filter"),
          holdback=holdback or None, posting_month=posting_months(), pipeline_name="P1",
          log=log)
    seconds = time.perf_counter() - t0

    comps, groups = _load(run_dir, "competencies.json"), _load(run_dir, "groups.json")
    base_comps, base_groups = _load(base_dir, "competencies.json"), _load(base_dir, "groups.json")
    base_units = [e.evidence_id for e in evidence if e.tag == COMPETENCY_TAG]
    out = {"notice": NOTICE, "version": STABILITY_VERSION, "base_run": base,
           "config": asdict(cfg), "name": cfg.name,
           "left_out": {k: v for k, v in info.items()
                        if k not in ("removed_ids", "removed_postings")},
           "n_competencies": [len(base_comps), len(comps)],
           "seconds": round(seconds, 1),
           **measure(base_comps, base_groups, comps, groups, base_units, info["removed_ids"])}
    target.mkdir(parents=True, exist_ok=True)
    (target / "list.json").write_text(json.dumps(
        [{"competency_id": c["competency_id"], "statement": c["statement"]["text"],
          "level": _level(c), "n_postings": c["n_postings"],
          "status": c["contract"]["status"]} for c in comps],
        ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame(sorted(partition(groups).items()), columns=["evidence_id", "group_id"]
                 ).to_parquet(target / "partition.parquet", index=False)
    (target / "left_out.json").write_text(json.dumps(
        {"removed_ids": info["removed_ids"], "removed_postings": info["removed_postings"]}),
        encoding="utf-8")
    shutil.copyfile(run_dir / "report.json", target / "report.json")
    if not keep_run:
        shutil.rmtree(run_dir)
    (target / "measures.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    log(to_text(out))
    return out


def to_text(m: Mapping) -> str:
    g, li = m["grouping"], m["list"]
    top = ", ".join(f"top {k}: {v['shared']} shared (Jaccard {v['jaccard']})"
                    for k, v in li["top_k"].items())
    lines = [f"{m['name']} against {m['base_run']} ({m['version']})",
             f"  grouping: {g['stays_with_most']} of the units grouped in both runs stay with "
             f"most of their old group; adjusted Rand {g['adjusted_rand']}; "
             f"same grouped/ungrouped state {g['same_state']}",
             f"  list: {li['n_shared']} of {li['n_lines'][0]} lines return (kept {li['kept']}, "
             f"demand kept {li['demand_kept']}, Jaccard {li['jaccard']}); {top}"]
    if m["config"]["kind"] == "none":
        lines.append(f"  self-check: identical = {m['self_check']['identical']} "
                     f"({m['self_check']['n_same']} of {m['self_check']['n'][0]})")
    return "\n".join(lines)


# ---------------------------------------------------------------- summary

def _spread(values: Sequence[float | None]) -> dict | None:
    v = [x for x in values if x is not None]
    if not v:
        return None
    return {"mean": round(sum(v) / len(v), 4), "min": round(min(v), 4), "max": round(max(v), 4)}


def summarise(measures: Sequence[Mapping],
              base_lines: Mapping[tuple[str, str], int] | None = None,
              lines_by_name: Mapping[str, Mapping[tuple[str, str], int]] | None = None) -> dict:
    """The runs of one base, by kind and share: the mean and the range over the seeds.
    A range over a handful of seeds is a description, not an interval. With the lists
    themselves (`base_lines`, `lines_by_name`) each row also says how much of the base
    list returns in every run of the row (`core_lines`)."""
    by: dict[tuple[str, float], list[Mapping]] = defaultdict(list)
    self_check = None
    for m in measures:
        if m["config"]["kind"] == "none":
            self_check = m["self_check"]
            continue
        by[(m["config"]["kind"], m["config"]["share"])].append(m)
    rows = []
    for (kind, share), ms in sorted(by.items()):
        ms = sorted(ms, key=lambda m: m["config"]["seed"])
        row = {"kind": kind, "share": share, "seeds": [m["config"]["seed"] for m in ms],
               "n_units_left_out": [m["left_out"].get("n_removed_units") for m in ms],
               "grouping_stays_with_most": _spread([m["grouping"]["stays_with_most"] for m in ms]),
               "grouping_adjusted_rand": _spread([m["grouping"]["adjusted_rand"] for m in ms]),
               "grouping_same_state": _spread([m["grouping"]["same_state"] for m in ms]),
               "list_kept": _spread([m["list"]["kept"] for m in ms]),
               "list_demand_kept": _spread([m["list"]["demand_kept"] for m in ms]),
               "list_jaccard": _spread([m["list"]["jaccard"] for m in ms]),
               "spearman_demand_shared": _spread([m["list"]["spearman_demand_shared"]
                                                  for m in ms]),
               "top_k_jaccard": {k: _spread([m["list"]["top_k"][k]["jaccard"] for m in ms])
                                 for k in ms[0]["list"]["top_k"]},
               "top_k_shared": {k: [m["list"]["top_k"][k]["shared"] for m in ms]
                                for k in ms[0]["list"]["top_k"]}}
        if base_lines is not None and lines_by_name is not None:
            row["core"] = core_lines(base_lines, [lines_by_name[m["name"]] for m in ms
                                                  if m["name"] in lines_by_name])
        rows.append(row)
    return {"notice": NOTICE, "version": STABILITY_VERSION,
            "base_run": measures[0]["base_run"] if measures else None,
            "self_check": self_check, "rows": rows}


def summary_text(s: Mapping) -> str:
    lines = [f"stability of run {s['base_run']} ({s['version']})",
             "self-check (nothing left out gives the base run back): "
             + ("NOT RUN" if s["self_check"] is None else str(s["self_check"]["identical"]))]
    for r in s["rows"]:
        def f(key):
            v = r[key]
            return "-" if v is None else f"{v['mean']} ({v['min']} to {v['max']})"
        lines.append(f"\n{r['kind']} {r['share']:g}, seeds {r['seeds']}, hard-skill units left "
                     f"out {r['n_units_left_out']}")
        lines.append(f"  units that stay with most of their old group  {f('grouping_stays_with_most')}")
        lines.append(f"  adjusted Rand of the grouping                 {f('grouping_adjusted_rand')}")
        lines.append(f"  lines of the working list that return         {f('list_kept')}")
        lines.append(f"  demand those lines carry                      {f('list_demand_kept')}")
        lines.append(f"  Jaccard of the two working lists              {f('list_jaccard')}")
        for k, v in r["top_k_jaccard"].items():
            lines.append(f"  top {k:>3}: Jaccard {v['mean']} ({v['min']} to {v['max']}), "
                         f"shared {r['top_k_shared'][k]}")
        core = r.get("core")
        if core:
            lines.append(f"  in every one of the {core['n_runs']} runs: {core['n_in_every_run']} "
                         f"of {core['n_lines']} lines ({core['share_in_every_run']}), carrying "
                         f"{core['demand_in_every_run']} of the demand; in none: "
                         f"{core['n_in_no_run']} lines ({core['demand_in_no_run']} of the demand)")
    return "\n".join(lines)


def collect(base: str, out_dir: Path = OUT_DIR) -> list[dict]:
    root = Path(out_dir) / base
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(root.glob("*/measures.json"))]


# ---------------------------------------------------------------- command line

def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    one = sub.add_parser("run", help="one leave-out run and its measures")
    ser = sub.add_parser("series", help="several seeds, one process each, one at a time")
    for p in (one, ser):
        p.add_argument("--base", required=True, help="tag of the finished run to perturb")
        p.add_argument("--kind", choices=KINDS, default=StabilityConfig.kind)
        p.add_argument("--share", type=float, default=None,
                       help=f"part left out (default {StabilityConfig.share}; 0 for 'none')")
        p.add_argument("--keep-run", action="store_true",
                       help="keep the whole run folder (70 MB) instead of removing it")
    one.add_argument("--seed", type=int, default=StabilityConfig.seed)
    ser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ser.add_argument("--min-free-mb", type=float, default=5000,
                     help="free physical memory needed before a run is started")
    ser.add_argument("--min-commit-mb", type=float, default=4500,
                     help="free commit needed before a run is started")
    su = sub.add_parser("summarise", help="the runs of one base, by kind and share")
    su.add_argument("--base", required=True)
    rr = sub.add_parser("rerun", help="the chain on a run's own evidence with the first "
                                      "stage of the grouping switched (a new run folder)")
    rr.add_argument("--base", required=True)
    rr.add_argument("--tag", required=True, help="name of the new run folder")
    rr.add_argument("--first-stage", choices=["steady", "as-before"], required=True)
    rr.add_argument("--attach-rare-by-work", action="store_true",
                    help="also switch on GroupingConfig.attach_rare_by_work (EXP-075)")
    rr.add_argument("--verbs-of-one-process", action="store_true",
                    help="also switch on GroupingConfig.verbs_of_one_process_are_one_word")
    rr.add_argument("--rare-joins-its-line", action="store_true",
                    help="also switch on GroupingConfig.rare_phrase_joins_its_line (EXP-077)")
    args = ap.parse_args(argv)

    if args.cmd == "rerun":
        report = rerun(args.base, args.tag, steady=args.first_stage == "steady",
                       attach_rare_by_work=args.attach_rare_by_work or None,
                       verbs_of_one_process_are_one_word=args.verbs_of_one_process or None,
                       rare_phrase_joins_its_line=args.rare_joins_its_line or None)
        print(f"-> {report['out_dir']}")
        return 0

    if args.cmd == "summarise":
        ms = collect(args.base)
        if not ms:
            raise SystemExit(f"no measured run under {OUT_DIR / args.base}")
        base_lines = working_list(_load(RUNS_DIR / args.base, "competencies.json"))
        lists = {m["name"]: lines_of_list(_load(OUT_DIR / args.base / m["name"], "list.json"))
                 for m in ms if (OUT_DIR / args.base / m["name"] / "list.json").is_file()}
        s = summarise(ms, base_lines, lists)
        out = _guard(OUT_DIR / args.base / "summary.json")
        out.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
        print(summary_text(s))
        print(f"\n-> {out}")
        return 0

    share = (0.0 if args.kind == "none" else StabilityConfig.share) if args.share is None \
        else args.share
    if args.cmd == "run":
        run_one(args.base, StabilityConfig(args.kind, share, args.seed), keep_run=args.keep_run)
        return 0
    for seed in ([1] if args.kind == "none" else args.seeds):
        cfg = StabilityConfig(args.kind, share, seed)
        if (OUT_DIR / args.base / cfg.name / "measures.json").is_file():
            print(f"{cfg.name}: already measured")
            continue
        mem = free_memory_mb()
        if mem is not None and (mem[0] < args.min_free_mb or mem[1] < args.min_commit_mb):
            print(f"STOPPED before {cfg.name}: {mem[0]:.0f} MB free physical, "
                  f"{mem[1]:.0f} MB free commit (needed {args.min_free_mb:.0f} / "
                  f"{args.min_commit_mb:.0f})")
            return 2
        cmd = [sys.executable, "-m", "competency.stability", "run", "--base", args.base,
               "--kind", args.kind, "--share", repr(share), "--seed", str(seed)]
        if args.keep_run:
            cmd.append("--keep-run")
        print(f"\n=== {cfg.name} ({time.strftime('%H:%M:%S')}) ===", flush=True)
        code = subprocess.call(cmd, cwd=str(REPO_ROOT))
        if code != 0:
            print(f"STOPPED: {cfg.name} ended with code {code}")
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
