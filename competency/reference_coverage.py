"""Coverage against the Spektrum Keahlian and the national Capaian Pembelajaran (CP).

The second official reference beside SKKNI (proposal §1.4, §3.3.5; audit `coverage-v2`,
reference `spektrum-cp-v1`, this step `reference-coverage-v1`). Two directions, as the
proposal asks:

  per competency   one of the four statuses, PROPOSED, against the CP elements in scope;
                   the three nearest elements with the part of each that matched and its
                   page; the konsentrasi (or, for a Fase E element, the programme) of the
                   element whose CAPABILITY part is nearest, at or above the partial
                   threshold, else "tidak ditempatkan".
  per CP element   which competencies reach it through a part that states a capability
                   (clearly / partly), and the postings behind them, pooled and per country
                   group; apart from them, those that reach it only through its title or a
                   verbless part. An element nothing reaches is listed as "tidak terlihat
                   pada lowongan". It is NEVER called obsolete: postings under-report what
                   every job assumes, and a label on a national learning outcome is not this
                   step's to give.

    python -m competency.reference_coverage --run DATA/competency/runs/<tag> [--allow-unverified]

writes the side file `<run>/coverage_spektrum_cp.json`. A finished run's own files are read,
never changed (the pattern of `competency.strata` and `competency.future`);
`competency.profile.build` carries the side file into the profile and the public dashboard
shows it, read-only.

reference-coverage-v2 (2026-12-03, after an independent review of the first rehearsal):
  * the element's title is no longer a part compared by default (a two-word title is a
    topic label; it had carried 53 of the 66 "tercakup jelas" on run e0_pool_all_v17);
  * `capability-part-v1`: "tercakup jelas" and a placement rest only on a part of the
    outcome that states a capability (a verb with its object);
  * `segments-v2`: an outcome is also cut before each further clause a verb opens;
  * `update_input_from = kandidat_tinjauan`: an uncovered competency below "kandidat
    tinjauan" is "belum tercakup"; "masukan pembaruan" of a national CP is the expert's call;
  * the side file records the run files it was computed from (`computed_from`), and
    `staleness` says when they have changed since: `profile.build` then refuses it.

Every result is a proposal: `validated_by_expert` is false everywhere and only an expert's
recorded verdict can change that (not built here). While the reference has rows nobody has
compared with the PDF, the step runs only when asked by name (`--allow-unverified`), the
file says "rujukan belum diperiksa peneliti", and a profile for release refuses it.

Nothing here decides or orders: no status of the contract and no order reads this file, and
KKNI plays no part. Free and local: one sentence-embedding model from the local cache, no
paid model, no network.
"""
from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from . import WORKING_STATUSES
from . import coverage as CV
from . import reference as RF
from .grouping import MULTILINGUAL_EMBEDDER

VERSION = "reference-coverage-v2"
REFERENCE_NAME = RF.REFERENCE_NAME
FILE_NAME = "coverage_spektrum_cp.json"
REPO_ROOT = Path(__file__).resolve().parents[1]
GS_DIR = REPO_ROOT / "DATA" / "gold_standard"
PROPOSAL_LABEL = "usulan, belum divalidasi ahli"
NOT_SEEN = "tidak terlihat pada lowongan"
ONLY_EXPLORATORY = "hanya terlihat pada kompetensi eksploratif"
SEEN = "terlihat pada lowongan"
NOTICE = ("ENGINEERING OUTPUT: every status here is a PROPOSAL of the system (usulan, belum "
          "divalidasi ahli); the evidence comes from an extractor whose accuracy has not been "
          "measured and from the postings collected so far; the thresholds are starting "
          "values. Not a finding.")
NOTICE_UNVERIFIED = (" The reference was keyed from the PDF text and NOT yet checked by the "
                     "researcher (rujukan belum diperiksa peneliti): do not cite.")
DELTA_LABEL = "terhadap CP nasional"


@dataclass(frozen=True)
class ReferenceCoverageConfig:
    """Every value is a STARTING VALUE: no expert score has calibrated any of it."""
    # proposal §1.4: "khususnya Rekayasa Perangkat Lunak dan Pengembangan Gim"
    konsentrasi_scope: tuple[str, ...] = ("4.1.1", "4.1.2")
    # the Fase E subject of the programme of those konsentrasi ("Dasar-dasar ...")
    include_programme_basics: bool = True
    # the accepted Indonesian statement where a competency has one, else the v1 text
    text_source: str = CV.TEXT_FORMULATED_FIRST
    # the best part of an element (a sentence, semicolon part or clause), not its whole text
    match_on: str = CV.MATCH_SENTENCE
    # how an outcome is cut into parts (reference.segments)
    segment_rule: str = RF.SEGMENTS_V2
    # the element's title as one more part compared (an ablation; off by default since
    # reference-coverage-v2: a title names a topic and states no capability)
    use_element_title: bool = False
    # the description of the element in the subject's table also takes part (off: the
    # Capaian Pembelajaran itself)
    use_element_description: bool = False
    # capability-part-v1: "tercakup jelas" and a placement only on a part of the outcome
    # that states a capability; a title or verbless part gives at most "tercakup sebagian"
    capability_rule: bool = True
    # which uncovered competencies may be proposed as "masukan pembaruan" of the national
    # CP: only those the contract calls strong enough ("kandidat tinjauan" or higher)
    update_input_from: str = CV.UPDATE_FROM_CANDIDATE
    # the other direction: per CP element, who reaches it
    reference_view: bool = True
    # a delta (menambah, memperdalam, ...) against the national CP. The researcher's and the
    # promotors' decision: the proposal ties the delta to "dokumen kurikulum yang dianalisis"
    delta_against_reference: bool = False
    covered_at: float = 0.65
    partial_at: float = 0.45
    top_matches: int = 3
    embedder_model: str = MULTILINGUAL_EMBEDDER
    thresholds_status: str = "starting values, not calibrated against expert judgement"
    version: str = VERSION

    def __post_init__(self):
        if self.segment_rule not in RF.SEGMENT_RULES:
            raise ValueError(f"segment_rule must be one of {RF.SEGMENT_RULES}")
        self.coverage_config()                   # the other switches are checked there

    def coverage_config(self) -> CV.CoverageConfig:
        return CV.CoverageConfig(covered_at=self.covered_at, partial_at=self.partial_at,
                                 embedder_model=self.embedder_model,
                                 top_matches=self.top_matches,
                                 thresholds_status=self.thresholds_status,
                                 text_source=self.text_source, match_on=self.match_on,
                                 capability_rule=self.capability_rule,
                                 update_input_from=self.update_input_from)


def formulated_statements(run_dir: Path) -> dict[str, str]:
    """competency id -> its accepted Indonesian statement, from the run's `formulated.json`."""
    f = Path(run_dir) / "formulated.json"
    if not f.is_file():
        return {}
    rows = json.loads(f.read_text(encoding="utf-8")).get("statements") or {}
    return {k: v["pernyataan"] for k, v in rows.items()
            if v.get("accepted") and (v.get("pernyataan") or "").strip()}


def _placement(entry: Mapping, reference: RF.Reference, cfg: ReferenceCoverageConfig) -> dict:
    """Where the competency is placed: by the element whose part stating a capability is
    nearest (capability-part-v1; without the rule, by the nearest element), when that is at
    or above the partial threshold. A title or a verbless part places nothing."""
    top = (entry.get("capability_match") if cfg.capability_rule
           else (entry.get("matches") or [None])[0])
    if not top or top["similarity"] < cfg.partial_at:
        return {"code": None, "name": RF.NOT_PLACED, "level": None}
    code = top["spektrum_code"]
    return {"code": code, "name": reference.name_of(code),
            "level": "program keahlian (Fase E)" if code in reference.programmes
            else "konsentrasi keahlian (Fase F)",
            # what the placement rests on, for the reader and the expert
            "ref_id": top["ref_id"], "element": top["title"], "similarity": top["similarity"],
            "matched_on": top.get("matched_on")}


def _count(values: Iterable) -> dict:
    out: dict = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], str(kv[0]))))


def _block(ids: Sequence[str], records: Mapping[str, dict]) -> dict:
    rows = [records[i] for i in ids]
    clear = [r for r in rows if r["proposed"] == CV.COVERED]
    return {"n": len(rows),
            "counts": {s: sum(1 for r in rows if r["proposed"] == s)
                       for s in CV.COVERAGE_STATUSES},
            "text_compared": _count(r.get("text_compared", CV.USED_RULE) for r in rows),
            "placement": _count(r["placement"]["name"] for r in rows),
            # which kind of part each "tercakup jelas" rests on (with the capability rule it
            # is always a part of the outcome; without it a title alone can carry it)
            "tercakup_jelas_matched_on": _count(
                ((r.get("capability_match") or r["matches"][0]).get("matched_on")
                 or "teks elemen") for r in clear)}


def compute(competencies: Sequence[Mapping], reference: RF.Reference,
            cfg: ReferenceCoverageConfig | None = None, *, embedder=None,
            formulated: Mapping[str, str] | None = None,
            postings: Mapping[str, Iterable[str]] | None = None,
            strata: Mapping[str, str] | None = None,
            denominators: Mapping[str, int] | None = None) -> dict:
    """The side file's content. `competencies` are read, never changed.

    `postings`: competency id -> its postings; `strata`: posting -> country group;
    `denominators`: the run's postings per group and "all". Without them the reference
    view gives the competencies only."""
    cfg = cfg or ReferenceCoverageConfig()
    if not cfg.konsentrasi_scope:
        raise ValueError("konsentrasi_scope is empty: name at least one konsentrasi code")
    unknown = [k for k in cfg.konsentrasi_scope if k not in reference.konsentrasi]
    if unknown:
        raise ValueError(f"konsentrasi_scope names {unknown}, which the index does not have")
    units = RF.units_for_audit(reference, cfg.konsentrasi_scope, cfg.include_programme_basics,
                               cfg.use_element_description, cfg.use_element_title,
                               cfg.segment_rule)
    if not units:
        raise ValueError(
            f"scope {list(cfg.konsentrasi_scope)}"
            + ("" if cfg.include_programme_basics else " without the programme basics")
            + f" has no CP units in reference {reference.version}: only "
            + ", ".join(sorted({u.spektrum_code for u in reference.units}))
            + " have keyed CP elements")
    work = copy.deepcopy(list(competencies))
    details: dict = {}
    summary = CV.audit(work, units, REFERENCE_NAME, cfg.coverage_config(), embedder=embedder,
                       official=True, formulated=formulated, details=details)
    status_of = {c["competency_id"]: c.get("contract", {}).get("status") for c in work}
    records: dict[str, dict] = {}
    for c in work:
        entry = c["coverage"][REFERENCE_NAME]
        entry["placement"] = _placement(entry, reference, cfg)
        records[c["competency_id"]] = entry
    ids = [c["competency_id"] for c in work]
    working = [i for i in ids if status_of[i] in WORKING_STATUSES]
    out = {
        "version": cfg.version, "coverage_version": summary["coverage_version"],
        "notice": NOTICE + ("" if reference.verified else NOTICE_UNVERIFIED),
        "label": PROPOSAL_LABEL, "validated_by_expert": False,
        "reference": reference.identity(),
        "config": {**asdict(cfg), "konsentrasi_scope": list(cfg.konsentrasi_scope)},
        "capability_rule": CV.CAPABILITY_RULE if cfg.capability_rule else None,
        "verb_table_version": _verb_table_version(),
        "rule": ("for each competency the cosine similarity of its text ("
                 + ("its accepted Indonesian statement, else its rule statement and five "
                    "most frequent phrases" if cfg.text_source == CV.TEXT_FORMULATED_FIRST
                    else "its rule statement and five most frequent phrases")
                 + ") to " + (f"the best part of each CP element in scope (outcome cut by "
                              f"{cfg.segment_rule}"
                              + ("; the element title" if cfg.use_element_title else "")
                              + ("; the element description" if cfg.use_element_description
                                 else "") + ")"
                              if cfg.match_on == CV.MATCH_SENTENCE
                              else "the whole text of each CP element in scope")
                 + f"; tercakup_jelas at {cfg.covered_at}"
                 + (" on a part of the outcome that states a capability (a verb of the verb "
                    "table with its object; capability-part-v1), which also places the "
                    "competency" if cfg.capability_rule else "")
                 + f", tercakup_sebagian at {cfg.partial_at}; below that "
                 + ("masukan_pembaruan for a competency of the working list"
                    if cfg.update_input_from == CV.UPDATE_FROM_WORKING_LIST else
                    "masukan_pembaruan only for a competency at 'kandidat tinjauan' or higher")
                 + ", else belum_tercakup. Proposed, never validated here."),
        "scope": {"konsentrasi": [{"code": k, "name": reference.name_of(k)}
                                  for k in cfg.konsentrasi_scope],
                  "programme_basics": cfg.include_programme_basics,
                  "n_units": len(units),
                  "units_per_subject": _count(u["group"] for u in units)},
        "competencies": records,
        "summary": {"all": _block(ids, records), "working_list": _block(working, records)},
    }
    if cfg.reference_view:
        out["elements"] = _reference_view(work, units, details, reference, cfg, working,
                                          postings, strata, denominators,
                                          formulated or {})
        for key, pick in (("all", lambda e: e["all"]), ("working_list",
                                                        lambda e: e["working_list"])):
            out["summary"][key]["elements_reached"] = sum(
                1 for e in out["elements"] if pick(e)["n_competencies"])
            out["summary"][key]["elements_not_reached"] = [
                e["ref_id"] for e in out["elements"] if not pick(e)["n_competencies"]]
    if cfg.delta_against_reference:
        from . import delta as DL
        d = DL.apply(work, REFERENCE_NAME, None)
        out["delta"] = {"label": DELTA_LABEL, **d,
                        "competencies": {c["competency_id"]: c["delta"] for c in work},
                        "counts_working_list": _count(
                            c["delta"]["type"] for c in work
                            if status_of[c["competency_id"]] in WORKING_STATUSES)}
    return out


def _verb_table_version() -> str:
    from .statement import VERB_TABLE_VERSION
    return VERB_TABLE_VERSION


def _reference_view(work, units, details, reference, cfg, working, postings, strata,
                    denominators, formulated) -> list[dict]:
    """Per CP element: the competencies that reach it and the postings behind them. A
    competency reaches an element when its similarity to a part of it that states a
    capability is at or above the partial threshold (capability-part-v1; without the rule,
    to any part); it may reach several, and a posting is counted once per element. Those
    that come near an element only through its title or a verbless part are counted apart
    (`only_title_or_verbless_part`): a topic named, no capability."""
    from . import strata as ST
    sims = details["similarity"]
    cap = details.get("capability_similarity")
    reach_sims = cap if (cfg.capability_rule and cap is not None) else sims
    by_unit = {u.ref_id: u for u in reference.units}
    working = set(working)
    ids = [c["competency_id"] for c in work]
    text = {c["competency_id"]: formulated.get(c["competency_id"]) or c["statement"]["text"]
            for c in work}
    n_post = {c["competency_id"]: c.get("n_postings", 0) for c in work}
    totals = dict(denominators or {})
    out = []
    for j, u in enumerate(units):
        src = by_unit[u["ref_id"]]

        def posting_figures(rows: list[int], block: dict, with_strata: bool = True) -> dict:
            if postings is not None:
                union: set[str] = set()
                for i in rows:
                    union |= set(map(str, postings.get(ids[i], ())))
                block["n_postings"] = len(union)
                if totals.get("all"):
                    block["share_of_postings"] = round(len(union) / totals["all"], 6)
                if strata is not None and with_strata:
                    block["by_stratum"] = ST.figures(union, strata, totals)
            return block

        def side(members: list[int]) -> dict:
            clear = [i for i in members if reach_sims[i, j] >= cfg.covered_at]
            partly = [i for i in members if cfg.partial_at <= reach_sims[i, j] < cfg.covered_at]
            block = posting_figures(clear + partly, {
                "n_competencies": len(clear) + len(partly),
                "tercakup_jelas": len(clear), "tercakup_sebagian": len(partly)})
            if cap is not None:
                # near only through the title or a part that states no capability; with the
                # capability rule off these are ALSO in n_competencies above
                only = [i for i in members if sims[i, j] >= cfg.partial_at
                        and cap[i, j] < cfg.partial_at]
                block["only_title_or_verbless_part"] = posting_figures(
                    only, {"n_competencies": len(only)}, with_strata=False)
            return block

        everyone = list(range(len(ids)))
        work_rows = [i for i in everyone if ids[i] in working]
        a, w = side(everyone), side(work_rows)
        reach = sorted((i for i in work_rows if reach_sims[i, j] >= cfg.partial_at),
                       key=lambda i: (-float(reach_sims[i, j]), ids[i]))
        out.append({
            "ref_id": u["ref_id"], "subject": src.subject, "fase": src.fase,
            "spektrum_code": src.spektrum_code, "spektrum_name": reference.name_of(
                src.spektrum_code),
            "element_no": src.element_no, "element": src.element, "text": src.text,
            "pages": list(src.pages), "verified": src.verified,
            "seen": SEEN if w["n_competencies"] else (ONLY_EXPLORATORY if a["n_competencies"]
                                                      else NOT_SEEN),
            "working_list": w, "all": a,
            # the nearest competencies of the working list, for the reader (most alike first)
            "competencies": [{"competency_id": ids[i], "statement": text[ids[i]],
                              "similarity": round(float(reach_sims[i, j]), 4),
                              "proposed_for_this_element": CV.COVERED
                              if reach_sims[i, j] >= cfg.covered_at else CV.PARTIAL,
                              "n_postings": n_post[ids[i]]} for i in reach[:25]]})
    return out


# ------------------------------------------------- is a side file still the run's own?
def _rel(path: Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(p)


def run_fingerprint(run_dir: Path) -> dict:
    """What a side file was computed from: the run's name and the SHA-256 of the two run
    files it reads that can change after the run (`formulated.json` is written later, by
    `competency.formulate`; None while it is absent)."""
    run_dir = Path(run_dir).resolve()
    f = run_dir / "formulated.json"
    return {"run": run_dir.name,
            "competencies.json": RF.file_sha256(run_dir / "competencies.json"),
            "formulated.json": RF.file_sha256(f) if f.is_file() else None}


def staleness(side: Mapping, run_dir: Path) -> str | None:
    """None when the side file is still the run's own; else why it is not. A side file
    written before reference-coverage-v2 records nothing and is never taken as current."""
    got = side.get("computed_from") or {}
    if not got:
        return ("it records no fingerprint of the run files it was computed from (written "
                "before reference-coverage-v2)")
    now = run_fingerprint(run_dir)
    if got.get("run") != now["run"]:
        return f"it was computed for run {got.get('run')!r}, not for {now['run']!r}"
    if got.get("competencies.json") != now["competencies.json"]:
        return "competencies.json has changed since it was computed"
    if got.get("formulated.json") != now["formulated.json"]:
        if got.get("formulated.json") is None:
            return ("it was computed before formulated.json was written (competency.formulate "
                    "ran after it), so every competency was compared on its rule text")
        if now["formulated.json"] is None:
            return "the formulated.json it was computed with is no longer in the run folder"
        return "formulated.json has changed since it was computed"
    ref_dir = got.get("reference_dir")
    if ref_dir:
        d = Path(ref_dir) if Path(ref_dir).is_absolute() else REPO_ROOT / ref_dir
        if not RF.exists(d):
            return f"the reference it was computed from ({ref_dir}) is no longer there"
        if RF.reference_sha256(d) != (side.get("reference") or {}).get("files"):
            return ("the reference files have changed since it was computed (keyed again, or "
                    "checked and signed by the researcher)")
    return None


def recompute_hint(run_dir: Path, side: Mapping | None = None) -> str:
    unchecked = side is not None and not (side.get("reference") or {}).get("verified", True)
    return (f"python -m competency.reference_coverage --run {_rel(run_dir)}"
            + (" --allow-unverified" if unchecked else ""))


def write(run_dir: Path, cfg: ReferenceCoverageConfig | None = None, *,
          allow_unverified: bool = False, ref_dir: Path = RF.REF_DIR, embedder=None,
          strata: Mapping[str, str] | None = None, gs_dir: Path = GS_DIR,
          out_name: str = FILE_NAME) -> dict:
    """Compute the coverage of a finished run against the reference and write
    `<run>/coverage_spektrum_cp.json`. The run's own files are read, never changed."""
    import pandas as pd
    run_dir = Path(run_dir).resolve()
    if GS_DIR.resolve() == run_dir or GS_DIR.resolve() in run_dir.parents:
        raise ValueError("reference coverage must not be written under DATA/gold_standard/")
    cfg = cfg or ReferenceCoverageConfig()
    reference = RF.load(ref_dir, allow_unverified=allow_unverified)      # fails closed
    # taken before the files are read: a file changed while this runs makes it stale
    computed_from = {**run_fingerprint(run_dir), "reference_dir": _rel(ref_dir)}
    comps = json.loads((run_dir / "competencies.json").read_text(encoding="utf-8"))
    ev = pd.read_parquet(run_dir / "evidence.parquet", columns=["evidence_id", "posting_id"])
    posting_of = dict(zip(ev["evidence_id"], ev["posting_id"].astype(str)))
    postings = {c["competency_id"]: {posting_of[i] for i in c["evidence"]["evidence_ids"]
                                     if i in posting_of} for c in comps}
    from . import strata as ST
    by = ST.load(run_dir) or {}
    denominators = by.get("denominators")
    if strata is None and denominators:
        strata = ST.posting_strata(gs_dir)        # read only: the sentence pool's groups
    if not denominators:
        report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
        denominators = {"all": (report.get("denominators") or {}).get("n_postings")}
        if strata is not None:
            for p in set(posting_of.values()):
                s = strata.get(p)
                if s in ST.STRATA:
                    denominators[s] = denominators.get(s, 0) + 1
    if embedder is None:
        from .mapping import shared_embedder
        embedder = shared_embedder()
    out = compute(comps, reference, cfg, embedder=embedder,
                  formulated=formulated_statements(run_dir), postings=postings, strata=strata,
                  denominators=denominators)
    out["run"] = run_dir.name
    out["computed_from"] = computed_from
    out["denominators"] = dict(denominators)
    (run_dir / out_name).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    return out


def load(run_dir: Path) -> dict | None:
    """The side file as it is on disk (current or not: see `load_current`)."""
    f = Path(run_dir) / FILE_NAME
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def load_current(run_dir: Path) -> tuple[dict | None, str | None]:
    """(side file, None) when it is the run's own; (None, why) when it is stale; (None,
    None) when the run has none."""
    side = load(run_dir)
    if side is None:
        return None, None
    why = staleness(side, run_dir)
    return (None, why) if why else (side, None)


def after_run(run_dir: Path, *, allow_unverified: bool = False, ref_dir: Path = RF.REF_DIR,
              embedder=None, log=print, **kw) -> dict | None:
    """What `competency.pipeline` calls after a run on the pool. It never raises: a side
    step must not lose a finished run. A side file already in the folder belongs to an
    earlier run written into the same folder and is removed first, so a skip or a failure
    never leaves it behind. No reference folder: nothing more is done. A reference with
    unchecked rows: the step is skipped unless the run asked for it by name."""
    old = Path(run_dir) / kw.get("out_name", FILE_NAME)
    if old.is_file():
        try:
            old.unlink()
            log(f"reference coverage: removed {old.name}, left by an earlier run in this folder")
        except OSError as exc:
            log(f"REFERENCE COVERAGE: could not remove the earlier {old.name} ({exc}); "
                f"profile.build refuses it as stale")
    if not RF.exists(ref_dir):
        log("reference coverage: no reference folder, nothing computed")
        return None
    try:
        out = write(run_dir, allow_unverified=allow_unverified, ref_dir=ref_dir,
                    embedder=embedder, **kw)
    except RF.ReferenceFileError as exc:
        log(f"REFERENCE COVERAGE NOT WRITTEN: {str(exc).splitlines()[0]} "
            f"(python -m competency.reference_coverage --run {Path(run_dir).name} "
            f"--allow-unverified computes it for an engineering run)")
        return None
    except Exception as exc:                                              # noqa: BLE001
        log(f"REFERENCE COVERAGE NOT WRITTEN: {type(exc).__name__}: {exc}")
        return None
    w = out["summary"]["working_list"]
    log(f"coverage against Spektrum/CP ({out['version']}, "
        f"{out['reference']['label'] or 'reference checked'}): working list {w['counts']}")
    if (out["computed_from"]["formulated.json"] is None
            and out["config"]["text_source"] == CV.TEXT_FORMULATED_FIRST):
        log("  computed before competency.formulate: every competency was compared on its "
            "rule text. After formulating, compute it again ("
            + recompute_hint(run_dir, out) + "); profile.build refuses it until then")
    return out


def main(argv=None) -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d = ReferenceCoverageConfig()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--allow-unverified", action="store_true",
                    help="ENGINEERING: use a reference whose rows nobody has compared with "
                         "the PDF; the output is labelled")
    ap.add_argument("--reference-dir", default=str(RF.REF_DIR))
    ap.add_argument("--scope", default=",".join(d.konsentrasi_scope),
                    help="konsentrasi codes, comma-separated")
    ap.add_argument("--no-programme-basics", action="store_true",
                    help="leave the Fase E subject of the programme out")
    ap.add_argument("--text-source", default=d.text_source, choices=list(CV.TEXT_SOURCES))
    ap.add_argument("--match-on", default=d.match_on, choices=list(CV.MATCH_MODES))
    ap.add_argument("--segment-rule", default=d.segment_rule, choices=list(RF.SEGMENT_RULES))
    ap.add_argument("--with-element-description", action="store_true")
    ap.add_argument("--with-element-title", action="store_true",
                    help="ABLATION: also compare with the element's title")
    ap.add_argument("--no-capability-rule", action="store_true",
                    help="ABLATION: let a title or verbless part give 'tercakup jelas' and "
                         "place a competency")
    ap.add_argument("--update-input-from", default=d.update_input_from,
                    choices=list(CV.UPDATE_INPUT_RULES))
    ap.add_argument("--no-reference-view", action="store_true")
    ap.add_argument("--delta-against-reference", action="store_true",
                    help="also state a delta against the national CP (off by default)")
    ap.add_argument("--out-name", default=FILE_NAME,
                    help="another file name for an ablation, so the run's side file is kept")
    a = ap.parse_args(argv)
    try:
        cfg = ReferenceCoverageConfig(
            konsentrasi_scope=tuple(k.strip() for k in a.scope.split(",") if k.strip()),
            include_programme_basics=not a.no_programme_basics, text_source=a.text_source,
            match_on=a.match_on, segment_rule=a.segment_rule,
            use_element_description=a.with_element_description,
            use_element_title=a.with_element_title,
            capability_rule=not a.no_capability_rule,
            update_input_from=a.update_input_from,
            reference_view=not a.no_reference_view,
            delta_against_reference=a.delta_against_reference)
        out = write(Path(a.run), cfg, allow_unverified=a.allow_unverified,
                    ref_dir=Path(a.reference_dir), out_name=a.out_name)
    except RF.ReferenceFileError as exc:
        print(exc)
        return 1
    except ValueError as exc:                    # a scope or a switch that cannot be used
        print(f"reference coverage not computed: {exc}")
        return 1
    print(json.dumps({"written": a.out_name,
                      **{k: out[k] for k in ("version", "run", "computed_from", "notice",
                                             "label", "scope", "config", "denominators",
                                             "summary")},
                      "reference": {k: out["reference"][k] for k in (
                          "version", "verified", "label", "edition", "files")},
                      "elements": [{k: e[k] for k in ("ref_id", "element", "seen")}
                                   | {"working_list": {k: v for k, v in e["working_list"].items()
                                                       if k not in ("by_stratum",)},
                                      "indonesia": ((e["working_list"].get("by_stratum") or {})
                                                    .get("indonesia") or {}).get("n_postings")}
                                   for e in out.get("elements", [])]},
                     indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
