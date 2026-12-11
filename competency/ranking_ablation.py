"""The ranking ablation of proposal §3.6.5 on one frozen run (step "ranking-ablation-v1").

Proposal §3.6.5 (p. 126): "Ablasi dilakukan dengan menghapus satu komponen pada satu waktu,
misalnya tanpa future weight, tanpa grounding score, tanpa taxonomy linking, atau tanpa validasi
ahli, kemudian perubahan urutan rekomendasi dianalisis menggunakan stabilitas Jaccard (Jaccard,
1901), perubahan Top-K, dan NDCG@K (Järvelin & Kekäläinen, 2002) apabila acuan peringkat
tersedia." Tabel 3.13 names the two reports this feeds ("Laporan pemeringkatan"; "Laporan
kestabilan dan ablasi").

For every ranking cell of the working list (class x all okupasi, and, when asked, class x one
okupasi), on the score of `competency.priority`:

  leave one out    the full order against the order without one component: Jaccard of the two
                   Top-K lists, entries and exits, the largest and mean rank shift, Kendall's tau
                   (competency.rank_metrics), for K in `ks`
  inert            a component that cannot move the order in a cell is REPORTED AS INERT, with
                   the reason, and given no Jaccard: absent for every competency, constant in
                   every status of the cell, or not part of the model-only score. A Jaccard of
                   1.0 for such a component would say nothing about stability, and must not be
                   read or quoted as stability
  duplicates       two components whose percentiles agree (Spearman >= `duplicate_rho`) in a
                   cell are named; removing one only re-weights the same signal
  sensitivity      the full order against the other form, other values of the adjustment
                   share, the pooled prevalence, other prevalence weights of the weighted sum,
                   the demand order, today's order (status, then the persistence weight) and
                   the second order (priority-v2)
  class switches   what each facet switch of `competency.classes` does to each class's Top-K
  cell sizes       how many competencies of the working list each okupasi x class cell holds
                   (sheet C-4 asks for a Top-10 or Top-20 per okupasi and class)
  reference        NDCG@K and P@K ONLY when a reference file is given (format
                   "c4-reference-v1": the reviewers' relevance per cell, with a provenance
                   block). Otherwise every such field says "not available". A reference whose
                   provenance says "synthetic" is refused next to a real run: it must be written
                   to another folder (--out-dir), never beside the evidence (the lesson of the
                   synthetic agreement reports of 2026-11-17). The two lists that are not
                   competencies are judged in the order classes.json gives them: "pendukung"
                   by postings (then tag and term), "sinyal lain" by its general duties only,
                   by postings (then id); they have no score and no ablation
  run level       "tanpa taxonomy linking" (lexicon v1 against v2) and "P3-tanpa-persistensi"
                   compare two RUNS; they are listed with what they need and not computed here

    python -m competency.ranking_ablation --run DATA/competency/runs/<tag> [--reference <file>]
                                          [--out-dir <folder>]

writes `<run>/ranking_ablation.json` (a side file; the run's own files are not changed). Free:
no model, no network, no new grouping. Every number is an ENGINEERING figure on the postings
collected so far; the confirmatory ablation belongs to the frozen candidate release.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Mapping, Sequence

from . import STATUS_RANK, WORKING_STATUSES
from . import priority as P
from . import rank_metrics as M

ABLATION_VERSION = "ranking-ablation-v1"
FILE_NAME = "ranking_ablation.json"
REFERENCE_FORMAT = "c4-reference-v1"
REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "DATA" / "competency" / "runs"
GS_DIR = REPO_ROOT / "DATA" / "gold_standard"
REFERENCE_CLASSES = ("teknis_inti", "proses_rekayasa", "pendukung", "sinyal_lain")
ALL_OKUPASI = "*"
NOT_AVAILABLE = ("not available: no reference ranking was given (sheet C-4 has not been "
                 "filled); NDCG@K and P@K are computed only against a reference")
NOTICE = ("ENGINEERING OUTPUT on the postings collected so far, on one frozen run. A component "
          "marked inert cannot move the order and its row says nothing about stability. Every "
          "weight and basis of the score is a starting value. Not a finding.")


class ReferenceError(ValueError):
    """A reference file that must not be used as it is, or not here."""


@dataclass(frozen=True)
class AblationConfig:
    ks: tuple = (10, 20)                       # the two K of sheet C-4
    gain: str = "linear"                       # NDCG gain: linear (rel) | exponential (2^rel - 1)
    precision_cut: float = 2.0                 # P@K counts relevance >= this ("relevan")
    statuses: tuple = WORKING_STATUSES
    okupasi_cells: bool = True
    adjust_shares: tuple = (0.5, 0.25)         # demand_product variants beside the configured one
    prevalence_weights: tuple = (0.4, 0.6, 0.8)  # weighted_sum variants: prevalence weight
    duplicate_rho: float = 0.999
    n_names: int = 20                          # top of each main cell listed with its words
    version: str = ABLATION_VERSION


# ------------------------------------------------------------------ the reference (C-4)
@dataclass(frozen=True)
class Reference:
    provenance: dict
    rows: tuple
    path: str

    @property
    def synthetic(self) -> bool:
        return str(self.provenance.get("kind", "")).lower() == "synthetic"


def load_reference(path: Path, known_ids: set | None = None,
                   ks: Sequence[int] = (10, 20)) -> Reference:
    """Refused: another format; no provenance, or a provenance without kind (expert |
    synthetic), instrument or date; a row without reviewer, class, competency or K; a class
    that is not one of the four of C-4; a K that is not one of `ks`; a relevance outside 0-3;
    the same reviewer rating the same item twice in one cell; and, when `known_ids` is given,
    a competency the run does not hold (a sheet of another release)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != REFERENCE_FORMAT:
        raise ReferenceError(f"{Path(path).name}: format {REFERENCE_FORMAT!r} expected")
    prov = data.get("provenance")
    if not isinstance(prov, dict) or not all(prov.get(k) for k in ("kind", "instrument",
                                                                     "created")):
        raise ReferenceError(f"{Path(path).name}: a provenance block with kind, instrument and "
                             f"created is required")
    if str(prov["kind"]).lower() not in ("expert", "synthetic"):
        raise ReferenceError(f"{Path(path).name}: provenance kind must be expert or synthetic")
    seen: set = set()
    rows = []
    for i, r in enumerate(data.get("rows") or [], 1):
        where = f"{Path(path).name} row {i}"
        for key in ("reviewer", "class", "competency_id", "k"):
            if r.get(key) in (None, ""):
                raise ReferenceError(f"{where}: {key} is missing")
        if r["class"] not in REFERENCE_CLASSES:
            raise ReferenceError(f"{where}: class {r['class']!r} is not one of {REFERENCE_CLASSES}")
        if int(r["k"]) not in ks:
            raise ReferenceError(f"{where}: K must be one of {tuple(ks)}")
        rel = r.get("relevance")
        if not isinstance(rel, (int, float)) or rel != int(rel) or not 0 <= rel <= 3:
            raise ReferenceError(f"{where}: relevance must be 0, 1, 2 or 3")
        okupasi = r.get("okupasi") or ALL_OKUPASI
        key = (r["reviewer"], r["class"], okupasi, int(r["k"]), r["competency_id"])
        if key in seen:
            raise ReferenceError(f"{where}: the same reviewer rated this item twice in one cell")
        seen.add(key)
        if (known_ids is not None and r["class"] in ("teknis_inti", "proses_rekayasa")
                and r["competency_id"] not in known_ids):
            raise ReferenceError(f"{where}: {r['competency_id']!r} is not a competency of this "
                                 f"run; a reference belongs to the release it was rated on")
        rows.append({**r, "okupasi": okupasi, "k": int(r["k"]), "relevance": int(rel)})
    if not rows:
        raise ReferenceError(f"{Path(path).name}: no rows")
    return Reference(provenance=dict(prov), rows=tuple(rows), path=str(Path(path).resolve()))


def reference_cells(ref: Reference) -> dict[tuple, dict[str, dict[str, float]]]:
    """(class, okupasi, K) -> reviewer -> {item id -> relevance}."""
    out: dict = {}
    for r in ref.rows:
        out.setdefault((r["class"], r["okupasi"], r["k"]), {}).setdefault(
            r["reviewer"], {})[r["competency_id"]] = float(r["relevance"])
    return out


def _inside(path: Path, root: Path) -> bool:
    path, root = Path(path).resolve(), Path(root).resolve()
    return path == root or root in path.parents


def guard_output(run_dir: Path, out_dir: Path | None, reference: Reference | None) -> Path:
    """Where the side file may be written. Never under the gold standard. A synthetic reference
    never beside a run: neither in the run's folder nor anywhere under the runs folder, and the
    synthetic file itself must not lie there either."""
    target = Path(out_dir) if out_dir else Path(run_dir)
    if _inside(target, GS_DIR):
        raise ReferenceError("a ranking ablation must not be written under DATA/gold_standard/")
    if reference is not None and reference.synthetic:
        if out_dir is None or _inside(target, run_dir) or _inside(target, RUNS_DIR):
            raise ReferenceError(
                "a SYNTHETIC reference is refused next to a run: give --out-dir outside "
                "DATA/competency/runs/ (a rehearsal must never look like an expert result)")
        if _inside(Path(reference.path), RUNS_DIR) or _inside(Path(reference.path), GS_DIR):
            raise ReferenceError("a synthetic reference file must not lie beside the evidence "
                                 "(under DATA/competency/runs/ or DATA/gold_standard/)")
    return target


# ------------------------------------------------------------------ the measures
def _spearman(a: Sequence[float], b: Sequence[float]) -> float | None:
    if len(a) < 3:
        return None
    from .robustness import spearman
    return spearman(a, b)


def _inert_reason(comp: str, members: Sequence[dict], notes: Mapping[str, dict],
                  pcfg: P.ClassPriorityConfig) -> str | None:
    """Why `comp` cannot move the order of this list (None when it can)."""
    if comp == P.EXPERT:
        return ("not part of the model-only score: expert acceptance is absent until C-1 "
                "ratings exist, and is never in the frozen model-only order")
    vals = [m["raw"].get(comp) for m in members]
    if all(v is None for v in vals):
        labels = sorted({str(m["labels"].get(comp)) for m in members})
        return f"not available for any competency of the cell ({'; '.join(labels)})"
    if pcfg.weight(comp) == 0:
        return "its weight is 0"
    if all(comp in (n.get("constant") or []) or comp in (n.get("absent") or [])
           for n in notes.values()) and notes:
        known = sorted({round(float(v), 6) for v in vals if v is not None})
        return (f"constant inside every status of the cell (value{'s' if len(known) > 1 else ''} "
                f"{', '.join(str(k) for k in known[:3])}): it carries no information here")
    return None


def _duplicates(members: Sequence[dict], parts: Mapping[str, Mapping[str, float]],
                live: Sequence[str], rho_at: float) -> list[dict]:
    out = []
    for i, a in enumerate(live):
        for b in live[i + 1:]:
            ids = [m["competency_id"] for m in members
                   if a in parts[m["competency_id"]] and b in parts[m["competency_id"]]]
            rho = _spearman([parts[x][a] for x in ids], [parts[x][b] for x in ids])
            if rho is not None and rho >= rho_at:
                out.append({"components": [a, b], "spearman": round(rho, 4),
                            "note": "the two components order this cell alike; removing one "
                                    "only re-weights the same signal"})
    return out


def _correlations(members: Sequence[dict], parts: Mapping[str, Mapping[str, float]],
                  live: Sequence[str]) -> dict:
    """Spearman between every two live components, and between each and the number of
    postings, over the cell: how far a component only repeats the demand."""
    out: dict = {}
    n_post = {m["competency_id"]: m["n_postings"] for m in members}
    for i, a in enumerate(live):
        ids = [m["competency_id"] for m in members if a in parts[m["competency_id"]]]
        rho = _spearman([parts[x][a] for x in ids], [n_post[x] for x in ids])
        out[f"{a} ~ n_postings"] = None if rho is None else round(rho, 4)
        for b in live[i + 1:]:
            ids = [m["competency_id"] for m in members
                   if a in parts[m["competency_id"]] and b in parts[m["competency_id"]]]
            rho = _spearman([parts[x][a] for x in ids], [parts[x][b] for x in ids])
            out[f"{a} ~ {b}"] = None if rho is None else round(rho, 4)
    return out


def _demand_order(items: Sequence[dict], ids: Sequence[str]) -> list[str]:
    by = {it["competency_id"]: it for it in items}
    return sorted(ids, key=lambda c: (-STATUS_RANK.get(by[c]["status"], 0),
                                      -by[c]["n_postings"], c))


def ablate_cell(items: Sequence[dict], cls: str, pcfg: P.ClassPriorityConfig,
                acfg: AblationConfig, *, okupasi: str | None = None,
                other_orders: Mapping[str, Sequence[str]] | None = None,
                sensitivity: bool = True) -> dict:
    full = P.order(items, pcfg, okupasi=okupasi, statuses=acfg.statuses)[cls]
    n = len(full)
    out: dict = {"class": cls, "okupasi": okupasi or ALL_OKUPASI, "n": n,
                 "too_small_for": [k for k in acfg.ks if n < k]}
    if n < 2:
        out["note"] = "fewer than two competencies: nothing to order"
        return out
    members = [it for it in items if it["competency_id"] in set(full)]
    scores, notes = P.score_cells(members, pcfg, okupasi=okupasi)
    live, rows = [], {}
    for comp in P.COMPONENTS:
        reason = _inert_reason(comp, members, notes, pcfg)
        if reason:
            rows[comp] = {"inert": True, "reason": reason}
            continue
        live.append(comp)
        alt = P.order(items, pcfg, okupasi=okupasi, statuses=acfg.statuses, remove=(comp,))[cls]
        rows[comp] = {"inert": False, **M.compare(full, alt, acfg.ks)}
    out["leave_one_out"] = rows
    out["live_components"] = live
    parts = {k: v["parts"] for k, v in scores.items()}
    out["duplicates"] = _duplicates(members, parts, live, acfg.duplicate_rho)
    out["correlations"] = _correlations(members, parts, live)
    out["cells_by_status"] = {k.split("|")[1]: v for k, v in notes.items()}
    if sensitivity:
        sens = {}
        other_form = next(f for f in P.FORMS if f != pcfg.form)
        variants = {f"form={other_form}": replace(pcfg, form=other_form)}
        if pcfg.form == "demand_product":
            for a in acfg.adjust_shares:
                if a != pcfg.adjust_share:
                    variants[f"adjust_share={a}"] = replace(pcfg, adjust_share=a)
        if pcfg.country_group != "pooled":
            variants["country_group=pooled"] = replace(pcfg, country_group="pooled")
        for w in acfg.prevalence_weights:
            variants[f"weighted_sum, prevalence weight {w}"] = replace(
                P.config_with_weights(pcfg, prevalence=w, expert_acceptance=0.0),
                form="weighted_sum")
        for name, v in variants.items():
            v_items = items if v.country_group == pcfg.country_group else None
            if v_items is None:        # another prevalence basis needs the raw items again
                v_items = (other_orders or {}).get("_items_pooled") or items
            alt = P.order(v_items, v, okupasi=okupasi, statuses=acfg.statuses)[cls]
            sens[name] = M.compare(full, alt, acfg.ks)
        sens["demand order (postings inside the status)"] = M.compare(
            full, _demand_order(items, full), acfg.ks)
        for name, o in (other_orders or {}).items():
            if name.startswith("_"):
                continue
            alt = [c for c in o if c in set(full)]
            sens[name] = M.compare(full, alt, acfg.ks)
        out["sensitivity"] = sens
    out["top"] = full[:max(acfg.ks)]
    return out


def class_switches(items: Sequence[dict], classes: Mapping, pcfg: P.ClassPriorityConfig,
                   acfg: AblationConfig) -> dict:
    """For each facet switch: the class sizes and each class's Top-K against the default."""
    recs = (classes or {}).get("competencies") or {}
    base = P.order(items, pcfg, statuses=acfg.statuses)
    keys = sorted({k for r in recs.values() for k in (r.get("would_change_with") or {})})
    out = {}
    for key in keys:
        moved: set = set()
        changed = []
        for it in items:
            w = (recs.get(it["competency_id"]) or {}).get("would_change_with") or {}
            if key in w and it["class"] in pcfg.classes_ranked and w[key]["class"] != it["class"]:
                moved.add(it["competency_id"])
                changed.append({**it, "class": w[key]["class"]})
            else:
                changed.append(it)
        alt = P.order(changed, pcfg, statuses=acfg.statuses)
        out[key] = {"n_moved_in_the_working_list": sum(
            1 for it in items if it["competency_id"] in moved and it["status"] in acfg.statuses),
            "sizes": {c: len(alt[c]) for c in pcfg.classes_ranked},
            "top_k": {c: M.compare(base[c], alt[c], acfg.ks)["at_k"] for c in pcfg.classes_ranked}}
    return {"default_sizes": {c: len(base[c]) for c in pcfg.classes_ranked}, "switches": out}


def cell_sizes(comps: Sequence[Mapping], items: Sequence[dict], pcfg: P.ClassPriorityConfig,
               acfg: AblationConfig) -> dict:
    """Okupasi x class: competencies of the working list in the cell (a competency belongs to
    each of its first `okupasi_top_n` okupasi), with whether the okupasi is official."""
    official: dict[str, bool] = {}
    for c in comps:
        for o in (c.get("okupasi") or [])[:pcfg.okupasi_top_n]:
            name = o.get("occupation_en") or o.get("occupation_id") or ""
            if name:
                official[name] = official.get(name, False) or bool(o.get("is_official"))
    sizes: dict = {}
    for it in items:
        if it["status"] not in acfg.statuses or it["class"] not in pcfg.classes_ranked:
            continue
        for o in it["okupasi"]:
            sizes.setdefault(o, {c: 0 for c in pcfg.classes_ranked})[it["class"]] += 1
    rows = [{"okupasi": o, "label": "resmi" if official.get(o) else "komunitas", **v}
            for o, v in sorted(sizes.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))]
    reach = {c: {str(k): sum(1 for r in rows if r[c] >= k) for k in acfg.ks}
             for c in pcfg.classes_ranked}
    return {"rule": f"a competency of the working list counts in each of its first "
                    f"{pcfg.okupasi_top_n} mapped okupasi", "n_okupasi": len(rows),
            "n_okupasi_whose_cell_reaches_k": reach, "cells": rows}


def evaluate_reference(ref: Reference, items: Sequence[dict], classes: Mapping,
                       pcfg: P.ClassPriorityConfig, acfg: AblationConfig) -> dict:
    """NDCG@K and P@K of the full order and of each leave-one-out order, per reference cell,
    against the mean relevance and per reviewer."""
    cells = reference_cells(ref)
    out = {}
    for (cls, okupasi, k), by_reviewer in sorted(cells.items()):
        ok = None if okupasi == ALL_OKUPASI else okupasi
        if cls in pcfg.classes_ranked:
            full = P.order(items, pcfg, okupasi=ok, statuses=acfg.statuses)[cls]
            orders = {"full": full}
            for comp in P.COMPONENTS:
                if comp == P.EXPERT:
                    continue
                orders[f"without {comp}"] = P.order(items, pcfg, okupasi=ok,
                                                    statuses=acfg.statuses, remove=(comp,))[cls]
        elif cls == "pendukung":
            orders = {"full": [t["key"] for t in (classes.get("pendukung") or {}).get("terms", [])]}
        else:
            orders = {"full": [d["competency_id"] for d in ((classes.get("sinyal_lain") or {})
                               .get("general_duties") or {}).get("items", [])]}
        out[f"{cls}|{okupasi}|K={k}"] = {
            name: M.evaluate(o, by_reviewer, k, gain_kind=acfg.gain, cut=acfg.precision_cut)
            for name, o in orders.items()}
    return {"available": True, "provenance": ref.provenance, "synthetic": ref.synthetic,
            "file": Path(ref.path).name, "gain": acfg.gain, "precision_cut": acfg.precision_cut,
            "cells": out}


# ------------------------------------------------------------------ the whole run
def run_ablation(comps: Sequence[Mapping], classes: Mapping, by_stratum: Mapping | None,
                 future: Mapping | None, pcfg: P.ClassPriorityConfig | None = None,
                 acfg: AblationConfig | None = None, reference: Reference | None = None) -> dict:
    from .delta import PriorityConfig, priority_order, priority_order_v2
    pcfg = pcfg or P.ClassPriorityConfig()
    acfg = acfg or AblationConfig()
    items = P.items_from(comps, classes, by_stratum, future, pcfg)
    pooled = P.items_from(comps, classes, by_stratum, future, replace(pcfg, country_group="pooled"))
    work = [c for c in comps if (c.get("contract") or {}).get("status") in acfg.statuses]
    lifts = {cid: (r or {}).get("lift") for cid, r in ((future or {}).get("competencies") or {}).items()}
    others = {"today's order (status, then the persistence weight)":
              [c["competency_id"] for c in priority_order(work)],
              "the second order (priority-v2)":
              [c["competency_id"] for c in priority_order_v2(work, PriorityConfig(), future=lifts)],
              "_items_pooled": pooled}
    main = {cls: ablate_cell(items, cls, pcfg, acfg, other_orders=others)
            for cls in pcfg.classes_ranked}
    okupasi_cells: dict = {}
    if acfg.okupasi_cells:
        names = sorted({o for it in items if it["status"] in acfg.statuses for o in it["okupasi"]})
        for name in names:
            for cls in pcfg.classes_ranked:
                cell = ablate_cell(items, cls, pcfg, acfg, okupasi=name, sensitivity=False)
                if cell["n"]:
                    okupasi_cells[f"{cls}|{name}"] = cell
    names = {}
    for cell in list(main.values()) + list(okupasi_cells.values()):
        for cid in cell.get("top", []):
            names[cid] = None
        for row in (cell.get("leave_one_out") or {}).values():
            for k in (row.get("at_k") or {}).values():
                for cid in k.get("entries", []) + k.get("exits", []):
                    names[cid] = None
    by = {c["competency_id"]: c for c in comps}
    named = {cid: {"statement": (by[cid].get("statement") or {}).get("text", ""),
                   "n_postings": by[cid].get("n_postings")} for cid in names if cid in by}
    inert = {}
    for cls, cell in main.items():
        for comp, row in (cell.get("leave_one_out") or {}).items():
            if row.get("inert"):
                inert.setdefault(comp, {})[cls] = row["reason"]
    return {"version": acfg.version, "notice": NOTICE, "config": asdict(acfg),
            "priority_config": asdict(pcfg), "priority_rule": P.rule_text(pcfg),
            "inputs": {"classes": (classes or {}).get("version"),
                       "by_stratum": (by_stratum or {}).get("version"),
                       "future_relevance": (future or {}).get("version") if future else None},
            "main_cells": main, "okupasi_cells": okupasi_cells,
            "inert_components": {"rule": "a component that cannot move the order of a cell is "
                                         "reported as inert, never as stable",
                                 "main_cells": inert},
            "class_switches": class_switches(items, classes, pcfg, acfg),
            "cell_sizes": cell_sizes(comps, items, pcfg, acfg),
            "reference": (evaluate_reference(reference, items, classes, pcfg, acfg)
                          if reference is not None else {"available": False,
                                                         "reason": NOT_AVAILABLE}),
            "run_level": {
                "tanpa taxonomy linking": {
                    "computed": False,
                    "needs": "a second run on the same postings with lexicon v1 (--lexicon v1: without the "
                             "O*NET/ESCO-derived names), paired with this one through "
                             "competency.robustness"},
                "P3-tanpa-persistensi": {
                    "computed": False,
                    "needs": "the end-to-end pair of competency.endtoend (P3 and its "
                             "ablation); the persistence weight is not a component of this "
                             "score"}},
            "names": named}


def write(run_dir: Path, pcfg: P.ClassPriorityConfig | None = None,
          acfg: AblationConfig | None = None, *, reference_path: Path | None = None,
          out_dir: Path | None = None, out_name: str = FILE_NAME) -> dict:
    """Compute the ablation of a finished run. The run's own files are read, never changed."""
    from . import classes as K
    run_dir = Path(run_dir).resolve()
    comps, cls, by, fut = P.load_side_files(run_dir)
    if cls is None:
        raise FileNotFoundError(f"{run_dir.name} has no {K.FILE_NAME}: run "
                                f"python -m competency.classes --run {run_dir} first")
    stale = K.staleness(cls, run_dir)
    if stale:
        raise ValueError(f"{run_dir.name}/{K.FILE_NAME} is not current: {stale}")
    acfg = acfg or AblationConfig()
    ref = (load_reference(reference_path, {c["competency_id"] for c in comps}, acfg.ks)
           if reference_path else None)
    target = guard_output(run_dir, out_dir, ref)
    out = run_ablation(comps, cls, by, fut, pcfg, acfg, ref)
    out["run"] = run_dir.name
    out["computed_from"] = P._hashes(run_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / out_name).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    out["out_file"] = str(target / out_name)
    return out


def load(run_dir: Path) -> dict | None:
    f = Path(run_dir) / FILE_NAME
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def digest(out: Mapping) -> dict:
    """The lines a reader looks at first: per main cell, each component's Jaccard at each K
    (or why it is inert), and the sensitivity rows."""
    def at(row):
        # a list shorter than K holds all of itself in its "top K": no Jaccard is read there
        return {f"jaccard@{k}": ("too small (n < K)" if v.get("too_small") else v["jaccard"])
                for k, v in row["at_k"].items()}

    res = {}
    for cls, cell in out["main_cells"].items():
        rows = {}
        for comp, row in (cell.get("leave_one_out") or {}).items():
            rows[comp] = ("inert: " + row["reason"]) if row.get("inert") else {
                **at(row), "kendall_tau": row["kendall_tau"], "max_shift": row["max_shift"]}
        sens = {name: {**at(row), "kendall_tau": row["kendall_tau"]}
                for name, row in (cell.get("sensitivity") or {}).items()}
        res[cls] = {"n": cell["n"], "leave_one_out": rows, "sensitivity": sens,
                    "duplicates": cell.get("duplicates"),
                    "correlations": cell.get("correlations")}
    return res


def main(argv=None) -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--reference", default=None, help=f"a {REFERENCE_FORMAT} file (sheet C-4)")
    ap.add_argument("--out-dir", default=None,
                    help="another folder; REQUIRED for a synthetic reference, and never under "
                         "DATA/competency/runs/")
    ap.add_argument("--no-okupasi-cells", action="store_true")
    a = ap.parse_args(argv)
    acfg = AblationConfig(okupasi_cells=not a.no_okupasi_cells)
    out = write(Path(a.run), acfg=acfg, reference_path=Path(a.reference) if a.reference else None,
                out_dir=Path(a.out_dir) if a.out_dir else None)
    print(json.dumps({"written": out["out_file"], "version": out["version"], "notice": out["notice"],
                      "priority_rule": out["priority_rule"], "digest": digest(out),
                      "class_switches": {k: {"n_moved": v["n_moved_in_the_working_list"],
                                             "sizes": v["sizes"]}
                                         for k, v in out["class_switches"]["switches"].items()},
                      "cell_sizes": {k: v for k, v in out["cell_sizes"].items() if k != "cells"},
                      "reference": {k: v for k, v in out["reference"].items() if k != "cells"}},
                     indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
