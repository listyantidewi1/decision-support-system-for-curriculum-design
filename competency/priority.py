"""The priority score per class (step "class-priority-v1"; proposal §3.6.5).

Proposal §3.6.5 (p. 126): "Skor prioritas kompetensi dihitung berdasarkan masing-masing
golongannya. Untuk kompetensi teknis inti, skor prioritas dapat dirumuskan sebagai gabungan dari
prevalensi dalam lowongan, jumlah lowongan sumber, kualitas bukti, skor grounding, koherensi
cluster, bobot masa depan, dan penerimaan ahli. Bobot masing-masing komponen ditetapkan pada
tahap pengembangan dan diuji melalui ablation study." It gives no formula, no form and no
weight. This module computes the score as EXTRA FIELDS beside the run; it replaces no order.

The seven components, each with its basis (every basis is a setting, `ClassPriorityConfig`):

  prevalence          the competency's share of the postings of ONE country group
                      (`country_group`, default "indonesia": the corpus of the claim, the
                      researcher's decision of 2026-12-03 to give Indonesian figures apart);
                      "pooled" = the share of all postings. Read from `by_stratum.json`;
                      without it the pooled share is used and the record says so
  source_support      the number of distinct employer or template groups behind the postings
                      (`n_posting_groups`), so that it is not the same number as prevalence
  evidence_quality    employer diversity: groups / postings (1 = every posting from another
                      employer or template). Extractor confidence joins it once the extractor
                      is measured; under E0 the unit score is a rule constant
  grounding           the statement's grounding score (`statement.grounding` of the run)
  coherence           how alike the competency's own hard-skill phrases are
                      (`evidence.cohesion_own`, runs since 2026-12-17). The older figure
                      `evidence.cohesion` is that of the family's first-stage cluster, before
                      rare phrases joined and before the cut by level: it says nothing of one
                      competency. A run without the own figure has no coherence component.
  future              the lift of `future_relevance.json`. A competency no report lists counts
                      0 ("tidak tercantum"); a lift whose deciding row has a source of
                      `future_zero_sources` (no source, the hand-set "Expert_consensus" rows of
                      the old file, or a model's suggestion) counts 0 and is labelled
                      "saran_model" (§3.6.5: "dicatat sebagai saran model dan bukan sebuah
                      bukti"). Without the side file: absent
  expert_acceptance   absent until C-1 ratings exist; the caller passes one value per
                      competency (`expert_basis`: the share of the reviewers whose C-1 decision
                      is "Diterima tanpa perubahan" or "Diterima dengan revisi redaksi"; no C-1
                      loader is built). NEVER part of the `model_only` score (§3.3.1: model
                      output frozen before human intervention, "model saja" and "model +
                      human-in-the-loop" reported apart)

Inside a cell (status x class, or status x class x okupasi) each component is turned into its
percentile among the cell's competencies that have a value. A component that is the same for
every competency of the cell carries no information there and is left out (and named); a
component a competency lacks is left out of ITS score and flagged in `missing`, never counted as
the worst value.

Two forms, both always stored:

  demand_product  score = d x ((1 - a) + a x m): d the percentile of prevalence, m the weighted
                  mean of the other available components, a = `adjust_share`. The score never
                  exceeds d; the others can lower it to d x (1 - a). At a = 1.0 (the starting
                  value, the design of 2026-12-02) it is the plain product d x m, in which the
                  other components weigh as much as demand: it is NOT led by demand. Only
                  a < 1 keeps part of the score pure demand, so the choice of a belongs to the
                  choice of the form
  weighted_sum    score = the weighted mean of every available component

Demand is the anchor of `demand_product`, so a competency without its own prevalence figure
while the rest of its cell has one is not scored on the other components alone (that would
replace a product by a mean and lift it): under `missing_demand` "unscored_last" its score is
None, it is flagged and it comes after the scored competencies of its status; under "neutral"
its demand percentile is `neutral_demand` and the record says so. Only when prevalence is
absent, constant or removed for the WHOLE cell (the ablation "without prevalence") does every
competency of the cell take the weighted mean of the other components, and the cell's notes say
so. A competency with no component at all is unscored the same way, never a silent 0.

Order of a class: status first (the score never raises or lowers a status, §3.3.4), then the
scored before the unscored, then the score of the configured form, then `tie_break` (postings,
then the id). KKNI, tools and the class itself never enter a score, and
`competency.contract.decide` takes no score (tests hold all three). The weights are never tuned
on the reviewers' C-4 answers: tuning on the yardstick and then reporting NDCG against it would
be circular (draft pre-registration docs/experiments/drafts/PREREG_priority_score_DRAFT.md).

    python -m competency.priority --run DATA/competency/runs/<tag>

writes `<run>/class_priority.json` (a side file). It needs `classes.json` (competency.classes);
it reads `by_stratum.json` and `future_relevance.json` when they are there. Every value of the
configuration is a STARTING VALUE. Nothing here is a finding.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Mapping, Sequence

from . import STATUS_RANK, WORKING_STATUSES

CLASS_PRIORITY_VERSION = "class-priority-v1"
FILE_NAME = "class_priority.json"
REPO_ROOT = Path(__file__).resolve().parents[1]
GS_DIR = REPO_ROOT / "DATA" / "gold_standard"
COMPONENTS = ("prevalence", "source_support", "evidence_quality", "grounding", "coherence",
              "future", "expert_acceptance")
DEMAND = "prevalence"
EXPERT = "expert_acceptance"
FORMS = ("demand_product", "weighted_sum")
COUNTRY_GROUPS = ("indonesia", "asean", "oecd", "pooled")
MISSING_DEMAND_RULES = ("unscored_last", "neutral")
TIE_KEYS = ("n_postings", "competency_id")
# the bases that are built; a configuration naming another one is refused (see check())
BUILT_BASES = {"quality_basis": ("employer_diversity",),
               "grounding_basis": ("statement.grounding",),
               "coherence_basis": ("evidence.cohesion_own", "evidence.cohesion"),
               "future_basis": ("future_relevance.lift",),
               "expert_basis": ("c1_accept_share",)}
MODEL_SUGGESTION = "saran_model"
NOT_LISTED = "tidak tercantum"
NOTICE = ("ENGINEERING OUTPUT on the postings collected so far: every weight, basis and the form "
          "are STARTING VALUES nobody has agreed; the evidence comes from an extractor whose "
          "accuracy has not been measured. The score orders only inside a status and never "
          "changes one. Not a finding.")
_EQUAL = tuple((c, 1.0 / len(COMPONENTS)) for c in COMPONENTS)


@dataclass(frozen=True)
class ClassPriorityConfig:
    form: str = "demand_product"
    # demand_product: the share of the score the other components can move (1.0 = the plain
    # product "demand times the mean of the others", in which they weigh as much as demand)
    adjust_share: float = 1.0
    # (component, weight) pairs adding up to 1; expert acceptance has its weight in the
    # with_experts score only (model_only renormalises the others)
    weights: tuple = _EQUAL
    country_group: str = "indonesia"
    source_basis: str = "posting_groups"           # posting_groups | postings
    quality_basis: str = "employer_diversity"
    grounding_basis: str = "statement.grounding"
    coherence_basis: str = "evidence.cohesion_own"
    future_basis: str = "future_relevance.lift"
    # a lift whose deciding row has one of these sources (lower case) counts 0 and is
    # labelled saran_model: no source, the hand-set "Expert_consensus" rows, a model's suggestion
    future_zero_sources: tuple = ("", "expert_consensus", "model_suggestion")
    # what the caller passes as expert acceptance (no C-1 loader is built)
    expert_basis: str = "c1_accept_share"
    # demand_product, one competency without its own prevalence while its cell has it:
    # "unscored_last" (no score, after the scored ones of its status) | "neutral"
    missing_demand: str = "unscored_last"
    neutral_demand: float = 0.5                    # the demand percentile under "neutral"
    # after the status, the scored before the unscored and the score: these, in this order
    tie_break: tuple = ("n_postings", "competency_id")
    scale: str = "percentile"
    drop_constant_components: bool = True
    # the classes a score is computed for (the other two are lists, not competencies)
    classes_ranked: tuple = ("teknis_inti", "proses_rekayasa")
    # cells: class x status always; with this on, also class x status x okupasi (a competency
    # belongs to an okupasi when it is among its first `okupasi_top_n` mapped okupasi)
    cell_by_okupasi: bool = False
    okupasi_top_n: int = 3
    version: str = CLASS_PRIORITY_VERSION

    def weight(self, name: str) -> float:
        return dict(self.weights).get(name, 0.0)

    def check(self) -> None:
        w = dict(self.weights)
        if set(w) - set(COMPONENTS):
            raise ValueError(f"unknown components in the weights: {sorted(set(w) - set(COMPONENTS))}")
        if any(v < 0 for v in w.values()):
            raise ValueError("a weight is never negative")
        if abs(sum(w.values()) - 1.0) > 1e-9:
            raise ValueError(f"the weights add up to {sum(w.values())}, not 1")
        if self.form not in FORMS:
            raise ValueError(f"form must be one of {FORMS}")
        if not 0.0 <= self.adjust_share <= 1.0:
            raise ValueError("adjust_share is between 0 and 1")
        if self.country_group not in COUNTRY_GROUPS:
            raise ValueError(f"country_group must be one of {COUNTRY_GROUPS}")
        if self.source_basis not in ("posting_groups", "postings"):
            raise ValueError("source_basis must be posting_groups or postings")
        for name, built in BUILT_BASES.items():
            if getattr(self, name) not in built:
                raise ValueError(f"{name} must be one of {built}: no other basis is built")
        if self.missing_demand not in MISSING_DEMAND_RULES:
            raise ValueError(f"missing_demand must be one of {MISSING_DEMAND_RULES}")
        if not 0.0 <= self.neutral_demand <= 1.0:
            raise ValueError("neutral_demand is a percentile, between 0 and 1")
        if (not self.tie_break or set(self.tie_break) - set(TIE_KEYS)
                or self.tie_break[-1] != "competency_id"):
            raise ValueError(f"tie_break takes keys of {TIE_KEYS} and ends with competency_id "
                             f"(so the order is total)")
        if self.scale != "percentile":
            raise ValueError("only the percentile scale is built")


def config_with_weights(cfg: ClassPriorityConfig, **weights: float) -> ClassPriorityConfig:
    """A copy whose named weights are set and the rest share what is left equally."""
    rest = [c for c in COMPONENTS if c not in weights]
    left = 1.0 - sum(weights.values())
    w = {**weights, **{c: left / len(rest) for c in rest}} if rest else dict(weights)
    return replace(cfg, weights=tuple((c, w[c]) for c in COMPONENTS))


# ------------------------------------------------------------------ inputs
def _percentile(values: Sequence[float]) -> list[float]:
    from .temporal import _percentile_rank
    return _percentile_rank(list(values))


def status_of(c: Mapping) -> str:
    return (c.get("delta") or {}).get("effective_status") or (c.get("contract") or {}).get("status")


def items_from(comps: Sequence[Mapping], classes: Mapping | None, by_stratum: Mapping | None,
               future: Mapping | None, cfg: ClassPriorityConfig,
               expert: Mapping[str, float] | None = None) -> list[dict]:
    """One plain record per competency: what the score reads, with the raw value and label of
    each component. Never reads KKNI, tools or the statement's words."""
    cls_by = (classes or {}).get("competencies") or {}
    strata = (by_stratum or {}).get("competencies") or {}
    fut = (future or {}).get("competencies") if future else None
    out = []
    for c in comps:
        cid = c["competency_id"]
        n = c.get("n_postings") or 0
        groups = c.get("n_posting_groups")
        raw: dict = {}
        labels: dict = {}
        # prevalence: the chosen country group, else pooled (said so)
        prev, basis = None, cfg.country_group
        if cfg.country_group != "pooled" and cid in strata:
            prev = ((strata[cid] or {}).get(cfg.country_group) or {}).get("share")
        if prev is None:
            prev, basis = c.get("share_of_postings"), (
                "pooled" if cfg.country_group == "pooled" else "pooled (no figure of the group)")
        raw["prevalence"], labels["prevalence"] = prev, basis
        raw["source_support"] = (groups if cfg.source_basis == "posting_groups" else n) or None
        labels["source_support"] = cfg.source_basis
        raw["evidence_quality"] = (groups / n) if groups and n else None
        labels["evidence_quality"] = cfg.quality_basis
        raw["grounding"] = (c.get("statement") or {}).get("grounding")
        raw["coherence"] = (c.get("evidence") or {}).get(cfg.coherence_basis.split(".", 1)[1])
        labels["coherence"] = ("" if raw["coherence"] is not None
                               else "not measured for this competency")
        if fut is None:
            raw["future"], labels["future"] = None, "no future relevance file"
        else:
            rec = fut.get(cid) or {}
            src = str(((rec.get("decided_by") or {}).get("source")) or "").strip().lower()
            if rec.get("lift") is not None and src in cfg.future_zero_sources:
                raw["future"], labels["future"] = 0.0, MODEL_SUGGESTION
            elif rec.get("lift") is None:
                raw["future"], labels["future"] = 0.0, rec.get("label") or NOT_LISTED
            else:
                raw["future"], labels["future"] = float(rec["lift"]), "tercantum"
        raw[EXPERT] = None if expert is None else expert.get(cid)
        labels[EXPERT] = "C-1 ratings" if expert is not None else "absent (no C-1 ratings yet)"
        crec = cls_by.get(cid) or {}
        okupasi = [o.get("occupation_en") or o.get("occupation_id") or ""
                   for o in (c.get("okupasi") or [])[:cfg.okupasi_top_n]]
        out.append({"competency_id": cid, "status": status_of(c),
                    "class": crec.get("class"), "n_postings": n, "raw": raw, "labels": labels,
                    "okupasi": [o for o in okupasi if o]})
    return out


# ------------------------------------------------------------------ scores
def _cell_parts(members: Sequence[dict], cfg: ClassPriorityConfig, remove: Sequence[str],
                with_experts: bool) -> tuple[dict, dict]:
    """Per competency: component -> percentile (only the components that take part), and the
    cell's own notes (constant, absent, removed)."""
    notes = {"constant": [], "absent": [], "removed": list(remove)}
    parts: dict[str, dict] = {m["competency_id"]: {} for m in members}
    for comp in COMPONENTS:
        if comp in remove:
            continue
        if comp == EXPERT and not with_experts:
            continue
        have = [m for m in members if m["raw"].get(comp) is not None]
        if not have:
            notes["absent"].append(comp)
            continue
        vals = [float(m["raw"][comp]) for m in have]
        if cfg.drop_constant_components and len(set(vals)) == 1 and len(members) > 1:
            notes["constant"].append(comp)
            continue
        for m, p in zip(have, _percentile(vals)):
            parts[m["competency_id"]][comp] = p
    return parts, notes


def _score(p: Mapping[str, float], cfg: ClassPriorityConfig, form: str) -> float | None:
    """The score of one set of percentiles. Without prevalence in `p` the demand_product form
    takes the weighted mean of the rest: `score_cells` lets that happen only when prevalence is
    missing for the whole cell, never for one competency alone. In the demand_product form
    demand is the anchor, not one of the weighted parts: its own weight is not read there, and
    when every other component has weight 0 the score is demand alone."""
    if not p:
        return None
    if form == "weighted_sum":
        w = {k: cfg.weight(k) for k in p}
        tot = sum(w.values())
        if tot <= 0:
            return sum(p.values()) / len(p)
        return sum(w[k] * p[k] for k in p) / tot
    others = {k: v for k, v in p.items() if k != DEMAND}
    if DEMAND not in p:                      # no demand anchor (removed or constant)
        return _score(others, cfg, "weighted_sum")
    d = p[DEMAND]
    if not others:
        return d
    w = {k: cfg.weight(k) for k in others}
    tot = sum(w.values())
    if tot <= 0:
        return d
    m = sum(w[k] * others[k] for k in others) / tot
    a = cfg.adjust_share
    return d * ((1.0 - a) + a * m)


def cell_key(item: Mapping, okupasi: str | None = None) -> str:
    return f"{item['class']}|{item['status']}" + (f"|{okupasi}" if okupasi else "")


def score_cells(items: Sequence[dict], cfg: ClassPriorityConfig, *, remove: Sequence[str] = (),
                with_experts: bool = False, form: str | None = None,
                okupasi: str | None = None) -> tuple[dict, dict]:
    """competency id -> {"score", "parts", "missing", "unscored", "imputed"} and cell key ->
    notes. Percentiles are taken among the competencies of the same class and status (and
    okupasi, when given). `unscored` says why a competency has no score (None otherwise)."""
    cfg.check()
    form = form or cfg.form
    cells: dict[str, list[dict]] = {}
    for it in items:
        if it["class"] not in cfg.classes_ranked:
            continue
        if okupasi is not None and okupasi not in it["okupasi"]:
            continue
        cells.setdefault(cell_key(it, okupasi), []).append(it)
    scores, notes = {}, {}
    for key, members in cells.items():
        parts, note = _cell_parts(members, cfg, remove, with_experts)
        notes[key] = {**note, "n": len(members)}
        taking_part = set(COMPONENTS) - set(note["constant"]) - set(note["absent"]) - set(remove)
        if not with_experts:
            taking_part.discard(EXPERT)
        demand_live = DEMAND in taking_part
        if form == "demand_product" and not demand_live:
            why = ("removed" if DEMAND in remove else
                   "constant" if DEMAND in note["constant"] else "absent")
            notes[key]["demand_anchor"] = (
                f"prevalence is {why} for the whole cell: every competency of the cell takes "
                f"the weighted mean of the other components")
        for m in members:
            p = parts[m["competency_id"]]
            use, imputed, unscored = p, {}, None
            if form == "demand_product" and demand_live and DEMAND not in p:
                if cfg.missing_demand == "unscored_last":
                    unscored = ("no prevalence figure for this competency while the rest of its "
                                "cell has one (missing_demand=unscored_last): not scored on the "
                                "other components alone")
                else:
                    use, imputed = {**p, DEMAND: cfg.neutral_demand}, {DEMAND: cfg.neutral_demand}
            score = None if unscored else _score(use, cfg, form)
            if score is None and unscored is None:
                unscored = "no component of the score has a value for this competency"
            scores[m["competency_id"]] = {
                "score": score, "parts": p,
                "missing": sorted(c for c in taking_part if c not in p),
                "unscored": unscored, "imputed": imputed}
    return scores, notes


def _sort_key(it: Mapping, s: Mapping, cfg: ClassPriorityConfig) -> tuple:
    """Status first, then the scored before the unscored (never a silent 0), then the score,
    then `tie_break`."""
    score = s["score"]
    key = [-STATUS_RANK.get(it["status"], 0), 1 if score is None else 0,
           0.0 if score is None else -score]
    for name in cfg.tie_break:
        key.append(-(it["n_postings"] or 0) if name == "n_postings" else it["competency_id"])
    return tuple(key)


def order(items: Sequence[dict], cfg: ClassPriorityConfig | None = None, *,
          remove: Sequence[str] = (), with_experts: bool = False, form: str | None = None,
          okupasi: str | None = None, statuses: Sequence[str] | None = None
          ) -> dict[str, list[str]]:
    """class -> competency ids, best first: status first, then the scored before the unscored,
    then the score, then postings, then the id. `statuses`: only these (e.g. the working
    list)."""
    cfg = cfg or ClassPriorityConfig()
    scores, _ = score_cells(items, cfg, remove=remove, with_experts=with_experts, form=form,
                            okupasi=okupasi)
    out: dict[str, list[str]] = {c: [] for c in cfg.classes_ranked}
    ranked = [it for it in items if it["competency_id"] in scores
              and (statuses is None or it["status"] in statuses)]
    ranked.sort(key=lambda it: _sort_key(it, scores[it["competency_id"]], cfg))
    for it in ranked:
        out[it["class"]].append(it["competency_id"])
    return out


def order_competencies(competencies: Sequence[dict], *, classes: Mapping | None = None,
                       by_stratum: Mapping | None = None, future: Mapping | None = None,
                       cfg: ClassPriorityConfig | None = None) -> list[dict]:
    """The records in the class-aware order, STATUS FIRST across the whole list: inside each
    status the ranked classes one after the other (teknis inti, then proses rekayasa), each by
    its score, then the competencies of no ranked class (a general duty, or no class file) in
    today's order. A competency of a lower status never comes before one of a higher status,
    whatever its class (§3.3.4: a weight orders only inside a status). Used by
    `competency.delta.priority_order(order=CLASS_PRIORITY_VERSION)`; never the default."""
    from .delta import priority_order
    cfg = cfg or ClassPriorityConfig()
    items = items_from(competencies, classes, by_stratum, future, cfg)
    by_cls = order(items, cfg)
    place = {cid: (0, ci, i) for ci, cls in enumerate(cfg.classes_ranked)
             for i, cid in enumerate(by_cls.get(cls, []))}
    today = {c["competency_id"]: i for i, c in enumerate(priority_order(competencies))}

    def key(c):
        cid = c["competency_id"]
        return (-STATUS_RANK.get(status_of(c), 0),) + place.get(cid, (1, 0, today[cid]))
    return sorted(competencies, key=key)


def order_by_name(competencies: Sequence[dict], name: str, **side_files) -> list[dict]:
    """The named order (see `competency.delta.priority_order`)."""
    if name == CLASS_PRIORITY_VERSION:
        known = {"classes", "by_stratum", "future", "cfg"}
        unknown = set(side_files) - known
        if unknown:
            raise TypeError(f"unknown side files for {name}: {sorted(unknown)}")
        return order_competencies(competencies, **side_files)
    raise ValueError(f"unknown order {name!r}: 'persistence' (the default) or "
                     f"{CLASS_PRIORITY_VERSION!r}")


# ------------------------------------------------------------------ the side file
def compute(comps: Sequence[Mapping], classes: Mapping, by_stratum: Mapping | None,
            future: Mapping | None, cfg: ClassPriorityConfig | None = None,
            expert: Mapping[str, float] | None = None) -> dict:
    cfg = cfg or ClassPriorityConfig()
    cfg.check()
    items = items_from(comps, classes, by_stratum, future, cfg, expert)
    by_id = {it["competency_id"]: it for it in items}
    forms = {}
    for form in FORMS:
        for variant, experts in (("model_only", False), ("with_experts", True)):
            forms[(form, variant)] = score_cells(items, cfg, with_experts=experts, form=form)
    main_scores, main_notes = forms[(cfg.form, "model_only")]
    orders = order(items, cfg)
    rank_in_class = {cid: i for cls in orders for i, cid in enumerate(orders[cls], 1)}
    work_orders = order(items, cfg, statuses=WORKING_STATUSES)
    rank_in_working = {cid: i for cls in work_orders for i, cid in enumerate(work_orders[cls], 1)}
    records = {}
    for cid, s in main_scores.items():
        it = by_id[cid]
        records[cid] = {
            "class": it["class"], "status": it["status"], "cell": cell_key(it),
            "rank_in_class": rank_in_class.get(cid),
            "rank_in_class_working_list": rank_in_working.get(cid),
            "score": _r(s["score"]),
            "forms": {f: {v: _r(forms[(f, v)][0][cid]["score"])
                          for v in ("model_only", "with_experts")} for f in FORMS},
            "components": {c: {"raw": _r(it["raw"].get(c), 6), "label": it["labels"].get(c),
                               "percentile": _r(s["parts"].get(c)),
                               "takes_part": c in s["parts"]} for c in COMPONENTS},
            "missing": s["missing"],
            # why the competency has no score (it comes after the scored ones of its status),
            # and a value used in place of a missing one (missing_demand="neutral")
            "unscored": s["unscored"], "imputed": s["imputed"]}
    out = {"version": cfg.version, "notice": NOTICE, "config": asdict(cfg),
           "rule": rule_text(cfg),
           "inputs": {"classes": (classes or {}).get("version"),
                      "by_stratum": (by_stratum or {}).get("version"),
                      "future_relevance": (future or {}).get("version") if future else None,
                      "expert_acceptance": "C-1 ratings" if expert is not None else None},
           "competencies": records,
           "cells": {k: v for k, v in sorted(main_notes.items())},
           "orders": {cls: ids for cls, ids in orders.items()},
           "summary": _summary(items, records, main_notes, cfg)}
    if cfg.cell_by_okupasi:
        out["okupasi_cells"] = okupasi_orders(items, cfg)
    return out


def okupasi_orders(items: Sequence[dict], cfg: ClassPriorityConfig, k: int = 20) -> dict:
    """class -> okupasi -> the top k of the working list, scored inside that cell."""
    names = sorted({o for it in items for o in it["okupasi"]})
    out: dict = {}
    for name in names:
        o = order(items, cfg, okupasi=name, statuses=WORKING_STATUSES)
        for cls, ids in o.items():
            if ids:
                out.setdefault(cls, {})[name] = {"n": len(ids), "top": ids[:k]}
    return out


def _summary(items, records, notes, cfg) -> dict:
    work = [it for it in items if it["status"] in WORKING_STATUSES
            and it["competency_id"] in records]
    constant = sorted({c for v in notes.values() for c in v["constant"]})
    absent = sorted({c for v in notes.values() for c in v["absent"]})
    return {"n_scored": len(records), "n_working_list_scored": len(work),
            "n_working_list_by_class": {cls: sum(1 for it in work if it["class"] == cls)
                                        for cls in cfg.classes_ranked},
            "components_constant_in_some_cell": constant,
            "components_absent_in_some_cell": absent,
            "prevalence_basis_used": sorted({it["labels"]["prevalence"] for it in items}),
            "future_labels": sorted({str(it["labels"]["future"]) for it in items}),
            "n_with_a_missing_component": sum(1 for r in records.values() if r["missing"]),
            "n_unscored": sum(1 for r in records.values() if r["unscored"]),
            "n_with_an_imputed_value": sum(1 for r in records.values() if r["imputed"]),
            "cells_without_a_demand_anchor": sorted(k for k, v in notes.items()
                                                    if v.get("demand_anchor"))}


def rule_text(cfg: ClassPriorityConfig) -> str:
    w = ", ".join(f"{c} {cfg.weight(c):.3f}" for c in COMPONENTS)
    form = (f"demand_product: percentile of prevalence x ((1 - {cfg.adjust_share}) + "
            f"{cfg.adjust_share} x weighted mean of the other components' percentiles)"
            + (" = the plain product, in which the other components weigh as much as demand"
               if cfg.adjust_share == 1.0 else "")
            if cfg.form == "demand_product" else
            "weighted_sum: weighted mean of the components' percentiles")
    missing = ("a competency without its own prevalence in a cell that has it is not scored "
               "and comes after the scored ones of its status"
               if cfg.missing_demand == "unscored_last" else
               f"a competency without its own prevalence takes the demand percentile "
               f"{cfg.neutral_demand} (recorded)")
    return (f"per class ({', '.join(cfg.classes_ranked)}) and status: {form}; weights {w}; "
            f"prevalence = share of the {cfg.country_group} postings; source support = "
            f"{cfg.source_basis}; evidence quality = {cfg.quality_basis}; grounding = "
            f"{cfg.grounding_basis}; coherence = {cfg.coherence_basis}; future = "
            f"{cfg.future_basis}, 0 and labelled {MODEL_SUGGESTION} when its source is one of "
            f"{list(cfg.future_zero_sources)}; a component constant in a cell is left out "
            f"({cfg.drop_constant_components}); another missing component is left out of that "
            f"competency's score and flagged; {missing}; expert acceptance "
            f"({cfg.expert_basis}) only in with_experts; order: status, scored before unscored, "
            f"score, {', '.join(cfg.tie_break)}. KKNI, tools and the class never enter")


def _r(x, nd: int = 4):
    return None if x is None else round(float(x), nd)


def _hashes(run_dir: Path) -> dict:
    from .classes import file_sha256
    return {name: file_sha256(run_dir / name)
            for name in ("competencies.json", "classes.json", "by_stratum.json",
                         "future_relevance.json") if (run_dir / name).is_file()}


def load_side_files(run_dir: Path) -> tuple[list, dict | None, dict | None, dict | None]:
    from . import classes as K, future as F, strata as S
    run_dir = Path(run_dir)
    comps = json.loads((run_dir / "competencies.json").read_text(encoding="utf-8"))
    return comps, K.load(run_dir), S.load(run_dir), F.load(run_dir)


def write(run_dir: Path, cfg: ClassPriorityConfig | None = None, *,
          out_name: str = FILE_NAME) -> dict:
    """Compute the scores of a finished run and write `<run>/class_priority.json`. Refused
    without a current `classes.json` (same files, same term list, default configuration)."""
    from . import classes as K
    run_dir = Path(run_dir).resolve()
    if GS_DIR.resolve() == run_dir or GS_DIR.resolve() in run_dir.parents:
        raise ValueError("scores must not be written under DATA/gold_standard/")
    comps, cls, by, fut = load_side_files(run_dir)
    if cls is None:
        raise FileNotFoundError(f"{run_dir.name} has no {K.FILE_NAME}: run "
                                f"python -m competency.classes --run {run_dir} first")
    stale = K.staleness(cls, run_dir)
    if stale:
        raise ValueError(f"{run_dir.name}/{K.FILE_NAME} is not current: {stale}")
    out = compute(comps, cls, by, fut, cfg)
    out["run"] = run_dir.name
    out["computed_from"] = _hashes(run_dir)
    (run_dir / out_name).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    return out


def load(run_dir: Path) -> dict | None:
    f = Path(run_dir) / FILE_NAME
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def staleness(side: Mapping, run_dir: Path,
              cfg: ClassPriorityConfig | None = None) -> str | None:
    """Why a side file is not this run's current one (None when it is): a file it was
    computed from has changed, or it was written with another configuration than `cfg` (the
    default), so an ablation file or one of an older default is never read as the run's
    scores."""
    stored = side.get("computed_from") or {}
    if not stored:
        return "it records no checksum of the files it was computed from"
    now = _hashes(Path(run_dir))
    changed = [k for k in set(stored) | set(now) if stored.get(k) != now.get(k)]
    reasons = [f"computed from other versions of {', '.join(sorted(changed))}"] if changed else []
    if side.get("config") is not None:
        from .classes import config_differences
        diff = config_differences(side["config"], cfg or ClassPriorityConfig())
        if diff:
            reasons.append(f"written with another configuration than the current default "
                           f"({', '.join(diff)})")
    return "; ".join(reasons) or None


def main(argv=None) -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d = ClassPriorityConfig()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--form", choices=FORMS, default=d.form)
    ap.add_argument("--adjust-share", type=float, default=d.adjust_share)
    ap.add_argument("--country-group", choices=COUNTRY_GROUPS, default=d.country_group)
    ap.add_argument("--out-name", default=None)
    a = ap.parse_args(argv)
    cfg = replace(d, form=a.form, adjust_share=a.adjust_share, country_group=a.country_group)
    if cfg != d and not a.out_name:
        ap.error("a setting other than the default is an ablation: give --out-name")
    out = write(Path(a.run), cfg, out_name=a.out_name or FILE_NAME)
    print(json.dumps({"written": a.out_name or FILE_NAME, "version": out["version"],
                      "run": out["run"], "notice": out["notice"], "rule": out["rule"],
                      "summary": out["summary"]}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
