"""Delta recommendations: what to do to a curriculum document (proposal §3.3.6).

When a curriculum has been uploaded and its coverage audited, each competency
is stated as one of five proposed actions on THAT document:

  menambah                not covered, and the evidence is strong
  memperdalam             partly covered
  meninjau_ulang_jenjang  covered, but the KKNI level asked for by the market
                          differs from the level the curriculum is written for
  mempertahankan          clearly covered and still in demand
  mengurangi_penekanan    covered, and demand has fallen in every window

and, when none applies, no action:

  (pemantauan)            not covered, or partly covered, but the evidence is
                          only exploratory: Tabel 3.8 limits such a signal to
                          monitoring

"Exploratory" includes `eksploratif_menunggu_korpus` (delta-v2; the researcher,
2026-12-16, after the Gemini audit, EXP-080): that sub-label says the corpus is not
yet declared valid, so no action on a curriculum is proposed from it. delta-v1
proposed "menambah" and "memperdalam" there. So that a reader of the working list
still sees where it leads, such a delta carries `when_corpus_valid`: the action that
would be proposed once the corpus is declared valid. It is a preview, not a proposal.

Two safeguards from the proposal are built in, not left to the reader:

  * "mengurangi penekanan" never exceeds the status eksploratif without expert
    review: falling demand in postings does not mean a competency stopped
    mattering. The delta carries `status_cap = eksploratif`.
  * a delta is a PROPOSAL. Coverage it rests on is itself only proposed until an
    expert validates it; the delta says so.

"Demand has fallen in every window" is taken literally: the share is strictly
lower in each window than in the one before, over at least three windows. A
statistical trend test is reported beside it when the time analysis has one.

Ordering: among recommendations with the same status, the persistence weight
decides the order. It never changes a status.

A second order, "priority-v2", stands BESIDE that one and replaces nothing
(`priority_order_v2`): status first; inside a status the demand of the
competency combined with its future relevance, the lift of `competency.future`
(proposal §3.3.4: a competency that holds a skill the report lists as rising
"naik prioritasnya pada pemeringkatan"). The corpus trend enters only behind a
switch that is off. The external prior enters ONE order once: priority-v2 never
reads the persistence weight (which holds a prior of its own), and the old
order never reads the lift.

priority-v2 is NOT yet the order of proposal §3.6.5. That section names four
components for the core technical competencies ("prevalensi pada lowongan,
jumlah lowongan sumber, skor keterpautan bukti, dan bobot kepentingan masa
depan") and computes the score per class ("berdasarkan masing-masing
golongannya"). priority-v2 holds two of the four, and inside one run they are
ONE quantity: the percentile of the number of postings is the percentile of
the share. It has no grounding term (skor keterpautan bukti), and it orders
all classes in one list. Both gaps are open and belong to the class-aware
ranking item; no switch is added for them here before that is designed. §3.6.5
names no corpus trend among its components.

The class-aware score of §3.6.5 now exists BESIDE both orders (2026-12-04):
`competency.priority` ("class-priority-v1": seven components, per class and
status, two forms), reached through `priority_order(..., order=
"class-priority-v1")`. The default of `priority_order` is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from . import STATUS_AWAITING, STATUS_CANDIDATE, STATUS_EXPLORATORY, STATUS_RANK, STATUS_READY
from .coverage import COVERED, MISSING, PARTIAL, UPDATE_INPUT

ADD, DEEPEN, REVIEW_LEVEL, KEEP, REDUCE = ("menambah", "memperdalam", "meninjau_ulang_jenjang",
                                           "mempertahankan", "mengurangi_penekanan")
DELTA_TYPES = (ADD, DEEPEN, REVIEW_LEVEL, KEEP, REDUCE)
MONITOR = "pemantauan"
DELTA_VERSION = "delta-v3"     # v3 (2026-12-17): a fall of almost nothing proposes no reduction
_RANK = STATUS_RANK
# the statuses from which an action on a curriculum may be proposed (Tabel 3.8)
_MAY_PROPOSE = (STATUS_CANDIDATE, STATUS_READY)


def falls_in_every_window(shares: Sequence[float] | None, min_windows: int = 3,
                          min_relative_fall: float | None = None) -> bool:
    """The share fell from every window to the next, and by enough to be called a fall: the
    slope per window, divided by the mean share, is below -`min_relative_fall` (default: the
    cut at which the time analysis says "turun", `TemporalConfig.direction_cut`; 0 is the
    reading of delta-v2, under which 10.00%, 9.99%, 9.98% was a fall)."""
    if not shares or len(shares) < min_windows or not all(
            b < a for a, b in zip(shares, shares[1:])):
        return False
    from .temporal import TemporalConfig, _linregress
    cut = TemporalConfig().direction_cut if min_relative_fall is None else min_relative_fall
    mean = sum(shares) / len(shares)
    return mean > 0 and _linregress(list(shares))[0] / mean < -cut


def decide(c: dict, reference_name: str, curriculum_kkni_level: int | None = None) -> dict:
    """The delta for one competency against one audited curriculum."""
    cov = (c.get("coverage") or {}).get(reference_name)
    if cov is None:
        raise KeyError(f"coverage against {reference_name!r} has not been audited")
    status = c.get("contract", {}).get("status", STATUS_EXPLORATORY)
    temporal = c.get("temporal") or {}
    shares = temporal.get("shares")
    falling = falls_in_every_window(shares)
    kkni = c.get("kkni") or {}
    level_differs = (curriculum_kkni_level is not None and kkni.get("confident")
                     and kkni.get("level") is not None
                     and int(kkni["level"]) != int(curriculum_kkni_level))
    proposed, basis, cap, later = cov["proposed"], [], None, None
    if proposed in (MISSING, UPDATE_INPUT, PARTIAL):
        action, what = ((DEEPEN, "partly covered") if proposed == PARTIAL
                        else (ADD, "not covered"))
        seen = f"{what} (best similarity {cov['best_similarity']})"
        if status in _MAY_PROPOSE:
            delta = action
            basis.append(f"{seen}; evidence status {status}")
        else:
            delta = MONITOR
            if status == STATUS_AWAITING:
                later = action
                basis.append(f"{seen}, but the corpus is not yet declared valid: monitoring "
                             "only")
            else:
                basis.append(f"{seen}, but the evidence is exploratory: monitoring only")
    elif falling:
        delta, cap = REDUCE, STATUS_EXPLORATORY
        basis.append(f"covered; share fell in every one of {len(shares)} windows: {shares}")
        basis.append("capped at eksploratif until an expert reviews it")
    elif level_differs:
        delta = REVIEW_LEVEL
        basis.append(f"covered; KKNI level proposed from the postings is {kkni['level']}, the "
                     f"curriculum is written for level {curriculum_kkni_level}")
    else:
        delta = KEEP
        basis.append(f"clearly covered (best similarity {cov['best_similarity']})"
                     + ("" if shares else "; demand over time not analysed"))
    if curriculum_kkni_level is None and proposed == COVERED and delta == KEEP:
        basis.append("level not compared: no curriculum KKNI level was given")
    effective = status if cap is None or _RANK.get(status, 0) <= _RANK[cap] else cap
    return {"type": delta, "reference": reference_name, "basis": basis, "status_cap": cap,
            "effective_status": effective, "delta_version": DELTA_VERSION,
            "when_corpus_valid": later,
            "coverage_validated_by_expert": bool(cov.get("validated_by_expert")),
            "trend_test": temporal.get("trend")}


def apply(competencies: Sequence[dict], reference_name: str,
          curriculum_kkni_level: int | None = None) -> dict:
    counts = {t: 0 for t in (*DELTA_TYPES, MONITOR)}
    later = {ADD: 0, DEEPEN: 0}
    for c in competencies:
        c["delta"] = decide(c, reference_name, curriculum_kkni_level)
        counts[c["delta"]["type"]] += 1
        if c["delta"]["when_corpus_valid"]:
            later[c["delta"]["when_corpus_valid"]] += 1
    return {"reference": reference_name, "delta_version": DELTA_VERSION,
            "curriculum_kkni_level": curriculum_kkni_level, "counts": counts,
            "counts_when_corpus_valid": later}


ORDER_PERSISTENCE = "persistence"


def priority_order(competencies: Sequence[dict], order: str = ORDER_PERSISTENCE,
                   **side_files) -> list[dict]:
    """Status first; inside a status, the persistence weight; then postings.
    The weight orders, it never promotes.

    `order` (class-aware ranking, 2026-12-04): the default "persistence" is the order above,
    exactly as it was. "class-priority-v1" is the score per class of `competency.priority`,
    with the run's side files passed by name (`classes=`, `by_stratum=`, ...); its one list
    keeps status first across the classes (inside a status: teknis inti, then proses
    rekayasa, then the rest in this order). It is offered beside this order and is never the
    default."""
    if order != ORDER_PERSISTENCE:
        from .priority import order_by_name
        return order_by_name(competencies, order, **side_files)

    def key(c):
        status = (c.get("delta") or {}).get("effective_status") or c["contract"]["status"]
        weight = (c.get("temporal") or {}).get("persistence_weight")
        return (-_RANK.get(status, 0), -(weight if weight is not None else -1.0),
                -c.get("n_postings", 0), c["competency_id"])
    return sorted(competencies, key=key)


PRIORITY_VERSION = "priority-v2"


@dataclass(frozen=True)
class PriorityConfig:
    """Every value is a STARTING VALUE no promotor or expert has seen."""
    # the share of the score given to the future relevance; the rest is the demand
    lambda_future: float = 0.25
    # False = the ablation "tanpa future weight": exactly the demand order inside a status
    use_future: bool = True
    # the corpus trend takes part only when this is on AND the caller says the time data
    # are adequate (proposal §1.4 and §3.3.4: until then the trend is exploratory and the
    # external weighting is the main mechanism)
    use_trend: bool = False
    lambda_trend: float = 0.25
    # the percentile of the demand is taken among the competencies of the same status
    # (False: among all competencies passed in)
    percentile_within_status: bool = True
    version: str = PRIORITY_VERSION


def _status_of(c: Mapping) -> str:
    return (c.get("delta") or {}).get("effective_status") or c["contract"]["status"]


def priority_scores_v2(competencies: Sequence[Mapping], cfg: PriorityConfig | None = None, *,
                       future: Mapping[str, float | None] | None = None,
                       time_data_adequate: bool = False) -> dict[str, dict]:
    """competency id -> {"score", "demand_percentile", "lift", "trend_percentile"}.

    score = (1 - lambda) x percentile of the demand + lambda x lift. The demand is the number
    of postings: inside one run its percentile is the percentile of the demand share. The
    lift is 0..1, or None for a competency no report lists (it then adds nothing; a listing
    never lowers a competency below an unlisted one of the same demand). `future`: id ->
    lift; when it is not given, the lift is read from each record's own "future" block."""
    from .temporal import _percentile_rank
    cfg = cfg or PriorityConfig()
    lam = cfg.lambda_future if cfg.use_future else 0.0
    with_trend = cfg.use_trend and time_data_adequate
    lam_t = cfg.lambda_trend if with_trend else 0.0
    groups: dict[str, list[Mapping]] = {}
    for c in competencies:
        groups.setdefault(_status_of(c) if cfg.percentile_within_status else "", []).append(c)
    out: dict[str, dict] = {}
    for members in groups.values():
        demand = _percentile_rank([m.get("n_postings", 0) for m in members])
        slopes = [(m.get("temporal") or {}).get("relative_slope") for m in members]
        known = [i for i, s in enumerate(slopes) if s is not None]
        trend = [0.5] * len(members)        # no time row: "cannot tell", neither up nor down
        if with_trend and known:
            for i, r in zip(known, _percentile_rank([slopes[i] for i in known])):
                trend[i] = r
        for m, d, t in zip(members, demand, trend):
            if future is not None:
                lift = future.get(m["competency_id"])
            else:
                lift = (m.get("future") or {}).get("lift")
            value = 0.0 if lift is None or not cfg.use_future else max(-1.0, min(1.0, float(lift)))
            out[m["competency_id"]] = {
                "score": (1.0 - lam - lam_t) * d + lam * value + lam_t * t,
                "demand_percentile": d, "lift": lift,
                "trend_percentile": t if with_trend else None}
    return out


def priority_order_v2(competencies: Sequence[dict], cfg: PriorityConfig | None = None, *,
                      future: Mapping[str, float | None] | None = None,
                      time_data_adequate: bool = False) -> list[dict]:
    """Status first; inside a status the priority-v2 score; then postings; then id.
    The lift orders, it never promotes: no status is read from it or written by it."""
    scores = priority_scores_v2(competencies, cfg, future=future,
                                time_data_adequate=time_data_adequate)

    def key(c):
        return (-_RANK.get(_status_of(c), 0), -scores[c["competency_id"]]["score"],
                -c.get("n_postings", 0), c["competency_id"])
    return sorted(competencies, key=key)
