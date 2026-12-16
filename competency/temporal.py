"""Time analysis: share per window, trend, volatility, persistence (proposal §3.3.4).

For any set of items (technologies, knowledge terms, competency groups) and the
postings that mention each, this computes, over rolling time windows:

  share        postings in the window that mention the item / postings in the window
  trend        slope of the share across windows, with a p-value, corrected for
               the number of items tested (Benjamini-Hochberg), and the
               Durbin-Watson statistic of the residuals
  volatility   how much the share varies (coefficient of variation) and how often
               the item enters or leaves the top-N list; plus, for the list as a
               whole, the turnover of the top-N between consecutive windows
  persistence  one weight per item from three ingredients the proposal names:
               current prevalence, the corpus trend, and the external prior of
               the Future of Jobs Report. Since temporal-v2 the prior is given
               per item with its source (`prior_by_item`, for a competency the
               lift of `competency.future`), kept inside 0..1, and the three
               parts of the weight are stored beside it. An item the prior does
               not list gets NO prior part, never a neutral 0.5. A run that
               passes no prior at all is numerically what it was under
               temporal-v1: the prior part is then the same constant for every
               item and orders nothing
  abstraction  a highly volatile item is recommended at its parent node in the
               ESCO-anchored taxonomy, with the specific item kept as an example

What these numbers may and may not do (proposal, same section): the persistence
weight and the volatility class change only the ORDER of recommendations that
already share a status, and the level of abstraction at which one is phrased.
They never raise a status.

Adequacy. The analysis needs dated postings and enough of them per window. A
window with fewer postings than `min_postings_per_window` is left out and
reported. With fewer than `min_windows_for_trend` windows the result is marked
EXPLORATORY, and with three or four windows a trend test has almost no power:
"not detected" then means "cannot tell", not "stable".

A share is a share of the postings COLLECTED for a window. The mix of platforms
and countries differs between windows, so a change in share can be a change in
what was collected. Use `only_stratum` to hold the stratum fixed, and read
trends across strata with that in mind.

Every threshold and the weight formula in `TemporalConfig` is a STARTING VALUE.
The proposal requires them to be fixed in development, validated by experts and
written into the configuration registry.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

from . import CHAIN_LEXICON

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO_ROOT / "DATA" / "competency" / "temporal"
GS_DIR = REPO_ROOT / "DATA" / "gold_standard"
FUTURE_DOMAINS = REPO_ROOT / "future_domains.csv"

NOTICE = ("ENGINEERING RUN: counts come from an extractor whose accuracy has not been measured, "
          "and the windows are few. Not a finding.")


@dataclass(frozen=True)
class TemporalConfig:
    window_months: int = 6
    step_months: int = 6                  # smaller than window_months = overlapping windows
    min_postings_per_window: int = 200
    min_windows_for_trend: int = 3
    min_item_postings: int = 20           # rarer items are not analysed
    top_n: int = 50
    fdr_alpha: float = 0.05
    volatility_cv_medium: float = 0.25
    volatility_cv_high: float = 0.50
    weight_prevalence: float = 0.50
    weight_trend: float = 0.25
    weight_prior: float = 0.25
    # the relative slope above which a direction is "naik", below minus which "turun"
    # (it was a number inside analyse() until temporal-v2)
    direction_cut: float = 0.05
    # (temporal-v3, 2026-12-17) the windows are a few observations of a longer series, so the
    # standard deviation divides by n - 1; "population" is the reading up to v2, which made
    # the coefficient 13% smaller with four windows and 29% smaller with two
    volatility_sd: str = "sample"
    # one window says nothing about change: "tidak_cukup_data", not "rendah" (v2)
    min_windows_for_volatility: int = 2
    thresholds_status: str = "starting values, not yet validated by experts"
    version: str = "temporal-v3"

    def __post_init__(self):
        if self.volatility_sd not in ("sample", "population"):
            raise ValueError("volatility_sd is 'sample' or 'population'")


NOT_ENOUGH = "tidak_cukup_data"


def month_index(date_text) -> int | None:
    """'2026-03-14...' -> 2026*12 + 2. None when the date cannot be read."""
    s = str(date_text or "")
    if len(s) < 7 or not (s[:4].isdigit() and s[5:7].isdigit() and s[4] == "-"):
        return None
    y, m = int(s[:4]), int(s[5:7])
    return y * 12 + (m - 1) if 1 <= m <= 12 and 1990 <= y <= 2100 else None


def _label(m: int) -> str:
    return f"{m // 12:04d}-{m % 12 + 1:02d}"


def make_windows(posting_month: Mapping[str, int], cfg: TemporalConfig) -> list[dict]:
    """Calendar-aligned windows covering every dated posting."""
    months = list(posting_month.values())
    if not months:
        return []
    start = (min(months) // cfg.step_months) * cfg.step_months
    out, k = [], 0
    while start + k * cfg.step_months <= max(months):
        a = start + k * cfg.step_months
        b = a + cfg.window_months
        postings = {p for p, m in posting_month.items() if a <= m < b}
        out.append({"start": _label(a), "end": _label(b - 1), "_a": a, "_b": b,
                    "n_postings": len(postings), "_postings": postings,
                    "included": len(postings) >= cfg.min_postings_per_window})
        k += 1
    return out


def _linregress(y: Sequence[float]) -> tuple[float, float | None, float | None]:
    """(slope per window, two-sided p-value, Durbin-Watson). p is None with
    fewer than 3 points; DW is None with fewer than 4."""
    n = len(y)
    if n < 2:
        return 0.0, None, None
    x = list(range(n))
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx
    resid = [b - (my + slope * (a - mx)) for a, b in zip(x, y)]
    p = None
    if n >= 3:
        sse = sum(r * r for r in resid)
        if sse <= 1e-18:
            p = 0.0 if abs(slope) > 0 else 1.0
        else:
            from scipy import stats
            t = slope / math.sqrt(sse / (n - 2) / sxx)
            p = float(2 * stats.t.sf(abs(t), n - 2))
    dw = None
    if n >= 4 and sum(r * r for r in resid) > 1e-18:
        dw = sum((resid[i] - resid[i - 1]) ** 2 for i in range(1, n)) / sum(r * r for r in resid)
    return slope, p, dw


def benjamini_hochberg(pvalues: Sequence[float | None]) -> list[float | None]:
    """q-values; None stays None."""
    idx = [i for i, p in enumerate(pvalues) if p is not None]
    m = len(idx)
    out: list[float | None] = [None] * len(pvalues)
    prev = 1.0
    for rank, i in zip(range(m, 0, -1), sorted(idx, key=lambda i: pvalues[i], reverse=True)):
        prev = min(prev, pvalues[i] * m / rank)
        out[i] = prev
    return out


def _percentile_rank(values: Sequence[float]) -> list[float]:
    """0..1; ties share the mean rank."""
    n = len(values)
    if n <= 1:
        return [0.5] * n
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        r = (i + j) / 2 / (n - 1)
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return ranks


def load_prior(path: Path | None = None, *, sources: Sequence[str] | None = None,
               checked_only: bool | None = None) -> dict[str, tuple[float, str, str]]:
    """term (lower case) -> (prior 0..1, report skill or domain, source).

    Without a path (temporal-v2) the versioned reference files of `competency.future` are
    read: the terms of the rows marked rising whose source is in `sources` (default: the
    sources that may order, `FutureConfig.sources_in_order`). `checked_only` (default: as
    `FutureConfig.checked_rows_only`, on) leaves out every row that no person has compared
    with its report, as `competency.future` does; up to temporal-v2 they were read. With a path, a file in the
    layout of the pre-approval `future_domains.csv` is read, the prior being the row's trend
    score divided by the largest score in the file. Either way the source is kept, and a
    row that is not rising gives no entry: a listing never lowers."""
    out: dict[str, tuple[float, str, str]] = {}
    if path is None:
        from . import future as F
        reference = F.load_reference()
        wanted = set(F.FutureConfig().sources_in_order if sources is None else sources)
        if checked_only is None:
            checked_only = F.FutureConfig().checked_rows_only
        for link in reference.links:
            row = reference.rows[link.row_id]
            if (link.kind == F.LINK_TERM and row.direction == F.RISING and not row.is_suggestion
                    and row.source in wanted and (row.checked or not checked_only)
                    and (link.term not in out or row.score > out[link.term][0])):
                out[link.term] = (row.score, row.report_skill, row.source)
        return out
    if not Path(path).is_file():
        return {}
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    scores = []
    for r in rows:
        try:
            scores.append(float(r.get("trend_score") or 0))
        except ValueError:
            scores.append(0.0)
    top = max(scores) if scores and max(scores) > 0 else 1.0
    for r, s in zip(rows, scores):
        if s <= 0 or (sources is not None and (r.get("source") or "") not in sources):
            continue
        for term in (r.get("example_terms") or "").split(","):
            t = term.strip().lower()
            if t and (t not in out or s / top > out[t][0]):
                out[t] = (s / top, r.get("future_domain") or "", r.get("source") or "")
    return out


def _clamp01(value) -> float:
    return max(0.0, min(1.0, float(value)))


def persistence_parts(current_shares: Sequence[float], relative_slopes: Sequence[float],
                      priors: Sequence[float | None], cfg: TemporalConfig | None = None
                      ) -> list[dict]:
    """The three parts of the persistence weight for a list of items that were analysed
    together, from the figures a run stored for them: [{"prior", "parts", "weight"}].

    The formula is the one `analyse` applies with `prior_by_item` (a test holds them equal):
    the percentile of the current share and of the relative slope among these items, and
    the prior kept inside 0..1; an item with no prior (None) has no prior part. It lets a
    prior that is computed AFTER a run (the lift of `competency.future`) be put into the
    weight the proposal describes, without running the time analysis again."""
    cfg = cfg or TemporalConfig()
    out = []
    for a, b, p in zip(_percentile_rank(list(current_shares)),
                       _percentile_rank(list(relative_slopes)), priors):
        value = None if p is None else _clamp01(p)
        parts = {"prevalence": cfg.weight_prevalence * a, "trend": cfg.weight_trend * b,
                 "prior": cfg.weight_prior * (value if value is not None else 0.0)}
        out.append({"prior": value, "parts": parts,
                    "weight": parts["prevalence"] + parts["trend"] + parts["prior"]})
    return out


def analyse(items: Mapping[str, set], posting_month: Mapping[str, int],
            cfg: TemporalConfig | None = None, *, labels: Mapping[str, str] | None = None,
            prior: Mapping[str, tuple] | None = None,
            parent: Mapping[str, tuple[str, str]] | None = None,
            prior_by_item: Mapping[str, tuple] | None = None) -> dict:
    """`items[item_id]` = the postings that mention it. `labels` gives a display
    text; `prior` and `parent` are looked up by the lower-cased label.

    `prior_by_item` (temporal-v2): item id -> (prior, source) or (prior, source, report
    skill). It is how a competency gets its prior: the lift `competency.future` aggregated
    from its member skills. The value is kept inside 0..1; an item it does not list, or
    lists with None, has no prior part. When it is given, `prior` is not consulted."""
    cfg, labels, prior, parent = cfg or TemporalConfig(), labels or {}, prior or {}, parent or {}
    windows = make_windows(posting_month, cfg)
    used = [w for w in windows if w["included"]]
    enough = len(used) >= cfg.min_windows_for_trend
    rows = []
    for item, postings in items.items():
        dated = {p for p in postings if p in posting_month}
        if len(dated) < cfg.min_item_postings:
            continue
        shares = [len(dated & w["_postings"]) / w["n_postings"] for w in used]
        slope, p, dw = _linregress(shares) if len(used) >= 2 else (0.0, None, None)
        mean = sum(shares) / len(shares) if shares else 0.0
        dof = len(shares) - (1 if cfg.volatility_sd == "sample" else 0)
        sd = math.sqrt(sum((s - mean) ** 2 for s in shares) / dof) if dof > 0 else 0.0
        rows.append({"item": item, "label": labels.get(item, item), "n_postings": len(dated),
                     "shares": [round(s, 5) for s in shares],
                     "current_share": shares[-1] if shares else 0.0,
                     "slope_per_window": slope,
                     "relative_slope": slope / mean if mean > 0 else 0.0,
                     "p_value": p if enough else None, "durbin_watson": dw,
                     "cv": sd / mean if mean > 0 else 0.0})
    for r, q in zip(rows, benjamini_hochberg([r["p_value"] for r in rows])):
        r["q_value"] = q
        if q is None:
            r["trend"] = "tidak_cukup_data"
        elif q < cfg.fdr_alpha:
            r["trend"] = "menaik" if r["slope_per_window"] > 0 else "menyurut"
        else:
            r["trend"] = "tidak_terdeteksi"
        r["direction"] = ("naik" if r["relative_slope"] > cfg.direction_cut else
                          "turun" if r["relative_slope"] < -cfg.direction_cut else "datar")
    # top-N membership per window
    tops = []
    for k in range(len(used)):
        ranked = sorted(rows, key=lambda r: (-r["shares"][k], r["item"]))[:cfg.top_n]
        tops.append({r["item"] for r in ranked})
    for r in rows:
        member = [r["item"] in t for t in tops]
        r["top_n_changes"] = sum(1 for a, b in zip(member, member[1:]) if a != b)
        r["volatility"] = (NOT_ENOUGH if len(used) < cfg.min_windows_for_volatility else
                           "tinggi" if r["cv"] >= cfg.volatility_cv_high else
                           "sedang" if r["cv"] >= cfg.volatility_cv_medium else "rendah")
    prev_rank = _percentile_rank([r["current_share"] for r in rows])
    trend_rank = _percentile_rank([r["relative_slope"] for r in rows])
    for r, a, b in zip(rows, prev_rank, trend_rank):
        key = r["label"].lower()
        if prior_by_item is not None:
            # temporal-v2: a value per item with its source; not listed = no prior part
            given = prior_by_item.get(r["item"])
            listed = given is not None and given[0] is not None
            value = _clamp01(given[0]) if listed else None
            source = (given[1] if len(given) > 1 else "") if listed else ""
            domain = (given[2] if len(given) > 2 else "") if listed else ""
        else:
            hit = prior.get(key)
            listed = bool(hit)
            # no prior passed, or a label the prior does not know: the neutral value of
            # temporal-v1, the same for all such items
            value = _clamp01(hit[0]) if hit else 0.5
            domain = hit[1] if hit else ""
            source = (hit[2] if len(hit) > 2 else "") if hit else ""
        r["prior"] = value
        r["prior_domain"] = domain
        r["prior_source"] = source
        r["prior_matched"] = listed
        parts = {"prevalence": cfg.weight_prevalence * a, "trend": cfg.weight_trend * b,
                 "prior": cfg.weight_prior * (value if value is not None else 0.0)}
        r["persistence_parts"] = parts
        r["persistence_weight"] = parts["prevalence"] + parts["trend"] + parts["prior"]
        node = parent.get(key)
        if r["volatility"] == "tinggi" and node:
            r["recommend_at"] = {"level": "parent", "node": node[1], "code": node[0],
                                 "example": r["label"]}
        else:
            r["recommend_at"] = {"level": "specific", "node": r["label"],
                                 "anchored": bool(node)}
    rows.sort(key=lambda r: (-r["persistence_weight"], r["item"]))
    turnover = [{"from": used[k]["start"], "to": used[k + 1]["start"],
                 "top_n_turnover": 1 - len(tops[k] & tops[k + 1]) / max(1, len(tops[k] | tops[k + 1]))}
                for k in range(len(tops) - 1)]
    return {
        "notice": NOTICE, "config": asdict(cfg),
        "adequacy": "memadai" if enough else "eksploratif",
        "adequacy_reason": (f"{len(used)} windows with at least {cfg.min_postings_per_window} "
                            f"postings; {cfg.min_windows_for_trend} are needed for a trend"),
        "trend_test_note": ("with three or four windows a trend test has almost no power: "
                            "'tidak_terdeteksi' means 'cannot tell', not 'stable'"
                            if len(used) < 6 else ""),
        "windows": [{k: v for k, v in w.items() if not k.startswith("_")} for w in windows],
        "n_dated_postings": len(posting_month), "n_items_analysed": len(rows),
        "n_items_too_rare": len(items) - len(rows),
        "trend_counts": _count(rows, "trend"), "volatility_counts": _count(rows, "volatility"),
        "n_prior_matched": sum(r["prior_matched"] for r in rows),
        "prior": ("per item, with its source (temporal-v2)" if prior_by_item is not None else
                  "looked up by label" if prior else
                  "none passed: the prior part is the same constant for every item and "
                  "orders nothing"),
        "n_recommended_at_parent": sum(r["recommend_at"]["level"] == "parent" for r in rows),
        "top_n_turnover": turnover, "items": rows,
    }


def ladder_technologies(competencies: Sequence[dict], postings_of: Mapping[str, set],
                        posting_month: Mapping[str, int], key_of, *,
                        cfg: TemporalConfig | None = None,
                        parent: Mapping[str, tuple[str, str]] | None = None) -> dict:
    """The abstraction ladder of proposal §3.3.4 on the tools listed beside each competency:
    a tool whose share swings strongly between the windows is recommended at the level of its
    parent group, with the tool as the example; any other keeps its own name.

    `postings_of[key]` are the postings of one technology in the run, `key_of(text)` its key.
    Written into each `evidence.technologies` entry (`volatility`, `recommend_at`), in place;
    a tool too rare to be analysed gets neither. It changes no statement, status or order."""
    names: dict[str, str] = {}
    for c in competencies:
        for t in (c.get("evidence") or {}).get("technologies") or ():
            names.setdefault(key_of(t["text"]), t["text"])
    items = {k: postings_of[k] for k in names if postings_of.get(k)}
    r = analyse(items, posting_month, cfg, labels=names,
                parent=esco_parents() if parent is None else parent)
    by = {x["item"]: x for x in r["items"]}
    n_parent = n_volatile = 0
    for c in competencies:
        for t in (c.get("evidence") or {}).get("technologies") or ():
            x = by.get(key_of(t["text"]))
            if x is not None:
                t["volatility"], t["recommend_at"] = x["volatility"], x["recommend_at"]
                n_volatile += x["volatility"] == "tinggi"
                n_parent += x["recommend_at"]["level"] == "parent"
    return {"n_technologies": len(names), "n_analysed": len(by),
            "volatility_counts": r["volatility_counts"],
            "n_technologies_recommended_at_parent": r["n_recommended_at_parent"],
            "n_mentions_volatile": n_volatile, "n_mentions_recommended_at_parent": n_parent}


def _count(rows, key) -> dict:
    out: dict[str, int] = {}
    for r in rows:
        out[r[key]] = out.get(r[key], 0) + 1
    return out


def rank_stability(share_rows: Sequence[Sequence[float]], top_ks: Sequence[int] = (20, 50, 100)
                   ) -> dict:
    """How stable is the ranking from one window to the next?

    `share_rows[i]` = the shares of item i in each window. For every pair of
    consecutive windows: Spearman's rank correlation of the shares over all
    items, and for each k the overlap (Jaccard) of the two top-k lists. This is
    the proposal's "kesamaan peringkat dan keanggotaan daftar kompetensi
    teratas" across time windows, for a FIXED set of items. It does not measure
    whether the items themselves would be formed again from another window's
    data; that needs the pipeline run separately per window.
    """
    rows = [list(r) for r in share_rows if r]
    n_windows = min((len(r) for r in rows), default=0)
    out = {"n_items": len(rows), "n_windows": n_windows, "pairs": []}
    if len(rows) < 3 or n_windows < 2:
        return out
    from scipy import stats
    for w in range(n_windows - 1):
        a, b = [r[w] for r in rows], [r[w + 1] for r in rows]
        rho = stats.spearmanr(a, b).statistic
        pair = {"from_window": w, "to_window": w + 1,
                "spearman": None if rho != rho else float(rho), "top_k_jaccard": {}}
        for k in top_ks:
            if k > len(rows):
                continue
            ta = set(sorted(range(len(rows)), key=lambda i: (-a[i], i))[:k])
            tb = set(sorted(range(len(rows)), key=lambda i: (-b[i], i))[:k])
            pair["top_k_jaccard"][str(k)] = len(ta & tb) / len(ta | tb)
        out["pairs"].append(pair)
    rhos = [p["spearman"] for p in out["pairs"] if p["spearman"] is not None]
    out["mean_spearman"] = sum(rhos) / len(rhos) if rhos else None
    return out


def aggregate(member_weights: Sequence[tuple[float, float]]) -> dict:
    """A competency's weight from its member skills: (weight, prevalence) pairs.
    The proposal leaves the rule open ("nilai maksimum atau rerata berbobot
    prevalensi"); both are reported and the choice is recorded by the caller."""
    if not member_weights:
        return {"max": None, "prevalence_weighted_mean": None}
    total = sum(p for _, p in member_weights)
    return {"max": max(w for w, _ in member_weights),
            "prevalence_weighted_mean": (sum(w * p for w, p in member_weights) / total
                                         if total > 0 else None)}


def esco_parents(lexicon_version: str = CHAIN_LEXICON) -> dict[str, tuple[str, str]]:
    from fivetag.lexicon import LEXICON_ROOT
    path = LEXICON_ROOT / lexicon_version / "ESCO_ICT.tsv"
    out: dict[str, tuple[str, str]] = {}
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                out[r["name"].lower()] = (r["parent_code"], r["parent_title"])
    return out


def write(result: dict, out_dir: Path, name: str = "temporal") -> Path:
    out_dir = Path(out_dir).resolve()
    if GS_DIR.resolve() in out_dir.parents:
        raise ValueError("temporal output must not be written under DATA/gold_standard/")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False),
                                          encoding="utf-8")
    labels = [f"{w['start']}..{w['end']}" for w in result["windows"] if w["included"]]
    with (out_dir / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "n_postings", *[f"share {x}" for x in labels], "direction",
                    "trend_test", "q_value", "volatility", "cv", "persistence_weight",
                    "prior_domain", "recommend_at", "example"])
        for r in result["items"]:
            rec = r["recommend_at"]
            w.writerow([r["label"], r["n_postings"], *[f"{s:.4f}" for s in r["shares"]],
                        r["direction"], r["trend"],
                        "" if r["q_value"] is None else f"{r['q_value']:.3f}", r["volatility"],
                        f"{r['cv']:.2f}", f"{r['persistence_weight']:.3f}", r["prior_domain"],
                        rec["node"], rec.get("example", "")])
    return out_dir / f"{name}.json"


def posting_months(gs_dir: Path = GS_DIR, only_stratum: str | None = None) -> dict[str, int]:
    """posting id -> month, through the hold-back guard (holdback-v1): a posting of
    the held-back window has no month in any development time analysis."""
    from governance import holdback as HB
    df = HB.read_pool(["posting_id", "date_posted", "stratum"], gs_dir=gs_dir,
                      where="competency.temporal.posting_months").drop_duplicates("posting_id")
    if only_stratum:
        df = df[df["stratum"] == only_stratum]
    out = {}
    for pid, d in zip(df["posting_id"], df["date_posted"]):
        m = month_index(d)
        if m is not None:
            out[str(pid)] = m
    return out


def run_pool(tag: str, tags: Sequence[str] = ("TT",), only_stratum: str | None = None,
             lexicon: str = CHAIN_LEXICON, cfg: TemporalConfig | None = None,
             log=print) -> dict:
    """Skill-level time analysis over the WHOLE sentence pool with the rule
    extractor. No grouping is needed at this level, so every dated posting is
    used."""
    import pandas as pd
    from fivetag.e0_rules import E0Rules
    from .evidence import canonical_key
    from governance import holdback as HB
    months = posting_months(only_stratum=only_stratum)
    df = HB.read_pool(["posting_id", "sentence_text"], gs_dir=GS_DIR,
                      where="competency.temporal.run_pool")
    df = df[df["posting_id"].isin(set(months))]
    log(f"{len(df)} sentences from {len(months)} dated postings"
        + (f" (stratum {only_stratum})" if only_stratum else ""))
    extractor = E0Rules(version=lexicon)
    wanted = set(tags)
    all_items: dict[str, dict[str, set]] = {t: {} for t in tags}
    all_surface: dict[str, dict[str, dict[str, int]]] = {t: {} for t in tags}
    for pid, text in zip(df["posting_id"], df["sentence_text"]):      # one pass for every tag
        for p in extractor.extract(text):
            if p.label in wanted:
                key = canonical_key(p.text, p.label)
                if key:
                    all_items[p.label].setdefault(key, set()).add(str(pid))
                    forms = all_surface[p.label].setdefault(key, {})
                    forms[p.text] = forms.get(p.text, 0) + 1
    out = {}
    for tag_code in tags:
        items, surface = all_items[tag_code], all_surface[tag_code]
        labels = {k: max(sorted(v), key=lambda s: v[s]) for k, v in surface.items()}
        # temporal-v2: the prior per item with its source, from the versioned reference
        # files; a skill they do not list has no prior part (it had 0.5 under temporal-v1)
        known = load_prior()
        by_item = {k: (known[labels[k].lower()][0], known[labels[k].lower()][2],
                       known[labels[k].lower()][1])
                   for k in items if labels.get(k, k).lower() in known}
        result = analyse(items, months, cfg, labels=labels, prior_by_item=by_item,
                         parent=esco_parents())
        result["evidence_source"] = (f"E0 rules, lexicon {lexicon}, whole pool"
                                     + (f", stratum {only_stratum}" if only_stratum else ""))
        result["tag"] = tag_code
        write(result, OUT_ROOT / tag, f"temporal_{tag_code}")
        out[tag_code] = result
        log(f"{tag_code}: {result['n_items_analysed']} items analysed, adequacy "
            f"{result['adequacy']}, trend {result['trend_counts']}, volatility "
            f"{result['volatility_counts']}")
    return out


def main() -> None:
    import argparse
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="name of the output folder")
    ap.add_argument("--tags", nargs="+", default=["TT"], help="which of TT KN SS WB SH")
    ap.add_argument("--stratum", default=None, help="indonesia | asean | oecd")
    ap.add_argument("--lexicon", default=CHAIN_LEXICON)
    args = ap.parse_args()
    results = run_pool(args.tag, args.tags, args.stratum, args.lexicon)
    for tag_code, r in results.items():
        print(f"\n{r['notice']}\n{tag_code}: windows " + ", ".join(
            f"{w['start']}..{w['end']} n={w['n_postings']}{'' if w['included'] else ' (left out)'}"
            for w in r["windows"]))
        for row in r["items"][:12]:
            print(f"  {row['label'][:28]:<28} shares {row['shares']}  {row['direction']:<5} "
                  f"vol {row['volatility']:<6} weight {row['persistence_weight']:.2f}")
    print(f"\n-> {OUT_ROOT / args.tag}")


if __name__ == "__main__":
    main()
