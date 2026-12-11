"""Robustness of the competency list (the plan, Workstream G: "robustness
(temporal/country holdout, ablations via stability pack)").

`scripts/build_stability_ablation_pack.py` reads only the old v2 chain; this is
its core (top-K overlap, rank agreement between runs) for the five-tag chain,
plus the time check the proposal asks of the persistence weight (§3.3.4).

Until the extractor is measured on the gold standard and the real corpus is in,
every number here is a REHEARSAL of the method on an engineering run (EXP-036).

compare   one run against another: the same chain on one country group
          (`--stratum`), or with one setting changed. Competencies are paired by
          the phrases they are made of, an identical statement only when it is
          unique in both runs (`profile.match_detail`), and, for runs over the same
          corpus, also by the sentences their evidence comes from.
time      does the persistence weight computed on the earlier windows predict the
          next window's share of postings better than the current share alone?
          On all dated postings, and on Indeed alone. Every posting in the pool is
          dated, but the newer platforms enter only in the last window, and the
          windows are the collection rounds (different countries, query lists and
          platforms), so the check is reported with each window's composition and
          with what a world in which nothing changes gives (`no_change_null`).

Version 2 (2026-11-21) follows two independent reviews of version 1 (EXP-036):
statement-only pairing restricted, candidates include "siap ditelaah formal",
the time check divides by every posting of the run like the chain does, and it
reports the trend against the next CHANGE, the window composition and the null.

    python -m competency.robustness compare --base RUN --other RUN [RUN ...] [--out F]
    python -m competency.robustness time --run RUN [--stratum S] [--out F]
    python -m competency.robustness window --held GROUP=RUN ... --comparison GROUP=RUN ...

window    the report of the single opening of the held-back window (holdback-v1,
          docs/experiments/PREREG_temporal_holdback.md): top-K 20 and 50 and the
          Spearman correlation between the held-back window and the comparison window,
          per country group, Indonesia first, with the posting count and the country
          and platform mix of each; no pass mark; exploratory below 200 postings.
          Refused before the opening. TOP_KS above is not changed by it.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Mapping, Sequence

from . import WORKING_STATUSES
from .profile import MATCH_JACCARD, match_detail

ROBUSTNESS_VERSION = "robustness-v2"
TOP_KS = (25, 50, 100)
# the working list: a review candidate or above, and (contract-v3) a competency that
# waits only for the corpus to be declared valid
CANDIDATE_STATUSES = WORKING_STATUSES


def load_competencies(run_dir: Path) -> list[dict]:
    comps = json.loads((Path(run_dir) / "competencies.json").read_text(encoding="utf-8"))
    return comps["competencies"] if isinstance(comps, dict) else comps


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Rank correlation with average ranks for ties; None below 3 pairs."""
    n = len(x)
    if n != len(y):
        raise ValueError(f"spearman: {n} values against {len(y)}")
    if n < 3:
        return None

    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    a, b = ranks(list(x)), ranks(list(y))
    ma, mb = sum(a) / n, sum(b) / n
    cov = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    va = sum((p - ma) ** 2 for p in a) ** 0.5
    vb = sum((q - mb) ** 2 for q in b) ** 0.5
    return round(cov / (va * vb), 4) if va and vb else None


def level_mix(comps: Sequence[dict]) -> dict[str, dict]:
    """Per cognitive level: the number of competencies, and the posting-weighted
    share (a posting counts once for every competency it supports)."""
    n: dict[str, int] = {}
    tot: dict[str, float] = {}
    for c in comps:
        code = (c.get("cognitive") or {}).get("code") or "none"
        n[code] = n.get(code, 0) + 1
        tot[code] = tot.get(code, 0) + c["n_postings"]
    s = sum(tot.values()) or 1
    return {"competencies": dict(sorted(n.items())),
            "posting_weighted_share": {k: round(v / s, 4) for k, v in sorted(tot.items())}}


def _sentence_ids(c: dict) -> set[str]:
    return {e.rsplit(":", 2)[0] for e in (c.get("evidence") or {}).get("evidence_ids", [])}


def match_by_sentences(base: Sequence[dict], other: Sequence[dict],
                       threshold: float = MATCH_JACCARD) -> dict[str, str]:
    """other id -> base id, by the Jaccard of the sentences the evidence comes from
    (runs over the same corpus only): immune to renaming and to changed span
    boundaries. Best overlaps first."""
    index: dict[str, list[int]] = {}
    b_sets = [_sentence_ids(b) for b in base]
    for i, s in enumerate(b_sets):
        for sid in s:
            index.setdefault(sid, []).append(i)
    pairs = []
    for o in other:
        os_ = _sentence_ids(o)
        shared: dict[int, int] = {}
        for sid in os_:
            for i in index.get(sid, ()):
                shared[i] = shared.get(i, 0) + 1
        for i, k in shared.items():
            j = k / (len(os_) + len(b_sets[i]) - k)
            if j >= threshold:
                pairs.append((-j, -k, o["competency_id"], base[i]["competency_id"]))
    out, used = {}, set()
    for _j, _k, o_id, b_id in sorted(pairs):
        if o_id not in out and b_id not in used:
            out[o_id] = b_id
            used.add(b_id)
    return out


def _is_candidate(c: dict) -> bool:
    return c["contract"]["status"] in CANDIDATE_STATUSES


def compare(base: Sequence[dict], other: Sequence[dict], top_ks: Sequence[int] = TOP_KS) -> dict:
    """How far `other` reproduces `base`'s list of review candidates (top-K by share
    of postings among candidates). Shares, not counts, so runs over corpora of
    different sizes compare."""
    detail = match_detail(base, other)                 # other id -> (base id, j, how)
    o_by = {c["competency_id"]: c for c in other}
    b_cand = sorted((c for c in base if _is_candidate(c)),
                    key=lambda c: (-c["share_of_postings"], c["competency_id"]))
    o_cand = sorted((c for c in other if _is_candidate(c)),
                    key=lambda c: (-c["share_of_postings"], c["competency_id"]))

    def summary(base_to_other: dict[str, str]) -> dict:
        found = [c for c in b_cand if c["competency_id"] in base_to_other]
        res = {"base_candidates_found": round(len(found) / max(1, len(b_cand)), 4),
               "base_candidates_found_as_candidates": round(sum(
                   1 for c in found if _is_candidate(o_by[base_to_other[c["competency_id"]]]))
                   / max(1, len(b_cand)), 4),
               "top_k_overlap": {}}
        for k in top_ks:
            top_o = {c["competency_id"] for c in o_cand[:k]}
            hits = sum(1 for c in b_cand[:k] if base_to_other.get(c["competency_id"]) in top_o)
            res["top_k_overlap"][str(k)] = round(hits / max(1, min(k, len(b_cand))), 4)
        both = [(c["share_of_postings"], o_by[base_to_other[c["competency_id"]]]["share_of_postings"])
                for c in found if _is_candidate(o_by[base_to_other[c["competency_id"]]])]
        res["spearman_shares_candidate_pairs"] = spearman([p[0] for p in both], [p[1] for p in both])
        res["n_candidate_pairs"] = len(both)
        top50 = [(c["share_of_postings"], o_by[base_to_other[c["competency_id"]]]["share_of_postings"])
                 for c in b_cand[:50] if c["competency_id"] in base_to_other]
        res["spearman_shares_base_top50_paired"] = spearman([p[0] for p in top50],
                                                            [p[1] for p in top50])
        res["n_base_top50_paired"] = len(top50)
        return res

    by_phrases = {b: o for o, (b, _j, how) in detail.items() if how == "phrases"}
    out = {"n_competencies": [len(base), len(other)],
           "n_candidates": [len(b_cand), len(o_cand)],
           "n_paired": len(detail),
           "n_paired_by_statement_only": sum(1 for _b, _j, how in detail.values()
                                             if how == "statement"),
           "level_mix": [level_mix(b_cand), level_mix(o_cand)],
           "paired_by_phrases_or_unique_statement": summary(
               {b: o for o, (b, _j, _how) in detail.items()}),
           "paired_by_phrases_only": summary(by_phrases)}
    if any(_sentence_ids(c) for c in base) and any(_sentence_ids(c) for c in other):
        out["paired_by_evidence_sentences"] = summary(
            {b: o for o, b in match_by_sentences(base, other).items()})
    return out


def _postings(c: dict) -> set[str]:
    return {e.split("#")[0] for e in (c.get("evidence") or {}).get("evidence_ids", [])}


def compare_within(base: Sequence[dict], part: Sequence[dict], part_postings: set[str],
                   top_ks: Sequence[int] = TOP_KS, threshold: float = MATCH_JACCARD) -> dict:
    """A run on one part of the corpus (one country group) against the whole-corpus
    run, seen through the same postings. A Jaccard between a part family and a
    whole family is about the part's share of the corpus, so it pairs almost nothing
    (EXP-036, first attempt); here a part competency is paired with the whole-run
    competency that holds most of its evidence sentences (containment >= threshold,
    one-to-one, best first), and each whole-run competency's share is recomputed
    within the part's postings."""
    n = max(1, len(part_postings))
    within = {c["competency_id"]: len(_postings(c) & part_postings) / n for c in base}
    index: dict[str, list[int]] = {}
    b_sets = [_sentence_ids(b) for b in base]
    for i, s in enumerate(b_sets):
        for sid in s:
            index.setdefault(sid, []).append(i)
    pairs = []
    for o in part:
        s_o = _sentence_ids(o)
        shared: dict[int, int] = {}
        for sid in s_o:
            for i in index.get(sid, ()):
                shared[i] = shared.get(i, 0) + 1
        for i, k in shared.items():
            if s_o and k / len(s_o) >= threshold:
                pairs.append((-k / len(s_o), -k, o["competency_id"], base[i]["competency_id"]))
    part_to_base, used = {}, set()
    for _c, _k, o_id, b_id in sorted(pairs):
        if o_id not in part_to_base and b_id not in used:
            part_to_base[o_id] = b_id
            used.add(b_id)
    base_to_part = {b: o for o, b in part_to_base.items()}
    p_by = {c["competency_id"]: c for c in part}
    b_cand = sorted((c for c in base if _is_candidate(c)),
                    key=lambda c: (-within[c["competency_id"]], c["competency_id"]))
    p_cand = sorted((c for c in part if _is_candidate(c)),
                    key=lambda c: (-c["share_of_postings"], c["competency_id"]))
    out = {"n_competencies": [len(base), len(part)], "n_candidates": [len(b_cand), len(p_cand)],
           "n_part_postings": len(part_postings), "n_paired": len(part_to_base),
           "part_candidates_inside_a_whole_run_competency": round(
               sum(1 for c in p_cand if c["competency_id"] in part_to_base) / max(1, len(p_cand)), 4),
           "part_candidates_inside_a_whole_run_candidate": round(
               sum(1 for c in p_cand if c["competency_id"] in part_to_base
                   and _is_candidate(next(b for b in base if b["competency_id"]
                                          == part_to_base[c["competency_id"]])))
               / max(1, len(p_cand)), 4),
           "top_k_overlap_within_the_part": {}}
    for k in top_ks:
        top_p = {c["competency_id"] for c in p_cand[:k]}
        hits = sum(1 for c in b_cand[:k] if base_to_part.get(c["competency_id"]) in top_p)
        out["top_k_overlap_within_the_part"][str(k)] = round(hits / max(1, min(k, len(b_cand))), 4)
    both = [(within[c["competency_id"]], p_by[base_to_part[c["competency_id"]]]["share_of_postings"])
            for c in b_cand if c["competency_id"] in base_to_part
            and _is_candidate(p_by[base_to_part[c["competency_id"]]])]
    out["spearman_within_shares_candidate_pairs"] = spearman([p[0] for p in both],
                                                             [p[1] for p in both])
    out["n_candidate_pairs"] = len(both)
    out["level_mix"] = [level_mix(b_cand), level_mix(p_cand)]
    return out


def between_parts(base: Sequence[dict], parts: Mapping[str, set[str]], top_k: int = 50) -> dict:
    """How differently the parts (country groups) ask for the whole run's candidates:
    rank agreement of their within-part shares and the overlap of their top lists.
    A description of the market in this corpus, not a robustness figure."""
    cand = [c for c in base if _is_candidate(c)]
    shares = {name: {c["competency_id"]: len(_postings(c) & ps) / max(1, len(ps)) for c in cand}
              for name, ps in parts.items()}
    names = sorted(parts)
    out = {"n_candidates": len(cand), "pairs": {}}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ids = [c["competency_id"] for c in cand]
            top_a = set(sorted(ids, key=lambda x: (-shares[a][x], x))[:top_k])
            top_b = set(sorted(ids, key=lambda x: (-shares[b][x], x))[:top_k])
            out["pairs"][f"{a} vs {b}"] = {
                "spearman_within_shares": spearman([shares[a][x] for x in ids],
                                                   [shares[b][x] for x in ids]),
                f"top_{top_k}_overlap": round(len(top_a & top_b) / top_k, 4)}
    return out


# --------------------------------------------------------------------- time
def _precision_at(pred: Mapping[str, float], truth: Mapping[str, float], k: int) -> float:
    top_p = sorted(pred, key=lambda i: (-pred[i], i))[:k]
    top_t = set(sorted(truth, key=lambda i: (-truth[i], i))[:k])
    return round(sum(1 for i in top_p if i in top_t) / max(1, min(k, len(top_p))), 4)


def _scores(full: dict, before: dict, top_ks: Sequence[int]) -> dict:
    truth = {r["item"]: r["shares"][-1] for r in full["items"]}
    rows = [r for r in before["items"] if r["item"] in truth]
    ids = [r["item"] for r in rows]
    t = [truth[i] for i in ids]
    weight = [r["persistence_weight"] for r in rows]
    current = [r["current_share"] for r in rows]
    slope = [r["relative_slope"] for r in rows]
    out = {"n_items": len(ids),
           "spearman_with_the_next_share": {
               "persistence_weight": spearman(weight, t),
               "current_share": spearman(current, t),
               "trend_alone": spearman(slope, t)},
           # the direct test of "what rose kept rising": the trend against the next
           # CHANGE; under pure noise regression to the mean makes it negative
           "spearman_trend_with_the_next_change": spearman(
               slope, [a - b for a, b in zip(t, current)]),
           "top_k_precision": {}}
    tr = dict(zip(ids, t))
    for k in top_ks:
        out["top_k_precision"][str(k)] = {
            "persistence_weight": _precision_at(dict(zip(ids, weight)), tr, k),
            "current_share": _precision_at(dict(zip(ids, current)), tr, k)}
    return out


def _composition(postings: set, meta: Mapping[str, Mapping[str, str]], field: str) -> dict:
    counts: dict[str, int] = {}
    for p in postings:
        v = (meta.get(p) or {}).get(field) or "?"
        counts[v] = counts.get(v, 0) + 1
    n = sum(counts.values()) or 1
    return {k: round(v / n, 3) for k, v in sorted(counts.items(), key=lambda kv: -kv[1])}


def time_check(items: Mapping[str, set], posting_month: Mapping[str, int], cfg=None,
               top_ks: Sequence[int] = (20, 50), meta: Mapping[str, Mapping[str, str]] | None = None,
               n_null: int = 0, seed: int = 36) -> dict:
    """Cut the last included window off, compute the persistence weight on what is
    left, and ask how well it ranks the items by their share in the window cut
    off, against the current share alone and the trend alone. `posting_month` must
    hold every posting of the run (the chain's denominators), not only those that
    carry evidence. With `n_null`, also what the same check gives when nothing
    changes (see no_change_null)."""
    from . import temporal as T
    cfg = cfg or T.TemporalConfig()
    if cfg.step_months < cfg.window_months:
        return {"evaluable": False, "reason": "overlapping windows: the window that straddles "
                                              "the cut would be truncated"}
    windows = T.make_windows(posting_month, cfg)
    used = [w for w in windows if w["included"]]
    if len(used) < cfg.min_windows_for_trend + 1:
        return {"evaluable": False, "reason": f"{len(used)} windows; the check needs "
                                              f"{cfg.min_windows_for_trend + 1}"}
    i_first, i_last = windows.index(used[0]), windows.index(used[-1])
    if any(not w["included"] for w in windows[i_first:i_last + 1]):
        return {"evaluable": False, "reason": "an excluded window lies between the included "
                                              "ones: the predicted window is not the next one"}
    full = T.analyse(items, posting_month, cfg)
    cut = used[-1]["_a"]
    early = {p: m for p, m in posting_month.items() if m < cut}
    before = T.analyse(items, early, cfg)
    out = {"evaluable": True,
           "forecast_origin": f"{used[-2]['start']} -> {used[-1]['start']} (one origin)",
           "windows_used_to_predict": [{"start": w["start"], "n_postings": w["n_postings"]}
                                       for w in used[:-1]],
           "window_predicted": {"start": used[-1]["start"], "n_postings": used[-1]["n_postings"]},
           "windows_in_the_slope": "with three windows the least-squares slope is (last - first) / 2: "
                                   "the middle window enters only the mean that scales it",
           **_scores(full, before, top_ks)}
    if meta:
        out["composition"] = {w["start"]: {f: _composition(w["_postings"], meta, f)
                                           for f in ("site", "stratum", "batch")}
                              for w in used}
    if n_null:
        out["no_change_null"] = no_change_null(items, posting_month, cfg, n_null, seed, top_ks)
    return out


def no_change_null(items: Mapping[str, set], posting_month: Mapping[str, int], cfg,
                   n_sims: int = 100, seed: int = 36, top_ks: Sequence[int] = (20, 50)) -> dict:
    """The check on simulated data in which nothing changes: each item keeps one
    share in every window (its share over the included windows), and its postings
    in each window are drawn at random with that share from the real window sizes.
    A result inside this range is what sampling noise alone produces."""
    from . import temporal as T
    used = [w for w in T.make_windows(posting_month, cfg) if w["included"]]
    pool = set().union(*(w["_postings"] for w in used))
    months = {p: posting_month[p] for p in pool}
    lists = [sorted(w["_postings"]) for w in used]
    share = {i: len(ps & pool) / len(pool) for i, ps in items.items()}
    share = {i: s for i, s in share.items() if s > 0}
    cut = used[-1]["_a"]
    early = {p: m for p, m in months.items() if m < cut}
    rng = random.Random(seed)
    runs = []
    for _ in range(n_sims):
        fake = {}
        for i, s in share.items():
            chosen: set = set()
            for lst in lists:
                chosen.update(rng.sample(lst, rng.binomialvariate(len(lst), s)))
            fake[i] = chosen
        runs.append(_scores(T.analyse(fake, months, cfg), T.analyse(fake, early, cfg), top_ks))

    def band(get):
        v = sorted(x for x in (get(r) for r in runs) if x is not None)
        if not v:
            return None
        q = lambda f: v[min(len(v) - 1, int(f * len(v)))]   # noqa: E731
        return {"mean": round(sum(v) / len(v), 4), "p2_5": q(0.025), "p97_5": q(0.975)}
    sp = "spearman_with_the_next_share"
    res = {"n_sims": n_sims, "seed": seed,
           "persistence_weight": band(lambda r: r[sp]["persistence_weight"]),
           "current_share": band(lambda r: r[sp]["current_share"]),
           "trend_alone": band(lambda r: r[sp]["trend_alone"]),
           "gap_current_minus_weight": band(
               lambda r: None if None in (r[sp]["current_share"], r[sp]["persistence_weight"])
               else round(r[sp]["current_share"] - r[sp]["persistence_weight"], 4)),
           "trend_with_the_next_change": band(lambda r: r["spearman_trend_with_the_next_change"])}
    return res


# --------------------------------------------------------------------- hold-back window
def _group_order(names) -> list[str]:
    """Indonesia first, the other country groups, then all postings together
    (PREREG_temporal_holdback.md §2: "per country group, Indonesia first, and for all
    postings together")."""
    names = list(names)
    head = [n for n in ("indonesia",) if n in names]
    tail = [n for n in ("all",) if n in names]
    return head + sorted(n for n in names if n not in head + tail) + tail


def window_comparison(held: Mapping[str, Sequence[dict]],
                      comparison: Mapping[str, Sequence[dict]],
                      held_postings: Mapping[str, set],
                      comparison_postings: Mapping[str, set],
                      meta: Mapping[str, Mapping[str, str]], cfg=None,
                      require_opened: bool = True) -> dict:
    """The report of the single opening of the held-back window (holdback-v1, §2):
    the frozen configuration run, unchanged, on the held-back window and on the last
    development window, per country group. For each group: the share of the top-K
    competencies of one window formed again in the other (K from the registration,
    20 and 50; both directions), the Spearman correlation of demand shares over the
    paired competencies, and beside them the number of postings and the country and
    platform mix of each window. There is NO pass mark (§4). Fewer postings in the
    held-back window than the floor (200, all groups together) makes the whole result
    exploratory. Refuses before the window is opened and when a group lacks a run."""
    from governance import holdback as HB
    cfg = cfg or HB.DEFAULT
    if require_opened and not HB.is_opened(cfg):
        raise HB.HoldbackRefusal("refusing: the held-back window has not been opened; the "
                                 "window comparison is the report of that one opening")
    groups = set(held) | set(comparison)
    missing = sorted(g for g in groups if g not in held or g not in comparison
                     or g not in held_postings or g not in comparison_postings)
    if missing:
        raise HB.HoldbackRefusal(f"refusing: no pair of runs (and postings) for {missing}; "
                                 f"each group is read on both windows")
    top_ks = tuple(int(k) for k in cfg.top_k)
    n_window = len(held_postings["all"]) if "all" in held_postings else len(
        set().union(*held_postings.values()) if held_postings else set())
    out = {"version": ROBUSTNESS_VERSION, "holdback_version": cfg.version,
           "held_back_window": [cfg.window_start, cfg.window_end],
           "comparison_window": [cfg.comparison_start, cfg.comparison_end],
           "top_k": list(top_ks), "pass_mark": cfg.stability_pass_mark,
           "n_postings_held_back_window": n_window,
           "min_postings_in_window": cfg.min_postings_in_window,
           "exploratory": n_window < cfg.min_postings_in_window,
           "note": ("no pass mark between windows: part of any change is the market itself "
                    "(PREREG_temporal_holdback.md §4); read the overlap against the mix"),
           "groups": {}}
    for g in _group_order(groups):
        hp, cp = set(map(str, held_postings[g])), set(map(str, comparison_postings[g]))
        out["groups"][g] = {
            "n_postings": {"held_back": len(hp), "comparison": len(cp)},
            "country_mix": {"held_back": _composition(hp, meta, "country_iso"),
                            "comparison": _composition(cp, meta, "country_iso")},
            "platform_mix": {"held_back": _composition(hp, meta, "site"),
                             "comparison": _composition(cp, meta, "site")},
            "comparison_window_formed_again_in_held_back": compare(
                comparison[g], held[g], top_ks),
            "held_back_window_formed_again_in_comparison": compare(
                held[g], comparison[g], top_ks),
        }
    return out


def run_items(run_dir: Path) -> dict[str, set]:
    """competency id -> the postings its evidence comes from."""
    return {c["competency_id"]: {e.split("#")[0] for e in c["evidence"]["evidence_ids"]}
            for c in load_competencies(Path(run_dir))}


def _guard(out: Path) -> Path:
    out = Path(out).resolve()
    if "gold_standard" in out.parts:
        raise SystemExit("refusing to write robustness output under DATA/gold_standard/")
    return out


def main(argv=None) -> int:
    import argparse
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--base", required=True)
    c.add_argument("--other", nargs="+", required=True)
    c.add_argument("--out", default=None)
    w = sub.add_parser("within", help="runs on one country group each, against the whole run")
    w.add_argument("--base", required=True)
    w.add_argument("--part", nargs="+", required=True, help="STRATUM=RUN, e.g. indonesia=DATA/...")
    w.add_argument("--out", default=None)
    hw = sub.add_parser("window", help="the opening of the held-back window (holdback-v1): "
                                       "runs on the held-back and the comparison window")
    hw.add_argument("--held", nargs="+", required=True, help="GROUP=RUN (indonesia, asean, "
                                                             "oecd, all)")
    hw.add_argument("--comparison", nargs="+", required=True, help="GROUP=RUN")
    hw.add_argument("--out", default=None)
    t = sub.add_parser("time")
    t.add_argument("--run", required=True)
    t.add_argument("--stratum", default=None, help="the run's country group, if it has one")
    t.add_argument("--null", type=int, default=100, help="simulations of the no-change null")
    t.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "compare":
        base = load_competencies(Path(args.base))
        result = {"version": ROBUSTNESS_VERSION, "base": str(Path(args.base)),
                  "comparisons": {str(Path(o)): compare(base, load_competencies(Path(o)))
                                  for o in args.other}}
    elif args.cmd == "within":
        import pandas as pd
        from .pipeline import GS_DIR
        base = load_competencies(Path(args.base))
        pool = pd.read_parquet(GS_DIR / "sentence_pool.parquet",
                               columns=["posting_id", "stratum"]).drop_duplicates("posting_id")
        parts = {}
        result = {"version": ROBUSTNESS_VERSION, "base": str(Path(args.base)), "within": {}}
        for spec in args.part:
            name, _, run = spec.partition("=")
            postings = {str(p) for p, s in zip(pool["posting_id"], pool["stratum"]) if s == name}
            parts[name] = postings
            result["within"][name] = {"run": str(Path(run)), **compare_within(
                base, load_competencies(Path(run)), postings)}
        result["between_parts"] = between_parts(base, parts)
    elif args.cmd == "window":
        from governance import holdback as HB
        from .pipeline import GS_DIR

        def runs(specs):
            return {g: Path(r) for g, _, r in (s.partition("=") for s in specs)}
        h, c = runs(args.held), runs(args.comparison)
        # postings of a run = those its competencies' evidence comes from (the run's
        # own report.json holds the full denominator; both are printed)
        hp = {g: set().union(*run_items(r).values()) if run_items(r) else set()
              for g, r in h.items()}
        cp = {g: set().union(*run_items(r).values()) if run_items(r) else set()
              for g, r in c.items()}
        pool = HB.read_pool(["posting_id", "country_iso", "site"], gs_dir=GS_DIR,
                            where="competency.robustness window").drop_duplicates("posting_id")
        meta = {str(p): {"country_iso": ci, "site": s}
                for p, ci, s in zip(pool["posting_id"], pool["country_iso"], pool["site"])}
        result = window_comparison({g: load_competencies(r) for g, r in h.items()},
                                   {g: load_competencies(r) for g, r in c.items()},
                                   hp, cp, meta)
        result["runs"] = {"held_back": {g: str(r) for g, r in h.items()},
                          "comparison": {g: str(r) for g, r in c.items()}}
    else:
        import pandas as pd
        from . import temporal as T
        from .pipeline import GS_DIR
        items = run_items(Path(args.run))
        # every posting of the run, as the chain divides (pipeline.run), not only
        # those that carry a competency
        months = T.posting_months(only_stratum=args.stratum)
        pool = pd.read_parquet(GS_DIR / "sentence_pool.parquet",
                               columns=["posting_id", "site", "stratum", "batch_id"]
                               ).drop_duplicates("posting_id")
        meta = {str(p): {"site": s, "stratum": st, "batch": (b or "")[:9]}   # batch-002x -> batch-002
                for p, s, st, b in zip(pool["posting_id"], pool["site"], pool["stratum"],
                                       pool["batch_id"])}
        indeed = {p for p, m in meta.items() if m["site"] == "indeed"}
        report = Path(args.run) / "report.json"
        check = None
        if report.exists():
            want = [(w["start"], w["n_postings"]) for w in
                    json.loads(report.read_text(encoding="utf-8"))["temporal"].get("windows", [])]
            got = [(w["start"], w["n_postings"]) for w in T.make_windows(months, T.TemporalConfig())]
            check = want == got
        result = {"version": ROBUSTNESS_VERSION, "run": str(Path(args.run)),
                  "denominators_equal_the_run": check,
                  "note": "competencies were formed on all windows: out of sample for the counts only",
                  "all_dated_postings": time_check(items, months, meta=meta, n_null=args.null),
                  "indeed_only": time_check(
                      {i: {p for p in ps if p in indeed} for i, ps in items.items()},
                      {p: m for p, m in months.items() if p in indeed}, meta=meta,
                      n_null=args.null)}
    text = json.dumps(result, indent=1, ensure_ascii=False)
    if args.out:
        _guard(Path(args.out)).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
