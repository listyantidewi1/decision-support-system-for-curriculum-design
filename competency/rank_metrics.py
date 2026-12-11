"""Measures for comparing two rankings, and for judging a ranking against a reference
(part of `ranking-ablation-v1`; proposal §3.6.5 and Tabel 3.14).

Proposal §3.6.5 (p. 126): the change of the order when one component is removed is analysed
"menggunakan stabilitas Jaccard (Jaccard, 1901), perubahan Top-K, dan NDCG@K (Järvelin &
Kekäläinen, 2002) apabila acuan peringkat tersedia". Tabel 3.14: "NDCG@K / P@K ... Dipakai bila
acuan peringkat ada"; "Jaccard stability ... Kemiripan dua daftar Top-K pada dua kali proses".

Two lists of competency ids, best first:

    jaccard_at_k      |A_K ∩ B_K| / |A_K ∪ B_K| of the two top-K sets
    entries_exits     what enters and what leaves the top K when B replaces A
    rank_shift        the largest and the mean absolute move of an item both lists hold
    kendall_tau       Kendall's tau over the items both lists hold (no ties: the lists are
                      orders; tau-a equals tau-b then)

A ranking against a reference of graded relevance (sheet C-4: 0 to 3 per competency):

    dcg_at_k / ndcg_at_k   gain(rel) / log2(rank + 1) summed over the top K; NDCG divides by
                           the DCG of the best order the reference allows. The gain is a
                           setting ("linear": rel; "exponential": 2^rel - 1). When every
                           relevance is 0 the ideal DCG is 0 and NDCG is NOT DEFINED (None),
                           never 0: a list cannot be judged against a reference that finds
                           nothing relevant.
    precision_at_k         the share of the top K whose relevance reaches the cut

An item the reference did not judge counts as relevance 0 and is COUNTED (`n_unjudged`), so
that a list full of unjudged items is not mistaken for a bad list without saying so. A list
shorter than K is measured on what it holds and flagged `too_small`, never dropped.

Every function here is plain Python and is tested on lists made by hand
(tests/test_ranking_ablation.py). Nothing here reads a run or a reference file.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

GAINS = ("linear", "exponential")


def top_k(order: Sequence[str], k: int) -> list[str]:
    return list(order[:k])


def jaccard_at_k(a: Sequence[str], b: Sequence[str], k: int) -> float | None:
    """Jaccard of the two top-K sets; None when both are empty."""
    sa, sb = set(a[:k]), set(b[:k])
    union = sa | sb
    return None if not union else len(sa & sb) / len(union)


def entries_exits(a: Sequence[str], b: Sequence[str], k: int) -> dict:
    """What enters (in B's top K, not in A's) and what leaves (in A's, not in B's), each in
    the order of the list it comes from."""
    sa, sb = set(a[:k]), set(b[:k])
    return {"entries": [x for x in b[:k] if x not in sa],
            "exits": [x for x in a[:k] if x not in sb]}


def rank_shift(a: Sequence[str], b: Sequence[str]) -> dict:
    """Over the items both lists hold: the largest absolute move (with the item; ties go to the
    item first in A), the mean absolute move, and how many items moved at all."""
    pos_a = {x: i for i, x in enumerate(a, 1)}
    pos_b = {x: i for i, x in enumerate(b, 1)}
    common = [x for x in a if x in pos_b]
    if not common:
        return {"n_common": 0, "max_shift": None, "max_shift_item": None, "mean_abs_shift": None,
                "n_moved": 0}
    moves = [(abs(pos_a[x] - pos_b[x]), x) for x in common]
    best = max(moves, key=lambda m: m[0])
    return {"n_common": len(common), "max_shift": best[0],
            "max_shift_item": best[1] if best[0] else None,
            "mean_abs_shift": sum(m for m, _ in moves) / len(moves),
            "n_moved": sum(1 for m, _ in moves if m)}


def kendall_tau(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Kendall's tau of the two orders over the items both hold. None for fewer than two
    common items. Each list is an order (no ties), so tau = (concordant - discordant) / pairs."""
    pos_b = {x: i for i, x in enumerate(b)}
    seq = [pos_b[x] for x in a if x in pos_b]
    n = len(seq)
    if n < 2:
        return None
    conc = disc = 0
    for i in range(n):
        si = seq[i]
        for j in range(i + 1, n):
            if seq[j] > si:
                conc += 1
            else:
                disc += 1
    return (conc - disc) / (n * (n - 1) / 2)


def compare(a: Sequence[str], b: Sequence[str], ks: Sequence[int] = (10, 20)) -> dict:
    """Everything above for two orders of one cell: B against A."""
    out = {"n_a": len(a), "n_b": len(b), "kendall_tau": _round(kendall_tau(a, b)),
           **{k: (_round(v) if isinstance(v, float) else v) for k, v in rank_shift(a, b).items()},
           "at_k": {}}
    for k in ks:
        ee = entries_exits(a, b, k)
        out["at_k"][str(k)] = {"jaccard": _round(jaccard_at_k(a, b, k)),
                               "n_entries": len(ee["entries"]), "entries": ee["entries"],
                               "exits": ee["exits"],
                               "too_small": len(a) < k or len(b) < k}
    return out


def _round(x, nd: int = 4):
    return None if x is None else round(float(x), nd)


# ------------------------------------------------------------------ against a reference
def gain(rel: float, kind: str = "linear") -> float:
    if kind == "linear":
        return float(rel)
    if kind == "exponential":
        return 2.0 ** float(rel) - 1.0
    raise ValueError(f"gain must be one of {GAINS}, got {kind!r}")


def dcg_at_k(rels: Sequence[float], k: int, kind: str = "linear") -> float:
    """rels: the relevance of the items in list order."""
    return sum(gain(r, kind) / math.log2(i + 2) for i, r in enumerate(list(rels)[:k]))


def ndcg_at_k(order: Sequence[str], relevance: Mapping[str, float], k: int,
              kind: str = "linear") -> dict:
    """{"ndcg", "dcg", "ideal_dcg", "n_unjudged", "too_small", "k", "n_items"}. The ideal order
    is the reference's own: its K highest relevances, whether or not the list holds them."""
    rels = [float(relevance.get(x, 0.0)) for x in order[:k]]
    ideal = sorted((float(v) for v in relevance.values()), reverse=True)[:k]
    idcg = dcg_at_k(ideal, k, kind)
    dcg = dcg_at_k(rels, k, kind)
    return {"ndcg": None if idcg == 0 else dcg / idcg, "dcg": dcg, "ideal_dcg": idcg,
            "n_unjudged": sum(1 for x in order[:k] if x not in relevance),
            "too_small": len(order) < k, "k": k, "n_items": min(k, len(order)),
            "gain": kind}


def precision_at_k(order: Sequence[str], relevance: Mapping[str, float], k: int,
                   cut: float) -> dict:
    """The share of the top K whose relevance is at least `cut`. A list shorter than K is
    measured on the items it holds and flagged `too_small`. None for an empty list."""
    head = list(order[:k])
    hits = sum(1 for x in head if float(relevance.get(x, 0.0)) >= cut)
    return {"precision": None if not head else hits / len(head), "hits": hits,
            "n_items": len(head), "k": k, "cut": cut, "too_small": len(order) < k,
            "n_unjudged": sum(1 for x in head if x not in relevance)}


def mean_relevance(by_reviewer: Mapping[str, Mapping[str, float]],
                   leave_out: str | None = None) -> dict[str, float]:
    """competency id -> mean relevance over the reviewers who judged it (one reviewer may be
    left out). by_reviewer: reviewer -> {competency id -> relevance}."""
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for reviewer, rels in by_reviewer.items():
        if reviewer == leave_out:
            continue
        for cid, r in rels.items():
            sums[cid] = sums.get(cid, 0.0) + float(r)
            counts[cid] = counts.get(cid, 0) + 1
    return {cid: sums[cid] / counts[cid] for cid in sums}


def evaluate(order: Sequence[str], by_reviewer: Mapping[str, Mapping[str, float]], k: int, *,
             gain_kind: str = "linear", cut: float = 2.0) -> dict:
    """NDCG@K and P@K against the mean relevance of all reviewers, and against each reviewer
    alone (the proposal reports agreement between reviewers apart; a mean hides it)."""
    mean = mean_relevance(by_reviewer)
    return {"mean_of_reviewers": {"ndcg": ndcg_at_k(order, mean, k, gain_kind),
                                  "precision": precision_at_k(order, mean, k, cut)},
            "by_reviewer": {r: {"ndcg": ndcg_at_k(order, rels, k, gain_kind),
                                "precision": precision_at_k(order, rels, k, cut)}
                            for r, rels in sorted(by_reviewer.items())},
            "n_reviewers": len(by_reviewer)}


def leave_one_reviewer_out(order_without, by_reviewer: Mapping[str, Mapping[str, float]],
                           k: int, *, gain_kind: str = "linear") -> dict:
    """When the experts' acceptance is part of the score, the list must not be judged by the
    reviewers whose ratings built it. For each reviewer r: the order built WITHOUT r
    (`order_without(r)`, a callable) is judged against r's own relevance only."""
    out = {}
    for r, rels in sorted(by_reviewer.items()):
        out[r] = ndcg_at_k(list(order_without(r)), rels, k, gain_kind)
    vals = [v["ndcg"] for v in out.values() if v["ndcg"] is not None]
    return {"by_reviewer": out, "mean_ndcg": (sum(vals) / len(vals)) if vals else None,
            "rule": "each reviewer judges an order built without that reviewer's ratings"}
