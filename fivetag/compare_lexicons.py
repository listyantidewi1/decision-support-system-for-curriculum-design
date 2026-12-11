"""Compare what E0 finds under two lexicon versions. Free: no model, no network.

    python -m fivetag.compare_lexicons v2 v4 --out DATA/fivetag/lexicon_compare/v2_v4.json
    python -m fivetag.compare_lexicons v3 v5 --n-sentences 20000 --seed 7

A new lexicon version is a change to the extractor, so it is measured before
anybody uses it. Two things are reported:

  development sets   the reviewed development sentences (`fivetag.evaluate`):
                     do the same items pass, are the same spans found?
  pool sample        whole postings drawn with a seed from the sentence pool
                     (the sample of `competency.pipeline`, read through the
                     hold-back guard): spans per tag under each version, and
                     the span texts that only one version finds, most frequent
                     first, so that a person can read the new hits.

The numbers are DEVELOPMENT numbers. Reading the new hits is how a bad entry is
found (v3's first build matched "Computer Science" 205 times as a technology);
it is not a precision estimate.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from . import lexicon as LX
from .e0_rules import RULES_VERSION, E0Rules
from .evaluate import development_sets, run_extractor, score_partial

TAGS = ("SH", "SS", "KN", "TT", "WB")


def _dev(extractor: E0Rules) -> dict:
    out = {}
    for name, items in development_sets().items():
        if not items:
            continue
        preds, _ = run_extractor(extractor, {it.item_id: it.sentence for it in items})
        s = score_partial(items, preds)
        s["spans"] = sorted((sid, p.start, p.end, p.label) for sid, ps in preds.items() for p in ps)
        out[name] = s
    return out


def _pool(extractor: E0Rules, sentences: dict[str, dict]) -> dict:
    by_tag: Counter = Counter()
    with_tag: Counter = Counter()
    texts: dict[str, Counter] = {t: Counter() for t in TAGS}
    spans = set()
    for sid, row in sentences.items():
        seen = set()
        for p in extractor.extract(row["text"]):
            by_tag[p.label] += 1
            seen.add(p.label)
            texts[p.label][row["text"][p.start:p.end].lower()] += 1
            spans.add((sid, p.start, p.end, p.label))
        for t in seen:
            with_tag[t] += 1
    return {"spans_by_tag": {t: by_tag[t] for t in TAGS},
            "sentences_with_tag": {t: with_tag[t] for t in TAGS},
            "_texts": texts, "_spans": spans}


def compare(a: str, b: str, n_sentences: int = 20000, seed: int = 7,
            root: Path | None = None, top: int = 60, gs_dir: Path | None = None) -> dict:
    ea, eb = E0Rules(lexicon=LX.load(a, root)), E0Rules(lexicon=LX.load(b, root))
    out = {"rules_version": RULES_VERSION,
           "lexicons": {a: ea.lexicon.sha256, b: eb.lexicon.sha256},
           "development_sets": {}, "pool": {}}
    da, db = _dev(ea), _dev(eb)
    for name in da:
        sa, sb = da[name].pop("spans"), db[name].pop("spans")
        drop = ("timing",)
        out["development_sets"][name] = {
            "same_spans": sa == sb, "n_spans": {a: len(sa), b: len(sb)},
            "only_" + a: [list(x) for x in sorted(set(sa) - set(sb))],
            "only_" + b: [list(x) for x in sorted(set(sb) - set(sa))],
            a: {k: v for k, v in da[name].items() if k not in drop},
            b: {k: v for k, v in db[name].items() if k not in drop}}
    if n_sentences:
        from competency.pipeline import GS_DIR, pool_sentences
        holdback: dict = {}
        sents = pool_sentences(n_sentences, seed, gs_dir=gs_dir or GS_DIR,
                               holdback_report=holdback)
        pa, pb = _pool(ea, sents), _pool(eb, sents)
        ta, tb = pa.pop("_texts"), pb.pop("_texts")
        xa, xb = pa.pop("_spans"), pb.pop("_spans")
        gained = Counter()
        lost = Counter()
        for (sid, s, e, lab) in xb - xa:
            gained[(lab, sents[sid]["text"][s:e].lower())] += 1
        for (sid, s, e, lab) in xa - xb:
            lost[(lab, sents[sid]["text"][s:e].lower())] += 1
        out["pool"] = {
            "n_sentences": len(sents),
            "n_postings": len({r["posting_id"] for r in sents.values()}),
            "seed": seed, "holdback": holdback, a: pa, b: pb,
            "n_spans_only_" + a: len(xa - xb), "n_spans_only_" + b: len(xb - xa),
            "top_spans_only_" + b: [[lab, text, n] for (lab, text), n in gained.most_common(top)],
            "top_spans_only_" + a: [[lab, text, n] for (lab, text), n in lost.most_common(top)],
            "distinct_span_texts": {t: {a: len(ta[t]), b: len(tb[t])} for t in TAGS}}
    return out


def main() -> None:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--n-sentences", type=int, default=20000,
                    help="0 = development sets only")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--root", help="read the lexicon versions from this folder "
                                   "(a trial build) instead of fivetag/lexicons")
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--out", help="write the full result to this JSON file")
    args = ap.parse_args()
    res = compare(args.a, args.b, args.n_sentences, args.seed,
                  Path(args.root) if args.root else None, args.top)
    print(f"E0 rules {res['rules_version']}: lexicon {args.a} against {args.b}")
    for name, d in res["development_sets"].items():
        print(f"  {name}: same spans {d['same_spans']}  "
              f"({d['n_spans'][args.a]} and {d['n_spans'][args.b]})")
    p = res["pool"]
    if p:
        print(f"  pool sample, seed {p['seed']}: {p['n_sentences']} sentences, "
              f"{p['n_postings']} postings")
        for t in TAGS:
            print(f"    {t}: {p[args.a]['spans_by_tag'][t]:>6} -> {p[args.b]['spans_by_tag'][t]:>6}"
                  f"   sentences {p[args.a]['sentences_with_tag'][t]:>6} -> "
                  f"{p[args.b]['sentences_with_tag'][t]:>6}")
        print(f"    spans only under {args.b}: {p['n_spans_only_' + args.b]}; "
              f"only under {args.a}: {p['n_spans_only_' + args.a]}")
        for key in ("top_spans_only_" + args.b, "top_spans_only_" + args.a):
            print(f"    {key}:")
            for lab, text, n in p[key][:args.top]:
                print(f"      {n:>4}  {lab}  {text}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                  encoding="utf-8")
        print(f"written: {args.out}")


if __name__ == "__main__":
    main()
