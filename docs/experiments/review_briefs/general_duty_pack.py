"""The blind pack for the review of the "too general" readings (EXP-048).

Every competency a run holds back ONLY for being too general (blocker
`statement_too_general`), mixed with a seeded sample of the review candidates it keeps,
shuffled and numbered, so that a reviewer cannot tell from the pack which were held
back. Per item: the rule statement, level, demand, verbs, objects, the most frequent
phrases, the tools, and evidence sentences drawn at random. The written Indonesian
statement is left out unless asked for (`--with-written`): only the review candidates and
the competencies held back since the last statement run have one, so its absence would
tell a reviewer which items were held back.

usage (from the repository root):
    python docs/experiments/review_briefs/general_duty_pack.py <run dir> <out dir>
        [--earlier <run dir with formulated.json>] [--with-written] [--per-level 15]
        [--chunks 4] [--sentences 8] [--seed 20261128]

Writes <out dir>/general_pack_<k>.json (what the reviewers read) and
<out dir>/general_pack_key.json (which items were held back, with the reading that held
them back; never shown to a reviewer). Both quote postings: keep them under DATA/.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, ".")
from competency.qualifiers import load_run                 # noqa: E402

HELD = ["statement_too_general"]


def written(run_dir: Path) -> dict:
    f = run_dir / "formulated.json"
    if not f.is_file():
        return {}
    return {k: v for k, v in json.loads(f.read_text(encoding="utf-8"))["statements"].items()
            if v.get("accepted")}


def item_for(c: dict, rows: list, statement_id, rng: random.Random,
             n_sentences: int) -> dict:
    ev = c["evidence"]
    sents, seen = [], set()
    pool = list(rows)
    rng.shuffle(pool)
    for r in pool:
        s = (r.get("sentence_text") or r["text"])[:300]
        if s not in seen:
            seen.add(s)
            sents.append({"phrase": r["text"], "sentence": s})
        if len(sents) >= n_sentences:
            break
    return {
        "level": c["cognitive"].get("code"), "n_postings": c["n_postings"],
        "rule_statement": c["statement"]["text"],
        **({"written_statement_id": statement_id} if statement_id is not False else {}),
        "verbs": [(x["verb"], x["n_postings"]) for x in (ev.get("verbs") or [])[:6]],
        "objects": [(x["text"], x["n_postings"]) for x in (ev.get("knowledge_objects") or [])[:8]],
        "most_frequent_phrases": [m["text"] for m in (ev.get("members") or [])[:12]],
        "tools_listed_beside_it": [x["text"] for x in (ev.get("technologies") or [])[:8]],
        "random_evidence_sentences": sents}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--earlier", default=None)
    ap.add_argument("--with-written", action="store_true")
    ap.add_argument("--per-level", type=int, default=15)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--sentences", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261128)
    a = ap.parse_args(argv)
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    comps, rows = load_run(run)
    here = written(run)
    before = written(Path(a.earlier)) if a.earlier else {}
    rng = random.Random(a.seed)
    held = [c for c in comps if c["contract"]["blockers"] == HELD]
    kept = [c for c in comps if c["contract"]["status"] in ("kandidat_tinjauan",
                                                        "eksploratif_menunggu_korpus")]
    by_level: dict = {}
    for c in sorted(kept, key=lambda c: c["competency_id"]):
        by_level.setdefault(c["cognitive"].get("code") or "none", []).append(c)
    sample = []
    for code in sorted(by_level):
        group = by_level[code]
        rng.shuffle(group)
        sample += group[:a.per_level]
    chosen = [("held", c) for c in held] + [("kept", c) for c in sample]
    rng.shuffle(chosen)
    items, key = [], {}
    for i, (side, c) in enumerate(chosen, 1):
        cid = c["competency_id"]
        st = ((here.get(cid) or before.get(cid) or {}).get("pernyataan")
              if a.with_written else False)
        item = {"item": f"G{i:03d}", **item_for(c, rows[cid], st, rng, a.sentences)}
        items.append(item)
        key[item["item"]] = {"competency_id": cid, "side": side,
                             "mark": (c.get("general_duty") or {}).get("mark"),
                             "statement_from": ("this run" if cid in here else
                                                "earlier run" if cid in before else None)}
    size = -(-len(items) // a.chunks)
    for k in range(a.chunks):
        part = items[k * size:(k + 1) * size]
        (out / f"general_pack_{k + 1}.json").write_text(
            json.dumps(part, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "general_pack_key.json").write_text(json.dumps({
        "run": str(run), "earlier": a.earlier, "seed": a.seed, "per_level": a.per_level,
        "sentences": a.sentences, "with_written": a.with_written,
        "n_held": len(held), "n_kept_sampled": len(sample),
        "n_kept_total": len(kept), "items": key}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(items)} items ({len(held)} held back, {len(sample)} of {len(kept)} kept) "
          f"in {a.chunks} chunks of up to {size} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
