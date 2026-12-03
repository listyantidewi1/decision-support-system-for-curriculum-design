"""The blind pack for the check of the rules of EXP-049 (rewrite of general duties, the
researcher's calibration of "too general").

Compares two runs competency by competency (same ids) and takes:
  rewritten   - review candidates of the new run whose rule statement changed
  rewritten_held - competencies both runs hold back only for being too general whose rule
                statement changed ("Support implementation" -> "Perform implementation")
  newly_held  - competencies the new run holds back only for being too general that the
                old run kept as review candidates
  newly_kept  - competencies the old run held back only for being too general that the
                new run keeps as review candidates (whatever their statement)
  control     - a seeded sample of unchanged review candidates and unchanged general duties
Items are shuffled and numbered; nothing in an item tells its kind. Per item: the rule
statement of the NEW run, level, demand, verbs, objects, the most frequent phrases, the
tools and evidence sentences drawn at random.

usage (from the repository root):
    python docs/experiments/review_briefs/rewrite_pack.py <old run> <new run> <out dir>
        [--controls 12] [--sentences 8] [--seed 20261128]
Writes <out dir>/rewrite_pack.json (what the reviewers read) and rewrite_pack_key.json
(the kind of each item, both statements and statuses; never shown to a reviewer). Both
quote postings: keep them under DATA/.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, ".")
from competency.qualifiers import load_run                 # noqa: E402

HELD = ["statement_too_general"]
# the working list (contract-v3 adds the competencies that wait only for a valid corpus)
CAND = ("kandidat_tinjauan", "eksploratif_menunggu_korpus")


def item_for(c: dict, rows: list, rng: random.Random, n_sentences: int) -> dict:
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
        "verbs": [(x["verb"], x["n_postings"]) for x in (ev.get("verbs") or [])[:6]],
        "objects": [(x["text"], x["n_postings"]) for x in (ev.get("knowledge_objects") or [])[:8]],
        "most_frequent_phrases": [m["text"] for m in (ev.get("members") or [])[:12]],
        "tools_listed_beside_it": [x["text"] for x in (ev.get("technologies") or [])[:8]],
        "random_evidence_sentences": sents}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("out")
    ap.add_argument("--controls", type=int, default=12)
    ap.add_argument("--sentences", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261128)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    old = {c["competency_id"]: c for c in json.loads(
        (Path(a.old) / "competencies.json").read_text(encoding="utf-8"))}
    comps, rows = load_run(Path(a.new))
    rng = random.Random(a.seed)
    chosen = []
    for c in sorted(comps, key=lambda c: c["competency_id"]):
        o = old.get(c["competency_id"])
        if o is None:
            continue
        was_held, is_held = o["contract"]["blockers"] == HELD, c["contract"]["blockers"] == HELD
        was_cand, is_cand = o["contract"]["status"] in CAND, c["contract"]["status"] in CAND
        if is_cand and o["statement"]["text"] != c["statement"]["text"]:
            chosen.append(("rewritten", c, o))
        elif is_held and was_held and o["statement"]["text"] != c["statement"]["text"]:
            chosen.append(("rewritten_held", c, o))
        elif is_held and was_cand:
            chosen.append(("newly_held", c, o))
        elif is_cand and was_held:
            chosen.append(("newly_kept", c, o))
    same_cand = [c for c in comps if c["contract"]["status"] in CAND
                 and c["competency_id"] in old and old[c["competency_id"]]["contract"]["status"] in CAND
                 and old[c["competency_id"]]["statement"]["text"] == c["statement"]["text"]]
    same_held = [c for c in comps if c["contract"]["blockers"] == HELD
                 and c["competency_id"] in old and old[c["competency_id"]]["contract"]["blockers"] == HELD]
    for group, k in ((same_cand, a.controls), (same_held, a.controls // 2)):
        group = sorted(group, key=lambda c: c["competency_id"])
        rng.shuffle(group)
        chosen += [("control", c, old[c["competency_id"]]) for c in group[:k]]
    rng.shuffle(chosen)
    items, key = [], {}
    for i, (kind, c, o) in enumerate(chosen, 1):
        item = {"item": f"R{i:03d}", **item_for(c, rows[c["competency_id"]], rng, a.sentences)}
        items.append(item)
        key[item["item"]] = {
            "competency_id": c["competency_id"], "kind": kind,
            "old_statement": o["statement"]["text"], "new_statement": c["statement"]["text"],
            "old_status": o["contract"]["status"], "new_status": c["contract"]["status"],
            "old_blockers": o["contract"]["blockers"], "new_blockers": c["contract"]["blockers"],
            "new_mark": (c.get("general_duty") or {}).get("mark"),
            "notes": c["statement"].get("notes", [])[-2:]}
    (out / "rewrite_pack.json").write_text(json.dumps(items, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    counts = {}
    for v in key.values():
        counts[v["kind"]] = counts.get(v["kind"], 0) + 1
    (out / "rewrite_pack_key.json").write_text(json.dumps({
        "old": a.old, "new": a.new, "seed": a.seed, "controls": a.controls,
        "sentences": a.sentences, "counts": counts, "items": key},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(items)} items {counts} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
