"""Score the blind review of the "too general" readings (EXP-048).

usage (from the repository root):
    python docs/experiments/review_briefs/score_general_review.py <workflow result json> <pack dir>
        [--out <scores json>]

<workflow result json>: what `general_duty_review_workflow.js` returned
({reviews: [{file, a, b}], disagreements, oneSided, failed, adjudicated}).
<pack dir>: the folder with general_pack_<k>.json and general_pack_key.json.

Per item the final label is the two reviewers' label when they agree, else the
adjudicator's. Reported: each reviewer's labels by side (held back / kept); the
agreement of the two reviewers (share of equal labels and Cohen's kappa, over the four
labels and over "general_duty" against the rest); and the method against the final label:
held back but called a competency (held back wrongly), kept but called a general duty
(kept wrongly), overall and per reading of the rule that held the item back.
"""
import argparse
import collections
import json
from pathlib import Path


def kappa(xs, ys):
    n = len(xs)
    if not n:
        return None, None
    labels = sorted(set(xs) | set(ys), key=str)
    po = sum(x == y for x, y in zip(xs, ys)) / n
    pe = sum((xs.count(lab) / n) * (ys.count(lab) / n) for lab in labels)
    return round(po, 3), (round((po - pe) / (1 - pe), 3) if pe < 1 else None)


def reading(mark):
    """The reading of `formulate.too_general` behind a mark (its wording)."""
    if not mark:
        return None
    if "ikut serta" in mark:
        return "participation verb"
    if "satu kata" in mark:
        return "apply + one-word object"
    if "jenis hasil kerja" in mark:
        return "bare kind of product"
    if "kegiatan tanpa objek" in mark:
        return "activity noun without object"
    return "general or placeholder object"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("packs")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = json.loads(Path(a.result).read_text(encoding="utf-8"))
    packs = Path(a.packs)
    key = json.loads((packs / "general_pack_key.json").read_text(encoding="utf-8"))["items"]
    items = {}
    for f in sorted(packs.glob("general_pack_[0-9]*.json")):
        for it in json.loads(f.read_text(encoding="utf-8")):
            items[it["item"]] = it
    ja, jb = {}, {}
    for r in res["reviews"]:
        for j in ((r.get("a") or {}).get("judgements") or []):
            ja[j["item"]] = j
        for j in ((r.get("b") or {}).get("judgements") or []):
            jb[j["item"]] = j
    adj = {j["item"]: j for j in ((res.get("adjudicated") or {}).get("judgements") or [])}
    both = [i for i in items if i in ja and i in jb]
    missing = sorted(set(items) - set(both))
    final = {}
    for i in both:
        final[i] = ja[i]["label"] if ja[i]["label"] == jb[i]["label"] else (adj.get(i) or {}).get("label")
    out = {"n_items": len(items), "n_judged_by_both": len(both), "missing": missing,
           "n_disagreements": sum(1 for i in both if ja[i]["label"] != jb[i]["label"]),
           "n_disagreements_adjudicated": sum(1 for i in both
                                              if ja[i]["label"] != jb[i]["label"] and i in adj)}
    for name, j in (("A", ja), ("B", jb)):
        out[f"labels_{name}"] = {side: dict(collections.Counter(
            j[i]["label"] for i in both if key[i]["side"] == side)) for side in ("held", "kept")}
    la = [ja[i]["label"] for i in both]
    lb = [jb[i]["label"] for i in both]
    out["agreement_four_labels"] = kappa(la, lb)
    out["agreement_general_duty_or_not"] = kappa([x == "general_duty" for x in la],
                                                 [x == "general_duty" for x in lb])
    out["final_labels"] = {side: dict(collections.Counter(
        final[i] for i in both if key[i]["side"] == side)) for side in ("held", "kept")}
    by_reading = collections.defaultdict(collections.Counter)
    for i in both:
        if key[i]["side"] == "held":
            by_reading[reading(key[i]["mark"])][final[i]] += 1
    out["held_by_reading_final"] = {k: dict(v) for k, v in sorted(by_reading.items())}

    def row(i):
        it = items[i]
        return {"item": i, "rule_statement": it["rule_statement"], "level": it["level"],
                "n_postings": it["n_postings"], "reading": reading(key[i]["mark"]),
                "A": ja[i]["label"], "B": jb[i]["label"], "final": final[i],
                "reason_A": ja[i]["reason"], "reason_B": jb[i]["reason"],
                "reason_adjudicator": (adj.get(i) or {}).get("reason"),
                "more_specific_work": [x for x in (ja[i].get("more_specific_work"),
                                                   jb[i].get("more_specific_work")) if x]}
    out["held_back_called_competency"] = [row(i) for i in both
                                          if key[i]["side"] == "held" and final[i] == "competency"]
    out["kept_called_general_duty"] = [row(i) for i in both
                                       if key[i]["side"] == "kept" and final[i] == "general_duty"]
    out["held_back_with_one_more_specific_work"] = [
        row(i) for i in both if key[i]["side"] == "held" and final[i] == "general_duty"
        and ja[i].get("more_specific_work") and jb[i].get("more_specific_work")]
    held = [i for i in both if key[i]["side"] == "held"]
    kept = [i for i in both if key[i]["side"] == "kept"]
    out["method_against_reviewers"] = {
        "held_back_items": len(held),
        "held_back_called_general_duty": sum(final[i] == "general_duty" for i in held),
        "held_back_called_competency": sum(final[i] == "competency" for i in held),
        "held_back_called_not_work": sum(final[i] == "not_work" for i in held),
        "held_back_unclear_or_unsettled": sum(final[i] in ("unclear", None) for i in held),
        "kept_items_sampled": len(kept),
        "kept_called_competency": sum(final[i] == "competency" for i in kept),
        "kept_called_general_duty": sum(final[i] == "general_duty" for i in kept),
        "kept_called_not_work": sum(final[i] == "not_work" for i in kept),
        "kept_unclear_or_unsettled": sum(final[i] in ("unclear", None) for i in kept)}
    text = json.dumps(out, ensure_ascii=False, indent=1)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
