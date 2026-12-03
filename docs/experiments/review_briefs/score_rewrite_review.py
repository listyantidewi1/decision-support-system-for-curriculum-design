"""Score the blind check of the rules of EXP-049 (general duties rewritten to the work their
postings name; the researcher's calibration of "too general").

usage (from the repository root):
    python docs/experiments/review_briefs/score_rewrite_review.py <workflow result json> <pack dir>
        [--out <scores json>]

<workflow result json>: what `rewrite_review_workflow.js` returned
({reviews: [{file, a, b}], disagreements, oneSided, failed, adjudicated}).
<pack dir>: the folder with rewrite_pack*.json and rewrite_pack_key.json (`rewrite_pack.py`).

Per item the final answer to each question (faithful; label) is the two reviewers' answer when
they agree, else the adjudicator's. The kind of an item comes from the key, never shown to a
reviewer: rewritten (a review candidate whose rule statement changed), rewritten_held (held
back in both runs, its statement changed), newly_held (held back now, a candidate before),
newly_kept (a candidate now, held back before), control_candidate and control_held
(unchanged; the baseline). Reported per kind: the final labels and faithful answers, and the
share the rules got right (rewritten, newly kept and candidate controls: faithful "yes" and
"competency"; the held kinds: "general_duty"); the reviewers' agreement (share equal and Cohen's
kappa) on each question; and the items the rules got wrong, with both statements.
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


def kind_of(k: dict) -> str:
    if k["kind"] != "control":
        return k["kind"]
    return "control_held" if k["new_blockers"] == ["statement_too_general"] else "control_candidate"


def right(kind: str, faithful, label) -> bool:
    """What the rules meant to do, per kind of item."""
    if kind in ("rewritten", "newly_kept", "control_candidate"):
        return faithful == "yes" and label == "competency"
    return label == "general_duty"                    # newly_held, control_held


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("packs")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = json.loads(Path(a.result).read_text(encoding="utf-8"))
    packs = Path(a.packs)
    key = json.loads((packs / "rewrite_pack_key.json").read_text(encoding="utf-8"))["items"]
    items = {}
    for f in sorted(packs.glob("rewrite_pack*.json")):
        if f.name == "rewrite_pack_key.json":
            continue
        for it in json.loads(f.read_text(encoding="utf-8")):
            items[it["item"]] = it
    ja, jb = {}, {}
    for r in res["reviews"]:
        for j in ((r.get("a") or {}).get("judgements") or []):
            ja[j["item"]] = j
        for j in ((r.get("b") or {}).get("judgements") or []):
            jb[j["item"]] = j
    adj = {j["item"]: j for j in ((res.get("adjudicated") or {}).get("judgements") or [])}
    both = [i for i in sorted(items) if i in ja and i in jb]
    missing = sorted(set(items) - set(both))

    def final(i, field):
        if ja[i][field] == jb[i][field]:
            return ja[i][field]
        return (adj.get(i) or {}).get(field)

    fin = {i: {"faithful": final(i, "faithful"), "label": final(i, "label")} for i in both}
    kinds = {i: kind_of(key[i]) for i in both}
    out = {"n_items": len(items), "n_judged_by_both": len(both), "missing": missing,
           "items_by_kind": dict(collections.Counter(kinds.values())),
           "n_disagreements": sum(1 for i in both if ja[i]["label"] != jb[i]["label"]
                                  or ja[i]["faithful"] != jb[i]["faithful"]),
           "n_adjudicated": sum(1 for i in both if i in adj)}
    out["agreement_label"] = kappa([ja[i]["label"] for i in both], [jb[i]["label"] for i in both])
    out["agreement_general_duty_or_not"] = kappa(
        [ja[i]["label"] == "general_duty" for i in both],
        [jb[i]["label"] == "general_duty" for i in both])
    out["agreement_faithful"] = kappa([ja[i]["faithful"] for i in both],
                                      [jb[i]["faithful"] for i in both])
    per = {}
    for kd in ("rewritten", "rewritten_held", "newly_held", "newly_kept", "control_candidate",
               "control_held"):
        ids = [i for i in both if kinds[i] == kd]
        if not ids:
            continue
        per[kd] = {
            "n": len(ids),
            "final_label": dict(collections.Counter(fin[i]["label"] for i in ids)),
            "final_faithful": dict(collections.Counter(fin[i]["faithful"] for i in ids)),
            "labels_A": dict(collections.Counter(ja[i]["label"] for i in ids)),
            "labels_B": dict(collections.Counter(jb[i]["label"] for i in ids)),
            "rules_right": sum(right(kd, fin[i]["faithful"], fin[i]["label"]) for i in ids)}
    out["by_kind"] = per

    def row(i):
        it, k = items[i], key[i]
        return {"item": i, "kind": kinds[i], "level": it["level"], "n_postings": it["n_postings"],
                "old_statement": k["old_statement"], "new_statement": k["new_statement"],
                "old_status": k["old_status"], "new_status": k["new_status"],
                "A": [ja[i]["faithful"], ja[i]["label"]], "B": [jb[i]["faithful"], jb[i]["label"]],
                "final": [fin[i]["faithful"], fin[i]["label"]],
                "reason_A": ja[i]["reason"], "reason_B": jb[i]["reason"],
                "reason_adjudicator": (adj.get(i) or {}).get("reason")}
    out["rules_wrong"] = [row(i) for i in both
                          if not right(kinds[i], fin[i]["faithful"], fin[i]["label"])]
    out["changed_items"] = [row(i) for i in both if kinds[i] in (
        "rewritten", "rewritten_held", "newly_held", "newly_kept")]
    text = json.dumps(out, ensure_ascii=False, indent=1)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
