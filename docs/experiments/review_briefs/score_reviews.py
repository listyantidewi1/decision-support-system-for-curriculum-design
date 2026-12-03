"""Score two reviewers' judgement files of one formulation check (EXP-043 to EXP-045).

usage (from the repository root):
    python docs/experiments/review_briefs/score_reviews.py <pack.json> <A.json> <B.json>

Prints, for the accepted statements (and for "mixed" and "not work" over all cases):
each reviewer's count, the count both share, and the agreement between the two
(share of equal labels and Cohen's kappa); then the marker's marks against the
reviewers'. Only `True` counts as a flag ("unclear" and null do not).
"""
import collections
import json
import sys

FLAGS_ACCEPTED = ("names_tool", "wrong_object", "unfitting_written", "fitting_left_out",
                  "skkni_wording_wrong", "too_general")
FLAGS_ALL = ("reviewer_mixed", "reviewer_not_work")


def kappa(xs, ys):
    """(share of equal labels, Cohen's kappa); kappa is None when chance agreement is 1."""
    n = len(xs)
    if not n:
        return None, None
    labels = sorted(set(xs) | set(ys), key=str)
    po = sum(x == y for x, y in zip(xs, ys)) / n
    pe = sum((xs.count(lab) / n) * (ys.count(lab) / n) for lab in labels)
    return round(po, 3), (round((po - pe) / (1 - pe), 3) if pe < 1 else None)


def main(pack_path, a_path, b_path):
    pack = json.load(open(pack_path, encoding="utf-8"))
    a = {r["case"]: r for r in json.load(open(a_path, encoding="utf-8"))}
    b = {r["case"]: r for r in json.load(open(b_path, encoding="utf-8"))}
    accepted = [p["case"] for p in pack if p["written"]["accepted"]]
    every = [p["case"] for p in pack]
    print(f"cases {len(every)}, accepted {len(accepted)}")
    va = [a[i]["verdict"] for i in accepted]
    vb = [b[i]["verdict"] for i in accepted]
    print("verdicts A", dict(collections.Counter(va)), "| B", dict(collections.Counter(vb)))
    both = collections.Counter(x for x, y in zip(va, vb) if x == y)
    print("same verdict", sum(both.values()), dict(both), "| agreement, kappa", kappa(va, vb))
    for flag, cases in [(f, accepted) for f in FLAGS_ACCEPTED] + [(f, every) for f in FLAGS_ALL]:
        xa = [a[i].get(flag) is True for i in cases]
        xb = [b[i].get(flag) is True for i in cases]
        print(f"{flag:22s} A {sum(xa):2d}  B {sum(xb):2d}  both {sum(x and y for x, y in zip(xa, xb)):2d}"
              f"  cases A {[i for i, x in zip(cases, xa) if x]}  B {[i for i, x in zip(cases, xb) if x]}"
              f"  agreement, kappa {kappa(xa, xb)}")
    marks = {p["case"]: p["written"]["marks"] for p in pack}
    mixed = [i for i in every if marks[i].get("mixed_works")]
    not_work = [i for i in every if marks[i].get("not_work")]
    general = [i for i in accepted
               if any(str(f).startswith("terlalu_umum") for f in marks[i].get("flags") or [])]
    both_mixed = [i for i in every if a[i].get("reviewer_mixed") is True
                  and b[i].get("reviewer_mixed") is True]
    both_nw = [i for i in every if a[i].get("reviewer_not_work") is True
               and b[i].get("reviewer_not_work") is True]
    either_nw = [i for i in every if a[i].get("reviewer_not_work") is True
                 or b[i].get("reviewer_not_work") is True]
    print("marker mixed", mixed, "| both reviewers mixed", both_mixed,
          "| shared", sorted(set(mixed) & set(both_mixed)))
    print("marker not work", not_work, "| both reviewers not work", both_nw,
          "| marker's not-work marks shared by a reviewer", sorted(set(not_work) & set(either_nw)))
    print("marker too general (accepted)", general)


if __name__ == "__main__":
    main(*sys.argv[1:4])
