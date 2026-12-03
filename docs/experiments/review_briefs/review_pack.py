"""The pack two reviewers read for a check of formulation version 6: per competency its
evidence (what the postings say) and what the chain wrote. The pack it writes quotes
postings and stays local (under DATA/, never committed).
usage (from the repository root): python docs/experiments/review_briefs/review_pack.py
    <formulated json name> <out json> [<run dir>, default DATA/competency/runs/e0_pool_all_v10]
Used for checks 3, 4 and 5 of formulation version 6 (EXP-043 to EXP-045); the brief the
reviewers read with it is formulation_v6_reviewers.md."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, ".")
from competency import formulate as F                      # noqa: E402
from competency.qualifiers import load_run                 # noqa: E402

run = Path(sys.argv[3] if len(sys.argv) > 3 else "DATA/competency/runs/e0_pool_all_v10")
comps, rows = load_run(run)
by = {c["competency_id"]: c for c in comps}
store = json.loads((run / sys.argv[1]).read_text(encoding="utf-8"))
cfg = F.FormulateConfig()
rng = random.Random(7)
pack = []
for i, (cid, v) in enumerate(sorted(store["statements"].items()), 1):
    c = by[cid]
    prof = F.qualifier_profile(c, rows[cid], cfg)
    offered = F.choose_qualifiers(prof, cfg)
    sents, seen = [], set()
    rr = list(rows[cid])
    rng.shuffle(rr)
    for r in rr:
        s = (r.get("sentence_text") or r["text"])[:320]
        if s not in seen:
            seen.add(s)
            sents.append({"phrase": r["text"], "sentence": s})
        if len(sents) >= 12:
            break
    ev = c["evidence"]
    sk = v.get("skkni") or {}
    pack.append({
        "case": i, "competency_id": cid,
        "level": c["cognitive"].get("code"), "n_postings": c["n_postings"],
        "rule_statement": c["statement"]["text"], "rule_object": c["statement"].get("object"),
        "evidence": {
            "verbs": [(x["verb"], x["n_postings"]) for x in (ev.get("verbs") or [])[:6]],
            "objects": [(x["text"], x["n_postings"]) for x in (ev.get("knowledge_objects") or [])[:8]],
            "most_frequent_phrases": [m["text"] for m in (ev.get("members") or [])[:12]],
            "tools_listed_beside_it": [x["text"] for x in (ev.get("technologies") or [])[:8]],
            "random_sentences": sents,
        },
        "offered_to_the_writer": [
            {"kind": q["kind"], "text": q["text"], "iso25010": q.get("iso25010"),
             "n_postings": q["n_postings"], "share": q["share"]} for q in offered],
        "written": {
            "accepted": v.get("accepted"),
            "statement_id": v.get("pernyataan"), "statement_en": v.get("statement_en"),
            "market_statement_id": v.get("pernyataan_pasar"),
            "wording_source": v.get("sumber_rumusan"),
            "qualifiers_written": [(k.get("kind"), k.get("text")) for k in (v.get("kualifikasi") or [])],
            "reason_no_qualifier": v.get("alasan_tanpa_kualifikasi"),
            "skkni": ({"code": sk.get("kode"), "title": sk.get("judul"), "relation": sk.get("hubungan"),
                       "confirmed_by_second_model": sk.get("dikonfirmasi"),
                       "same_level": sk.get("tingkat_sama")} if sk else None),
            "marks": {"not_work": (v.get("tanda") or {}).get("bukan_pekerjaan"),
                      "mixed_works": (v.get("tanda") or {}).get("keluarga_campuran"),
                      "marker_reason": (v.get("tanda") or {}).get("alasan"),
                      "flags": v.get("flags", [])},
            "refusal_problems": v.get("problems") if not v.get("accepted") else None,
        }})
Path(sys.argv[2]).write_text(json.dumps(pack, ensure_ascii=False, indent=1), encoding="utf-8")
acc = sum(1 for p in pack if p["written"]["accepted"])
print(len(pack), "cases,", acc, "accepted ->", sys.argv[2])
