"""An invented finished run for the DACUM chart, the theme audit and the review package tests
(tests/test_dacum.py, tests/test_themes.py, tests/test_review_package.py,
tests/test_dashboard_v3.py).

Every name, phrase and sentence is invented. Posting ids are assembled at run time (the
hygiene test reads this file), and no file under DATA/ is read.

    run = make_run(tmp_dir)     # writes <tmp>/runs/fx_run_v1/ and <tmp>/gs/, returns paths
"""
from __future__ import annotations

import json
from pathlib import Path

RUN_NAME = "fx_run_v1"
EMPLOYER = "PT Rekaan Maju Sentosa"          # invented
EMPLOYER_LOOSE = "Rekaan Maju Sentosa"
N_POSTINGS = 60


def pid(i: int) -> str:
    """An invented posting id of the study's shape, assembled at run time."""
    return "u-" + format(0xABC0000000000 + i, "016x")


def _demand(n, d=N_POSTINGS):
    return {"n_postings": n, "share": round(n / d, 6), "ci95": [0.0, 1.0]}


def _samples(ids, phrase, sentence):
    return [{"evidence_id": f"{pid(i)}#00{k % 10}:0-10:SH", "text": phrase,
             "sentence_text": sentence.format(i=i)} for k, i in enumerate(ids)]


def _comp(cid, family, level, text, obj, status, n, *, blockers=(), okupasi=None, kkni=3,
          tools=(), knowledge=(), members=(), samples=(), evidence_ids=(), mark=None,
          coverage="tercakup_sebagian"):
    return {
        "competency_id": cid,
        "statement": {"text": text, "object": obj, "grounding": 0.91},
        "n_postings": n, "n_posting_groups": max(1, n // 2), "n_evidence": n,
        "kkni": {"level": kkni, "confident": False},
        "okupasi": [okupasi] if okupasi else [],
        "cognitive": {"code": level, "level": {"C2": "memahami", "C3": "menerapkan",
                                               "C4": "menganalisis", "C6": "mencipta"}[level]},
        "family": {"id": family, "n_postings": n + 5},
        "evidence": {"group_id": family,
                     "members": [{"text": m, "n_postings": n - j} for j, m in enumerate(members)],
                     "technologies": [{"text": t} for t in tools],
                     "knowledge": [{"text": k} for k in knowledge],
                     "knowledge_context": [], "soft_skills": [{"text": "komunikasi"}],
                     "work_behaviours": [{"text": "teliti"}], "knowledge_objects": [{"text": obj}],
                     "evidence_ids": list(evidence_ids), "samples": list(samples)},
        "demand": _demand(n),
        "general_duty": {"mark": mark} if mark else {},
        "contract": {"status": status, "blockers": list(blockers),
                     "grounding_check": "lexical>=0.80",
                     "blockers_to_formal_review": ["corpus_not_yet_valid_for_indonesian_claim"]},
        "coverage": {"SKKNI": {"proposed": coverage, "best_similarity": 0.61,
                               "matches": [{"ref_id": "J.00REK00.001.1",
                                            "title": "Membangun Aplikasi Rekaan",
                                            "similarity": 0.61}]}},
    }


OKU_PROG = {"occupation_en": "Programmer", "occupation_id": "Pemrogram", "is_official": True,
            "cosine": 0.8}
OKU_WEB = {"occupation_en": "Web Developer", "occupation_id": "Pengembang Web",
           "is_official": False, "cosine": 0.7}
OKU_DATA = {"occupation_en": "Data Engineer", "occupation_id": "Insinyur Data",
            "is_official": False, "cosine": 0.7}


def build_parts() -> dict:
    """comps, groups, formulated statements, by_stratum, report and evidence rows."""
    aw, ex = "eksploratif_menunggu_korpus", "eksploratif"
    web_ids, pipe_ids = list(range(0, 30)), list(range(30, 45))
    web_sentence = ("We at PT Rekaan Maju Sentosa develop web applications with Laravel; "
                    "apply at https://karir.rekaan-maju.co.id or hr@rekaan-maju.co.id ({i})")
    comps = [
        _comp("comp-cluster_h0001@C3", "cluster_h0001", "C3", "Develop web applications",
              "web applications", aw, 30, okupasi=OKU_PROG, kkni=4,
              tools=("Laravel", "PHP"), knowledge=("MVC",),
              members=("develop web applications",
                       "Develop web applications at PT Rekaan Maju Sentosa"),
              samples=_samples(web_ids[:6], "develop web applications", web_sentence),
              evidence_ids=[f"{pid(i)}#001:0-10:SH" for i in web_ids]),
        _comp("comp-cluster_h0001@C6", "cluster_h0001", "C6", "Build web applications",
              "web applications", aw, 12, okupasi=OKU_WEB, kkni=5, tools=("Laravel",),
              members=("build web applications with Laravel",),
              samples=_samples(web_ids[:4], "build web applications", web_sentence),
              evidence_ids=[f"{pid(i)}#002:0-10:SH" for i in web_ids[:12]]),
        _comp("comp-cluster_h0002@C4", "cluster_h0002", "C4", "Build data pipelines",
              "data pipelines", aw, 15, okupasi=OKU_DATA, kkni=4, tools=("Airflow",),
              members=("build data pipelines", "maintain data pipelines"),
              samples=_samples(pipe_ids[:5], "build data pipelines",
                               "You will build data pipelines in Airflow ({i})"),
              evidence_ids=[f"{pid(i)}#003:0-10:SH" for i in pipe_ids]),
        _comp("comp-cluster_h0004@C3", "cluster_h0004", "C3", "Develop solutions", "solutions",
              ex, 25, blockers=["statement_too_general"], okupasi=OKU_PROG,
              members=("develop solutions",), mark="terlalu_umum",
              samples=_samples(range(45, 48), "develop solutions", "Develop solutions ({i})"),
              evidence_ids=[f"{pid(i)}#004:0-10:SH" for i in range(45, 55)]),
        _comp("comp-cluster_h0003@C2", "cluster_h0003", "C2", "Understand rekaan", "rekaan", ex,
              3, blockers=["too_few_postings"], members=("understand rekaan",),
              evidence_ids=[f"{pid(i)}#005:0-10:SH" for i in range(55, 58)]),
        # ON the working list and marked too general (a task, never a held-back general duty);
        # its rule statement names ".NET" the way the upstream text writes it, without the dot;
        # one of its phrases occurs in a single posting (pid 59, see the evidence below)
        _comp("comp-cluster_h0006@C3", "cluster_h0006", "C3", "Maintain NET applications",
              "NET applications", aw, 8, okupasi=OKU_PROG, tools=(".NET", "C#"),
              members=("maintain net applications", "maintain legacy .NET applications"),
              mark="terlalu_umum",
              samples=_samples([59], "maintain legacy .NET applications",
                               "Maintain legacy .NET applications ({i})")
              + _samples([50, 51], "maintain net applications",
                         "Maintain NET applications daily ({i})"),
              evidence_ids=[f"{pid(i)}#006:0-10:SH" for i in range(50, 58)]),
    ]
    groups = []
    for fid, status, n in (("cluster_h0001", "sahih", 35), ("cluster_h0002", "perlu_dipecah", 20),
                           ("cluster_h0003", "sahih", 3), ("cluster_h0004", "sahih", 25),
                           ("cluster_h0005", "penampung_proses_penunjang", 9),
                           ("cluster_h0006", "sahih", 8)):
        own = [c for c in comps if c["family"]["id"] == fid]
        # a grouping label quotes phrases; the one of h0006 quotes a phrase of one posting
        groups.append({"group_id": fid, "status": status, "status_flags": [],
                       "label": f"label of {fid[-4:]}: " + (
                           "maintain legacy .NET applications, maintain net applications"
                           if fid == "cluster_h0006" else "invented"),
                       "n_postings": n,
                       "members": [m for c in own for m in c["evidence"]["members"]]
                       or [{"text": "attend meetings", "n_postings": 9}],
                       "technologies": [t for c in own for t in c["evidence"]["technologies"]],
                       "knowledge_objects": [{"text": "rapat"}] if not own else
                       own[0]["evidence"]["knowledge_objects"],
                       "work_profile": {"main": "rapat" if not own else
                                        own[0]["statement"]["object"]},
                       "evidence_ids": [e for c in own for e in c["evidence"]["evidence_ids"]]})
    formulated = {
        "comp-cluster_h0001@C3": {"accepted": True, "pernyataan": "Mengembangkan aplikasi web",
                                  "statement_en": "Develop web applications", "flags": []},
        # a written statement that names its own tool: kept verbatim and marked
        "comp-cluster_h0001@C6": {"accepted": True,
                                  "pernyataan": "Membangun aplikasi web dengan Laravel",
                                  "statement_en": "Build web applications with Laravel",
                                  "flags": []},
        # comp-cluster_h0002@C4 has no written statement: the rule statement, "belum ditulis"
    }
    by_stratum = {"competencies": {
        c["competency_id"]: {"indonesia": _demand(c["n_postings"] // 2, 20),
                             "asean": _demand(c["n_postings"] // 3, 20),
                             "oecd": _demand(c["n_postings"] - c["n_postings"] // 2
                                             - c["n_postings"] // 3, 20)}
        for c in comps}}
    # the fields the admin page's "Run" view reads, so the invented run renders there too
    report = {"notice": "ENGINEERING RUN: invented fixture",
              "denominators": {"n_postings": N_POSTINGS},
              "n_evidence": 0, "n_competencies": len(comps), "evidence_source": "fixture",
              "seconds": 0.0,
              "grouping": {"grouping_version": "grouping-fx", "n_groups": len(groups)},
              "contract": {"version": "contract-v3"},
              "temporal": {"windows": [{"start": "2026-01", "end": "2026-06", "included": True},
                                       {"start": "2026-07", "end": "2026-12", "included": True}]}}
    evidence = []
    for c in comps:
        tools = [t["text"] for t in c["evidence"]["technologies"]]
        for e in c["evidence"]["evidence_ids"]:
            p = e.split("#")[0]
            evidence.append({"evidence_id": e, "posting_id": p, "tag": "SH",
                             "text": c["statement"]["text"].lower(),
                             "sentence_text": f"{c['statement']['text']} here"})
            for k, t in enumerate(tools):
                evidence.append({"evidence_id": e.replace(":SH", f":T{k}"), "posting_id": p,
                                 "tag": "TT", "text": t, "sentence_text": f"Use {t}"})
    # a phrase of one posting only, outside every family
    evidence.append({"evidence_id": f"{pid(59)}#007:0-10:SH", "posting_id": pid(59), "tag": "SH",
                     "text": "maintain legacy .NET applications",
                     "sentence_text": "Maintain legacy .NET applications (59)"})
    report["n_evidence"] = len(evidence)
    return {"comps": comps, "groups": groups, "formulated": formulated,
            "by_stratum": by_stratum, "report": report, "evidence": evidence}


THEMES_TSV = (
    "theme_id\tlabel_id\tlabel_en\tterms_en\tterms_id\tlist\tsource\tadded_on\tnote\n"
    "web\tAplikasi web\tWeb applications\tweb application*\taplikasi web\tgladi\tfixture\t"
    "2026-12-03\t\n"
    "laravel\tLaravel\tLaravel\tlaravel\t\tgladi\tfixture\t2026-12-03\t\n"
    "standup\tRapat harian\tStand-ups\tstandup*\trapat harian\tgladi\tfixture\t2026-12-03\t\n"
    "quantum\tKomputasi kuantum\tQuantum computing\tquantum\tkuantum\tgladi\tfixture\t"
    "2026-12-03\t\n")


def make_run(root: Path, *, write_side_files: bool = True) -> dict:
    """Write the run, a sentence pool and employer groups under `root`; with
    `write_side_files`, also the DACUM chart and the theme audit of the run."""
    import pandas as pd
    root = Path(root)
    parts = build_parts()
    run = root / "runs" / RUN_NAME
    gs = root / "gs"
    run.mkdir(parents=True)
    gs.mkdir()
    for name, obj in (("competencies.json", parts["comps"]), ("groups.json", parts["groups"]),
                      ("formulated.json", {"statements": parts["formulated"]}),
                      ("by_stratum.json", parts["by_stratum"]),
                      ("report.json", parts["report"])):
        (run / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame(parts["evidence"]).to_parquet(run / "evidence.parquet")
    strata = ("indonesia", "asean", "oecd")
    pool = [{"posting_id": pid(i), "site": "indeed" if i % 2 else "lowongku",
             "country_iso": ("ID", "SG", "US")[i % 3], "stratum": strata[i % 3],
             "date_posted": f"2026-{1 + i % 12:02d}-15",
             "sentence_text": ("We build web applications" if i < 30 else "Daily standups")}
            for i in range(N_POSTINGS)]
    pd.DataFrame(pool).to_parquet(gs / "sentence_pool.parquet")
    pd.DataFrame({"posting_id": [pid(i) for i in range(N_POSTINGS)],
                  "group_id": [f"g{i % 20}" for i in range(N_POSTINGS)]}).to_parquet(
        gs / "leakage_groups.parquet")
    themes = root / "marker_themes_fx.tsv"
    themes.write_text(THEMES_TSV, encoding="utf-8")
    if write_side_files:
        from competency import dacum as DC
        from competency import themes as TH
        DC.write(run)
        TH.write(run, TH.ThemeAuditConfig(min_postings=3, min_share_of_postings=0.0,
                                          min_employer_groups=2), themes, gs)
    employers = {pid(i): EMPLOYER for i in range(N_POSTINGS)}
    return {"run": run, "gs": gs, "themes": themes, "parts": parts, "employers": employers,
            "packages": root / "packages"}
