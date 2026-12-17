"""Tests for dashboard_v3/ — both dashboards are run headless on invented data.

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_dashboard_v3.py

Streamlit's own test harness runs each page as a script. COMPETENCY_DATA_ROOT
points the dashboards at a temporary folder, so nothing under DATA/ is read or
written. No embedding model, no network.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streamlit.testing.v1 import AppTest                                   # noqa: E402

from competency import profile as PF                                       # noqa: E402

PUBLIC = str(PROJECT_ROOT / "dashboard_v3" / "public.py")
ALL_STATUSES = ("siap_ditelaah_formal", "kandidat_tinjauan", "eksploratif")
ADMIN = str(PROJECT_ROOT / "dashboard_v3" / "admin.py")


def _comp(cid, text, status, n, members):
    return {"competency_id": cid, "stream": "technical", "n_postings": n,
            "share_of_postings": n / 100, "n_posting_groups": n, "group_status": "sahih",
            "n_evidence": n,
            "statement": {"text": text, "verb": text.split()[0].lower(), "krathwohl": "apply",
                          "language": "en", "grounding": 1.0, "notes": []},
            "contract": {"status": status, "blockers": [] if status != "eksploratif" else ["postings<5"]},
            "kkni": {"level": 4, "confident": False, "similarity": 0.3},
            "cognitive": {"level": "create", "code": "C6", "share": 0.9,
                          "n_postings_with_a_verb": 10, "share_of_group_postings": 0.8,
                          "highest": {"level": "create", "code": "C6", "share": 0.9},
                          "levels": [{"level": "create", "code": "C6", "n_postings": 9,
                                      "share": 0.9},
                                     {"level": "apply", "code": "C3", "n_postings": 2,
                                      "share": 0.2}]},
            "okupasi": [{"occupation_en": "Junior Programmer"}],
            "coverage": {"SKKNI": {"proposed": "tercakup_sebagian", "best_similarity": 0.5,
                                   "validated_by_expert": False,
                                   "matches": [{"ref_id": "J.1", "title": "Develop software",
                                                "group": "x", "similarity": 0.5}]}},
            "temporal": {"shares": [0.1, 0.2, 0.3], "direction": "naik", "volatility": "sedang",
                         "trend": "tidak_terdeteksi", "persistence_weight": 0.6},
            "evidence": {"group_id": cid, "label": text,
                         "members": [{"text": m, "tag": "SH", "n_postings": n, "n_evidence": n}
                                     for m in members],
                         "technologies": [{"text": "Docker", "n_postings": 3}],
                         "knowledge_context": [], "tag_counts": {"SH": n}, "cohesion": 0.8,
                         "evidence_ids": [], "samples": [{"evidence_id": "e", "text": members[0],
                                                          "tag": "SH",
                                                          "sentence_text": "An invented sentence."}]}}


def _env():
    """A temporary data root with one run and (optionally) one draft profile."""
    root = Path(tempfile.mkdtemp(prefix="dash_"))
    run = root / "runs" / "run_a"
    run.mkdir(parents=True)
    comps = [_comp("c1", "Develop REST APIs", "kandidat_tinjauan", 12, ["develop rest apis"]),
             _comp("c2", "Perform unit testing", "eksploratif", 3, ["unit testing"])]
    (run / "competencies.json").write_text(json.dumps(comps), encoding="utf-8")
    (run / "groups.json").write_text(json.dumps([
        {"group_id": "g1", "status": "sahih", "label": "develop rest apis", "n_postings": 12,
         "cohesion": 0.8, "status_flags": [], "members": comps[0]["evidence"]["members"]},
        {"group_id": "g2", "status": "berfrekuensi_rendah", "label": "x", "n_postings": 2,
         "cohesion": 0.7, "status_flags": ["weak_low_frequency"],
         "members": comps[1]["evidence"]["members"]}]), encoding="utf-8")
    (run / "report.json").write_text(json.dumps({
        "notice": "ENGINEERING RUN: test", "evidence_source": "test", "seconds": 1.0,
        "denominators": {"n_postings": 100, "n_sentences": 900}, "n_evidence": 15,
        "n_evidence_by_tag": {"SH": 15}, "n_competencies": 2,
        "status_distribution": {"kandidat_tinjauan": 1, "eksploratif": 1},
        "grouping": {"n_groups": 2, "status_distribution": {"sahih": 1, "berfrekuensi_rendah": 1},
                     "n_evidence_grouped": 15, "n_evidence_left_ungrouped": 0},
        "statement_method": "deterministic-v1", "verb_table_version": "v", "grounding_version": "g",
        "contract": {"min_postings": 5}}), encoding="utf-8")
    os.environ["COMPETENCY_DATA_ROOT"] = str(root)
    return root, run


def _ok(at) -> None:
    assert not at.exception, [e.value for e in at.exception]


def test_the_framework_tab_shows_each_step_and_what_it_did():
    """The researcher, 2026-11-22: "the dashboard is to visualize and prove that the
    framework works". The profile carries the steps (counts only) and the tab shows them."""
    root, run = _env()
    (run / "rootcause").mkdir()
    (run / "rootcause" / "final.json").write_text(json.dumps({
        "1": {"verdict": "bad", "origin": "GROUPING"}, "2": {"verdict": "good", "origin": "NONE"}}),
        encoding="utf-8")
    p = PF.build(run, "2026-1", profiles_dir=root / "profiles")
    fw = p["framework"]
    keys = [s["key"] for s in fw["steps"]]
    assert keys == ["corpus", "filter", "extraction", "grouping", "structure", "weighting",
                    "status", "statements"]
    corpus = fw["steps"][0]["numbers"]
    assert corpus == {"n_postings": 100, "n_sentences": 900}
    assert fw["checks"]["root_cause_sample"] == {"n": 2, "verdicts": {"bad": 1, "good": 1},
                                                 "first_faulty_stage": {"GROUPING": 1, "NONE": 1}}
    # no corpus text travels in the summary: only counts, versions and settings
    assert "develop rest apis" not in json.dumps(fw).lower()
    at = AppTest.from_file(PUBLIC).run(timeout=60)
    _ok(at)
    subheaders = [s.value for s in at.subheader]
    assert "1. Korpus lowongan" in subheaders and "9. Profil ini" in subheaders
    assert any(s.startswith("Pemeriksaan kerangka") for s in subheaders)
    # what each step uses and why (competency/framework_methods.json; the researcher,
    # 2026-11-22: "explain what tools/routine/tech/model/algorithm ... and why", "write it in
    # the dashboard as well"): one expander per run step, and the steps before and after a run
    from dashboard_v3 import framework_view as FV
    meth = FV.load_methods()
    assert meth and {s["key"] for s in meth["steps"]} >= {
        "corpus", "filter", "extraction", "grouping", "structure", "weighting", "status", "statements"}
    labels = [e.label for e in at.expander]
    assert labels.count("Alat, model, algoritma, dan alasannya") >= 8
    assert "Sebelum run: data, standar emas, dan model" in subheaders
    assert "Langkah lain kerangka" in subheaders
    # the document is generated from the same file, so the two cannot drift apart
    from competency.framework import METHODS_DOC, methods_markdown
    assert METHODS_DOC.read_text(encoding="utf-8") == methods_markdown()


def test_public_dashboard_says_so_when_no_profile_exists():
    _env()
    at = AppTest.from_file(PUBLIC).run(timeout=60)
    _ok(at)
    assert any("Belum ada profil" in i.value for i in at.info)


def test_public_dashboard_shows_a_draft_with_its_warning_and_the_evidence():
    root, run = _env()
    PF.build(run, "2026-1", profiles_dir=root / "profiles")
    at = AppTest.from_file(PUBLIC).run(timeout=60)
    _ok(at)
    assert at.title[0].value == "Profil Kompetensi RPL 2026-1"
    assert any("DRAFT" in w.value and "belum boleh dikutip" in w.value for w in at.warning)
    assert [m.value for m in at.metric][:4] == ["100", "15", "2", "2"]
    text = " ".join(m.value for m in at.markdown)
    assert "Develop REST APIs" in text and "Frasa dari lowongan" in text
    # the level is the one the postings' verbs ask for, with the Bloom code
    assert "Tingkat kognitif yang diminta lowongan: **C6 mencipta**" in text
    assert "90% dari 10 lowongan yang memakai kata kerja" in text
    assert any("An invented sentence." in c.value for c in at.caption)
    assert any("Versi pertama" in i.value for i in at.info)


def test_public_dashboard_draws_the_cluster_map_of_knowledge_and_technology():
    from competency import termmap as TM
    from dashboard_v3 import termmap_view as TV
    root, run = _env()
    rows = []
    for s, terms in enumerate([["React", "TypeScript", "CSS"], ["Python", "pandas", "Docker"]]):
        for p in range(12):
            rows += [(f"p{s}-{p}", "TT", t.lower(), t) for t in terms]
            rows.append((f"p{s}-{p}", "KN", f"topic {s}", f"topic {s}"))
    tm = TM.build(rows, 24, TM.TermMapConfig(n_clusters=2))
    (run / "term_map.json").write_text(json.dumps(tm), encoding="utf-8")
    PF.build(run, "2026-1", profiles_dir=root / "profiles")
    assert (root / "profiles" / "drafts" / "2026-1" / "term_map.json").is_file()
    at = AppTest.from_file(PUBLIC).run(timeout=90)
    _ok(at)
    assert any("8 dari 8 istilah" in c.value and "2 kelompok" in c.value for c in at.caption)
    assert any(s.value == "Kelompok" for s in at.subheader)
    # one cluster in focus: its terms, and the competencies that use them
    at.selectbox(key="termmap_cluster").select(
        next(t["cluster"] for t in tm["terms"] if t["term"] == "Docker")).run(timeout=90)
    _ok(at)
    assert any("Kompetensi yang memakai istilah kelompok ini" in m.value for m in at.markdown)
    # a cluster keeps its colour when a filter removes other clusters' points
    df, domain, colours = TV.frame(tm)
    assert len(domain) == 2 and colours == TV.PALETTE[:2]
    hit = TV.related_competencies([{"statement": {"text": "X"}, "n_postings": 3,
                                    "evidence": {"technologies": [{"text": "docker"}]}}], {"Docker"})
    assert hit == [{"Pernyataan kompetensi": "X", "Lowongan": 3, "Istilah kelompok ini": "docker"}]


def test_public_dashboard_shows_related_competencies_per_level_and_filters_by_level():
    root, run = _env()
    comps = json.loads((run / "competencies.json").read_text(encoding="utf-8"))
    rel = [{"competency_id": "c1", "code": "C6", "level": "create",
            "statement": "Develop websites", "n_postings": 12},
           {"competency_id": "c2", "code": "C3", "level": "apply",
            "statement": "Apply web programming", "n_postings": 3}]
    for c, r in zip(comps, rel):
        c["statement"]["text"] = r["statement"]
        c["cognitive"] = {"level": r["level"], "code": r["code"], "n_postings": r["n_postings"],
                          "share_of_family_postings": r["n_postings"] / 14,
                          "n_family_postings": 14, "n_family_postings_with_a_verb": 14}
        c["family"] = {"id": "f1", "label": "web", "n_postings": 14, "competencies": rel,
                       "description": {"text": "A paragraph for the whole family.",
                                       "method": "v2-generator"}}
    (run / "competencies.json").write_text(json.dumps(comps), encoding="utf-8")
    PF.build(run, "2026-1", profiles_dir=root / "profiles")
    at = AppTest.from_file(PUBLIC).run(timeout=90)
    _ok(at)
    text = " ".join(m.value for m in at.markdown)
    assert "Tingkat kognitif: **C6 mencipta**" in text and "dari 14 lowongan rumpun" in text
    assert "Kompetensi serumpun, per tingkat kognitif" in text
    assert "A paragraph for the whole family." in text
    # an institution keeps only the levels it teaches to (here the C3 one is exploratory,
    # which the list hides until it is asked for)
    at.sidebar.multiselect[0].set_value(list(ALL_STATUSES)).run(timeout=90)
    at.sidebar.multiselect[2].set_value(["C3"]).run(timeout=90)
    _ok(at)
    assert any("1 dari 2 rekomendasi" in c.value for c in at.caption)
    assert "Tingkat kognitif: **C3 menerapkan**" in " ".join(m.value for m in at.markdown)


def test_public_dashboard_shows_the_formulated_statement_and_its_skkni_match():
    root, run = _env()
    (run / "formulated.json").write_text(json.dumps({"statements": {
        "c1": {"accepted": True, "pernyataan": "Mengembangkan REST API sesuai prinsip REST",
               "statement_en": "Develop RESTful APIs", "sumber_rumusan": "pasar",
               "kualifikasi": [{"id": "S1", "kind": "standard", "text": "REST principles",
                                "n_postings": 5}],
               "skkni": {"kode": "J.620100.032.01", "judul": "Menerapkan Code Review",
                         "tahun": "2016", "hubungan": "sama", "kode_tingkat_judul": "C3",
                         "tingkat_sama": False},
               "flags": ["keluarga_campuran: objek utama hanya 7 dari 101 lowongan"],
               "carried_from": {"run": "run_old", "competency_id": "c1", "exact": False}},
        "c2": {"accepted": False, "problems": ["x"]}}}), encoding="utf-8")
    PF.build(run, "2026-1", profiles_dir=root / "profiles")
    at = AppTest.from_file(PUBLIC).run(timeout=90)
    _ok(at)
    text = " ".join(m.value for m in at.markdown)
    assert "Mengembangkan REST API sesuai prinsip REST" in text
    assert "REST principles (5 lowongan)" in text
    assert "SKKNI J.620100.032.01 (2016)" in text and "judul SKKNI pada C3" in text
    assert any("Pernyataan aturan (tanpa model bahasa): Develop REST APIs" in c.value
               for c in at.caption)
    # a mark is shown, readably, and the competency stays in the list (marked, not left out)
    assert any("Kelompok campuran: objek utama hanya 7 dari 101 lowongan" in w.value for w in at.warning)
    assert any("Tanda tidak mengubah status" in c.value for c in at.caption)
    # a statement carried over from the previous draft says so (EXP-035)
    assert any("dibawa dari draf sebelumnya" in c.value for c in at.caption)
    # a competency without an accepted formulation keeps the rule statement
    from dashboard_v3 import common as CM
    assert CM.statement_text({"statement": {"text": "Perform unit testing"}}) == "Perform unit testing"
    rec = {"formulated": {"flags": ["bukan_pekerjaan: slogan", "kalimat_berulang: 6 lowongan",
                                    "bukan_pekerjaan: lagi", "something else"]}}
    assert CM.mark_labels(rec) == ["Mungkin bukan pekerjaan", "Kalimat berulang"]
    assert CM.flag_text("terlalu_umum: objeknya umum") == "Terlalu umum: objeknya umum"
    assert CM.flag_text("unknown: x") == "unknown: x" and CM.mark_labels({}) == []


def test_public_filters_narrow_the_list():
    root, run = _env()
    PF.build(run, "2026-1", profiles_dir=root / "profiles")
    at = AppTest.from_file(PUBLIC).run(timeout=60)
    _ok(at)
    # exploratory competencies are hidden until asked for (a cut phrase such as
    # "Write clean" is exploratory; the researcher, 2026-11-21)
    assert any(c.value.startswith("1 dari 2 rekomendasi") for c in at.caption)
    # (contract-v3) the default view also shows what waits only for a valid corpus
    assert at.sidebar.multiselect[0].value == ["siap_ditelaah_formal", "kandidat_tinjauan",
                                               "eksploratif_menunggu_korpus"]
    at.sidebar.multiselect[0].set_value(list(ALL_STATUSES)).run(timeout=60)
    assert any(c.value.startswith("2 dari 2 rekomendasi") for c in at.caption)
    at.text_input[0].set_value("unit testing").run(timeout=60)
    _ok(at)
    assert any(c.value.startswith("1 dari 2 rekomendasi") for c in at.caption)


def test_public_list_can_be_ordered_by_priority_or_by_demand():
    """The researcher asked (2026-11-21) whether the order shows the highest demand. The
    priority order does not quite (status and the persistence weight come first), so
    the reader chooses."""
    root, run = _env()
    comps = json.loads((run / "competencies.json").read_text(encoding="utf-8"))
    comps[1]["n_postings"] = 30                       # exploratory, but asked for more often
    (run / "competencies.json").write_text(json.dumps(comps), encoding="utf-8")
    PF.build(run, "2026-1", profiles_dir=root / "profiles")
    at = AppTest.from_file(PUBLIC).run(timeout=60)
    _ok(at)
    pick = lambda: next(s for s in at.selectbox if s.label == "Pilih pernyataan")   # noqa: E731
    at.sidebar.multiselect[0].set_value(list(ALL_STATUSES)).run(timeout=60)
    assert pick().options[0].startswith("1. Develop REST APIs")            # priority: status first
    assert any("Bobot persistensi = 50% peringkat pangsa lowongan" in c.value
               and "belum diterapkan pada kompetensi" in c.value for c in at.caption)
    at.sidebar.radio[0].set_value("lowongan").run(timeout=60)
    _ok(at)
    assert pick().options[0].startswith("2. Perform unit testing")          # 30 postings first; # stays
    assert any(c.value.startswith("2 dari 2 rekomendasi. Urutan: jumlah lowongan") for c in at.caption)
    from dashboard_v3 import common as CM
    recs = [{"rank": 1, "n_postings": 5}, {"rank": 2, "n_postings": 50}, {"rank": 3, "n_postings": 50}]
    assert [r["rank"] for r in CM.sort_recommendations(recs, "lowongan")] == [2, 3, 1]
    assert [r["rank"] for r in CM.sort_recommendations(list(reversed(recs)), "prioritas")] == [1, 2, 3]
    assert CM.weight_text({"temporal": {"persistence_weight": 0.8516}}) == "0.85"
    assert CM.weight_text({}) == "—"


def _checked_reference():
    """An invented reference whose one row a person is said to have compared with its
    report (figure and page invented): the only kind of row that may give a lift."""
    from competency import future as FU
    tmp = Path(tempfile.mkdtemp(prefix="dash_ref_"))
    (tmp / "prior.tsv").write_text(
        "row_id\tsource\treport_skill\tdirection\tpublished_figure\tlocator\tscore\t"
        "score_rule\tchecked\thorizon_year\tnote\n"
        f"K1\tWEF_FutureOfJobs_2027\tInvented cloud skill\trising\t85\tp. 9\t0.85\t"
        f"{FU.FIGURE_RULE}\tyes\t2030\tan invented note on the row\n", encoding="utf-8")
    (tmp / "concordance.tsv").write_text(
        "term\tkind\trow_id\tauthor\treviewed\tnote\n"
        f"docker\t{FU.LINK_TERM}\tK1\tinvented\tno\t\n", encoding="utf-8")
    return FU.load_reference(tmp / "prior.tsv", tmp / "concordance.tsv")


def _env_with_future(checked: bool = True):
    """The usual run plus its future-relevance side file, computed by the real step on
    invented evidence: c1's phrases share a sentence with an invented use of a container
    tool in 6 of its 12 postings; c2 has nothing a report lists.
    `checked`: with an invented reference whose row is checked (it gives a lift), or with the
    tracked DRAFT reference, of which no row is checked (labels only)."""
    from competency import future as FU
    root, run = _env()
    comps = json.loads((run / "competencies.json").read_text(encoding="utf-8"))
    rows = []
    for c, n, tool_in in ((comps[0], 12, 6), (comps[1], 3, 0)):
        ids = []
        for i in range(n):
            sid, pid = f"{c['competency_id']}-p{i}#001", f"{c['competency_id']}-p{i}"
            ids.append(f"{sid}:0-9:SH")
            rows.append((f"{sid}:0-9:SH", sid, pid, "SH", "an invented phrase"))
            if i < tool_in:
                rows.append((f"{sid}:20-26:TT", sid, pid, "TT", "docker" if checked else "siem"))
        c["evidence"]["evidence_ids"] = ids
        # the two figures of a time row that the three-part persistence weight is made from
        c["temporal"].update(current_share=0.3 if tool_in else 0.1,
                             relative_slope=0.5 if tool_in else 0.2)
    (run / "competencies.json").write_text(json.dumps(comps), encoding="utf-8")
    out = FU.compute(comps, rows, _checked_reference() if checked else None)
    out["run"] = run.name
    (run / FU.FILE_NAME).write_text(json.dumps(out), encoding="utf-8")
    return root, run


def test_public_detail_shows_three_labelled_signals_and_where_the_future_relevance_comes_from():
    """Demand, the direction inside the corpus (exploratory) and the future relevance are
    shown apart, each under its own label; the third names the report skill, the member
    skill, its share and its source, and says it is a global prior."""
    root, run = _env_with_future()
    PF.build(run, "2026-1", profiles_dir=root / "profiles")
    at = AppTest.from_file(PUBLIC).run(timeout=90)
    _ok(at)
    text = " ".join(m.value for m in at.markdown)
    for label in ("Sinyal 1 · Permintaan", "Sinyal 2 · Arah di korpus (eksploratif)",
                  "Sinyal 3 · Relevansi masa depan (prior eksternal)"):
        assert label in text, label
    assert "Diminta oleh 12 lowongan" in text
    assert "Arah pangsa lowongan antarjendela waktu: naik (eksploratif)" in text
    assert ("tercantum sebagai “Invented cloud skill” (WEF_FutureOfJobs_2027), "
            "melalui “docker” yang disebut 50% lowongan kompetensi ini (6 lowongan)") in text
    assert "cara cocok: nama yang sama; nilai 0.85." in text and "(draf," not in text
    captions = " ".join(c.value for c in at.caption)
    assert "prior eksternal global, bukan bukti kebutuhan Indonesia" in captions
    assert "masih DRAF" not in captions                       # every row of this one is checked
    assert "pernyataan kompetensi tetap tidak menyebut alat" in captions
    assert "Bobot persistensi tiga bagian (dilaporkan, tidak mengurutkan)" in captions
    assert any(e.label.startswith("Dasar relevansi masa depan") for e in at.expander)
    # the default order is the one it was, and the list shows no new column for it
    assert at.sidebar.radio[0].value == "prioritas"
    assert any("Urutan: status, lalu bobot persistensi" in c.value for c in at.caption)
    # a competency no report lists: "tidak tercantum", and no number
    at.sidebar.multiselect[0].set_value(list(ALL_STATUSES)).run(timeout=90)
    at.text_input[0].set_value("unit testing").run(timeout=90)
    _ok(at)
    text = " ".join(m.value for m in at.markdown)
    assert "Menurut laporan eksternal: tidak tercantum pada laporan" in text
    assert "(tanpa nilai)" in text and "nilai 0." not in text
    from dashboard_v3 import common as CM
    assert CM.future_value_text({"future": {"lift": None}}) == "—"
    assert CM.future_text({}) == "belum dihitung untuk profil ini"
    assert "belum dapat dibaca" in CM.direction_text({"temporal": None})
    # the note of the reference row stands beside the member in the basis table
    p = json.loads((root / "profiles" / "drafts" / "2026-1" / "profile.json").read_text(
        encoding="utf-8"))
    c1 = next(r for r in p["recommendations"] if r["competency_id"] == "c1")
    basis = CM.future_rows(c1, p["future"]["rows"])
    assert basis[0]["Catatan baris rujukan"] == "an invented note on the row"
    assert basis[0]["Ikut mengurutkan"] == "ya" and basis[0]["Lowongan"] == 6


def test_a_draft_reference_is_shown_as_labels_and_gives_no_value_anywhere():
    """The review of 2026-12-03: a row whose own note doubts it ordered by default. Now a
    row nobody compared with its report is a label: named beside the competency with the
    reason, no value in the detail, none in the list, and the second order says that it is
    the demand order."""
    root, run = _env_with_future(checked=False)
    p = PF.build(run, "2026-1", profiles_dir=root / "profiles")
    assert p["future"]["reference_is_a_draft"] and not p["future"]["unchecked_rows_give_a_lift"]
    assert all(r["future"]["lift"] is None for r in p["recommendations"])
    at = AppTest.from_file(PUBLIC).run(timeout=90)
    _ok(at)
    text = " ".join(m.value for m in at.markdown)
    assert ("Menurut laporan eksternal: tidak tercantum pada baris rujukan yang boleh "
            "mengurutkan (tanpa nilai); disebut sebagai label saja: “Cybersecurity and "
            "networks” (WEF_FutureOfJobs_2027; baris belum diperiksa terhadap laporan)") in text
    assert "nilai 0." not in text
    captions = " ".join(c.value for c in at.caption)
    assert "masih DRAF" in captions and "tidak memberi nilai dan tidak mengurutkan" in captions
    from dashboard_v3 import common as CM
    c1 = next(r for r in p["recommendations"] if r["competency_id"] == "c1")
    basis = CM.future_rows(c1, p["future"]["rows"])
    siem = next(b for b in basis if b["Sumber"] == "WEF_FutureOfJobs_2027")
    assert siem["Ikut mengurutkan"] == "tidak: baris belum diperiksa terhadap laporan"
    assert siem["Baris sudah diperiksa terhadap laporan"] == "belum"
    # what the earlier edition said stands beside the row, and that nobody checked it
    assert "edisi 2025: Networks and cybersecurity (+70)" in siem["Catatan baris rujukan"]
    assert CM.future_value_text(c1) == "—"
    # the second order is offered (the profile carries it) and its caption says what it is here
    at.sidebar.radio[0].set_value("prioritas_v2").run(timeout=90)
    _ok(at)
    cap = next(c.value for c in at.caption if "rekomendasi. " in c.value)
    assert "Tidak ada kompetensi profil ini yang mendapat nilai relevansi masa depan" in cap
    assert "baris yang belum diperiksa tidak mengurutkan" in cap
    assert "sama dengan urutan permintaan" in cap and "skor prioritas v2" not in cap


def test_public_list_offers_a_third_order_and_keeps_the_first_as_the_default():
    root, run = _env_with_future()
    comps = json.loads((run / "competencies.json").read_text(encoding="utf-8"))
    # more competencies of c1's status, listed by no report; c3 is asked for a little more
    # often than c1 and has the highest persistence weight
    extra = _comp("c3", "Maintain databases", "kandidat_tinjauan", 13, ["maintain databases"])
    extra["temporal"]["persistence_weight"] = 0.9
    comps.append(extra)
    comps += [_comp(f"c{k}", f"Write reports {k}", "kandidat_tinjauan", n, [f"write reports {k}"])
              for k, n in ((4, 5), (5, 6), (6, 7))]
    (run / "competencies.json").write_text(json.dumps(comps), encoding="utf-8")
    from competency import future as FU
    fut = json.loads((run / FU.FILE_NAME).read_text(encoding="utf-8"))
    fut["competencies"]["c3"] = dict(fut["competencies"]["c2"])
    (run / FU.FILE_NAME).write_text(json.dumps(fut), encoding="utf-8")
    p = PF.build(run, "2026-1", profiles_dir=root / "profiles")
    recs = {r["competency_id"]: r for r in p["recommendations"]}
    # first order: the persistence weight puts c3 first. Second order: the listed c1 passes
    # it (0.75 x 0.75 + 0.25 x 0.85 against 0.75 x 1.0); the exploratory c2 stays last
    assert (recs["c3"]["rank"], recs["c1"]["rank"]) == (1, 2)
    assert (recs["c1"]["rank_v2"], recs["c3"]["rank_v2"]) == (1, 2)
    assert recs["c2"]["rank"] == recs["c2"]["rank_v2"] == 6
    at = AppTest.from_file(PUBLIC).run(timeout=90)
    _ok(at)
    pick = lambda: next(s for s in at.selectbox if s.label == "Pilih pernyataan")   # noqa: E731
    assert len(at.sidebar.radio[0].options) == 3 and at.sidebar.radio[0].value == "prioritas"
    assert pick().options[0].startswith("1. Maintain databases")
    at.sidebar.radio[0].set_value("prioritas_v2").run(timeout=90)
    _ok(at)
    assert pick().options[0].startswith("2. Develop REST APIs")        # the column # stays
    assert any("skor prioritas v2" in c.value and "75% peringkat permintaan" in c.value
               and "bukan bukti kebutuhan Indonesia" in c.value for c in at.caption)
    from dashboard_v3 import common as CM
    assert list(CM.ORDER_LABEL) == ["prioritas", "lowongan", "prioritas_v2"]
    rows = [{"rank": 1, "rank_v2": 3, "n_postings": 5}, {"rank": 2, "rank_v2": 1, "n_postings": 50},
            {"rank": 3, "rank_v2": 2, "n_postings": 9}]
    assert [r["rank"] for r in CM.sort_recommendations(rows, "prioritas")] == [1, 2, 3]
    assert [r["rank"] for r in CM.sort_recommendations(rows, "lowongan")] == [2, 3, 1]
    assert [r["rank"] for r in CM.sort_recommendations(rows, "prioritas_v2")] == [2, 3, 1]
    # a profile published before the second order existed keeps the first order
    old = [{"rank": 2, "n_postings": 1}, {"rank": 1, "n_postings": 9}]
    assert [r["rank"] for r in CM.sort_recommendations(old, "prioritas_v2")] == [1, 2]
    # the caption reads the split from THE PROFILE, not from today's defaults: a profile
    # built when the share was another one is described with its own share
    other = json.loads(json.dumps(p))
    other["future"]["priority"]["lambda_future"] = 0.4
    cap = CM.order_caption("prioritas_v2", 6, 6, other)
    assert "60% peringkat permintaan" in cap and "40% relevansi masa depan" in cap
    assert "75%" not in cap
    # a value that came from the mean rule is said to be a mean, by the profile's own record
    other["future"]["config"]["aggregation"] = "prevalence_weighted_mean"
    assert "rerata berbobot prevalensi atas semua keterampilan penyusun" in CM.order_caption(
        "prioritas_v2", 6, 6, other)
    # the help text no longer says the first order uses a future-domain weight
    src = (PROJECT_ROOT / "dashboard_v3" / "public.py").read_text(encoding="utf-8")
    assert "(permintaan terkini, tren, bidang" not in src
    assert "diterapkan pada kompetensi, jadi tidak ikut mengurutkan" in src


def test_a_profile_published_before_the_second_order_never_shows_it_under_its_caption():
    """The review of 2026-12-03: on a profile without rank_v2 (every profile published
    before that day) the option "Prioritas v2" showed the FIRST order under a caption that
    described the second. Such a profile is not offered the option, and whatever asks for
    its caption is told what it sees."""
    from dashboard_v3 import common as CM
    root, run = _env()
    p = PF.build(run, "2026-1", profiles_dir=root / "profiles")
    path = root / "profiles" / "drafts" / "2026-1" / "profile.json"
    # the profile as it was written before 2026-12-03: no second rank, no future block
    for r in p["recommendations"]:
        r.pop("rank_v2")
        r.pop("future")
    p.pop("future")
    p["method"].pop("priority_v2")
    path.write_text(json.dumps(p), encoding="utf-8")
    recs = p["recommendations"]
    assert not CM.has_v2_order(recs) and CM.order_options(recs) == ["prioritas", "lowongan"]
    at = AppTest.from_file(PUBLIC).run(timeout=90)
    _ok(at)
    assert len(at.sidebar.radio[0].options) == 2
    assert not any("v2" in str(o) for o in at.sidebar.radio[0].options)
    captions = " ".join(c.value for c in at.caption)
    assert "Urutan: status, lalu bobot persistensi" in captions
    assert "Prioritas v2" not in captions and "skor prioritas v2" not in captions
    text = " ".join(m.value for m in at.markdown)
    assert "Menurut laporan eksternal: belum dihitung untuk profil ini" in text
    # asked for anyway (a stored choice, another caller): the first order, and said so
    assert [r["rank"] for r in CM.sort_recommendations(list(reversed(recs)), "prioritas_v2")] == \
        sorted(r["rank"] for r in recs)
    cap = CM.order_caption("prioritas_v2", 2, 2, p)
    assert "belum memuat urutan v2; yang tampil adalah urutan pertama" in cap
    assert "skor prioritas v2" not in cap and "relevansi masa depan" not in cap.lower()
    # a profile that carries the second rank but whose run had no future relevance file: the
    # option is offered, and its caption says the order is the demand order
    PF.build(run, "2026-2", profiles_dir=root / "profiles")
    at = AppTest.from_file(PUBLIC).run(timeout=90)
    _ok(at)
    assert len(at.sidebar.radio[0].options) == 3
    at.sidebar.radio[0].set_value("prioritas_v2").run(timeout=90)
    _ok(at)
    cap = next(c.value for c in at.caption if "rekomendasi. " in c.value)
    assert "Relevansi masa depan belum dihitung untuk profil ini" in cap
    assert "sama dengan urutan permintaan" in cap and "skor prioritas v2" not in cap
    # a value is never called "tidak tercantum", and a competency without a value is never
    # given a number, whatever the record holds
    odd = {"future": {"lift": 0.8, "decided_by": None, "aggregation": "prevalence_weighted_mean"}}
    assert CM.future_text(odd).startswith("tercantum; nilai 0.80")
    assert "tanpa nilai" in CM.future_text({"future": {"lift": None, "decided_by": {"x": 1}}})


def test_public_list_hides_statements_marked_too_general_until_asked_for():
    """The researcher on draft 8 (2026-11-21): broad duties such as "Mengembangkan
    aplikasi" are not competency statements. Marked, hidden from the default list,
    one tick away."""
    root, run = _env()
    (run / "formulated.json").write_text(json.dumps({"statements": {
        "c1": {"accepted": True, "pernyataan": "Mengembangkan aplikasi", "statement_en": "Develop apps",
               "sumber_rumusan": "pasar", "skkni": None,
               "flags": ["terlalu_umum: objeknya umum ('applications')"]}}}), encoding="utf-8")
    PF.build(run, "2026-1", profiles_dir=root / "profiles")
    at = AppTest.from_file(PUBLIC).run(timeout=60)
    _ok(at)
    assert any(c.value.startswith("0 dari 2 rekomendasi") for c in at.caption)
    assert any("1 pernyataan lain disembunyikan" in c.value for c in at.caption)
    # ... and not dropped: the hidden duty is listed for the experts to elaborate
    assert any(e.label.startswith("Tugas umum yang banyak diminta (1)") for e in at.expander)
    at.sidebar.checkbox[0].check().run(timeout=60)
    _ok(at)
    assert any(c.value.startswith("1 dari 2 rekomendasi") for c in at.caption)
    assert not any(e.label.startswith("Tugas umum") for e in at.expander)   # it is in the list now
    from dashboard_v3 import common as CM
    assert CM.hidden_by_marks({"formulated": {"flags": ["bukan_pekerjaan: slogan"]}})
    assert not CM.hidden_by_marks({"formulated": {"flags": ["keluarga_campuran: x"]}})
    assert not CM.hidden_by_marks({"statement": {"text": "x"}})
    # a too-general duty is listed; one that is not work is not a duty
    duty = {"n_postings": 9, "flags": ["terlalu_umum: x", "keluarga_campuran: y"]}
    other = {"n_postings": 90, "flags": ["terlalu_umum: x", "bukan_pekerjaan: slogan"]}
    assert CM.general_duties([other, duty]) == [duty]
    # (the researcher, 2026-11-23) a duty held back from the review candidates ONLY for
    # being too general is listed too; one that is exploratory for another reason is not
    held = {"n_postings": 50, "flags": ["terlalu_umum: x"],
            "contract": {"status": "eksploratif", "blockers": ["statement_too_general"]}}
    thin = {"n_postings": 3, "flags": ["terlalu_umum: x"],
            "contract": {"status": "eksploratif",
                         "blockers": ["postings<5", "statement_too_general"]}}
    assert CM.general_duties([thin, duty, held]) == [held, duty]
    assert CM.frequent_phrases({"evidence": {"members": [
        {"text": "a", "n_postings": 1}, {"text": "b", "n_postings": 5}]}}, n=1) == ["b"]


def test_a_competency_without_a_written_statement_still_gets_the_free_too_general_mark():
    root, run = _env()
    comps = json.loads((run / "competencies.json").read_text(encoding="utf-8"))
    comps[0]["statement"]["object"] = "applications"          # "Develop applications"-like
    (run / "competencies.json").write_text(json.dumps(comps), encoding="utf-8")
    p = PF.build(run, "2026-1", profiles_dir=root / "profiles")
    rec = next(r for r in p["recommendations"] if r["competency_id"] == "c1")
    assert rec["formulated"] is None and rec["flags"][0].startswith("terlalu_umum")
    from dashboard_v3 import common as CM
    assert CM.hidden_by_marks(rec) and CM.mark_labels(rec) == ["Terlalu umum"]


class _TopicEmbedder:
    """Toy embedding for the coverage tests: one axis per topic word, one for no topic."""
    AXES = ["api", "database", "testing", "network"]

    def encode(self, texts, **kw):
        import numpy as np
        out = []
        for t in texts:
            v = [1.0 if a in t.lower() else 0.0 for a in self.AXES]
            v = np.array(v + [0.0 if any(v) else 1.0])
            out.append(v / np.linalg.norm(v))
        return np.array(out)


def _env_with_cp(verified: bool = False):
    """The usual run plus its coverage against an INVENTED second official reference
    (tests/fixtures/reference_invented/), computed by the real step with a toy embedding.
    `verified` False: every row of the reference is turned to unchecked in a temporary
    copy, as the tracked reference is until the researcher has compared it with the PDF."""
    from competency import reference as RF
    from competency import reference_coverage as RC
    fixture = PROJECT_ROOT / "tests" / "fixtures" / "reference_invented"
    folder = fixture
    if not verified:
        folder = Path(tempfile.mkdtemp(prefix="dash_cp_"))
        for name in (RF.INDEX_FILE, RF.UNITS_FILE):
            doc = json.loads((fixture / name).read_text(encoding="utf-8"))
            doc["checked"] = {"by": None, "on": None}
            for key in ("bidang", "programmes", "konsentrasi", "subjects", "units"):
                for r in doc.get(key) or []:
                    r["verified"] = False
            (folder / name).write_text(json.dumps(doc), encoding="utf-8")
    root, run = _env()
    comps = json.loads((run / "competencies.json").read_text(encoding="utf-8"))
    cfg = RC.ReferenceCoverageConfig(konsentrasi_scope=("90.1.1", "90.1.2"))
    postings = {"c1": {f"c1-p{i}" for i in range(12)}, "c2": {f"c2-p{i}" for i in range(3)}}
    strata = {p: ("indonesia" if i % 2 else "oecd")
              for ps in postings.values() for i, p in enumerate(sorted(ps))}
    out = RC.compute(comps, RF.load(folder, allow_unverified=not verified), cfg,
                     embedder=_TopicEmbedder(), postings=postings, strata=strata,
                     denominators={"indonesia": 50, "asean": 0, "oecd": 50, "all": 100})
    out["run"] = run.name
    # what RC.write records, so that profile.build takes the file as the run's own
    out["computed_from"] = {**RC.run_fingerprint(run), "reference_dir": str(folder)}
    (run / RC.FILE_NAME).write_text(json.dumps(out), encoding="utf-8")
    return root, run


def test_public_dashboard_shows_each_official_reference_apart_and_the_cp_map():
    """One column, one detail and one chart per official reference; the view "Peta CP" from
    the side of the reference; everything a proposal, and an unchecked reference said so."""
    from dashboard_v3 import common as CM
    root, run = _env_with_cp(verified=False)
    p = PF.build(run, "2026-1", profiles_dir=root / "profiles")
    refs = CM.official_references(p)
    assert [(r["name"], r["short"], r["verified"]) for r in refs] == [
        ("SKKNI", "SKKNI", True), ("SPEKTRUM_CP", "Spektrum/CP", False)]
    assert refs[0]["note"] == "usulan, belum divalidasi ahli"
    assert refs[1]["note"] == "usulan, belum divalidasi ahli; rujukan belum diperiksa peneliti"
    at = AppTest.from_file(PUBLIC).run(timeout=90)
    _ok(at)
    table = next(d.value for d in at.dataframe if "Pernyataan kompetensi" in d.value.columns
                 and "Status" in d.value.columns)
    assert "Cakupan SKKNI (usulan)" in table.columns
    assert "Cakupan Spektrum/CP (usulan)" in table.columns
    assert list(table["Cakupan SKKNI (usulan)"]) == ["Tercakup sebagian"]
    assert list(table["Cakupan Spektrum/CP (usulan)"]) == ["Tercakup jelas"]
    text = " ".join(m.value for m in at.markdown)
    assert "**Rujukan resmi · SKKNI**" in text
    assert "**Rujukan resmi · Spektrum Keahlian · Capaian Pembelajaran (CP)**" in text
    assert ("Cakupan (usulan, belum divalidasi ahli; rujukan belum diperiksa peneliti): "
            "**Tercakup jelas**") in text
    # a placement is a proposal too, and it names the element it rests on
    assert ("Penempatan menurut elemen terdekat (usulan): 90.1.1 Konsentrasi Rekaan A · "
            "konsentrasi keahlian (Fase F) · lewat elemen \"Database\" (kemiripan 1.00)") in text
    # the nearest CP elements with the part that matched and the page of the document
    detail = next(d.value for d in at.dataframe if "Bagian yang cocok" in d.value.columns)
    assert detail.iloc[0]["Unit rujukan"] == "Database"
    assert detail.iloc[0]["Bagian yang cocok"] == "Menerapkan api rekaan dalam proyek sederhana."
    assert detail.iloc[0]["Halaman dokumen"] == "3" and detail.iloc[0]["Fase"] == "F"
    assert detail.iloc[0]["Bagian menyatakan kemampuan"] == "ya"
    subheaders = [s.value for s in at.subheader]
    assert "Cakupan oleh rujukan resmi: SKKNI (usulan, belum divalidasi ahli)" in subheaders
    assert ("Cakupan oleh rujukan resmi: Spektrum Keahlian · Capaian Pembelajaran (CP) (usulan, "
            "belum divalidasi ahli; rujukan belum diperiksa peneliti)") in subheaders
    # the view from the side of the reference
    assert "Peta Capaian Pembelajaran (CP): dari sisi rujukan resmi" in subheaders
    assert any("usulan, belum divalidasi ahli" in w.value
               and "rujukan belum diperiksa peneliti" in w.value for w in at.warning)
    assert any(c.value == CM.SEEN_NOTE for c in at.caption)
    cp = next(d.value for d in at.dataframe if "Elemen CP" in d.value.columns)
    assert list(cp["Elemen CP"]) == ["1. Dasar network", "1. Database", "2. Uji rekaan",
                                     "1. Suara rekaan"]
    seen = dict(zip(cp["Elemen CP"], cp["Pada lowongan"]))
    assert seen["1. Database"] == "terlihat pada lowongan"
    assert seen["2. Uji rekaan"] == "hanya terlihat pada kompetensi eksploratif"
    assert seen["1. Suara rekaan"] == seen["1. Dasar network"] == "tidak terlihat pada lowongan"
    row = cp[cp["Elemen CP"] == "1. Database"].iloc[0]
    assert row["Kompetensi yang menjangkau"] == 1 and row["Lowongan (gabungan)"] == 12
    assert row["Lowongan Indonesia"] == 6 and row["Pangsa di Indonesia"] == "12.0%"
    # reach only through a title or a verbless part is a column of its own
    assert row[CM.ONLY_TITLE_COLUMN] == 0
    assert "tidak terlihat pada lowongan" in text and "Elemen CP yang tidak terlihat pada lowongan" in text
    # an element is never called obsolete: where the page speaks of elements, the word
    # occurs only in the note that says an unseen element is NOT obsolete
    for m in at.markdown:
        if "Fase " in m.value or "elemen" in m.value.lower():
            assert "usang" not in m.value.lower(), m.value
    assert [c.value for c in at.caption
            if "usang" in c.value.lower() and "elemen" in c.value.lower()] == [CM.SEEN_NOTE]
    assert "bukan tanda elemen tersebut usang" in CM.SEEN_NOTE
    # a checked reference carries no such label
    root, run = _env_with_cp(verified=True)
    p = PF.build(run, "2026-1", profiles_dir=root / "profiles")
    assert CM.official_references(p)[1]["note"] == "usulan, belum divalidasi ahli"
    at = AppTest.from_file(PUBLIC).run(timeout=90)
    _ok(at)
    shown = " ".join([m.value for m in at.markdown] + [w.value for w in at.warning]
                     + [s.value for s in at.subheader] + [c.value for c in at.caption])
    assert "rujukan belum diperiksa peneliti" not in shown
    assert "usulan, belum divalidasi ahli" in shown


def test_a_profile_without_a_second_reference_shows_skkni_alone_and_no_cp_map():
    from dashboard_v3 import common as CM
    root, run = _env()
    p = PF.build(run, "2026-1", profiles_dir=root / "profiles")
    assert [r["name"] for r in CM.official_references(p)] == ["SKKNI"]
    assert CM.cp_map(p) is None
    at = AppTest.from_file(PUBLIC).run(timeout=90)
    _ok(at)
    table = next(d.value for d in at.dataframe if "Pernyataan kompetensi" in d.value.columns
                 and "Status" in d.value.columns)
    assert "Cakupan SKKNI (usulan)" in table.columns
    assert not any("Spektrum" in c for c in table.columns)
    subheaders = [s.value for s in at.subheader]
    assert "Cakupan oleh rujukan resmi: SKKNI (usulan, belum divalidasi ahli)" in subheaders
    assert not any("Peta Capaian Pembelajaran" in s for s in subheaders)
    assert "Spektrum Keahlian" not in " ".join(m.value for m in at.markdown)
    # a profile whose records carry no coverage at all names no reference
    assert CM.official_references({"recommendations": [{"coverage": None}]}) == []
    assert CM.coverage_columns({"coverage": None}, []) == {}


def test_admin_pages_render_and_a_profile_can_be_published_as_a_draft():
    root, run = _env()
    at = AppTest.from_file(ADMIN).run(timeout=60)
    _ok(at)
    assert any("ENGINEERING RUN" in w.value for w in at.warning)
    for page in ("Audit kelompok", "Telaah pernyataan", "Log eksperimen", "Koleksi lowongan",
                 "Telaah konflik D1/D2", "Paket telaah ahli"):
        at.sidebar.radio[0].set_value(page).run(timeout=60)
        _ok(at)
    at.sidebar.radio[0].set_value("Terbitkan profil").run(timeout=60)
    at.text_input[0].set_value("2026-9").run(timeout=60)
    assert at.checkbox[0].value is False                    # release is never the default
    next(b for b in at.button if b.label == "Terbitkan").click().run(timeout=60)
    _ok(at)
    assert (root / "profiles" / "drafts" / "2026-9" / "profile.json").is_file()
    assert not (root / "profiles" / "releases").exists()


def test_admin_saves_statement_reviews_next_to_the_run():
    root, run = _env()
    at = AppTest.from_file(ADMIN).run(timeout=60)
    at.sidebar.radio[0].set_value("Telaah pernyataan").run(timeout=60)
    next(b for b in at.button if b.label == "Simpan telaah").click().run(timeout=60)
    _ok(at)
    saved = (run / "review_statements.csv").read_text(encoding="utf-8-sig")
    assert "Develop REST APIs" in saved and "keputusan" in saved.splitlines()[0]
    # the working list is said not to be the expert review
    assert any("bukan telaah ahli" in i.value for i in at.info)


def test_admin_shows_a_frozen_review_package_and_the_runs_chart_read_only():
    """The page reads the package files (competency/review_package.py) as plain JSON; an
    invented run (tests/fixtures/review_run.py) is frozen here, never from the page."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "review_run", PROJECT_ROOT / "tests" / "fixtures" / "review_run.py")
    fx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fx)
    from competency import review_package as RP
    root = Path(tempfile.mkdtemp(prefix="dash_pkg_"))
    paths = fx.make_run(root)
    RP.freeze(paths["run"], "GLADI-fx", RP.ReviewPackageConfig(c1_sample_n=2,
                                                               c3_other_families_n=1),
              packages_dir=root / "review_packages", today="2026-12-03", gs_dir=paths["gs"])
    RP.sheets("GLADI-fx", root / "review_packages", employers=paths["employers"],
              gs_dir=paths["gs"])
    os.environ["COMPETENCY_DATA_ROOT"] = str(root)
    before = sorted(p.name for p in (root / "review_packages" / "GLADI-fx").rglob("*"))
    at = AppTest.from_file(ADMIN).run(timeout=60)
    at.sidebar.radio[0].set_value("Paket telaah ahli").run(timeout=60)
    _ok(at)
    assert any("GLADI" in w.value for w in at.warning)
    assert any(w.value.startswith("Daftar GLADI pengembang") for w in at.warning)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Tugas"] == "4" and metrics["Area tugas"] == "3"
    assert len(at.dataframe) >= 3
    # reading the page wrote nothing
    assert sorted(p.name for p in (root / "review_packages" / "GLADI-fx").rglob("*")) == before


def test_the_admin_page_never_freezes_or_writes_a_package():
    src = (PROJECT_ROOT / "dashboard_v3" / "admin.py").read_text(encoding="utf-8")
    code = [ln for ln in src.splitlines() if not ln.strip().startswith(("#", '"', "'", "f\""))]
    for banned in ("import review_package", "review_package import", "freeze(", "sheets(",
                   "kunci_lokal"):
        assert banned not in src, banned
    assert not any("review_package" in ln and "python -m" not in ln for ln in code
                   if "import" in ln)


def _with_class_files(run: Path) -> None:
    """Add a process competency and write classes.json and class_priority.json beside the
    invented run (competency.classes, competency.priority), as the command line would."""
    from competency import classes as K
    from competency import priority as PR
    comps = json.loads((run / "competencies.json").read_text(encoding="utf-8"))
    comps[0]["evidence"]["evidence_ids"] = ["e1", "e2"]
    if not any(c["competency_id"] == "c3" for c in comps):
        comps.append(_comp("c3", "Review code", "kandidat_tinjauan", 8, ["review code"]))
    comps[2]["evidence"]["evidence_ids"] = ["e3", "e4"]
    (run / "competencies.json").write_text(json.dumps(comps), encoding="utf-8")
    groups = json.loads((run / "groups.json").read_text(encoding="utf-8"))
    units = [("e1", "p1", "develop rest apis"), ("e2", "p2", "develop rest apis"),
             ("e3", "p3", "review code"), ("e4", "p4", "review pull requests")]
    support = [(f"p{i}", "SS", "communication", "communication") for i in range(1, 7)]
    out = K.compute(comps, units, groups, 100, support_rows=support)
    out["computed_from"] = K._hashes(run)
    (run / K.FILE_NAME).write_text(json.dumps(out), encoding="utf-8")
    PR.write(run)


def test_the_classes_tab_appears_only_with_the_side_files_and_changes_no_order():
    """The four classes of Tabel 1.2 are an ADDITIONAL view: a profile without the side files
    shows no such tab, and with them the profile's own order is the same."""
    root, run = _env()
    comps = json.loads((run / "competencies.json").read_text(encoding="utf-8"))
    comps.append(_comp("c3", "Review code", "kandidat_tinjauan", 8, ["review code"]))
    (run / "competencies.json").write_text(json.dumps(comps), encoding="utf-8")
    p1 = PF.build(run, "2026-1", profiles_dir=root / "profiles")
    at = AppTest.from_file(PUBLIC).run(timeout=60)
    _ok(at)
    assert "Golongan & prioritas" not in [t.label for t in at.tabs]
    _with_class_files(run)
    p2 = PF.build(run, "2026-2", profiles_dir=root / "profiles")
    assert ([r["competency_id"] for r in p1["recommendations"]]
            == [r["competency_id"] for r in p2["recommendations"]])
    assert [r["rank"] for r in p1["recommendations"]] == [r["rank"] for r in p2["recommendations"]]
    assert {r["golongan"]["class"] for r in p2["recommendations"]} == {"teknis_inti",
                                                                       "proses_rekayasa"}
    at = AppTest.from_file(PUBLIC).run(timeout=60)
    _ok(at)
    assert "Golongan & prioritas" in [t.label for t in at.tabs]
    subheaders = [s.value for s in at.subheader]
    for title in ("Kompetensi teknis inti (", "Proses rekayasa (", "Keterampilan pendukung (",
                  "Sinyal lain"):
        assert any(s.startswith(title) for s in subheaders), title
    radio = at.radio(key="golongan_urutan")
    assert radio.value == "prioritas"                 # the profile's own order by default
    radio.set_value("skor_golongan").run(timeout=60)
    _ok(at)
    assert any(c.value.startswith("Keterangan teknis: skor dihitung per golongan")
               for c in at.caption)


def test_admin_shows_the_ranking_ablation_read_only():
    from competency import ranking_ablation as RA
    root, run = _env()
    at = AppTest.from_file(ADMIN).run(timeout=60)
    at.sidebar.radio[0].set_value("Pemeringkatan per golongan").run(timeout=60)
    _ok(at)
    assert any("belum memiliki hasil ablasi" in i.value for i in at.info)
    _with_class_files(run)
    RA.write(run)
    before = sorted(p.name for p in run.iterdir())
    at = AppTest.from_file(ADMIN).run(timeout=60)
    at.sidebar.radio[0].set_value("Pemeringkatan per golongan").run(timeout=60)
    _ok(at)
    assert any("bukan temuan" in w.value for w in at.warning)
    assert any("NDCG@K dan P@K belum tersedia" in i.value for i in at.info)
    assert sorted(p.name for p in run.iterdir()) == before       # reading wrote nothing


def test_dashboards_cannot_collect_pay_or_touch_the_gold_standard():
    for name in ("public.py", "admin.py", "common.py", "reference_view.py", "classes_view.py",
                 "explorer_view.py", "outside_view.py", "quadrant_view.py",
                 "explanations.py"):
        src = (PROJECT_ROOT / "dashboard_v3" / name).read_text(encoding="utf-8")
        for banned in ("capped_caller", "run_llm", "call_model", "gold_standard", "legacy",
                       '"--go"', "'--go'", "requests.", "pipeline_orchestrator"):
            assert banned not in src, (name, banned)
    admin = (PROJECT_ROOT / "dashboard_v3" / "admin.py").read_text(encoding="utf-8")
    assert '"acquisition.monthly", "status"' in admin


def test_every_direction_on_the_public_page_carries_the_note_that_it_is_no_forecast():
    from dashboard_v3 import common as CM
    assert "bukan perkiraan" in CM.DIRECTION_NOTE
    src = (PROJECT_ROOT / "dashboard_v3" / "public.py").read_text(encoding="utf-8")
    places = src.count("C.direction_text(pick)") + src.count("C.code_text(t['direction'])")
    assert places == 2 and src.count("st.caption(C.DIRECTION_NOTE)") == places


def _run_standalone() -> int:
    """Plain-python runner (the repo has no pytest). Pytest-compatible too."""
    fns = {n: f for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)}
    passed, failed = 0, []
    for name, fn in fns.items():
        try:
            fn()
            passed += 1
            print(f"  PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(fns)} passed"
          + (f", {len(failed)} FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
