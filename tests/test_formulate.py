"""Tests for competency.qualifiers (how well / which standards / outcome, read
from a competency's own postings) and competency.formulate (competency
statements formulated the way SKKNI unit titles are, with SKKNI wording only
where a competency IS an SKKNI unit on the same level).
Every sentence, phrase and SKKNI unit here is invented; no model is called.

Run:  .venv-ml\\Scripts\\python.exe tests\\test_formulate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from competency import formulate as F                                         # noqa: E402
from competency import qualifiers as Q                                        # noqa: E402


def _competency(level="create", code="C6", statement="Develop web applications", n=10,
                obj="web applications"):
    return {
        "competency_id": f"comp-f1@{code}", "n_postings": n,
        "statement": {"text": statement, "object": obj},
        "contract": {"status": "kandidat_tinjauan"},
        "cognitive": {"level": level, "code": code},
        "evidence": {
            "verbs": [{"verb": "develop", "n_postings": 8}, {"verb": "build", "n_postings": 4}],
            "knowledge_objects": [{"text": obj, "n_postings": 9, "share": 0.9}],
            "technologies": [{"text": "React", "n_postings": 6}, {"text": "Node.js", "n_postings": 3},
                             {"text": "SQL", "n_postings": 3}],
            "knowledge": [], "work_behaviours": [], "soft_skills": [],
            "members": [{"text": "Develop scalable web applications"}],
            "samples": [{"sentence_text": "Develop scalable, secure web applications following "
                                         "best practices to improve performance."}]}}


def _rows():
    s1 = "Develop scalable, secure web applications following best practices to improve performance."
    s2 = "Build secure web applications according to OWASP guidelines."
    s3 = "Develop web applications. Our office offers a scalable career."
    rows = []
    for p in range(3):
        rows.append({"text": "Develop scalable, secure web applications", "posting_id": f"p{p}",
                     "sentence_text": s1, "start": 0,
                     "end": len("Develop scalable, secure web applications")})
    for p in range(3, 5):
        rows.append({"text": "Build secure web applications", "posting_id": f"p{p}",
                     "sentence_text": s2, "start": 0, "end": len("Build secure web applications")})
    rows.append({"text": "Develop web applications", "posting_id": "p5", "sentence_text": s3,
                 "start": 0, "end": len("Develop web applications")})
    return rows


# ------------------------------------------------------------------ qualifiers
def test_the_profile_reads_how_well_which_standards_and_what_outcome_from_the_postings():
    prof = Q.profile(_competency(), _rows())
    q = {r["text"]: (r["n_postings"], r["iso25010"]) for r in prof["qualities"]}
    assert q == {"secure": (5, "security"), "scalable": (3, "performance efficiency")}
    s = {r["text"]: r["n_postings"] for r in prof["standards"]}
    assert s["best practices"] == 3 and s["OWASP"] == 2
    assert [(r["text"], r["n_postings"]) for r in prof["outcomes"]] == [("improve performance", 3)]
    assert "career" not in json.dumps(prof["qualities"])        # after the end of the sentence
    own = Q.profile(_competency(statement="Perform code reviews"),
                    [{"text": "Perform code reviews", "posting_id": "p1", "start": 0, "end": 20,
                      "sentence_text": "Perform code reviews."},
                     {"text": "Perform code reviews", "posting_id": "p2", "start": 0, "end": 20,
                      "sentence_text": "Perform code reviews."}])
    assert own["standards"] == []                                # it only restates the competency


# --------------------------------------------------------------------- slots
def test_qualifiers_enter_a_statement_only_when_enough_postings_ask_for_them():
    prof = {"standards": [
        {"id": "S1", "text": "following: company guidelines", "n_postings": 9, "share": 0.30},
        {"id": "S2", "text": "REST principles", "n_postings": 6, "share": 0.20},
        {"id": "S3", "text": "best practices", "n_postings": 4, "share": 0.13},
        {"id": "S4", "text": "OWASP", "n_postings": 1, "share": 0.03}],
        "qualities": [
            {"id": "Q1", "text": "high-quality", "n_postings": 12, "share": 0.4, "iso25010": "general"},
            {"id": "Q2", "text": "scalable", "n_postings": 8, "share": 0.27,
             "iso25010": "performance efficiency"},
            {"id": "Q3", "text": "scalability", "n_postings": 5, "share": 0.17,
             "iso25010": "performance efficiency"},
            {"id": "Q4", "text": "secure", "n_postings": 5, "share": 0.17, "iso25010": "security"},
            {"id": "Q5", "text": "reliable", "n_postings": 4, "share": 0.13, "iso25010": "reliability"}],
        "outcomes": [{"id": "R1", "text": "ensure code quality", "n_postings": 2, "share": 0.07},
                     {"id": "R2", "text": "improve performance", "n_postings": 6, "share": 0.2}]}
    got = F.choose_qualifiers(prof)
    # named standards first; "high-quality" is too vague; one word per characteristic;
    # an outcome needs 5 postings (R1 has 2): the first outcome that has them enters
    assert [(q["id"], q["kind"]) for q in got] == [("S2", "standard"), ("S3", "standard"),
                                                  ("Q2", "quality"), ("Q4", "quality"),
                                                  ("R2", "outcome")]
    prof["outcomes"] = [prof["outcomes"][0]]
    assert [q["kind"] for q in F.choose_qualifiers(prof)].count("outcome") == 0
    strict = F.choose_qualifiers(prof, F.FormulateConfig(min_share=0.25, max_standards=1))
    assert [q["id"] for q in strict] == ["S1", "Q2"]           # the generic phrase is all there is


def test_the_writer_is_given_the_verbs_on_the_level_or_the_neutral_verbs_without_one():
    idn, en = F.allowed_verbs("create")
    assert "mengembangkan" in idn and "membangun" in idn and "memelihara" not in idn
    assert "develop" in en and "maintain" not in en
    assert F.allowed_verbs(None) == (["melakukan", "melaksanakan"], ["perform", "carry out"])


# ------------------------------------------------------------ SKKNI candidates
UNITS = [
    {"code": "J.620100.005.01", "title": "Mengimplementasikan User Interface",
     "description": "Unit ini menentukan kompetensi untuk mengimplementasikan user interface.",
     "elements": [{"title": "Menerapkan rancangan user interface"}], "decree_year": "2016",
     "source": "Software Development Pemrograman.pdf"},
    {"code": "J.620100.032.01", "title": "Menerapkan Code Review",
     "description": "Unit ini menentukan kompetensi untuk menerapkan code review.",
     "elements": [{"title": "Melakukan code review"}], "decree_year": "2016",
     "source": "Software Development Pemrograman.pdf"},
    {"code": "J.62SAD00.001.1", "title": "Mengembangkan Aplikasi Web",
     "description": "Unit ini berkaitan dengan pengembangan aplikasi web.", "elements": [],
     "decree_year": "2017", "source": "Software Requirement Analysis and Design.pdf"},
]


def _embed(texts):
    """A stand-in embedder: bag of a few words, enough to rank the invented units."""
    vocab = ["interface", "review", "web", "aplikasi", "applications", "code", "kode"]
    return [[t.lower().count(w) + 0.01 for w in vocab] for t in texts]


def test_the_nearest_skkni_units_are_found_by_their_title_description_and_elements():
    idx = F.SkkniIndex(UNITS, embed=_embed)
    top = idx.nearest("Develop web applications. web applications. aplikasi web", 2)
    assert top[0][0]["code"] == "J.62SAD00.001.1" and len(top) == 2
    assert F.candidate_rows(top)[0]["judul"] == "Mengembangkan Aplikasi Web"


def _answer(**over):
    a = {"pernyataan": "Mengembangkan aplikasi web yang aman sesuai best practices",
         "statement_en": "Develop secure web applications following best practices",
         "kualifikasi_dipakai": ["S1", "Q1"], "alasan_tanpa_kualifikasi": "",
         "skkni": {"kode": None, "hubungan": "tidak", "alasan": ""}, "pernyataan_skkni": None}
    a.update(over)
    return json.dumps(a)


def test_the_checker_accepts_a_grounded_statement_and_names_every_problem_of_a_bad_one():
    prof = Q.profile(_competency(), _rows())
    chosen = F.choose_qualifiers(prof, F.FormulateConfig(min_share=0.2, min_postings=3,
                                                         max_qualities=1, max_standards=1))
    assert [q["text"] for q in chosen] == ["best practices", "secure"]
    ids = {q["text"]: q["id"] for q in chosen}
    cands = F.SkkniIndex(UNITS, embed=_embed).nearest("web aplikasi", 3)
    good = _answer(kualifikasi_dipakai=[ids["best practices"], ids["secure"]])
    a, problems = F.check(good, prof, chosen, cands)
    assert problems == [] and a is not None
    bad = _answer(pernyataan="Memelihara aplikasi web dengan React dalam 3 hari",   # C3, tool, number
                  statement_en="Develop scalable web applications using OWASP",     # quality, standard
                  kualifikasi_dipakai=["S9"])
    a, problems = F.check(bad, prof, chosen, cands)
    text = " | ".join(problems)
    assert a is None
    assert "does not open with a verb on the level 'create'" in text
    assert "names the tool 'React'" in text and "states the number 3" in text
    assert "adds the quality 'scalable'" in text and "adds the standard 'OWASP'" in text
    assert "['S9']" in text
    a, problems = F.check(_answer(pernyataan="Mengembangkan aplikasi web yang skalabel"), prof,
                          chosen, cands)
    assert any("adds the quality 'skalabel'" in p for p in problems)          # Indonesian too
    # (EXP-043, EXP-044) a clause that states a standard needs a standard of the slots
    loose = _answer(pernyataan="Mengembangkan aplikasi web sesuai kebutuhan bisnis dan teknis",
                    statement_en="Develop web applications according to business needs",
                    kualifikasi_dipakai=[])
    a, problems = F.check(loose, prof, chosen, cands)
    assert sum("adds the standard clause" in p for p in problems) == 2 and a is None
    assert not any("adds the standard clause" in p for p in F.check(
        loose, prof, chosen, cands, F.FormulateConfig(standard_clause_needs_a_standard=False))[1])
    # ordinary English words have an Indonesian form; established terms may stay
    a, problems = F.check(_answer(pernyataan="Mengembangkan web applications yang aman sesuai "
                                             "best practices"), prof, chosen, cands)
    assert any("mixes English words" in p and "applications" in p for p in problems)
    a, problems = F.check(_answer(pernyataan="mengembangkan user interface aplikasi web yang aman "
                                             "sesuai best practices",
                                  kualifikasi_dipakai=[ids["best practices"], ids["secure"]]),
                          prof, chosen, cands)
    assert problems == [] and a["pernyataan"].startswith("Mengembangkan")      # capitalised
    # slips in the SKKNI fields do not cost the statement: the link takes the cautious reading
    q = [ids["best practices"], ids["secure"]]
    outside = _answer(skkni={"kode": "J.000000.001.01", "hubungan": "sama", "alasan": ""},
                      pernyataan_skkni="Mengembangkan Aplikasi Web", kualifikasi_dipakai=q)
    a, problems = F.check(outside, prof, chosen, cands)
    assert problems == [] and a["skkni"]["hubungan"] == "tidak" and a["skkni"]["kode"] is None
    assert "tanpa kode kandidat" in a["skkni"]["catatan"][0]
    nearest = _answer(skkni={"kode": "J.62SAD00.001.1", "hubungan": "tidak", "alasan": "terdekat"},
                      kualifikasi_dipakai=q)
    a, problems = F.check(nearest, prof, chosen, cands)
    assert problems == [] and a["skkni"]["kode"] is None and "dibuang" in a["skkni"]["catatan"][0]
    no_code = _answer(skkni={"kode": None, "hubungan": "sebagian", "alasan": ""}, kualifikasi_dipakai=q)
    a, problems = F.check(no_code, prof, chosen, cands)
    assert problems == [] and a["skkni"]["hubungan"] == "tidak"
    reworded = _answer(skkni={"kode": "J.62SAD00.001.1", "hubungan": "sama", "alasan": "sama"},
                       pernyataan_skkni="Membangun aplikasi berbasis web",
                       pernyataan_skkni_en="Develop web applications")
    assert any("must begin with the SKKNI title" in p for p in F.check(reworded, prof, chosen, cands)[1])
    glued = _answer(skkni={"kode": "J.62SAD00.001.1", "hubungan": "sama", "alasan": "sama"},
                    pernyataan_skkni="Mengembangkan Aplikasi Web yang aman",
                    pernyataan_skkni_en="Develop secure web applications",
                    kualifikasi_dipakai=[ids["best practices"], ids["secure"]])
    assert any("no quality may be appended" in p for p in F.check(glued, prof, chosen, cands)[1])
    standard = _answer(skkni={"kode": "J.62SAD00.001.1", "hubungan": "sama", "alasan": "sama"},
                       pernyataan_skkni="Mengembangkan Aplikasi Web sesuai best practices",
                       pernyataan_skkni_en="Develop web applications following best practices",
                       kualifikasi_dipakai=[ids["best practices"], ids["secure"]])
    assert F.check(standard, prof, chosen, cands)[1] == []
    no_en = _answer(skkni={"kode": "J.62SAD00.001.1", "hubungan": "sama", "alasan": "sama"},
                    pernyataan_skkni="Mengembangkan Aplikasi Web")
    assert any("needs pernyataan_skkni_en" in p for p in F.check(no_en, prof, chosen, cands)[1])
    # the postings' own verb, not a stock verb of the same level
    swapped = _answer(pernyataan="Merancang aplikasi web yang aman sesuai best practices",
                      statement_en="Design secure web applications following best practices",
                      kualifikasi_dipakai=[ids["best practices"], ids["secure"]])
    assert any("does not use a verb the postings use" in p
               for p in F.check(swapped, prof, chosen, cands)[1])
    assert F.check("not json", prof, chosen, cands) == (None, ["the answer is not JSON"])


def test_a_competency_without_a_level_keeps_a_neutral_verb():
    # (the rule object is the statement's own, "web programming": the object check of
    # version 6 compares the written object with it)
    prof = Q.profile(_competency(level=None, code=None, statement="Perform web programming",
                                 obj="web programming"), _rows())
    cands = F.SkkniIndex(UNITS, embed=_embed).nearest("web", 2)
    ok = _answer(pernyataan="Melakukan pemrograman web", statement_en="Perform web programming",
                 kualifikasi_dipakai=[])
    assert F.check(ok, prof, [], cands)[1] == []
    _, problems = F.check(_answer(kualifikasi_dipakai=[]), prof, [], cands)
    assert any("must open with melakukan or melaksanakan" in p for p in problems)
    # a named practice keeps its English name
    trunk = _answer(pernyataan="Melakukan trunk-based development",
                    statement_en="Perform trunk-based development", kualifikasi_dipakai=[])
    practice = Q.profile(_competency(level=None, code=None, statement="Perform trunk-based development",
                                     obj="trunk-based development"), _rows())
    assert F.check(trunk, practice, [], cands)[1] == []


def test_skkni_wording_is_used_only_for_the_same_competency_on_the_same_level():
    cands = F.SkkniIndex(UNITS, embed=_embed).nearest("web aplikasi review code interface", 3)
    prof = {"level": "create", "statement": "Develop web applications"}
    same = json.loads(_answer(skkni={"kode": "J.62SAD00.001.1", "hubungan": "sama", "alasan": "x"},
                              pernyataan_skkni="Mengembangkan Aplikasi Web",
                              pernyataan_skkni_en="Develop web applications"))
    w = F.decide_wording(same, prof, cands)
    assert w["pernyataan"] == "Mengembangkan aplikasi web"         # the title, in sentence case
    assert w["statement_en"] == "Develop web applications"                 # ITS English
    assert w["sumber_rumusan"] == "SKKNI J.62SAD00.001.1" and w["skkni"]["tingkat_sama"]
    with_std = json.loads(_answer(skkni={"kode": "J.62SAD00.001.1", "hubungan": "sama", "alasan": "x"},
                                  pernyataan_skkni="Mengembangkan Aplikasi Web sesuai best practices",
                                  pernyataan_skkni_en="Develop web applications following best practices"))
    w = F.decide_wording(with_std, prof, cands)
    assert w["pernyataan"] == "Mengembangkan aplikasi web sesuai best practices"
    assert w["sumber_rumusan"] == "SKKNI J.62SAD00.001.1 + pasar"
    assert F.sentence_case("Melaksanakan Pengujian Unit Program dalam alur CI/CD dan API") == \
        "Melaksanakan pengujian unit program dalam alur CI/CD dan API"
    assert F.sentence_case("memantau sistem IoT") == "Memantau sistem IoT"
    assert w["pernyataan_pasar"].startswith("Mengembangkan aplikasi web")
    # the market asks to REVIEW code (C5); the standard's title applies code review (C3)
    review = {"level": "evaluate", "statement": "Review code"}
    a = json.loads(_answer(pernyataan="Menelaah kode program", statement_en="Review code",
                           skkni={"kode": "J.620100.032.01", "hubungan": "sama", "alasan": "x"},
                           pernyataan_skkni="Menerapkan Code Review"))
    w = F.decide_wording(a, review, cands)
    assert w["pernyataan"] == "Menelaah kode program" and w["sumber_rumusan"] == "pasar"
    assert w["skkni"]["kode_tingkat_judul"] == "C3" and w["skkni"]["tingkat_sama"] is False
    part = json.loads(_answer(skkni={"kode": "J.620100.005.01", "hubungan": "sebagian", "alasan": "x"}))
    w = F.decide_wording(part, prof, cands)
    assert w["sumber_rumusan"] == "pasar" and w["skkni"]["hubungan"] == "sebagian"


def _plain(**over):
    return _answer(**{"pernyataan": "Mengembangkan aplikasi web",
                      "statement_en": "Develop web applications", "kualifikasi_dipakai": [],
                      **over})


def _bare(**over):
    """A written statement with a bare category object (no area, no qualifier)."""
    return _plain(pernyataan="Mengembangkan aplikasi", statement_en="Develop applications",
                  **over)


def test_a_statement_is_written_checked_retried_once_and_a_general_one_is_flagged():
    c = _competency()
    idx = F.SkkniIndex(UNITS, embed=_embed)
    # first answer: wrong level; second: correct, and it adds no quality or standard,
    # because with min_share 0.9 none was given
    answers = [_answer(pernyataan="Memelihara aplikasi web", kualifikasi_dipakai=[]), _plain()]
    seen = []

    def call(messages):
        seen.append(messages)
        return answers.pop(0)
    cfg = F.FormulateConfig(min_share=0.9)                    # no qualifier reaches 90%
    r = F.formulate_one(c, _rows(), idx, call, cfg)
    assert r["accepted"] and len(r["attempts"]) == 2 and "DITOLAK" in seen[1][1]["content"]
    payload = json.loads(seen[0][1]["content"])
    assert payload["contoh_gaya_skkni"][0] == "Menggunakan struktur data"
    assert payload["tingkat_kognitif"] == "C6 create" and payload["kualifikasi"] == []
    assert r["pernyataan"] == "Mengembangkan aplikasi web" and r["kualifikasi"] == []
    assert any("adds the quality 'secure'" in p for p in r["attempts"][0]["problems"])
    assert r["sumber_rumusan"] == "pasar" and r["kandidat_skkni"][0]["kode"] == "J.62SAD00.001.1"
    general = F.formulate_one({**c, "statement": {"text": "Develop applications",
                                                  "object": "applications"}},
                              _rows(), idx, lambda m: _bare(), cfg)
    assert any(f.startswith("terlalu_umum") for f in general["flags"])
    # the same work written with its area is a competency of that area (the researcher,
    # 2026-11-22), not too general, when the rule statement names that area ...
    area = F.formulate_one({**c, "statement": {"text": "Develop web applications",
                                               "object": "web applications"}},
                           _rows(), idx, lambda m: _plain(), cfg)
    assert not any(f.startswith("terlalu_umum") for f in area["flags"])
    # ... and not when the writer adds an area the competency does not have
    invented = F.formulate_one({**c, "statement": {"text": "Develop applications",
                                                   "object": "applications"}},
                               _rows(), idx, lambda m: _plain(), cfg)
    assert any(f.startswith("terlalu_umum") for f in invented["flags"])
    # a bare category object stays too general when the statement writes no qualifier,
    # even if the postings offered one (the mark is read on what was written)
    bare = F.formulate_one({**c, "statement": {"text": "Develop applications",
                                               "object": "applications"}},
                           _rows(), idx, lambda m: _bare(alasan_tanpa_kualifikasi="x"),
                           F.FormulateConfig(min_share=0.2))
    assert bare["accepted"] and any(f.startswith("terlalu_umum") for f in bare["flags"])
    never = F.formulate_one(c, _rows(), idx, lambda m: "{}", cfg)
    assert not never["accepted"] and never["problems"] and len(never["attempts"]) == 2


def test_skkni_wording_needs_a_second_model_to_agree_that_the_competency_is_the_same():
    c = _competency()
    idx = F.SkkniIndex(UNITS, embed=_embed)
    cfg = F.FormulateConfig(min_share=0.9)
    same = _plain(skkni={"kode": "J.62SAD00.001.1", "hubungan": "sama", "alasan": "x"},
                  pernyataan_skkni="Mengembangkan Aplikasi Web",
                  pernyataan_skkni_en="Develop web applications")
    seen = []

    def confirm_with(answer):
        def confirm(messages):
            seen.append(messages)
            return answer
        return confirm
    ok = F.formulate_one(c, _rows(), idx, lambda m: same, cfg,
                         confirm=confirm_with('{"hubungan": "sama", "alasan": "y"}'))
    assert ok["sumber_rumusan"] == "SKKNI J.62SAD00.001.1" and ok["skkni"]["dikonfirmasi"]
    # the second model sees the competency and the one unit, nothing the writer decided
    payload = json.loads(seen[0][1]["content"])
    assert set(payload) == {"kompetensi", "unit_skkni"} and payload["unit_skkni"]["kode"] == "J.62SAD00.001.1"
    assert "kemiripan" not in payload["unit_skkni"] and "pernyataan" not in payload["kompetensi"]
    # not confirmed: the market's statement stays and the relation becomes 'sebagian'
    no = F.formulate_one(c, _rows(), idx, lambda m: same, cfg,
                         confirm=confirm_with('{"hubungan": "sebagian", "alasan": "scope"}'))
    assert no["sumber_rumusan"] == "pasar" and no["pernyataan"] == "Mengembangkan aplikasi web"
    assert no["skkni"]["hubungan"] == "sebagian" and no["skkni"]["hubungan_penulis"] == "sama"
    assert no["statement_en"] == "Develop web applications" and "statement_en_pasar" not in no
    # an unreadable answer, or no second model at all, confirms nothing
    garbage = F.formulate_one(c, _rows(), idx, lambda m: same, cfg, confirm=confirm_with("not json"))
    assert garbage["skkni"]["hubungan"] == "sebagian" and garbage["skkni"]["konfirmasi"]["masalah"]
    alone = F.formulate_one(c, _rows(), idx, lambda m: same, cfg)
    assert alone["sumber_rumusan"] == "pasar" and alone["skkni"]["dikonfirmasi"] is False
    # only a 'sama' is sent for confirmation
    part = _plain(skkni={"kode": "J.62SAD00.001.1", "hubungan": "sebagian", "alasan": "x"})

    def never(messages):
        raise AssertionError("a 'sebagian' must not be sent for confirmation")
    r = F.formulate_one(c, _rows(), idx, lambda m: part, cfg, confirm=never)
    assert r["skkni"]["hubungan"] == "sebagian" and "dikonfirmasi" not in r["skkni"]
    # one definition of 'sama' for the writer and the confirmation
    assert F.SAME_RULE in F.SYSTEM and F.SAME_RULE in F.CONFIRM_SYSTEM
    # an answer cut off by the token allowance is asked once more; twice is not a confirmation
    answers = ["", '{"hubungan": "sama", "alasan": "y"}']
    again = F.formulate_one(c, _rows(), idx, lambda m: same, cfg, confirm=lambda m: answers.pop(0))
    assert again["skkni"]["dikonfirmasi"] and again["skkni"]["konfirmasi"]["percobaan"] == 2
    twice = F.formulate_one(c, _rows(), idx, lambda m: same, cfg, confirm=lambda m: "")
    assert not twice["skkni"]["dikonfirmasi"] and twice["skkni"]["konfirmasi"]["percobaan"] == 2
    assert again["version"] == F.FORMULATE_VERSION == twice["version"]


def test_a_slip_in_the_skkni_fields_is_asked_again_and_the_first_answer_kept_if_the_second_is_worse():
    c = _competency()
    idx = F.SkkniIndex(UNITS, embed=_embed)
    cfg = F.FormulateConfig(min_share=0.9)
    slip = _plain(skkni={"kode": "J.62SAD00.001.1", "hubungan": "tidak", "alasan": "terdekat"})
    seen = []

    def answers(*xs):
        xs = list(xs)

        def call(messages):
            seen.append(messages)
            return xs.pop(0)
        return call
    r = F.formulate_one(c, _rows(), idx, answers(slip, _plain()), cfg)
    assert r["accepted"] and r["attempts"][0]["disimpan"] and "catatan_skkni" not in r
    assert "must be null when hubungan is 'tidak'" in seen[1][1]["content"]
    worse = _answer(pernyataan="Memelihara aplikasi web", kualifikasi_dipakai=[])   # wrong level
    r = F.formulate_one(c, _rows(), idx, answers(slip, worse), cfg)
    assert r["accepted"] and r["attempts"][1]["dipakai_jawaban"] == 1
    assert r["pernyataan"] == "Mengembangkan aplikasi web" and "dibuang" in r["catatan_skkni"][0]
    assert r["skkni"] is None                                       # 'tidak': no link is shown


def test_a_fitting_qualifier_is_written_and_what_is_not_work_or_mixed_is_marked():
    """The researcher's decisions of 2026-11-21: a statement names the standard or
    quality its postings ask for; what is not work, or mixes works, is marked."""
    prof = Q.profile(_competency(), _rows())
    chosen = F.choose_qualifiers(prof, F.FormulateConfig(min_share=0.2, min_postings=3,
                                                         max_qualities=1, max_standards=1))
    cands = F.SkkniIndex(UNITS, embed=_embed).nearest("web aplikasi", 3)
    ids = {q["text"]: q["id"] for q in chosen}
    bare = _plain()                                            # qualifiers offered, none used
    assert any("none is used" in p for p in F.check(bare, prof, chosen, cands)[1])
    why = _plain(alasan_tanpa_kualifikasi="mutu dan standar tidak menerangkan objek ini")
    assert F.check(why, prof, chosen, cands)[1] == []
    # a qualifier listed as used must be written, in English or in Indonesian
    claimed = _answer(pernyataan="Mengembangkan aplikasi web", statement_en="Develop web applications",
                      kualifikasi_dipakai=[ids["secure"]])                  # "aman" is not there
    assert any("does not say it" in p for p in F.check(claimed, prof, chosen, cands)[1])
    as_std = _answer(pernyataan="Mengembangkan aplikasi web sesuai prinsip aman",
                     statement_en="Develop web applications according to secure principles",
                     kualifikasi_dipakai=[ids["secure"]])
    assert any("writes a quality as if it were a standard" in p
               for p in F.check(as_std, prof, chosen, cands)[1])
    written = _answer(pernyataan="Mengembangkan aplikasi web yang aman", kualifikasi_dipakai=[ids["secure"]],
                      statement_en="Develop secure web applications")
    assert F.check(written, prof, chosen, cands)[1] == []
    std = {"id": "S9", "kind": "standard", "text": "design patterns"}
    assert F._says(std, "Merancang aplikasi sesuai pola desain") and not F._says(std, "Merancang aplikasi")
    assert F._says({"id": "O1", "kind": "outcome", "text": "improve performance"},
                   "Mengoptimalkan kueri untuk meningkatkan kinerja")
    # an Indonesian rendering of a standard the slots did not give is refused too
    added = _answer(pernyataan="Mengembangkan aplikasi web sesuai pola desain",
                    statement_en="Develop web applications", kualifikasi_dipakai=[],
                    alasan_tanpa_kualifikasi="x")
    assert any("adds the standard 'design patterns'" in p for p in F.check(added, prof, chosen, cands)[1])
    # MARKS: a focused second model, shown only the evidence, marks what is not work or mixed
    c = _competency()
    idx = F.SkkniIndex(UNITS, embed=_embed)
    cfg = F.FormulateConfig(min_share=0.9)
    seen = []

    def marker(answer):
        def mark(messages):
            seen.append(messages)
            return answer
        return mark

    def never(messages):
        raise AssertionError("what is not work needs no confirmation of an SKKNI unit")
    linked = _plain(skkni={"kode": "J.62SAD00.001.1", "hubungan": "sama", "alasan": "x"},
                    pernyataan_skkni="Mengembangkan Aplikasi Web",
                    pernyataan_skkni_en="Develop web applications")
    r = F.formulate_one(c, _rows(), idx, lambda m: linked, cfg, confirm=never,
                        mark=marker('{"bukan_pekerjaan": true, "keluarga_campuran": false, '
                                    '"alasan": "slogan perusahaan"}'))
    # marked, not left out: the statement is written; what is not work keeps no SKKNI link
    assert r["accepted"] and r["pernyataan"] == "Mengembangkan aplikasi web" and r["skkni"] is None
    assert r["sumber_rumusan"] == "pasar" and "tidak dipakai" in r["catatan_skkni"][-1]
    assert "bukan_pekerjaan: slogan perusahaan" in r["flags"] and r["tanda"]["bukan_pekerjaan"]
    payload = json.loads(seen[0][1]["content"])
    assert "pernyataan" not in payload and "kandidat_skkni" not in payload
    assert 0 < payload["porsi_objek_utama"] <= 1 and payload["contoh_kalimat"]
    mixed = F.formulate_one(c, _rows(), idx, lambda m: _plain(), cfg,
                            mark=marker('{"bukan_pekerjaan": false, "keluarga_campuran": true, '
                                        '"alasan": "RPA hanya 7 dari 101 lowongan"}'))
    assert "keluarga_campuran: RPA hanya 7 dari 101 lowongan" in mixed["flags"]
    assert mixed["version"] == "formulate-v6" and mixed["tanda_asal"] == "bukti_ini"
    # an unreadable mark marks nothing and says so; a refused competency is marked as well
    lost = F.formulate_one(c, _rows(), idx, lambda m: "{}", cfg, mark=marker("not json"))
    assert not lost["accepted"] and lost["tanda"]["masalah"] and lost["tanda"]["percobaan"] == 2
    assert not any(f.startswith(("bukan_pekerjaan", "keluarga_campuran")) for f in lost["flags"])
    # the writer writes; marking is not its task
    assert "bukan_pekerjaan" not in F.SYSTEM and "bukan_pekerjaan" in F.MARK_SYSTEM
    # one employer's sentence repeated across postings is marked without a model
    same = [{"text": "Support families", "posting_id": f"p{i}", "start": 0, "end": 16,
             "sentence_text": "We support our employees and their families."} for i in range(6)]
    assert F.repeated_sentences(same, F.FormulateConfig()).startswith("kalimat_berulang: 6 lowongan")
    assert F.repeated_sentences(_rows(), F.FormulateConfig()) is None       # 6 postings, 3 sentences
    assert F.repeated_sentences(same[:4], F.FormulateConfig()) is None      # too few postings
    assert "alasan_tanpa_kualifikasi" in F.SYSTEM
    # the English of an SKKNI title is in sentence case, like every other statement
    same_unit = json.loads(_answer(skkni={"kode": "J.62SAD00.001.1", "hubungan": "sama", "alasan": "x"},
                                   pernyataan_skkni="Mengembangkan Aplikasi Web",
                                   pernyataan_skkni_en="Develop Web Applications"))
    w = F.decide_wording(same_unit, {"level": "create", "statement": "Develop web applications"}, cands)
    assert w["statement_en"] == "Develop web applications"


def test_a_general_object_is_marked_too_general_whatever_its_qualities():
    """The researcher on draft 8 (2026-11-21): "Menerapkan perubahan", "Menjaga standar",
    "Menerapkan teknologi" ... are too broad to be competency statements."""
    def c(statement, obj):
        return {"statement": {"text": statement, "object": obj}}
    # empty nouns name no work: always too general, whatever is attached
    for statement, obj in (("Implement changes", "changes"), ("Maintain standards", "standards"),
                           ("Implement technologies", "technologies"),
                           ("Build relationships", "relationships"),
                           ("Deliver enterprise-grade solutions", "enterprise-grade solutions"),
                           ("Deliver robust solutions", "robust solutions")):
        assert F.too_general(c(statement, obj), used=["Q1"]).startswith("terlalu_umum"), statement
    # ... except a modifier that names the DOMAIN of the empty noun, on the rule statement
    # as on the written one (EXP-045: as a status blocker the rule had moved "Perform
    # test-driven development" and "Design data solutions" out of the review candidates)
    for statement, obj in (("Perform test-driven development", "test-driven development"),
                           ("Analyse test results", "test results"),
                           ("Maintain coding standards", "coding standards")):
        assert F.too_general(c(statement, obj), used=[]) is None, statement
        assert F.too_general(c(statement, obj), used=[], domain=False) is not None, statement
    # ... but not of a PLACEHOLDER noun: "solutions" stands for anything, whatever its
    # field (the researcher on draft 10, 2026-11-23: "menerapkan solusi AI/ML")
    for statement, obj in (("Design data solutions", "data solutions"),
                           ("Deploy AI/ML solutions", "ai/ml solutions"),
                           ("Research AI technologies", "ai technologies")):
        assert F.too_general(c(statement, obj), used=[]) is not None, statement
        assert F.too_general(c(statement, obj), used=[], placeholder=False) is None, statement
    for statement, obj in (("Deliver digital solutions", "digital solutions"),
                           ("Evaluate emerging technologies", "emerging technologies"),
                           ("Develop software solutions", "software solutions"),
                           ("Deliver technical solutions", "technical solutions")):
        assert F.too_general(c(statement, obj), used=[]) is not None, statement
    # category nouns: too general when bare, also with a plain modifier ...
    for statement, obj in (("Develop applications", "applications"), ("Develop new features",
                                                                       "new features"),
                           ("Implement processes", "processes")):
        assert F.too_general(c(statement, obj), used=[]).startswith("terlalu_umum"), statement
    # ... but an AREA makes a category specific (the researcher, 2026-11-22: a general duty
    # is "rewritten or grouped into develop mobile application or develop web application")
    for statement, obj in (("Develop web applications", "web applications"),
                           ("Develop mobile applications", "mobile applications")):
        assert F.too_general(c(statement, obj), used=[]) is None, statement
    # ... not when a specific modifier, a quality, or a qualifier used says which / how well
    assert F.too_general(c("Implement QA processes", "QA processes"), used=[]) is None
    assert F.too_general(c("Develop cross-platform mobile applications",
                           "cross-platform mobile applications"), used=[]) is None
    assert F.too_general(c("Develop services", "services"), used=["S1"]) is None   # "sesuai REST"
    assert F.too_general(c("Develop services", "services")) is not None            # nothing chosen
    assert F.too_general(c("Develop services", "services"), chosen=[{"id": "S1"}]) is None
    for statement, obj in (("Review code", "code"), ("Write unit tests", "unit tests"),
                           ("Design databases", "databases"), ("Perform debugging", "")):
        assert F.too_general(c(statement, obj)) is None, statement
    # a verb that names specific work carries a category object; never an empty one
    debug = {"statement": {"text": "Debug issues", "object": "issues", "verb": "debug"}}
    monitor = {"statement": {"text": "Monitor systems", "object": "systems", "verb": "monitor"}}
    assert F.too_general(debug, used=[]) is None and F.too_general(monitor, used=[]) is None
    empty = {"statement": {"text": "Monitor solutions", "object": "solutions", "verb": "monitor"}}
    assert F.too_general(empty, used=[]) is not None
    develop = {"statement": {"text": "Develop applications", "object": "applications", "verb": "develop"}}
    assert F.too_general(develop, used=[]) is not None


def test_a_written_statement_is_marked_on_its_own_words_read_head_first():
    """The writer may name the work better than the rule statement did; the mark is
    read on what it wrote. Indonesian puts the head noun first ("aplikasi web",
    "antarmuka pengguna"), the opposite of English (2026-11-21, EXP-037)."""
    rule = {"statement": {"text": "Develop applications", "object": "applications", "verb": "develop"}}

    def mark(s, used=()):
        return F.too_general(rule, used=list(used), statement=s)
    for s in ("Mengembangkan aplikasi", "Mengembangkan fitur baru",
              "Menjaga standar", "Menerapkan solusi yang skalabel dan andal",  # quality: no rescue
              "Memberikan dukungan teknis",              # a verb the table lacks: object after it
              "Mengelola hasil pekerjaan"):
        assert mark(s) and mark(s).startswith("terlalu_umum"), s
    for s in ("Mengembangkan aplikasi web", "Mengembangkan aplikasi mobile"):
        # an area the rule statement does not name does not make the work specific ...
        assert mark(s) and mark(s).startswith("terlalu_umum"), s
    web = {"statement": {"text": "Develop web applications", "object": "web applications"}}
    tools = {"statement": {"text": "Develop mobile applications", "object": "applications",
                           "area_from_tools": "mobile"}}
    # ... the area the competency has (from its phrases or from its tools) does
    assert F.too_general(web, used=[], statement="Mengembangkan aplikasi web") is None
    assert F.too_general(tools, used=[], statement="Mengembangkan aplikasi seluler") is None
    assert F.too_general(tools, used=[]) is None and F.too_general(web, used=[]) is None
    for s in ("Mengembangkan antarmuka pengguna yang responsif",   # not a general noun
              "Mengevaluasi kualitas data",                          # category + domain
              "Menjaga standar pengodean",                           # empty + domain
              "Mengembangkan aplikasi web sesuai kebutuhan pengguna",  # a qualifier clause
              "Mengembangkan sistem yang skalabel dan andal",          # category + quality
              "Melakukan debugging masalah",                           # a verb naming the work
              "Melakukan code review"):                                # the activity is the work
        assert mark(s) is None, s
    assert mark("Mengembangkan aplikasi", used=["S1"]) is None      # a qualifier it uses
    # (2026-11-23) a placeholder noun is general whatever its field; with the switch off
    # the domain reading of EXP-037 is back
    for s in ("Merancang solusi penyimpanan data", "Menerapkan solusi AI/ML"):
        assert mark(s) and mark(s).startswith("terlalu_umum"), s
        assert F.too_general(rule, used=[], statement=s, placeholder=False) is None, s
    # without a written statement the rule statement is read, as before
    assert F.too_general(rule, used=[]) is not None


def test_a_statement_is_carried_over_only_when_the_formulation_input_is_the_same():
    """--carry-from (EXP-035): after a re-run of the chain, a competency whose input to
    the writer did not change keeps its statement instead of being paid for again."""
    prof = Q.profile(_competency(), _rows())
    chosen = F.choose_qualifiers(prof)
    fp = F.input_fingerprint(prof, chosen)
    assert fp == F.input_fingerprint(Q.profile(_competency(), _rows()), F.choose_qualifiers(prof))
    assert len(fp) == 16
    longer = _rows() + [{"text": "Write clean, efficient web applications code", "posting_id": "p9",
                         "sentence_text": "Write clean, efficient web applications code.",
                         "start": 0, "end": 44}]
    c = _competency()
    c["evidence"] = {**c["evidence"], "members": c["evidence"]["members"]
                     + [{"text": "Write clean, efficient web applications code"}]}
    other = Q.profile(c, longer)
    assert F.input_fingerprint(other, F.choose_qualifiers(other)) != fp       # a new phrase
    lower = Q.profile(_competency(level="apply", code="C3"), _rows())
    assert F.input_fingerprint(lower, F.choose_qualifiers(lower)) != fp       # another level
    # the loose fingerprint keeps only what the statement is made of: a new supporting
    # phrase does not change it, another level or other qualifiers do
    loose = F.input_fingerprint(prof, chosen, strict=False)
    assert F.input_fingerprint(other, F.choose_qualifiers(other), strict=False) == loose \
        or F.choose_qualifiers(other) != chosen
    assert F.input_fingerprint(lower, F.choose_qualifiers(lower), strict=False) != loose


def test_the_checker_reads_the_work_before_its_qualifiers_and_the_glossary_verbs():
    from competency.statement import read_phrase
    # the qualifier clause is not the work: 'according to ...' hid 'testing' (C5) behind 'perform'
    assert F.levels_of("Perform API testing according to REST principles") == ["evaluate"]
    assert F.levels_of("Mengembangkan aplikasi web yang aman sesuai best practices") == ["create"]
    assert F.work_part("Melaksanakan pengujian unit program dalam alur CI/CD") == \
        "Melaksanakan pengujian unit program"
    # Indonesian activity nouns of the noun list v1.1
    assert read_phrase("Melakukan peninjauan kode").verbs == ("meninjau",)
    assert F.levels_of("Melakukan peninjauan kode sesuai best practices") == ["evaluate"]
    assert F.levels_of("Melakukan pendokumentasian desain") == ["apply"]
    # 'deliver' has no Indonesian verb of its own: the glossary's 'menerapkan' (C3) counts as it
    text = "Deliver reliable systems"
    rows = [{"text": text, "posting_id": f"p{i}", "sentence_text": text + " to our clients.",
             "start": 0, "end": len(text)} for i in range(4)]
    c = _competency(level="apply", code="C3", statement="Deliver systems", obj="systems")
    c["evidence"] = {**c["evidence"], "verbs": [{"verb": "deliver", "n_postings": 4}]}
    prof = Q.profile(c, rows)
    assert F.main_verbs(prof) == ["deliver"]
    cands = F.SkkniIndex(UNITS, embed=_embed).nearest("sistem", 2)
    ok = _answer(pernyataan="Menerapkan sistem", statement_en="Implement systems", kualifikasi_dipakai=[])
    assert F.check(ok, prof, [], cands)[1] == []
    swapped = _answer(pernyataan="Mengoperasikan sistem", statement_en="Operate systems",
                      kualifikasi_dipakai=[])
    assert any("does not use a verb the postings use" in p for p in F.check(swapped, prof, [], cands)[1])
    # a statement may name its own work with a practice term: "code review" for "Review code"
    assert Q.restates("code review", "Review code") and not Q.restates("best practices", "Review code")
    text = "Review code"
    rows = [{"text": text, "posting_id": f"p{i}", "sentence_text": "Perform code review weekly.",
             "start": 0, "end": len(text)} for i in range(4)]
    c = _competency(level="evaluate", code="C5", statement="Review code", obj="code")
    c["evidence"] = {**c["evidence"], "verbs": [{"verb": "review", "n_postings": 4}]}
    prof = Q.profile(c, rows)
    review = _answer(pernyataan="Melakukan code review", statement_en="Perform code review",
                     kualifikasi_dipakai=[])
    assert F.check(review, prof, [], cands)[1] == []


def test_a_fragment_is_not_formulated_and_costs_no_call():
    from competency.statement import is_fragment
    for text in ("Perform Design, develop", "Write clean", "Design scalable",
                 "Perform deliver secure", "Melakukan Mengembangkan, memelihara", "Perform",
                 "Perform building, documenting", "Perform developing, implementing",
                 "Perform Creates, implements, optimizes, debugs, refactors",
                 "Perform deliver integrated", "Perform building and operating, monitoring",
                 "Perform deliver", "Melakukan melakukan debug", "Perform developing test",
                 "Deliver high-quality"):
        assert is_fragment(text), text
    for text in ("Develop web applications", "Perform support releases", "Review code",
                 "Perform debugging", "Perform refactoring", "Perform test plans",
                 "Perform debugging, troubleshooting", "Perform Testing and Debugging",
                 "Translate business/feature requirements", "Monitor tools",
                 "Maintain code quality", "Improve reliability", "Perform create prototypes",
                 "Melakukan pemrograman", "Perform unit testing", "Design scalable systems"):
        assert not is_fragment(text), text
    c = {**_competency(), "statement": {"text": "Perform Design, develop", "object": ""}}

    def no_call(messages):
        raise AssertionError("a fragment must not be sent to the model")
    r = F.formulate_one(c, _rows(), F.SkkniIndex(UNITS, embed=_embed), no_call)
    assert r["skipped"] and not r["accepted"] and r["flags"] == ["fragmen"]


def test_a_sample_is_spread_over_the_levels():
    comps = [{"competency_id": f"c{i}", "n_postings": 100 - i,
              "statement": {"text": "Develop APIs" if i != 3 else "Perform Design, develop"},
              "contract": {"status": "kandidat_tinjauan"},
              "cognitive": {"code": ["C6", "C3", "C5", None][i % 4]}} for i in range(40)]
    s = F.pick_sample(comps, 8, 1, "kandidat_tinjauan")
    assert len(s) == 8 and {c["cognitive"]["code"] for c in s} == {"C6", "C3", "C5", None}
    assert "c3" not in {c["competency_id"] for c in s}                    # a fragment is not sampled
    assert F.pick_sample(comps, 8, 1, "kandidat_tinjauan") == s                    # seeded


# ------------------------------------------------------- version 6 (EXP-038)
def _row(pid, sentence, phrase):
    start = sentence.index(phrase)
    return {"text": phrase, "posting_id": pid, "sentence_text": sentence, "start": start,
            "end": start + len(phrase)}


def test_a_standard_counts_only_when_it_governs_the_phrase_not_as_a_list_neighbour():
    """EXP-038 (d), case 44: a list of duties (unit tests, code reviews, CI/CD) had given
    CI/CD and code review as standards of unit testing. A standard counts when a governing
    word attaches it to the phrase; a later item of the same list is another duty."""
    phrase = "Write unit tests"
    rows = [_row("p1", "Write unit tests, perform code reviews, and maintain CI/CD pipelines.", phrase),
            _row("p2", "Write unit tests, code reviews and CI/CD.", phrase),
            _row("p3", "Write unit tests following best practices and coding standards.", phrase),
            _row("p4", "Write unit tests in CI/CD pipelines.", phrase),
            _row("p5", "Write unit tests and follow design patterns.", phrase),
            _row("p6", "Write unit tests, following design patterns.", phrase),
            _row("p7", "Write unit tests for continuous integration.", phrase),
            _row("p8", "Write unit tests according to best practices.", phrase)]
    c = _competency(level="evaluate", code="C5", statement=phrase, n=8, obj="unit tests")
    prof = Q.profile(c, rows)
    assert {r["text"]: r["n_postings"] for r in prof["standards"]} == {"CI/CD": 2, "best practices": 2}
    # what only a list neighbour named is counted apart, for the report
    assert prof["standards_not_governed"] == {"CI/CD": 2, "code review": 2, "design patterns": 1}
    v1 = Q.profile(c, rows, Q.QualifierConfig(governed_standards_only=False))
    s1 = {r["text"]: r["n_postings"] for r in v1["standards"]}
    assert s1["CI/CD"] == 4 and s1["code review"] == 2 and s1["design patterns"] == 2
    # the formulation's switch reaches the same reading (ablation: --off governed_standards)
    assert F.qualifier_profile(c, rows, F.FormulateConfig(governed_standards=False))["standards"] \
        == v1["standards"]
    assert F.qualifier_profile(c, rows)["standards"] == prof["standards"]
    assert Q.QUALIFIERS_VERSION == "qualifiers-v4.1"
    rx = dict(Q._NAMED)
    governed = [("SOP / sesuai standar", "Membangun aplikasi kasir", " sesuai SOP perusahaan"),
                ("security standards", "Design portals", ", ensuring adherence to security guidelines"),
                ("coding standards", "Write tests", " following best practices and coding standards"),
                ("best practices", "Review code", " to ensure code quality, adherence to best practices"),
                ("REST principles", "Develop APIs", " (RESTful) for kiosks"),
                ("REST principles", "Develop RESTful APIs", "")]
    for name, ph, after in governed:
        assert Q.governs(rx[name], ph, after), (name, after)
    neighbours = [("SOP / sesuai standar", "Membangun aplikasi kasir", " dan mengikuti SOP perusahaan"),
                  ("best practices", "Write tests", ", code reviews, and adherence to best practices"),
                  ("best practices", "Develop modules", " and contribute to best practices"),
                  ("unit tests", "Develop applications", " using Python, write unit tests")]
    for name, ph, after in neighbours:
        assert not Q.governs(rx[name], ph, after), (name, after)
    # the same for a standard named in the posting's own words ("mengikuti <...>")
    ph = "Membangun aplikasi kasir"
    own = Q.profile(_competency(statement=ph, obj="aplikasi kasir"),
                    [_row("q1", "Membangun aplikasi kasir mengikuti prosedur gudang.", ph),
                     _row("q2", "Membangun aplikasi kasir mengikuti prosedur gudang.", ph),
                     _row("q3", "Membangun aplikasi kasir dan mengikuti prosedur gudang.", ph)])
    assert [(s["text"], s["n_postings"]) for s in own["standards"]] == [("following: prosedur gudang", 2)]
    assert own["standards_not_governed"] == {"following: prosedur gudang": 1}
    eff = F.offer_effects([prof])
    assert eff["competencies_with_a_standard_named_only_by_a_list_neighbour"] == 1
    assert eff["standard_posting_pairs_left_out_as_list_neighbours"] == 5


def test_qualities_are_offered_by_their_iso_characteristic_with_their_words_pooled():
    """EXP-038 (d), case 28: 'reliable', 'high availability' and 'robust' were each under
    the threshold while together they asked for reliability in about 10% of the postings."""
    sents = [("p1", "Maintain reliable databases."), ("p2", "Maintain reliable databases."),
             ("p3", "Maintain robust databases."), ("p4", "Maintain robust databases."),
             ("p5", "Maintain stable databases."), ("p6", "Maintain secure databases.")]
    rows = [_row(p, s, s[:-1]) for p, s in sents]
    c = _competency(level="apply", code="C3", statement="Maintain databases", n=40, obj="databases")
    prof = Q.profile(c, rows)
    rel = next(q for q in prof["quality_characteristics"] if q["iso25010"] == "reliability")
    assert rel["n_postings"] == 5 and rel["text"] == "reliable" and rel["id"] == "Q1"
    assert [w["text"] for w in rel["words"]] == ["reliable", "robust", "stable"]
    got = F.choose_qualifiers(prof)
    assert [(q["kind"], q["iso25010"], q["n_postings"]) for q in got] == [("quality", "reliability", 5)]
    assert F.choose_qualifiers(prof, F.FormulateConfig(pool_qualities=False)) == []    # version 5
    # any word of the characteristic writes it
    assert F._says(got[0], "Memelihara basis data yang andal") and F._says(got[0], "robust databases")
    assert F.offer_effects([prof])["quality_characteristics_over_the_threshold_only_when_pooled"] == 1


def _noun_label_competency():
    """A family whose statement keeps the noun 'pemrograman' (41 of 50 postings) while its
    most shared verb-led object, 'kode', has 7."""
    c = _competency(statement="Melakukan pemrograman", n=50, obj="pemrograman")
    c["statement"]["object_source"] = "noun phrase"
    c["cognitive"]["nominal_label"] = {"text": "pemrograman", "n_postings": 41, "indonesian": True}
    c["cognitive"]["read_from"] = {"noun made from a verb": 30, "verb": 10}
    c["evidence"]["knowledge_objects"] = [{"text": "kode", "n_postings": 7, "share": 0.14}]
    return c


def test_the_marker_is_told_the_share_of_the_object_the_statement_is_built_from():
    """EXP-038 (f), case 24: the marker was told 14% (the verb-led object 'kode') where the
    statement rests on the noun 'pemrograman', named in 82% of the postings. The review of
    EXP-038 (finding 9): told only the statement's share, a family held together by its verb
    looks like one work (case 43, 0.04 -> 0.35), so the marker is told both shares, and how
    many units name the work with the noun."""
    prof = Q.profile(_noun_label_competency(), _rows())
    assert prof["statement_object"] == {"text": "pemrograman", "source": "noun label",
                                        "object_source": "noun phrase", "n_postings": 41,
                                        "share": 0.82, "language": None,
                                        "share_of_units_named_by_a_noun": 0.75}
    assert F.main_object_share(prof) == 0.82
    off = F.FormulateConfig(mark_statement_object_share=False)
    assert F.main_object_share(prof, off) == 0.14                                     # version 5
    messages = F.mark_messages(prof)
    payload = json.loads(messages[1]["content"])
    assert payload["porsi_objek_utama"] == 0.14           # the verb-led object, as version 5 said
    assert payload["objek_pernyataan"] == {"teks": "pemrograman", "n": 41}
    assert payload["porsi_objek_pernyataan"] == 0.82 and payload["porsi_frasa_kata_benda"] == 0.75
    assert payload["objek_kerja"][0] == {"teks": "pemrograman", "n": 41}
    assert "objek_pernyataan" in messages[0]["content"]                 # the prompt explains it
    v5 = F.mark_messages(prof, off)
    assert v5[0]["content"] == F.MARK_SYSTEM and "objek_pernyataan" not in v5[1]["content"]
    assert json.loads(v5[1]["content"])["objek_kerja"] == [{"teks": "kode", "n": 7}]
    # the statement's object IS the most shared verb-led object: version 5's messages
    plain = Q.profile(_competency(), _rows())
    assert plain["statement_object"]["share"] == 0.9
    assert F.mark_messages(plain) == F.mark_messages(plain, off)
    # an object found nowhere: the version-5 share
    lost = _competency()
    lost["statement"]["object"] = "portals"
    p = Q.profile(lost, _rows())
    assert p["statement_object"]["n_postings"] is None and F.main_object_share(p) == 0.9


def test_the_written_object_must_be_the_competency_s_object_or_one_its_postings_name_often():
    """EXP-038 (b), cases 3 and 9: the writer replaced 'services' (34% of the postings) by
    'solusi' (10%), and a company slogan by 'sistem'."""
    c = _competency(level="apply", code="C3", statement="Maintain services", n=20, obj="services")
    c["evidence"]["verbs"] = [{"verb": "maintain", "n_postings": 15}]
    c["evidence"]["knowledge_objects"] = [{"text": "services", "n_postings": 7, "share": 0.35},
                                          {"text": "backend platforms", "n_postings": 5, "share": 0.25},
                                          {"text": "solutions", "n_postings": 2, "share": 0.1}]
    prof = Q.profile(c, [_row(f"p{i}", "Maintain services for the bank.", "Maintain services")
                         for i in range(5)])
    cands = F.SkkniIndex(UNITS, embed=_embed).nearest("layanan", 2)

    def ans(pid, pen):
        return _answer(pernyataan=pid, statement_en=pen, kualifikasi_dipakai=[])
    swapped = ans("Memelihara solusi", "Maintain solutions")
    problems = F.check(swapped, prof, [], cands)[1]
    assert any("the object written ('solusi')" in p and "('services')" in p for p in problems)
    assert F.problem_kind(problems[0]) == "objek diganti (b)"
    for pid, pen in (("Memelihara layanan", "Maintain services"),
                     ("Memelihara layanan backend", "Maintain backend services"),   # more specific
                     ("Memelihara platform backend", "Maintain backend platforms")):  # 25% name it
        assert F.check(ans(pid, pen), prof, [], cands)[1] == [], pid
    assert F.check(swapped, prof, [], cands, F.FormulateConfig(check_object=False))[1] == []
    # a slogan read as the object: a respectable object may not stand in for it
    slogan = _competency(statement="Build brighter shared future", obj="brighter shared future")
    slogan["evidence"]["verbs"] = [{"verb": "build", "n_postings": 8}]
    sp = Q.profile(slogan, [_row(f"p{i}", "Help us build brighter shared future.",
                                 "build brighter shared future") for i in range(4)])
    assert any("the object written ('sistem')" in p
               for p in F.check(ans("Membangun sistem", "Build systems"), sp, [], cands)[1])
    # a rule object that names a tool is not compared: the statement names its area instead
    tool = _competency(statement="Develop React components", obj="React components")
    tp = Q.profile(tool, _rows())
    assert F.check(ans("Mengembangkan antarmuka pengguna", "Develop user interfaces"), tp, [], cands)[1] == []
    # the prompt says it, and no longer tells the writer to read 'monitoring tools' as systems
    assert "1g. OBJEK" in F.SYSTEM and "yang dipantau adalah sistem" not in F.SYSTEM


def test_the_quality_most_postings_ask_for_is_written_or_the_writer_says_why():
    """EXP-038 (e), case 42: offered 'best practices' (182 postings) and 'clean' (556), the
    writer wrote only the rarer standard."""
    prof = Q.profile(_competency(), _rows())
    chosen = F.choose_qualifiers(prof, F.FormulateConfig(min_share=0.2, min_postings=3,
                                                         max_qualities=1, max_standards=1))
    ids = {q["text"]: q["id"] for q in chosen}       # best practices 3 postings, secure 5
    cands = F.SkkniIndex(UNITS, embed=_embed).nearest("web aplikasi", 3)
    rarer = _answer(pernyataan="Mengembangkan aplikasi web sesuai best practices",
                    statement_en="Develop web applications following best practices",
                    kualifikasi_dipakai=[ids["best practices"]])
    problems = F.check(rarer, prof, chosen, cands)[1]
    assert any("the one most postings ask for" in p and "'secure'" in p for p in problems)
    assert F.problem_kind(problems[0]) == "mutu tersering tidak ditulis (e)"
    why = json.dumps({**json.loads(rarer), "alasan_tanpa_kualifikasi": "mutu tidak menerangkan objek"})
    assert F.check(why, prof, chosen, cands)[1] == []
    both = _answer(kualifikasi_dipakai=[ids["best practices"], ids["secure"]])
    assert F.check(both, prof, chosen, cands)[1] == []
    off = F.FormulateConfig(top_quality_written=False)
    assert F.check(rarer, prof, chosen, cands, off)[1] == []                          # version 5


def test_a_quality_written_on_code_is_that_quality_not_the_clean_code_standard():
    """EXP-038 case 36: 'clean' was offered as a quality, the writer wrote "kode yang
    bersih", and the checker refused it as the standard 'clean code' nobody offered."""
    sents = [(f"p{i}", "Write clean, maintainable code for the cashier module.") for i in range(4)]
    rows = [_row(p, s, "Write clean, maintainable code") for p, s in sents]
    c = _competency(level="create", code="C6", statement="Write code", n=10, obj="code")
    c["evidence"]["verbs"] = [{"verb": "write", "n_postings": 8}]
    prof = Q.profile(c, rows)
    chosen = F.choose_qualifiers(prof)
    assert [(q["kind"], q["iso25010"]) for q in chosen] == [("quality", "maintainability")]
    cands = F.SkkniIndex(UNITS, embed=_embed).nearest("kode", 2)
    clean = _answer(pernyataan="Menulis kode yang bersih", statement_en="Write clean code",
                    kualifikasi_dipakai=[chosen[0]["id"]])
    assert F.check(clean, prof, chosen, cands)[1] == []
    # the switch (the review of EXP-038, finding 4: every repair can be switched off)
    v5 = F.FormulateConfig(quality_word_not_a_standard=False)
    assert any("adds the standard 'clean code'" in p for p in F.check(clean, prof, chosen, cands, v5)[1])
    # with no quality offered it is still a standard the slots did not give
    added = _answer(pernyataan="Menulis kode yang bersih", statement_en="Write code",
                    kualifikasi_dipakai=[], alasan_tanpa_kualifikasi="x")
    assert any("adds the standard 'clean code'" in p for p in F.check(added, prof, [], cands)[1])


def test_skkni_wording_keeps_the_standard_the_market_statement_writes():
    """EXP-038 (c), cases 41 and 47: the SKKNI title replaced a market statement that
    said 'sesuai best practices' (or 'yang efisien'), and the qualifier was lost."""
    prof = Q.profile(_competency(), _rows())
    chosen = F.choose_qualifiers(prof, F.FormulateConfig(min_share=0.2, min_postings=3,
                                                         max_qualities=1, max_standards=1))
    ids = {q["text"]: q["id"] for q in chosen}
    idx = F.SkkniIndex(UNITS, embed=_embed)
    cands = idx.nearest("web aplikasi", 3)

    def same(sk_text, sk_en):
        return _answer(pernyataan="Mengembangkan aplikasi web sesuai best practices",
                       statement_en="Develop web applications following best practices",
                       kualifikasi_dipakai=[ids["best practices"]],
                       alasan_tanpa_kualifikasi="mutu tidak menerangkan objek ini",
                       skkni={"kode": "J.62SAD00.001.1", "hubungan": "sama", "alasan": "x"},
                       pernyataan_skkni=sk_text, pernyataan_skkni_en=sk_en)
    bare = same("Mengembangkan Aplikasi Web", "Develop web applications")
    kept = same("Mengembangkan Aplikasi Web sesuai best practices",
                "Develop web applications following best practices")
    a, problems = F.check(bare, prof, chosen, cands)
    assert problems == [] and any("drops" in s and "best practices" in s for s in a["_skkni_slips"])
    a, problems = F.check(kept, prof, chosen, cands)
    assert problems == [] and "_skkni_slips" not in a
    # the writer is asked once more; its answer with the standard after the title is used
    answers, seen = [bare, kept], []

    def call(messages):
        seen.append(messages)
        return answers.pop(0)
    cfg = F.FormulateConfig(min_share=0.2, min_postings=3, max_qualities=1, max_standards=1)
    ok = '{"hubungan": "sama", "alasan": "y"}'
    r = F.formulate_one(_competency(), _rows(), idx, call, cfg, confirm=lambda m: ok)
    assert r["pernyataan"] == "Mengembangkan aplikasi web sesuai best practices"
    assert r["sumber_rumusan"] == "SKKNI J.62SAD00.001.1 + pasar" and "drops" in seen[1][1]["content"]
    # asked again and still without it: the market statement stays, the unit is a link
    r = F.formulate_one(_competency(), _rows(), idx, lambda m: bare, cfg, confirm=lambda m: ok)
    assert r["sumber_rumusan"] == "pasar" and r["skkni"]["kode"] == "J.62SAD00.001.1"
    assert r["pernyataan"] == "Mengembangkan aplikasi web sesuai best practices"
    assert any("tidak menyebut 'best practices'" in n for n in r["catatan_skkni"])
    # version 5: the title replaced it
    v5 = F.formulate_one(_competency(), _rows(), idx, lambda m: bare,
                         F.FormulateConfig(min_share=0.2, min_postings=3, max_qualities=1,
                                           max_standards=1, skkni_keeps_qualifiers=False),
                         confirm=lambda m: ok)
    assert v5["pernyataan"] == "Mengembangkan aplikasi web" and v5["sumber_rumusan"].startswith("SKKNI")
    # a quality cannot follow an SKKNI title, so a market line with a quality is kept
    quality = [q for q in chosen if q["kind"] == "quality"]
    w = F.decide_wording(json.loads(_answer(skkni={"kode": "J.62SAD00.001.1", "hubungan": "sama",
                                                   "alasan": "x"},
                                            pernyataan_skkni="Mengembangkan Aplikasi Web",
                                            pernyataan_skkni_en="Develop web applications")),
                         {"level": "create", "statement": "Develop web applications"}, cands,
                         used=quality)
    assert w["sumber_rumusan"] == "pasar" and w["pernyataan"].endswith("yang aman sesuai best practices")


def test_a_light_verb_with_a_bare_activity_noun_is_too_general_without_a_qualifier():
    """EXP-038 (g), case 40: the most demanded competency was written "Melakukan
    pemrograman" and carried no mark."""
    rule = {"statement": {"text": "Melakukan pemrograman", "object": "pemrograman"}}
    assert F.too_general(rule).startswith("terlalu_umum: kegiatan tanpa objek ('pemrograman')")
    assert F.too_general(rule, chosen=[{"id": "S1"}]) is None       # the postings say how well
    assert F.too_general(rule, bare=False) is None                    # version 5

    def written(s, used=()):
        return F.too_general(rule, used=list(used), statement=s)
    for s in ("Melakukan pemrograman", "Perform programming", "Melaksanakan pengembangan",
              "Carry out programming"):
        assert (written(s) or "").startswith("terlalu_umum: kegiatan tanpa objek"), s
    for s in ("Melakukan pemrograman sesuai best practices", "Melakukan pemrograman basis data",
              "Melakukan pemrograman berorientasi objek", "Melakukan code review",
              "Melakukan debugging masalah", "Melakukan debugging", "Melakukan pengujian"):
        assert written(s) is None, s
    assert written("Melakukan pemrograman", used=["S1"]) is None
    assert F.too_general(rule, used=[], statement="Melakukan pemrograman", bare=False) is None
    store = {"x@C6": {"accepted": True, "flags": [written("Melakukan pemrograman")]}}
    comps = [{"competency_id": "x@C6", "n_postings": 9, "statement": {"text": "Perform programming"},
              "contract": {"status": "kandidat_tinjauan"}, "cognitive": {"code": "C6"}}]
    assert F.formulate_report(store, comps)["terlalu_umum_bare_activity"] == 1


def _cand(cid, rule, obj, code="C6", n=10, status="kandidat_tinjauan", lang="en"):
    return {"competency_id": cid, "n_postings": n, "contract": {"status": status},
            "statement": {"text": rule, "object": obj, "language": lang},
            "cognitive": {"code": code, "level": {"C6": "create", "C3": "apply"}[code]},
            "evidence": {"knowledge_objects": [{"text": obj, "n_postings": n}],
                         "technologies": [{"text": "Laravel", "n_postings": 3}]}}


def test_review_candidates_on_one_level_with_the_same_statement_are_marked_and_the_writer_told():
    """The researcher's rule (2026-11-22, EXP-038 (h)): no two review candidates on one
    level keep the same statement; until they are merged or rewritten they are marked as
    the same as the other one, and the writer is shown the statements already taken."""
    comps = [_cand("a", "Develop applications", "applications", n=50),
             _cand("b", "Develop apps", "apps", n=30),
             _cand("c", "Mengembangkan aplikasi", "aplikasi", n=20, lang="id"),
             _cand("d", "Develop web portals", "web portals", n=10),
             _cand("e", "Maintain applications", "applications", code="C3", n=8),
             _cand("f", "Mengembangkan aplikasi", "aplikasi", n=5, lang="id"),       # no entry
             _cand("x", "Develop applications", "applications", n=60, status="eksploratif")]
    by_id = {c["competency_id"]: c for c in comps}

    def entry(text):
        return {"accepted": True, "pernyataan": text, "flags": []}
    statements = {"a": entry("Mengembangkan aplikasi"), "b": entry("Mengembangkan Aplikasi."),
                  "c": entry("Mengembangkan aplikasi web"),
                  "d": {**entry("Mengembangkan portal web"), "flags": ["pernyataan_sama: lama"]},
                  "e": entry("Mengembangkan aplikasi"), "x": entry("Mengembangkan aplikasi")}
    rep = F.same_statement_marks(statements, comps)
    assert (rep["n_statements"], rep["n_candidates"], rep["n_without_an_entry"]) == (1, 3, 1)
    assert [x["competency_id"] for x in rep["groups"][0]["competencies"]] == ["a", "b", "f"]
    assert statements["a"]["flags"] == ["pernyataan_sama: sama dengan #2 (b), #6 (f)"]
    assert [o["competency_id"] for o in statements["b"]["sama_dengan"]] == ["a", "f"]
    assert statements["d"]["flags"] == [] and statements["e"]["flags"] == []   # cleared; other level
    assert statements["x"]["flags"] == [] and not statements["c"].get("sama_dengan")
    assert F.formulate_report(statements, comps)["same_statement"]["n_marked"] == 2
    off = F.same_statement_marks(statements, comps, F.FormulateConfig(mark_same_statement=False))
    assert off == {"switch": "off"} and statements["a"]["flags"] == []
    # the writer of a new candidate is shown the statements taken by the same rule statement
    # or the same object head, in either language; not another level, not an exploratory one
    g = _cand("g", "Build applications", "applications", n=12)
    taken = F.taken_statements(g, statements, {**by_id, "g": g}, F.FormulateConfig())
    assert [t["competency_id"] for t in taken] == ["a", "c"]        # one statement shown once
    h = _cand("h", "Develop web portals", "web portals", n=4)
    assert [t["competency_id"] for t in F.taken_statements(h, statements, {**by_id, "h": h},
                                                            F.FormulateConfig())] == ["d"]
    prof = Q.profile(_competency(), _rows())
    payload = json.loads(F.build_messages(prof, [], [], taken=taken)[1]["content"])
    assert payload["pernyataan_terpakai"][0]["pernyataan"] == "Mengembangkan aplikasi"
    assert payload["alat_kompetensi"] == ["React", "Node.js", "SQL"]
    assert "pernyataan_terpakai" not in json.loads(F.build_messages(prof, [], [])[1]["content"])
    level = F.level_statements(g, statements, {**by_id, "g": g}, F.FormulateConfig())
    assert set(level) == {"mengembangkan aplikasi", "mengembangkan aplikasi web",
                          "mengembangkan portal web"}


def test_an_answer_that_repeats_another_candidate_s_statement_is_asked_once_more():
    """EXP-038 (h): the writer is asked to name what tells the competency apart; its first
    answer is kept when the second is refused."""
    idx = F.SkkniIndex(UNITS, embed=_embed)
    cfg = F.FormulateConfig(min_share=0.9)
    other = {"competency_id": "comp-other@C6", "pernyataan": "Mengembangkan aplikasi web",
             "pernyataan_aturan": "Develop web apps", "objek_kerja": ["web apps"], "n_postings": 40}
    level = {"mengembangkan aplikasi web": other}
    distinct = _answer(pernyataan="Mengembangkan aplikasi web pemesanan",
                       statement_en="Develop web booking applications", kualifikasi_dipakai=[])
    answers, seen = [_plain(), distinct], []

    def call(messages):
        seen.append(messages)
        return answers.pop(0)
    r = F.formulate_one(_competency(), _rows(), idx, call, cfg, level_taken=level)
    assert r["pernyataan"] == "Mengembangkan aplikasi web pemesanan"
    assert r["attempts"][0]["sama_dengan"] == "comp-other@C6" and len(seen) == 2
    assert "already the statement of another review candidate" in seen[1][1]["content"]
    payload = json.loads(seen[1][1]["content"].split("\n\nJAWABAN")[0])
    assert payload["pernyataan_terpakai"][0]["pernyataan"] == "Mengembangkan aplikasi web"
    assert F.problem_kind(r["attempts"][0]["problems"][0]) == "pernyataan sama dengan kandidat lain (h)"
    # the second answer refused: the first is kept (it will carry the same-statement mark)
    answers = [_plain(), "{}"]
    kept = F.formulate_one(_competency(), _rows(), idx, lambda m: answers.pop(0), cfg, level_taken=level)
    assert kept["pernyataan"] == "Mengembangkan aplikasi web" and kept["attempts"][1]["dipakai_jawaban"] == 1
    # switched off: one call, the repeat is accepted
    calls = []
    once = F.formulate_one(_competency(), _rows(), idx, lambda m: calls.append(m) or _plain(),
                           F.FormulateConfig(min_share=0.9, retry_same_statement=False),
                           level_taken=level)
    assert once["accepted"] and len(calls) == 1


def _stored(**over):
    e = {"competency_id": "comp-old@C6", "version": "formulate-v5", "accepted": True,
         "pernyataan": "Mengembangkan aplikasi web yang aman sesuai best practices",
         "pernyataan_pasar": "Mengembangkan aplikasi web yang aman sesuai best practices",
         "statement_en": "Develop secure web applications following best practices",
         "sumber_rumusan": "pasar", "skkni": None, "alasan_tanpa_kualifikasi": "",
         "kualifikasi": [{"id": "S1", "kind": "standard", "text": "best practices"},
                         {"id": "Q9", "kind": "quality", "text": "secure", "iso25010": "security"}],
         "tanda": {"bukan_pekerjaan": False, "keluarga_campuran": False, "alasan": "satu pekerjaan"},
         "flags": [], "attempts": [{"problems": []}]}
    e.update(over)
    return e


def test_a_refused_entry_is_written_again_and_marks_judged_on_other_evidence_are_judged_again():
    """EXP-038 (a): case 35 ('Perform automated testing', 1,082 postings) kept the refusal
    carried from run v8 with no new attempt; 162 of v9's 393 carried entries kept marks
    the marker had judged on v8's evidence."""
    c = _competency()
    rows = _rows()
    prof = Q.profile(c, rows)
    cfg = F.FormulateConfig()
    chosen = F.choose_qualifiers(prof, cfg)

    def plan(old, exact=True, conf=cfg):
        return F.plan_carry(old, exact, c, prof, chosen, rows, conf, None)
    refused = _stored(accepted=False, problems=["the answer is not JSON"])
    action, reasons, _ = plan(refused)
    assert action == "write" and reasons[0].startswith("refused before")
    assert F.problem_kind(reasons[0]) == "ditolak sebelumnya"
    assert plan(refused, conf=F.FormulateConfig(retry_refused=False))[0] != "write"   # version 5
    # refused on this very input under the same rules already: not paid for twice; refused
    # under other rules (a starting-value word list corrected since): written again (the
    # review of EXP-038, finding 14: keyed on the version, it would never be retried)
    assert plan(_stored(accepted=False, version=F.FORMULATE_VERSION, problems=["x"],
                        aturan_penulis=F.writer_rules(cfg)))[0] != "write"
    assert plan(_stored(accepted=False, version=F.FORMULATE_VERSION, problems=["x"],
                        aturan_penulis="0" * 16))[0] == "write"
    assert plan(_stored(accepted=False, version=F.FORMULATE_VERSION, problems=["x"],
                        aturan_penulis=F.writer_rules(cfg)), exact=False)[0] == "write"
    # (2026-11-27) the fingerprint changes with the rules of acceptance, not with a switch
    # that only sets the "too general" mark: a refusal is not paid for again because of one
    import dataclasses
    for mark_only in ("domain_names_an_empty_object", "participation_verb_names_no_work",
                      "application_verb_needs_an_object", "placeholder_noun_is_always_general",
                      "bare_kind_of_product_is_general", "bare_activity_too_general"):
        assert F.writer_rules(dataclasses.replace(cfg, **{mark_only: False})) == \
            F.writer_rules(cfg), mark_only
    for accept_rule in ("standard_clause_needs_a_standard", "own_object_qualities"):
        assert F.writer_rules(dataclasses.replace(cfg, **{accept_rule: False})) != \
            F.writer_rules(cfg), accept_rule
    # a good statement on the same evidence is carried as it is, with its version kept
    action, reasons, r = plan(_stored())
    assert (action, reasons) == ("carry", []) and r["versi_penulisan"] == "formulate-v5"
    assert r["version"] == F.FORMULATE_VERSION and r["tanda_asal"] == "bukti_ini"
    assert [q["iso25010"] for q in r["kualifikasi"] if q["kind"] == "quality"] == ["security"]
    # changed supporting evidence: marked again; by option written again
    action, reasons, r = plan(_stored(), exact=False)
    assert action == "mark" and r["tanda_asal"] == "bukti_lain"
    assert plan(_stored(), exact=False, conf=F.FormulateConfig(rewrite_changed=True))[0] == "write"
    assert plan(_stored(), exact=False, conf=F.FormulateConfig(remark_changed=False))[0] == "carry"
    # marks that were themselves carried from other evidence are not this evidence's either
    loose = _stored(carried_from={"run": "older", "competency_id": "comp-x@C6", "exact": False})
    assert not F.marks_own(loose) and plan(loose)[0] == "mark"
    marked = F.remark(r, prof, lambda m: '{"bukan_pekerjaan": false, "keluarga_campuran": true, '
                                         '"alasan": "dua pekerjaan"}', cfg)
    assert marked["tanda_asal"] == "bukti_ini" and "keluarga_campuran: dua pekerjaan" in marked["flags"]
    # today's checker refuses the stored statement: written again, with the reason
    swapped = _stored(pernyataan="Mengembangkan solusi yang aman sesuai best practices",
                      pernyataan_pasar="Mengembangkan solusi yang aman sesuai best practices",
                      statement_en="Develop secure solutions following best practices")
    action, reasons, _ = plan(swapped)
    assert action == "write" and any(F.problem_kind(x) == "objek diganti (b)" for x in reasons)
    assert plan(swapped, conf=F.FormulateConfig(recheck_carried=False))[0] == "carry"
    # free fixes: a repeated-sentence mark is read on today's evidence; an SKKNI wording that
    # drops a qualifier the market line writes gives way to the market line
    stale = _stored(flags=["kalimat_berulang: 38 lowongan memakai hanya 8 kalimat berbeda"],
                    pernyataan="Mengembangkan aplikasi web", sumber_rumusan="SKKNI J.62SAD00.001.1",
                    statement_en_pasar="Develop secure web applications following best practices",
                    skkni={"kode": "J.62SAD00.001.1", "hubungan": "sama", "dikonfirmasi": True})
    _, _, r = plan(stale)
    assert not any(f.startswith("kalimat_berulang") for f in r["flags"])
    assert r["sumber_rumusan"] == "pasar" and r["pernyataan"].startswith("Mengembangkan aplikasi web yang aman")
    assert "rumusan pasar dipakai" in r["perbaikan_gratis"] and r["skkni"]["kode"] == "J.62SAD00.001.1"
    # the free re-check of a whole store lists what a paid run would send where
    store = {"statements": {c["competency_id"]: refused}}
    rep = F.recheck_store(store, [c], {c["competency_id"]: rows}, cfg)
    assert rep["sent_to_writer"] == 1 and rep["sent_to_writer_by_rule"] == {"(a) refused before": 1}
    assert store["statements"][c["competency_id"]]["dikirim_ulang"][0].startswith("refused before")
    assert rep["offer"]["n_profiles"] == 1 and rep["report"]["n_refused"] == 1


def test_an_old_entry_is_carried_to_one_competency_only():
    """EXP-038 (a, h): run v9 carried one v8 statement to four families that shared only
    the rule statement "Troubleshoot issues"; four review candidates then had the same line."""
    c1 = _competency()
    c2 = _competency()
    c2["competency_id"] = "comp-f2@C6"
    c2["evidence"] = {**c2["evidence"], "members": c2["evidence"]["members"]
                      + [{"text": "Develop booking portals"}]}
    rows = _rows()
    profs = {c["competency_id"]: Q.profile(c, rows) for c in (c1, c2)}
    cfg = F.FormulateConfig()
    chosen = F.choose_qualifiers(profs["comp-f1@C6"], cfg)
    assert F.input_fingerprint(profs["comp-f1@C6"], chosen) != F.input_fingerprint(
        profs["comp-f2@C6"], chosen)
    loose_fp = F.input_fingerprint(profs["comp-f1@C6"], chosen, strict=False)
    old = _stored()
    loose = {loose_fp: [(old, {"develop booking portals", "web applications", "develop"})]}
    got, lost = F.match_carried([c1, c2], profs, {}, loose, "statement", cfg)
    assert set(got) == {"comp-f2@C6"} and got["comp-f2@C6"][1] is False      # the most alike
    assert lost["comp-f1@C6"][0].startswith("carried to comp-f2@C6")
    assert F.problem_kind(lost["comp-f1@C6"][0]) == "satu entri lama untuk beberapa kompetensi (a)"
    several, _ = F.match_carried([c1, c2], profs, {}, loose, "statement",
                                 F.FormulateConfig(carry_once=False))          # version 5
    assert set(several) == {"comp-f1@C6", "comp-f2@C6"}
    assert F.match_carried([c1, c2], profs, {}, loose, "exact", cfg) == ({}, {})
    # an exact match comes first
    exact = {F.input_fingerprint(profs["comp-f1@C6"], chosen): old}
    got, lost = F.match_carried([c1, c2], profs, exact, loose, "statement", cfg)
    assert got["comp-f1@C6"][1] is True and "comp-f2@C6" in lost and "comp-f2@C6" not in got
    # the report counts entries that share one old entry
    statements = {cid: {**_stored(), "carried_from": {"run": "v8", "competency_id": "comp-old@C6",
                                                      "exact": False}}
                  for cid in ("comp-f1@C6", "comp-f2@C6")}
    rep = F.formulate_report(statements, [c1, c2])
    assert rep["carried"]["entries_sharing_one_old_entry"] == 2
    assert rep["carried"]["marks_judged_on_other_evidence"] == 2
    assert F.FORMULATE_VERSION == "formulate-v6" and "formulate-v5" in F.CARRY_VERSIONS


# --------------------------------------- the review of version 6 (EXP-038, its findings)
def _pooled_reliability():
    """C3 'Maintain databases', 40 postings: reliable 2, robust 2, stable 1. Version 6 offers
    reliability (pooled, 5 postings); version 5 offered nothing (each word under 3)."""
    sents = [("p1", "Maintain reliable databases."), ("p2", "Maintain reliable databases."),
             ("p3", "Maintain robust databases."), ("p4", "Maintain robust databases."),
             ("p5", "Maintain stable databases."), ("p6", "Maintain the databases daily.")]
    c = _competency(level="apply", code="C3", statement="Maintain databases", n=40, obj="databases")
    c["evidence"]["verbs"] = [{"verb": "maintain", "n_postings": 30}]
    return c, [_row(p, s, s[:-1]) for p, s in sents]


def test_a_stored_reason_for_writing_no_qualifier_counts_only_for_the_offer_it_answered():
    """Finding 1: 29 statements of run v9 were kept on a reason the version-5 writer gave
    about an empty offer ('no qualifier was given'), although version 6 offers them a
    quality; the reason now stands only for the offer it answered."""
    c, rows = _pooled_reliability()
    cfg = F.FormulateConfig()
    prof = F.qualifier_profile(c, rows, cfg)
    chosen = F.choose_qualifiers(prof, cfg)
    assert F.offer_keys(chosen) == [["quality", "reliability"]]
    assert F.version5_offer(c, rows, cfg) == []                     # what its writer saw
    old = _stored(pernyataan="Memelihara basis data", pernyataan_pasar="Memelihara basis data",
                  statement_en="Maintain databases", kualifikasi=[],
                  alasan_tanpa_kualifikasi="Tidak ada kualifikasi yang diberikan pada bukti.")
    action, reasons, r = F.plan_carry(old, True, c, prof, chosen, rows, cfg, None)
    assert action == "write" and "answered another offer" in reasons[0] and "'reliability'" in reasons[0]
    assert F.problem_kind(reasons[0]) == "alasan untuk tawaran lain (d)"
    assert r["kualifikasi_ditawarkan"] == []                         # the offer it answered
    answered = {**old, "kualifikasi_ditawarkan": [["quality", "reliability"]]}
    assert F.plan_carry(answered, True, c, prof, chosen, rows, cfg, None)[0] == "carry"
    off = F.FormulateConfig(reason_answers_offer=False)                # the first draft
    assert F.plan_carry(old, True, c, prof, chosen, rows, off, None)[0] == "carry"
    rep = F.recheck_store({"statements": {c["competency_id"]: old}}, [c], {c["competency_id"]: rows}, cfg)
    assert rep["sent_to_writer_by_rule"] == {"(d) the offer changed": 1}
    # a new entry keeps the offer its writer saw and the rules it was held to
    ans = _answer(pernyataan="Memelihara basis data yang andal", statement_en="Maintain reliable databases",
                  kualifikasi_dipakai=[chosen[0]["id"]])
    new = F.formulate_one(c, rows, F.SkkniIndex(UNITS, embed=_embed), lambda m: ans, cfg)
    assert new["accepted"] and new["kualifikasi_ditawarkan"] == [["quality", "reliability"]]
    assert new["aturan_penulis"] == F.writer_rules(cfg)


def test_marks_are_judged_again_when_what_the_marker_is_told_has_changed():
    """Finding 2: repair (f) changed what the marker is told, but a verdict was carried
    whenever the evidence was the same; 23 verdicts of run v9 judged on version 5's object
    share were kept, four of them citing that very share."""
    c, rows = _noun_label_competency(), _rows()
    cfg = F.FormulateConfig(recheck_carried=False)                  # the marks alone
    prof = F.qualifier_profile(c, rows, cfg)
    chosen = F.choose_qualifiers(prof, cfg)

    def plan(old, conf=cfg):
        return F.plan_carry(old, True, c, prof, chosen, rows, conf, None)
    old = _stored()                                     # judged by version 5: no 'masukan'
    assert F.marker_input_changed(old, prof, cfg)
    action, reasons, r = plan(old)
    assert (action, reasons) == ("mark", ["marks judged on another input to the marker"])
    assert r["tanda_asal"] == "masukan_lain" and F.marks_judged_here(r) and not F.marks_own(r)
    assert plan(old, F.FormulateConfig(recheck_carried=False, remark_changed_input=False))[0] == "carry"
    judged = F.mark_family(prof, lambda m: '{"bukan_pekerjaan": false, "keluarga_campuran": true, '
                                           '"alasan": "dua pekerjaan"}', cfg=cfg)
    assert judged["masukan"] == F.mark_input_fingerprint(prof, cfg)
    assert plan(_stored(tanda=judged))[0] == "carry"                # judged on today's input
    # stored as judged on another input by a run that could not ask: asked now, for that reason
    assert plan(_stored(tanda=judged, tanda_asal="masukan_lain"))[1] == [
        "marks judged on another input to the marker"]
    # the statement rests on the most shared verb-led object: nothing changed for the marker
    pc = _competency()
    pp = F.qualifier_profile(pc, rows, cfg)
    assert not F.marker_input_changed(_stored(), pp, cfg)
    assert F.plan_carry(_stored(), True, pc, pp, F.choose_qualifiers(pp, cfg), rows, cfg, None)[0] == "carry"
    rep = F.formulate_report({c["competency_id"]: {**r, "carried_from": {
        "run": "v8", "competency_id": "x", "exact": True}}}, [c])
    assert rep["carried"]["marks_judged_on_another_marker_input"] == 1
    assert rep["carried"]["marks_judged_on_other_evidence"] == 0


def test_the_written_object_keeps_the_head_and_its_modifiers_read_on_the_indonesian_line():
    """Finding 3: one shared word, on either line, let swaps through (a back-end object
    written 'frontend'; 'solusi' where the English line said 'services'). The head and every
    specific modifier of an allowed object are now read on the Indonesian line, and the
    English line stands in only for words the map cannot read."""
    def prof(obj, objects=(), n=100, tools=()):
        return {"statement": "x", "n_postings": n, "statement_object": {"text": obj, "language": "en"},
                "objects": [{"text": t, "n_postings": k} for t, k in objects],
                "tools": [{"text": t} for t in tools]}

    def problem(obj, pid, pen, objects=(), **kw):
        return F.object_problem(pid, pen, prof(obj, objects, **kw), 0.2)
    for obj, pid, pen in (
            ("services", "Menerapkan solusi yang skalabel", "Deliver scalable services"),
            ("services", "Menerapkan solusi perbankan", "Deliver banking services"),
            ("test cases", "Melakukan pengujian sistem", "Perform system testing"),
            ("back-end portal development", "Mengembangkan portal frontend", "Develop frontend portals"),
            ("APIs", "Mengembangkan layanan", "Develop APIs"),
            ("logging systems", "Mengembangkan sistem", "Develop systems"),
            ("brighter shared future", "Membangun sistem", "Build systems")):
        assert problem(obj, pid, pen), (obj, pid)
    for obj, pid, pen in (
            ("codebase", "Memelihara basis kode", "Maintain the code base"),
            ("user interfaces", "Mengembangkan UI yang responsif", "Develop responsive UIs"),
            ("requirements", "Menganalisis persyaratan bisnis", "Analyse business requirements"),
            ("back-end portal development", "Mengembangkan portal backend", "Develop backend portals"),
            ("technologies", "Memilih teknologi", "Select technologies"),
            ("emerging tools", "Mengevaluasi alat baru", "Evaluate new tools"),        # a grading word
            ("customer-facing features", "Mengembangkan fitur yang melayani pelanggan",
             "Develop customer-facing features"),                             # a relative clause
            ("production issues", "Melakukan troubleshooting masalah di lingkungan produksi",
             "Perform troubleshooting of production issues"),
            ("enterprise-grade platforms", "Membangun platform yang tangguh", "Build robust platforms"),
            ("user-friendly dashboards", "Membangun dasbor", "Build dashboards"),
            ("coding conventions", "Menerapkan konvensi pemrograman", "Apply coding conventions"),
            ("create wireframes", "Melakukan pembuatan wireframe", "Perform wireframe creation"),
            ("managing releases", "Melakukan pengelolaan rilis", "Perform release management"),
            ("way you test", "Menentukan cara pengujian", "Define the way of testing"),
            ("inclusive classroom", "Menciptakan ruang kelas yang inklusif",
             "Create an inclusive classroom"),
            ("billing services", "Mengembangkan layanan penagihan", "Develop billing services"),
            ("code reviews", "Melakukan code review", "Perform code reviews"),
            ("unit tests", "Melakukan pengujian unit", "Perform unit testing"),
            # a general head may go when the written object is the object's specific part
            ("network issues", "Melakukan troubleshooting jaringan", "Perform network troubleshooting")):
        assert problem(obj, pid, pen) is None, (obj, pid)
    # ... not when another noun takes its place; and an object of the evidence is read in the
    # language its words tell, not both ways (read the Indonesian way, 'customer experiences'
    # had 'customer' as its head and kept any line naming customers)
    assert problem("customer experiences", "Mengembangkan antarmuka pelanggan", "Develop customer interfaces",
                   [("customer experiences", 30), ("antarmuka pelanggan", 12)], n=120)
    assert (F.object_language("customer experiences"), F.object_language("antarmuka pelanggan")) == ("en", "id")
    # an object a fifth of the postings name may be written instead
    assert problem("services", "Memelihara platform backend", "Maintain backend platforms",
                   [("services", 7), ("backend platforms", 5)], n=20) is None
    # a rule object that names a tool is not compared
    assert problem("React components", "Mengembangkan antarmuka pengguna", "Develop user interfaces",
                   tools=["React"]) is None
    # the first draft of version 6 (one shared word, either line) let the swap through
    assert F.object_problem("Mengembangkan portal frontend", "Develop frontend portals",
                            prof("back-end portal development"), 0.2, head_rule=False) is None
    c = F.FormulateConfig(object_head_rule=False)
    assert c.object_head_rule is False and F.FormulateConfig().object_head_rule is True


def test_with_the_switches_off_the_prompts_are_version_5_s_word_for_word():
    """Finding 4: the ablation switches changed the checker only, so a paid run with --off
    still sent version 6's prompts. The prompts are built from the switches; with them off
    they are version 5's (held by the hashes of version 5's texts), and a run records the
    hashes of the prompts it sent."""
    import hashlib

    def sha(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    switches = ("top_quality_written", "check_object", "tell_taken_statements", "skkni_keeps_qualifiers")
    off = F.FormulateConfig(**{s: False for s in switches}, mark_statement_object_share=False)
    assert sha(F.writer_system(off)) == "26955a2e76f9a1d4"             # version 5's writer prompt
    assert sha(F.MARK_SYSTEM) == "c817496c89ae147f"                   # version 5's marker prompt
    assert F.SYSTEM == F.writer_system() != F.writer_system(off)
    for s in switches:
        assert F.writer_system(F.FormulateConfig(**{s: False})) != F.SYSTEM, s
    prof = F.qualifier_profile(_competency(), _rows(), off)
    assert F.build_messages(prof, [], [], cfg=off)[0]["content"] == F.writer_system(off)
    assert F.mark_messages(Q.profile(_noun_label_competency(), _rows()), off)[0]["content"] == F.MARK_SYSTEM
    settings = F.run_settings(off)
    assert settings["prompts"]["writer_sha256"] == "26955a2e76f9a1d4"
    assert settings["prompts"]["marker_with_statement_object_sha256"] is None
    assert settings["writer_rules"] == F.writer_rules(off) != F.writer_rules(F.FormulateConfig())
    # finding 16: the qualifier reading is recorded beside the formulation's settings
    assert settings["qualifiers_version"] == "qualifiers-v4.1"
    assert settings["qualifier_settings"]["governed_standards_only"] is True
    # the light-verb reading has its own switch: off, the reader's verbs (version 5)
    assert F.statement_verbs("Melakukan debugging masalah") == ("debug",)
    assert F.statement_verbs("Melakukan debugging masalah", light=False) == ("melakukan",)
    assert F.FormulateConfig().light_verb_reading is True


class _Fake:
    """A model caller with the capped caller's interface; no network. `budget`: the number of
    calls after which it raises the budget error."""

    def __init__(self, answer, budget=None):
        self.answer, self.n_calls, self.budget = answer, 0, budget

    def __call__(self, messages):
        if self.budget is not None and self.n_calls >= self.budget:
            from labeling.run import BudgetError
            raise BudgetError("the invented budget is spent")
        self.n_calls += 1
        return self.answer(messages) if callable(self.answer) else self.answer

    def spent(self):
        return 0.0


def _make_run(root, comps_rows, statements=None):
    """An invented finished run: competencies.json, evidence.parquet, formulated.json."""
    import pandas as pd
    root.mkdir(parents=True, exist_ok=True)
    comps, ev = [], []
    for c, rows in comps_rows:
        c = json.loads(json.dumps(c))
        c["evidence"]["evidence_ids"] = []
        for i, r in enumerate(rows):
            eid = f"{c['competency_id']}:{i}"
            c["evidence"]["evidence_ids"].append(eid)
            ev.append({"evidence_id": eid, **r})
        comps.append(c)
    (root / "competencies.json").write_text(json.dumps(comps), encoding="utf-8")
    pd.DataFrame(ev).to_parquet(root / "evidence.parquet")
    if statements is not None:
        (root / "formulated.json").write_text(json.dumps({"statements": statements}), encoding="utf-8")
    return root


def _with_fake_models(test):
    """Run `test(tmp, install)` with the model callers, the SKKNI units and the embedder
    replaced by fakes; `install(writer, budget=None)` sets the writer's answers."""
    import shutil
    import tempfile
    import competency.skkni as SK
    import fivetag.llm as L
    saved = (L.capped_caller, SK.load_units, F._default_embed)
    tmp = Path(tempfile.mkdtemp(prefix="formulate_test_"))
    fakes: dict = {}

    def install(writer, budget=None, marker='{"bukan_pekerjaan": false, "keluarga_campuran": false, '
                                           '"alasan": "satu pekerjaan"}'):
        def capped(model, prices, max_usd, max_tokens=0, log_path=None):
            name = Path(log_path).stem
            role = ("writer" if name.endswith("llm_log") else
                    "confirm" if name.endswith("confirm_log") else "marker")
            fakes[role] = _Fake(writer if role == "writer" else
                                '{"hubungan": "sebagian", "alasan": "x"}' if role == "confirm" else marker,
                                budget if role == "writer" else None)
            return fakes[role]
        L.capped_caller = capped
        return fakes
    try:
        SK.load_units = lambda: UNITS
        F._default_embed = _embed
        test(tmp, install)
    finally:
        L.capped_caller, SK.load_units, F._default_embed = saved
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_command_rechecks_free_carries_over_and_keeps_what_was_carried_when_the_budget_stops():
    """Findings 5 and 10: main() had no test; and when the recheck sent a carried statement
    to the writer, the carried entry was thrown away before the call, so a budget stop left
    that competency with nothing and every later competency unstored. Invented runs in a
    temporary folder, fake model callers."""
    a = _competency()                                                       # comp-f1@C6
    b = _competency(level="apply", code="C3", statement="Maintain web applications")
    b["evidence"]["verbs"] = [{"verb": "maintain", "n_postings": 8}]
    rows_b = [_row(f"m{i}", "Maintain secure web applications following best practices.",
                   "Maintain secure web applications") for i in range(4)]
    s = _competency(statement="Develop booking applications", obj="booking applications")
    s["competency_id"] = "comp-f4@C6"
    s["evidence"]["members"] = [{"text": "Develop booking applications"}]
    rows_s = [_row(f"b{i}", "Develop booking applications for the clinic.",
                   "Develop booking applications") for i in range(4)]
    u = _competency(n=4)
    u["competency_id"] = "comp-f5@C6"
    u["evidence"]["members"] = [{"text": "Develop web portals"}]
    refused = {"competency_id": b["competency_id"], "version": "formulate-v5", "accepted": False,
               "problems": ["the answer is not JSON"], "flags": [], "attempts": [{"problems": ["x"]}]}
    swapped = _stored(competency_id=s["competency_id"], pernyataan="Mengembangkan solusi pemesanan",
                      pernyataan_pasar="Mengembangkan solusi pemesanan",
                      statement_en="Develop booking solutions", kualifikasi=[],
                      alasan_tanpa_kualifikasi="x")
    statements = {a["competency_id"]: _stored(competency_id=a["competency_id"]),
                  b["competency_id"]: refused, s["competency_id"]: swapped}
    runs = [(a, _rows()), (b, rows_b), (s, rows_s), (u, _rows())]

    def writer(messages):
        payload = json.loads(messages[1]["content"].split("\n\nJAWABAN")[0])
        q = {x["teks"]: x["id"] for x in payload["kualifikasi"]}
        return _answer(pernyataan="Memelihara aplikasi web yang aman sesuai best practices",
                       statement_en="Maintain secure web applications following best practices",
                       kualifikasi_dipakai=[q[k] for k in ("best practices", "secure") if k in q])

    def test(tmp, install):
        old = _make_run(tmp / "old", runs, statements)
        new = _make_run(tmp / "new", runs, statements)
        # 1. free: --recheck-only writes beside the run's statements, never over them
        before = (new / "formulated.json").read_text(encoding="utf-8")
        assert F.main(["--run", str(new), "--recheck-only"]) == 0
        assert (new / "formulated.json").read_text(encoding="utf-8") == before
        rec = json.loads((new / "formulated_recheck.json").read_text(encoding="utf-8"))
        assert rec["info"]["this_call"]["sent_to_writer"] == 2
        assert rec["statements"][b["competency_id"]]["dikirim_ulang"][0].startswith("refused before")
        assert rec["info"]["qualifiers_version"] == Q.QUALIFIERS_VERSION
        (new / "formulated.json").unlink()
        # 2. the writer's budget is spent at its first call: what was carried is kept (the
        # refused entry and the statement sent back, marked as waiting), and the free carry
        # after them is still made; a competency with nothing carried stays unwritten
        install(writer, budget=0)
        assert F.main(["--run", str(new), "--all", "--max-usd", "0.01", "--carry-from", str(old)]) == 0
        out = json.loads((new / "formulated.json").read_text(encoding="utf-8"))
        st, tc = out["statements"], out["info"]["this_call"]
        assert st[b["competency_id"]]["penulisan_tertunda"] == "anggaran habis"
        assert not st[b["competency_id"]]["accepted"]
        assert st[s["competency_id"]]["accepted"] and st[s["competency_id"]]["penulisan_tertunda"]
        assert st[s["competency_id"]]["dikirim_ulang"][0].startswith("recheck:")
        assert st[a["competency_id"]]["carried_from"]["exact"] and "penulisan_tertunda" not in st[a["competency_id"]]
        assert u["competency_id"] not in st
        assert (tc["stopped_by_budget"], tc["n_waiting_for_the_writer"], tc["n_left_unwritten"]) == (True, 2, 1)
        assert out["info"]["report"]["waiting_for_the_writer"] == 2
        # 3. with the budget: the refused entry is written again; the carried one is kept with
        # the version that wrote it, and no run-specific note of the earlier call travels
        (new / "formulated.json").unlink()
        fakes = install(writer)
        assert F.main(["--run", str(new), "--ids", a["competency_id"], b["competency_id"],
                       "--max-usd", "0.01", "--carry-from", str(old)]) == 0
        out = json.loads((new / "formulated.json").read_text(encoding="utf-8"))
        st = out["statements"]
        assert st[b["competency_id"]]["accepted"] and st[b["competency_id"]]["dikirim_ulang"][0].startswith("refused before")
        assert st[a["competency_id"]]["versi_penulisan"] == "formulate-v5"
        assert st[a["competency_id"]]["version"] == "formulate-v6"
        assert fakes["writer"].n_calls == 1 and fakes["marker"].n_calls == 1
        assert out["info"]["report"]["version"] == "formulate-v6"
        assert out["info"]["prompts"]["writer_sha256"] and out["info"]["qualifier_settings"]
        # carried again from this run: the notes of that call stay behind
        again = F.carry_entry({**st[b["competency_id"]], "dikirim_ulang": ["x"], "perlu_ditandai_ulang": ["y"],
                               "penulisan_tertunda": "z"}, b, F.qualifier_profile(b, rows_b),
                              [], rows_b, F.FormulateConfig(), None, True)
        assert not {"dikirim_ulang", "perlu_ditandai_ulang", "penulisan_tertunda"} & set(again)
    _with_fake_models(test)


def test_a_rewrite_of_the_same_statement_does_not_ask_the_marker_again():
    """Finding 14: --rewrite-same asked the marker again on unchanged evidence (3 marker
    calls for 2 competencies); a rewrite now keeps the verdicts already judged there."""
    a = _competency()
    b = _competency(n=7)
    b["competency_id"] = "comp-f2@C6"
    b["statement"] = {"text": "Build web applications", "object": "web applications"}

    def test(tmp, install):
        run = _make_run(tmp / "run", [(a, _rows()), (b, _rows())])
        fakes = install(lambda m: _plain(alasan_tanpa_kualifikasi="x"))   # always the same line
        assert F.main(["--run", str(run), "--all", "--max-usd", "0.01", "--rewrite-same"]) == 0
        out = json.loads((run / "formulated.json").read_text(encoding="utf-8"))
        # b: two calls (its answer repeats a's); its rewrite: two more; the marker: once each
        assert fakes["writer"].n_calls == 5 and fakes["marker"].n_calls == 2
        assert out["info"]["this_call"]["n_rewritten_same_statement"] == 0
        assert any(f.startswith("pernyataan_sama") for f in out["statements"]["comp-f2@C6"]["flags"])
    _with_fake_models(test)


def test_a_slip_that_could_not_keep_the_market_line_s_qualifiers_is_not_asked_again():
    """Finding 6: a market line with a quality AND a standard can never keep SKKNI wording
    (no quality may follow a title), yet the writer was asked once more, a paid call that
    changed nothing."""
    cfg = F.FormulateConfig(min_share=0.2, min_postings=3, max_qualities=1, max_standards=1)
    prof = Q.profile(_competency(), _rows())
    ids = {q["text"]: q["id"] for q in F.choose_qualifiers(prof, cfg)}
    answer = _answer(kualifikasi_dipakai=[ids["best practices"], ids["secure"]],
                     skkni={"kode": "J.62SAD00.001.1", "hubungan": "sama", "alasan": "x"},
                     pernyataan_skkni="Mengembangkan Aplikasi Web", pernyataan_skkni_en="Develop web applications")
    calls = []
    r = F.formulate_one(_competency(), _rows(), F.SkkniIndex(UNITS, embed=_embed),
                        lambda m: calls.append(m) or answer, cfg,
                        confirm=lambda m: '{"hubungan": "sama", "alasan": "y"}')
    assert len(calls) == 1 and r["sumber_rumusan"] == "pasar"
    assert r["pernyataan"] == "Mengembangkan aplikasi web yang aman sesuai best practices"
    assert any("tidak menyebut" in n for n in r["catatan_skkni"])
    # two standards: rule 5 allows one after a title, so the market line is kept, no retry,
    # even when the writer put both after the title
    two = F.FormulateConfig(min_share=0.2, min_postings=2, max_standards=2)
    ids = {q["text"]: q["id"] for q in F.choose_qualifiers(prof, two)}
    both = _answer(pernyataan="Mengembangkan aplikasi web sesuai best practices dan OWASP",
                   statement_en="Develop web applications following best practices and OWASP",
                   kualifikasi_dipakai=[ids["best practices"], ids["OWASP"]],
                   alasan_tanpa_kualifikasi="mutu tidak menerangkan objek ini",
                   skkni={"kode": "J.62SAD00.001.1", "hubungan": "sama", "alasan": "x"},
                   pernyataan_skkni="Mengembangkan Aplikasi Web sesuai best practices dan OWASP",
                   pernyataan_skkni_en="Develop web applications following best practices and OWASP")
    calls.clear()
    r = F.formulate_one(_competency(), _rows(), F.SkkniIndex(UNITS, embed=_embed),
                        lambda m: calls.append(m) or both, two,
                        confirm=lambda m: '{"hubungan": "sama", "alasan": "y"}')
    assert len(calls) == 1 and r["sumber_rumusan"] == "pasar"
    assert r["pernyataan"] == "Mengembangkan aplikasi web sesuai best practices dan OWASP"
    assert any("lebih dari satu standar" in n for n in r["catatan_skkni"])
    assert F.formulate_report({"comp-f1@C6": r}, [_competency()])["skkni_wording_replaced_by_market_line"] == 1


def test_any_word_of_an_offered_quality_characteristic_writes_it_in_either_language():
    """Finding 7: offered as 'maintainable' (pooled with 'clean'), 'kode yang bersih' was
    refused as not saying it."""
    sents = [(f"p{i}", "Write maintainable code for the cashier module.") for i in range(5)] + \
            [(f"q{i}", "Write clean code for the cashier module.") for i in range(3)]
    rows = [_row(p, s, s.split(" for")[0]) for p, s in sents]
    c = _competency(level="create", code="C6", statement="Write code", n=10, obj="code")
    c["evidence"]["verbs"] = [{"verb": "write", "n_postings": 8}]
    prof = Q.profile(c, rows)
    chosen = F.choose_qualifiers(prof)
    q = next(x for x in chosen if x["kind"] == "quality")
    assert (q["text"], q["n_postings"]) == ("maintainable", 8)
    cands = F.SkkniIndex(UNITS, embed=_embed).nearest("kode", 2)
    for pid, pen in (("Menulis kode yang bersih", "Write clean code"),
                     ("Menulis kode yang mudah dipelihara", "Write maintainable code"),
                     ("Menulis kode yang rapi", "Write tidy code")):
        assert F.check(_answer(pernyataan=pid, statement_en=pen, kualifikasi_dipakai=[q["id"]]),
                       prof, chosen, cands)[1] == [], pid


def test_a_skkni_link_taken_by_a_not_work_mark_comes_back_when_a_new_verdict_says_work():
    """Finding 8: 15 of run v9's links were dropped by 'not work' verdicts judged on run v8's
    evidence; marked again as work, the entry stayed unlinked."""
    cfg = F.FormulateConfig()
    prof = F.qualifier_profile(_competency(), _rows(), cfg)
    work = '{"bukan_pekerjaan": false, "keluarga_campuran": false, "alasan": "pekerjaan"}'
    link = {"kode": "J.62SAD00.001.1", "judul": "Mengembangkan Aplikasi Web", "hubungan": "sebagian"}
    w = _stored(skkni=dict(link), level="create", kandidat_skkni=[
        {"kode": "J.62SAD00.001.1", "judul": "Mengembangkan Aplikasi Web", "kemiripan": 0.8}])
    dropped = F.drop_link_if_not_work(w, {"bukan_pekerjaan": True})
    assert dropped["skkni"] is None and dropped["skkni_ditahan"]["kode"] == "J.62SAD00.001.1"
    back = F.remark(dropped, prof, lambda m: work, cfg)
    assert back["skkni"] == link and "skkni_ditahan" not in back
    assert "dipulihkan" in back["catatan_skkni"][-1]
    still = F.remark(dropped, prof, lambda m: '{"bukan_pekerjaan": true, "keluarga_campuran": false, '
                                              '"alasan": "slogan"}', cfg)
    assert still["skkni"] is None and still["skkni_ditahan"]
    # an entry stored before the link was held: read back from its note and its candidates
    older = {k: v for k, v in dropped.items() if k != "skkni_ditahan"}
    assert F.held_link(older)["dipulihkan_dari_catatan"] and F.remark(older, prof, lambda m: work, cfg)["skkni"]
    # a 'sama' was never confirmed for what was marked not work: it comes back as 'sebagian'
    # and the market's statement stays
    same = _stored(skkni={**link, "hubungan": "sama"}, pernyataan="Mengembangkan aplikasi web",
                   sumber_rumusan="SKKNI J.62SAD00.001.1",
                   statement_en_pasar="Develop secure web applications following best practices")
    back = F.remark(F.drop_link_if_not_work(same, {"bukan_pekerjaan": True}), prof, lambda m: work, cfg)
    assert back["skkni"]["hubungan"] == "sebagian" and back["sumber_rumusan"] == "pasar"
    assert back["pernyataan"] == "Mengembangkan aplikasi web yang aman sesuai best practices"
    assert F.formulate_report({"comp-f1@C6": dropped}, [_competency()])["skkni_links_held_by_a_not_work_mark"] == 1


def test_the_governed_reading_keeps_its_rules_at_the_edges_of_a_list():
    """Finding 11: a coordinated finite verb leaked through an earlier governing word, an
    Oxford comma cut a participle off, a modified standard ended a list, a flattened bullet
    list let the next item's standard govern, and 'in depth' governed."""
    rx = dict(Q._NAMED)
    for expected, name, phrase, after in (
            (False, "coding standards", "Develop web applications", " in Python and follow coding standards"),
            (False, "coding standards", "Write unit tests", " for the payment module and follow coding standards"),
            (False, "SOP / sesuai standar", "Membangun aplikasi kasir", " dengan Laravel dan mengikuti SOP perusahaan"),
            (False, "best practices", "Write unit tests", " to ensure quality and follow best practices"),
            (True, "best practices", "Write code", " following coding standards, industry best practices and design patterns"),
            (True, "design patterns", "Write code", " following coding standards, industry best practices and design patterns"),
            (True, "best practices", "Write code", " following security guidelines and engineering best practices"),
            (True, "best practices", "Write code", ", and following best practices"),
            (True, "best practices", "Menulis kode", ", serta sesuai best practices"),
            (True, "best practices", "Menulis kode", " sesuai standar industri dan best practices"),
            (False, "REST principles", "Develop web applications", " and REST APIs"),
            (False, "REST principles", "Test APIs", " for the portal Experience with web services (REST)"),
            (False, "REST principles", "Build pages", " using React Experience with REST APIs"),
            # a capitalised standard is the item itself, not the start of the next one
            (True, "test-driven development (TDD)", "Write unit tests", " following Test-Driven Development"),
            (True, "design patterns", "Write code", " using Design Patterns"),
            (True, "clean code", "Write code", " following Clean Code principles")):
        assert Q.governs(rx[name], phrase, after) is expected, (name, after)
    # "in depth" governs nothing; "in" before a pipeline does
    assert not Q.GOVERNING.match("in depth") and not Q.GOVERNING.match("in-depth")
    assert Q.GOVERNING.match("in CI/CD pipelines")


def test_a_quality_word_that_describes_people_is_not_read():
    """Finding 15: 51 of 154 'high-performing' hits in run v9 described a team, and pooling
    added them to performance efficiency."""
    rows = [_row(f"p{i}", "Build high-performing APIs for the shop.", "Build high-performing APIs") for i in range(3)]
    rows += [_row(f"q{i}", "Build APIs as part of a high-performing team.", "Build APIs") for i in range(3)]
    rows += [_row(f"r{i}", "Membangun API bersama tim yang andal.", "Membangun API") for i in range(3)]
    c = _competency(statement="Build APIs", obj="APIs")
    got = {q["text"]: q["n_postings"] for q in Q.profile(c, rows)["qualities"]}
    assert got == {"high-performing": 3}
    old = Q.QualifierConfig(quality_not_of_people=False, quality_of_own_object=False)
    v1 = {q["text"]: q["n_postings"] for q in Q.profile(c, rows, old)["qualities"]}
    assert v1 == {"high-performing": 6, "andal": 3}
    assert F.qualifier_profile(c, rows, F.FormulateConfig(
        quality_not_of_people=False, own_object_qualities=False))["qualities"] == \
        Q.profile(c, rows, old)["qualities"]


def test_the_uniqueness_rule_and_the_light_verb_apply_as_the_rules_say():
    """Finding 12: an exploratory competency got the paid retry and the taken statements,
    although the uniqueness rule covers review candidates only. Finding 13: a line opening
    with the light verb the postings themselves use on the level ("Perform ... tasks") was
    refused for not using their verb."""
    comps = [_cand("a", "Develop applications", "applications"),
             _cand("x", "Develop applications", "applications", status="eksploratif")]
    by_id = {c["competency_id"]: c for c in comps}
    st = {"a": {"accepted": True, "pernyataan": "Mengembangkan aplikasi", "flags": []}}
    cfg = F.FormulateConfig()
    assert F.level_statements(by_id["x"], st, by_id, cfg) == {}
    assert F.taken_statements(by_id["x"], st, by_id, cfg) == []
    assert set(F.level_statements(_cand("y", "Build apps", "apps"), st, {**by_id}, cfg)) == {"mengembangkan aplikasi"}
    c = _competency(level="apply", code="C3", statement="Perform system installation", n=20,
                    obj="operating systems")
    c["evidence"]["verbs"] = [{"verb": "install", "n_postings": 9}, {"verb": "apply", "n_postings": 5},
                              {"verb": "perform", "n_postings": 4}]
    cands = F.SkkniIndex(UNITS, embed=_embed).nearest("x", 2)
    # the light-verb reading takes 'operate' from "operating system": not the postings' verb
    ans = _answer(pernyataan="Melakukan tugas instalasi sistem operasi",
                  statement_en="Perform operating system installation tasks",
                  kualifikasi_dipakai=[], alasan_tanpa_kualifikasi="x")
    assert F.check(ans, Q.profile(c, _rows()), [], cands)[1] == []
    c["evidence"]["verbs"] = c["evidence"]["verbs"][:2]          # the postings do not use 'perform'
    assert any("does not use a verb" in p for p in F.check(ans, Q.profile(c, _rows()), [], cands)[1])


def test_a_quality_counts_only_when_it_is_said_of_the_phrase_itself():
    """The check of version 6 (EXP-043): "scalable" reached 15 of 36 statements, mostly
    from a neighbouring item of the sentence ("analyse business processes and design
    scalable solutions" says nothing of the business processes)."""
    from competency import qualifiers as Q

    def qualities(sentence, phrase, cfg=None):
        s = sentence.index(phrase)
        c = {"competency_id": "x", "n_postings": 3, "statement": {"text": phrase}, "cognitive": {},
             "evidence": {"members": [{"text": phrase, "n_postings": 3}], "knowledge_objects": [],
                          "technologies": []}}
        rows = [{"text": phrase, "posting_id": f"p{i}", "sentence_text": sentence, "start": s,
                 "end": s + len(phrase)} for i in range(3)]
        return [q["text"] for q in Q.profile(c, rows, cfg)["qualities"]]
    later = "Analyse business processes and design scalable solutions."
    assert qualities(later, "Analyse business processes") == []
    assert qualities("Review code, ensure maintainable modules, and mentor juniors.",
                     "Review code") == []
    assert qualities("Menganalisis proses bisnis dan merancang solusi yang skalabel.",
                     "Menganalisis proses bisnis") == []
    # inside the phrase, or in the rest of its own item, it counts
    assert qualities("Build scalable APIs for partners.", "Build scalable APIs") == ["scalable"]
    assert qualities("Develop APIs that are secure and reliable, and write documentation.",
                     "Develop APIs") == ["reliable", "secure"]
    assert qualities("Mengembangkan API yang aman.", "Mengembangkan API") == ["aman"]
    # the switch off is version 2
    v2 = Q.QualifierConfig(attached_qualities_only=False)
    assert qualities(later, "Analyse business processes", v2) == ["scalable"]


def test_the_statements_the_researcher_called_too_general_on_draft_10_are_general_duties():
    """The researcher, 2026-11-23, reading draft 10: "menerapkan AI", "merancang tests",
    "menerapkan solusi AI/ML", "mendukung implementasi", "melakukan SIT", "mendukung
    pelaporan", "menulis tests", "mendukung analytics" are still too general, and the
    cognitive level of "mendukung" is unclear (EXP-047)."""
    def c(statement, obj, verb):
        return {"statement": {"text": statement, "object": obj, "verb": verb}}
    offered = [{"id": "Q1"}]
    # a verb that only says one takes part names no work and no level: general whatever
    # the object and whatever the postings offer
    for statement, obj, verb in (("Support implementation", "implementation", "support"),
                                 ("Support testing", "testing", "support"),
                                 ("Support production systems", "production systems", "support"),
                                 ("Mendukung pelaporan", "pelaporan", "mendukung")):
        m = F.too_general(c(statement, obj, verb), chosen=offered)
        assert m and "ikut serta" in m and "tingkat kognitif" in m, statement
        assert F.too_general(c(statement, obj, verb), chosen=offered, participation=False) is None
    assert "support" in F.PARTICIPATION_VERBS and "mendukung" in F.PARTICIPATION_VERBS
    assert "maintain" not in F.PARTICIPATION_VERBS
    # a verb that only says something is used, on a one-word object
    assert "satu kata" in F.too_general(c("Apply AI", "AI", "apply"), chosen=offered)
    assert F.too_general(c("Apply AI", "AI", "apply"), application=False) is None
    assert F.too_general(c("Apply security best practices", "security best practices",
                           "apply")) is None
    # a kind of work product named alone; its kind, a verb naming the work, or a
    # qualifier of the postings makes it specific
    for statement, obj, verb in (("Design tests", "tests", "design"),
                                 ("Write tests", "tests", "write"),
                                 ("Write scripts", "scripts", "write"),
                                 ("Review reports", "reports", "review")):
        assert "jenis hasil kerja" in F.too_general(c(statement, obj, verb)), statement
        assert F.too_general(c(statement, obj, verb), bare_kind=False) is None, statement
    # "Menulis unit tests" is a competency: the researcher, 2026-11-27 ("changed my mind,
    # it's not too general"); a kind with its sub-kind is specific
    assert F.too_general(c("Write unit tests", "unit tests", "write")) is None
    assert F.too_general(c("Develop automation scripts", "automation scripts", "develop")) is None
    assert F.too_general(c("Test scripts", "scripts", "test")) is None
    assert F.too_general(c("Write tests", "tests", "write"), chosen=offered) is None
    # on the written statement: the opener, the placeholder and the bare kind
    rule = c("Maintain reports", "reports", "maintain")

    def mark(s, used=()):
        return F.too_general(rule, used=list(used), statement=s)
    for s in ("Mendukung pelaporan", "Mendukung implementasi", "Mendukung analytics"):
        assert mark(s) and "ikut serta" in mark(s), s
    for s in ("Merancang tests", "Menulis tests", "Menulis skrip"):
        assert mark(s) and "jenis hasil kerja" in mark(s), s
    for s in ("Menulis unit tests", "Mengembangkan skrip otomatisasi",
              "Menerapkan praktik keamanan terbaik sesuai standar"):
        assert mark(s) is None, s
    # "menerapkan" stays the C3 verb of a written statement
    assert mark("Menerapkan pengujian") is None
    # the switches are fields of the formulation's configuration
    cfg = F.FormulateConfig()
    assert all((cfg.participation_verb_names_no_work, cfg.application_verb_needs_an_object,
                cfg.placeholder_noun_is_always_general, cfg.bare_kind_of_product_is_general))



def test_the_written_statement_keeps_the_work_its_rule_statement_names():
    """The blind check of EXP-049 (2026-12-02) and the adversarial check of the same day: in run
    v16 the writer first wrote "Melakukan pengelolaan insiden" for the rule statement "Perform
    incident management" (support 6, implement 3 postings on the level); the checker refused
    it because neither 'perform' nor 'manage' is a posting verb, and the writer went back to
    "Mendukung ...". Where the participation verb gave way, the writer is given the rule
    statement's own verbs first and may not open with a verb that only says one takes part."""
    text = "Support incident management"
    rows = [{"text": text, "posting_id": f"p{i}", "sentence_text": text + " for our platforms.",
             "start": 0, "end": len(text)} for i in range(9)]
    c = _competency(level="apply", code="C3", statement="Perform incident management",
                    obj="incident management")
    c["statement"]["gave_way_from"] = "support"
    c["evidence"] = {**c["evidence"], "verbs": [{"verb": "support", "n_postings": 6},
                                                {"verb": "implement", "n_postings": 3}]}
    prof = Q.profile(c, rows)
    assert prof["gave_way_from"] == "support"
    assert F.main_verbs(prof) == ["support", "implement"]           # the fingerprint's verbs
    assert F.writer_verbs(prof) == ["manage", "implement"]      # not the light verb itself
    off = F.FormulateConfig(writer_keeps_the_rule_s_work=False)
    assert F.writer_verbs(prof, off) == ["support", "implement"]
    cands = F.SkkniIndex(UNITS, embed=_embed).nearest("insiden", 2)

    def problems(pid, pen, cfg=None):
        return F.check(_answer(pernyataan=pid, statement_en=pen, kualifikasi_dipakai=[]),
                       prof, [], cands, cfg)[1]
    assert problems("Melakukan pengelolaan insiden", "Perform incident management") == []
    assert not any("does not use a verb" in p or "takes part" in p
                   for p in problems("Mengelola insiden", "Manage incidents"))
    for pid, pen in (("Mendukung pengelolaan insiden", "Support incident management"),
                     ("Melakukan dukungan pengelolaan insiden", "Perform incident management support")):
        got = problems(pid, pen)
        assert any("only says one takes part" in p for p in got), (pid, got)
    kind = F.problem_kind("the rule statement names the work: ... only says one takes part")
    assert kind == "kata kerja ikut serta" and kind in F._RULE_OF_KIND
    assert not any("takes part" in p for p in problems("Mendukung pengelolaan insiden",
                                                        "Support incident management", off))
    payload = json.loads(F.build_messages(prof, [], cands)[-1]["content"])
    assert [v["verb"] for v in payload["kata_kerja_utama"]] == ["perform", "manage", "implement"]
    # the checker is not held to "perform": another activity behind the light verb is another
    # work ("Melakukan koordinasi ...", accepted by the first revision)
    for pid, pen in (("Melakukan koordinasi pengelolaan insiden", "Perform incident management coordination"),
                     ("Melakukan pemeliharaan pengelolaan insiden", "Perform incident management maintenance")):
        assert any("does not use a verb" in p for p in problems(pid, pen)), pid
    # where no participation verb gave way the writer is not held ("Maintain compliance": 3 of
    # 11 postings maintain, 7 support): "Mendukung ..." is then listed with the general duties
    c2 = _competency(level="apply", code="C3", statement="Maintain compliance", obj="compliance")
    c2["evidence"] = {**c2["evidence"], "verbs": [{"verb": "support", "n_postings": 7},
                                                  {"verb": "maintain", "n_postings": 3}]}
    prof2 = Q.profile(c2, rows)
    assert not F.keeps_the_rule_s_work(prof2) and F.writer_verbs(prof2) == F.main_verbs(prof2)
    # the fingerprint does not depend on the switch or the field: carry-over decides by the
    # recheck (a stored statement that passes is kept, "Mendukung ..." is written again)
    assert F.input_fingerprint(prof, []) == F.input_fingerprint({**prof, "gave_way_from": ""}, [])
    # the too-general mark reads "support" said as a noun behind a light verb, not a service
    rule = {"statement": {"text": "Perform incident management", "object": "incident management",
                          "verb": "perform"}}
    assert "ikut serta" in (F.too_general(rule, used=[],
                                          statement="Melakukan dukungan pengelolaan insiden") or "")
    for service in ("Memberikan dukungan teknis kepada pengguna", "Melakukan dukungan produksi",
                    "Melaksanakan dukungan pengguna"):          # support as the service itself
        assert "ikut serta" not in (F.too_general(rule, used=[], statement=service) or ""), service


def test_the_researcher_s_calibration_of_the_review_of_2026_11_28():
    """EXP-048/049: of the kept items two reviewers called too general, she called
    "Membangun capabilities" too general, "Merancang eksperimen" and "Mengimplementasikan
    arsitektur" maybe; integration testing, code quality and best practices not."""
    def c(statement, obj, verb):
        return {"statement": {"text": statement, "object": obj, "verb": verb}}
    assert F.too_general(c("Build capabilities", "capabilities", "build"), chosen=[{"id": "Q1"}])
    assert F.too_general(c("Build data capabilities", "data capabilities", "build"))   # placeholder
    assert "jenis hasil kerja" in F.too_general(c("Design experiments", "experiments", "design"))
    assert F.too_general(c("Design A/B experiments", "a/b experiments", "design")) is None
    assert F.too_general(c("Implement architectures", "architectures", "implement"))
    assert F.too_general(c("Implement microservices architectures",
                           "microservices architectures", "implement")) is None
    assert F.too_general(c("Design architecture", "architecture", "design"),
                         chosen=[{"id": "Q1"}]) is None          # the postings say how well
    for statement, obj, verb in (("Test integrations", "integrations", "test"),
                                 ("Improve code quality", "code quality", "improve"),
                                 ("Apply software engineering best practices",
                                  "software engineering best practices", "apply")):
        assert F.too_general(c(statement, obj, verb)) is None, statement
    # written statements too
    rule = c("Implement architectures", "architectures", "implement")
    assert F.too_general(rule, used=[], statement="Mengimplementasikan arsitektur")
    assert F.too_general(rule, used=[], statement="Mengimplementasikan arsitektur microservices") is None
    assert F.too_general(rule, used=[], statement="Membangun kapabilitas data")
    assert F.too_general(rule, used=[], statement="Melaksanakan pengujian integrasi program") is None


def test_the_checker_knows_the_indonesian_form_of_an_offered_quality_and_terms_of_art():
    """EXP-047: 9 of the 37 competencies of run v13 left without a statement had been
    written correctly ("... sistem terdistribusi berskala besar", "... yang responsif dan
    intuitif") and refused, because the checker knew no Indonesian form of 'large-scale'
    or 'intuitive'; "Memelihara Infrastructure as Code" was refused for the word 'code'."""
    large = {"id": "Q1", "kind": "quality", "text": "large-scale",
             "iso25010": "performance efficiency"}
    usable = {"id": "Q2", "kind": "quality", "text": "intuitive", "iso25010": "usability"}
    assert F._says(large, "Membangun sistem terdistribusi berskala besar")
    assert F._says(large, "Mengoperasikan sistem terdistribusi skala besar")
    assert F._says(usable, "Membangun antarmuka pengguna yang responsif dan intuitif")
    assert not F._says(large, "Membangun sistem terdistribusi")
    assert not F._says(usable, "Membangun antarmuka pengguna yang responsif")
    # every characteristic a statement can be offered has an Indonesian form
    chars = {c for c in Q.QUALITY_TERMS.values() if c != "general"}
    assert chars <= set(F._QUALITY_ID.values())
    # a quality nobody offered is still refused, in its Indonesian form too
    prof = Q.profile(_competency(), _rows())
    cands = F.SkkniIndex(UNITS, embed=_embed).nearest("web aplikasi", 3)
    a, problems = F.check(_answer(pernyataan="Mengembangkan aplikasi web yang intuitif",
                                  kualifikasi_dipakai=[]), prof, [], cands)
    assert any("adds the quality 'intuitif'" in p for p in problems)
    # "<something> as code" is a term of art; a lone English 'code' is still refused
    assert not F._ENGLISH_KEPT_RX.sub(" ", " memelihara infrastructure as code ").count("code")
    a, problems = F.check(_answer(pernyataan="Mengembangkan aplikasi web sebagai infrastructure as code",
                                  kualifikasi_dipakai=[]), prof, [], cands)
    assert not any("mixes English words" in p for p in problems)
    a, problems = F.check(_answer(pernyataan="Mengembangkan code aplikasi web",
                                  kualifikasi_dipakai=[]), prof, [], cands)
    assert any("mixes English words" in p and "code" in p for p in problems)


def test_a_quality_enters_a_statement_from_one_posting_in_ten():
    """The researcher left the share to the developer (2026-11-23): 10%. Two reviewers had
    questioned qualities written from 6% to 8% of the postings (EXP-043, EXP-044)."""
    prof = {"standards": [{"id": "S1", "text": "best practices", "n_postings": 6, "share": 0.06}],
            "qualities": [
                {"id": "Q1", "text": "scalable", "n_postings": 12, "share": 0.12,
                 "iso25010": "performance efficiency"},
                {"id": "Q2", "text": "cross-platform", "n_postings": 8, "share": 0.08,
                 "iso25010": "portability"}],
            "outcomes": []}
    got = F.choose_qualifiers(prof)
    assert [(q["id"], q["kind"]) for q in got] == [("S1", "standard"), ("Q1", "quality")]
    assert F.FormulateConfig().quality_min_share == 0.10
    # the bar of a standard is unchanged (5%); the switch gives the general bar back
    old = F.choose_qualifiers(prof, F.FormulateConfig(quality_min_share=0.0))
    assert [q["id"] for q in old] == ["S1", "Q1", "Q2"]
    assert F._V5_OFFER["quality_min_share"] == 0.0


def test_a_standard_the_statement_itself_names_is_not_a_standard_of_it():
    """EXP-043, third check: "Membangun pipeline CI/CD sesuai CI/CD" and "Mengintegrasikan
    RESTful APIs sesuai prinsip REST": the object's own name matched the pattern of a
    named standard in every posting."""
    assert Q.restates("CI/CD", "Build CI/CD pipelines")
    assert Q.restates("REST principles", "Integrate RESTful APIs")
    assert Q.restates("code review", "Review code") and Q.restates("unit tests", "Write unit tests")
    assert not Q.restates("CI/CD", "Deploy applications")
    assert not Q.restates("REST principles", "Develop web services")
    rows = [_row(f"p{i}", "Build CI/CD pipelines following best practices.",
                 "Build CI/CD pipelines") for i in range(4)]
    c = _competency(statement="Build CI/CD pipelines", obj="CI/CD pipelines", n=4)
    assert [s["text"] for s in Q.profile(c, rows)["standards"]] == ["best practices"]
    other = _competency(statement="Deploy applications", obj="applications", n=4)
    rows = [_row(f"p{i}", "Deploy applications in CI/CD pipelines.", "Deploy applications")
            for i in range(4)]
    assert [s["text"] for s in Q.profile(other, rows)["standards"]] == ["CI/CD"]


def test_a_quality_counts_only_when_it_is_said_of_the_competency_s_own_object():
    """EXP-043: the second check of version 6 on run v10 wrote "scalable" and
    "well-structured" into statements about analysing business processes and requirements:
    the words stood inside the phrase, but described the designs the requirements are
    translated into. A quality now counts only in the noun phrase of the statement's
    object, in either language."""
    def profile(statement, obj, sentence, phrase=None, cfg=None, lang="en"):
        phrase = phrase or sentence.rstrip(".")
        c = _competency(statement=statement, obj=obj, n=10)
        c["statement"]["language"] = lang
        return Q.profile(c, [_row(f"p{i}", sentence, phrase) for i in range(3)], cfg)

    def words(*a, **k):
        return [q["text"] for q in profile(*a, **k)["qualities"]]
    req = ("Analyse business requirements", "business requirements")
    s1 = "Analyze business requirements and convert them into scalable system designs."
    assert words(*req, s1) == []
    assert profile(*req, s1)["qualities_of_another_object"] == {"scalable": 3}
    assert words(*req, "Analyze business requirements and convert them into well-structured, "
                       "efficient, scalable programs.") == []
    # an outcome of the work is not a quality of its object
    assert words("Write unit tests", "unit tests",
                 "Write unit tests to raise code quality and reliability.") == []
    assert words("Write unit tests", "unit tests", "Write unit tests to keep a reliable "
                 "server codebase.") == []
    # the noun phrase the quality opens, through a chain of qualities and a second noun
    pipe = ("Build data pipelines", "data pipelines")
    assert words(*pipe, "Create scalable, reliable data pipelines.") == [
        "reliable", "scalable"]
    assert words(*pipe, "Maintain efficient and reliable batch jobs and data pipelines "
                        "for the office.") == ["efficient", "reliable"]
    assert words(*pipe, "Build data pipelines for scalable platforms.") == []
    # behind the object: "that are", "yang"; a compound; "of the"
    assert words("Develop APIs", "APIs", "Develop APIs that are secure and reliable.") == [
        "reliable", "secure"]
    assert words("Write code", "code", "Write code and ensure code reliability.") == ["reliability"]
    assert words("Maintain systems", "systems",
                 "Maintain systems and improve the reliability of the systems.") == ["reliability"]
    assert words("Build data pipelines", "data pipelines",
                 "Build data pipelines and reliable APIs.") == []
    # either language, head by head: Indonesian evidence under an English statement and back
    assert words("Develop web applications", "web applications",
                 "Mengembangkan aplikasi web yang aman dan skalabel.") == ["aman", "skalabel"]
    assert words("Mengembangkan aplikasi", "aplikasi", "Develop secure web applications.",
                 lang="id") == ["secure"]
    assert words("Develop models", "models",
                 "Membangun API (REST/gRPC) yang aman dan scalable.") == []
    assert Q.object_head({"statement": {"object": "infrastructure as code", "language": "en"}}) \
        == "infrastructure"
    assert Q.object_head({"statement": {"object": "basis data", "language": "id"}}) == "database"
    # the switch off is qualifiers-v3; the formulation hands its own switch down
    v3 = Q.QualifierConfig(quality_of_own_object=False)
    assert words(*req, s1, cfg=v3) == ["scalable"]
    assert F.qualifier_config(F.FormulateConfig(own_object_qualities=False)) == v3
    assert F.qualifier_config().quality_of_own_object
    c = _competency(statement=req[0], obj=req[1], n=10)
    eff = F.offer_effects([Q.profile(c, [_row(f"p{i}", s1, s1[:-1]) for i in range(3)])])
    assert eff["competencies_with_a_quality_said_of_another_object"] == 1
    assert eff["quality_posting_pairs_left_out_as_of_another_object"] == 3


def test_every_reading_of_too_general_follows_the_same_switches():
    """Before the statement is written, after it, and when it is carried over: until
    2026-12-17 the last two passed one switch of the six."""
    import inspect
    switches = F.general_switches(F.FormulateConfig())
    known = {k for k, p in inspect.signature(F.too_general).parameters.items()
             if isinstance(p.default, bool)}
    assert set(switches) == known and all(switches.values())
    off = F.general_switches(F.FormulateConfig(placeholder_noun_is_always_general=False))
    assert off["placeholder"] is False and off["domain"] is True
    src = Path(F.__file__).read_text(encoding="utf-8")
    assert src.count("bare=cfg.") == 0 and src.count("**general_switches(cfg)") == 3


def _run_standalone() -> int:
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS {name}")
        except Exception as exc:                                            # noqa: BLE001
            failed.append(name)
            print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed"
          + (f", {len(failed)} FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
