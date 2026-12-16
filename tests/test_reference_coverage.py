"""Tests for coverage-v2 and competency.reference_coverage (Spektrum Keahlian + CP).

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_reference_coverage.py

Everything runs on an INVENTED reference (tests/fixtures/reference_invented/), invented
competencies and a toy embedding. No model is loaded, nothing under DATA/ is written, no
network. One test READS the released profiles on this computer, where there are any, to
make sure none rests on a reference nobody has checked.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from competency import (STATUS_AWAITING, STATUS_CANDIDATE, STATUS_EXPLORATORY,   # noqa: E402
                        WORKING_STATUSES)
from competency import coverage as CV                                       # noqa: E402
from competency import delta as DL                                          # noqa: E402
from competency import profile as PF                                        # noqa: E402
from competency import reference as RF                                      # noqa: E402
from competency import reference_coverage as RC                             # noqa: E402

FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "reference_invented"
SCOPE = ("90.1.1", "90.1.2")
CFG = RC.ReferenceCoverageConfig(konsentrasi_scope=SCOPE)


class _TopicEmbedder:
    """Toy embedding: one axis per topic word, and one for a text that names no topic (so
    two texts without a topic are alike and a text with a topic is unlike them)."""
    AXES = ["api", "database", "testing", "teamwork", "network"]

    def __init__(self):
        self.seen: list[str] = []

    def encode(self, texts, **kw):
        import numpy as np
        out = []
        for t in texts:
            self.seen.append(t)
            v = [1.0 if a in t.lower() else 0.0 for a in self.AXES]
            v = np.array(v + [0.0 if any(v) else 1.0])
            out.append(v / np.linalg.norm(v))
        return np.array(out)


def _comp(cid, text, members, status=STATUS_AWAITING, n=10):
    return {"competency_id": cid, "stream": "technical", "n_postings": n,
            "share_of_postings": n / 100, "n_posting_groups": n,
            "statement": {"text": text, "language": "en", "krathwohl": "apply"},
            "contract": {"status": status, "blockers": []},
            "kkni": {"level": 4, "confident": True}, "okupasi": [],
            "evidence": {"members": [{"text": m, "tag": "SH", "n_postings": n, "n_evidence": n}
                                     for m in members],
                         "evidence_ids": [f"{cid}-e{i}" for i in range(n)],
                         "technologies": [], "knowledge_context": [], "samples": []}}


def _comps():
    return [_comp("c1", "Develop API", ["develop api"], n=12),
            _comp("c2", "Maintain api database testing", ["api database testing"], n=8),
            _comp("c3", "Demonstrate teamwork", ["teamwork"], n=6),
            _comp("c4", "Demonstrate teamwork", ["teamwork"], status=STATUS_EXPLORATORY, n=3),
            _comp("c5", "Configure network", ["network"], status=STATUS_EXPLORATORY, n=4)]


def _reference(verified: bool = True) -> RF.Reference:
    if verified:
        return RF.load(FIXTURE)
    return RF.load(_unverified_folder(), allow_unverified=True)


def _unverified_folder() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="refcov_"))
    for name in (RF.INDEX_FILE, RF.UNITS_FILE):
        doc = json.loads((FIXTURE / name).read_text(encoding="utf-8"))
        doc["checked"] = {"by": None, "on": None}
        for key in ("bidang", "programmes", "konsentrasi", "subjects", "units"):
            for r in doc.get(key) or []:
                r["verified"] = False
        (tmp / name).write_text(json.dumps(doc), encoding="utf-8")
    return tmp


def _coverage_v1(competencies, units, reference_name, embedder, official=True,
                 covered_at=0.65, partial_at=0.45, top=3):
    """The audit as coverage-v1 computed it (the code of 2026-11-22), kept here so that a
    change of the method cannot pass for 'no change'."""
    kw = dict(normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    ref = embedder.encode([u["text"] for u in units], **kw)
    vec = embedder.encode([c["statement"]["text"] + ". " + "; ".join(
        m["text"] for m in c["evidence"]["members"][:5]) for c in competencies], **kw)
    sims = vec @ ref.T
    out = {}
    for c, row in zip(competencies, sims):
        order = sorted(range(len(units)), key=lambda i: (-float(row[i]), i))[:top]
        best = float(row[order[0]])
        if best >= covered_at:
            status = CV.COVERED
        elif best >= partial_at:
            status = CV.PARTIAL
        elif official and c.get("contract", {}).get("status") in WORKING_STATUSES:
            status = CV.UPDATE_INPUT
        else:
            status = CV.MISSING
        out[c["competency_id"]] = {
            "proposed": status, "best_similarity": round(best, 4),
            "matches": [{"ref_id": units[i]["ref_id"], "title": units[i]["title"],
                         "group": units[i].get("group", ""),
                         "similarity": round(float(row[i]), 4)} for i in order],
            "validated_by_expert": False}
    return out


def test_with_the_switches_off_the_audit_gives_the_figures_of_coverage_v1():
    units = [{"ref_id": "U1", "title": "Develop API", "text": "Develop API", "group": "x"},
             {"ref_id": "U2", "title": "Database and network administration",
              "text": "database network", "group": "x"},
             {"ref_id": "U3", "title": "Unit testing", "text": "testing", "group": "y"}]
    cfg = CV.CoverageConfig()
    assert (cfg.text_source, cfg.match_on, cfg.version) == ("rule", "element", "coverage-v2")
    for official in (True, False):
        comps = _comps()
        s = CV.audit(comps, units, "SKKNI", embedder=_TopicEmbedder(), official=official,
                     # an Indonesian statement is offered and must NOT be read: the switch is off
                     formulated={"c1": "Mengembangkan teamwork"})
        want = _coverage_v1(_comps(), units, "SKKNI", _TopicEmbedder(), official)
        assert {c["competency_id"]: c["coverage"]["SKKNI"] for c in comps} == want
        assert sum(s["counts"].values()) == len(comps) and s["validated_by_expert"] is False
        assert s["text_source"] == "rule" and s["match_on"] == "element"
    for bad in ({"text_source": "anything"}, {"match_on": "word"}):
        try:
            CV.CoverageConfig(**bad)
        except ValueError:
            continue
        raise AssertionError(f"an unknown switch value was accepted: {bad}")


def test_four_statuses_are_proposed_against_the_cp_and_never_validated():
    comps = _comps()
    before = copy.deepcopy(comps)
    out = RC.compute(comps, _reference(), CFG, embedder=_TopicEmbedder())
    assert comps == before, "the run's competencies were changed"
    got = {k: v["proposed"] for k, v in out["competencies"].items()}
    # c1 says what a part of an element says; c2 shares one of its three topics with a part
    # (cosine 0.58); c3 and c4 name what no element names. Neither is "kandidat tinjauan",
    # so neither is proposed as input for revising the national CP: both "belum tercakup"
    assert got == {"c1": CV.COVERED, "c2": CV.PARTIAL, "c3": CV.MISSING,
                   "c4": CV.MISSING, "c5": CV.COVERED}
    assert out["validated_by_expert"] is False and out["label"] == "usulan, belum divalidasi ahli"
    assert all(v["validated_by_expert"] is False for v in out["competencies"].values())
    top = out["competencies"]["c1"]["matches"][0]
    assert (top["ref_id"], top["matched_on"], top["pages"], top["fase"]) == (
        "CP-F-RA-1", RF.OUTCOME, [3], "F")
    assert top["matched_text"] == "Menerapkan api rekaan dalam proyek sederhana."
    assert top["states_capability"] is True
    assert out["competencies"]["c1"]["capability_match"]["ref_id"] == "CP-F-RA-1"
    # the placement: the konsentrasi of the element whose capability part is nearest, the
    # programme for a Fase E element, and "tidak ditempatkan" when nothing is near enough
    place = {k: v["placement"] for k, v in out["competencies"].items()}
    assert place["c1"] == {"code": "90.1.1", "name": "Konsentrasi Rekaan A",
                           "level": "konsentrasi keahlian (Fase F)", "ref_id": "CP-F-RA-1",
                           "element": "Database", "similarity": 1.0, "matched_on": RF.OUTCOME}
    assert {k: place["c5"][k] for k in ("code", "name", "level", "ref_id")} == {
        "code": "90.1", "name": "Program Rekaan", "level": "program keahlian (Fase E)",
        "ref_id": "CP-E-DR-1"}
    assert place["c3"] == {"code": None, "name": "tidak ditempatkan", "level": None}
    s = out["summary"]
    assert s["all"]["counts"] == {CV.COVERED: 2, CV.PARTIAL: 1, CV.MISSING: 2, CV.UPDATE_INPUT: 0}
    assert s["working_list"]["n"] == 3 and s["working_list"]["counts"] == {
        CV.COVERED: 1, CV.PARTIAL: 1, CV.MISSING: 1, CV.UPDATE_INPUT: 0}
    assert s["working_list"]["tercakup_jelas_matched_on"] == {RF.OUTCOME: 1}
    assert out["reference"]["verified"] is True and out["reference"]["label"] == ""
    assert "rujukan belum diperiksa" not in out["notice"]
    assert out["scope"]["n_units"] == 4 and out["config"]["konsentrasi_scope"] == list(SCOPE)
    assert out["coverage_version"] == "coverage-v2" and out["version"] == RC.VERSION
    assert out["capability_rule"] == "capability-part-v2" and out["verb_table_version"]
    unv = RC.compute(_comps(), _reference(False), CFG, embedder=_TopicEmbedder())
    assert unv["reference"]["label"] == "rujukan belum diperiksa peneliti"
    assert "rujukan belum diperiksa peneliti" in unv["notice"]
    assert {k: v["proposed"] for k, v in unv["competencies"].items()} == got


def test_the_indonesian_statement_is_compared_where_it_exists_and_the_row_says_which():
    emb = _TopicEmbedder()
    # c3's accepted Indonesian statement names a topic an element names; its rule statement
    # does not. With the switch on it is the Indonesian statement that is compared
    out = RC.compute(_comps(), _reference(), CFG, embedder=emb,
                     formulated={"c3": "Menerapkan testing"})
    assert "Menerapkan testing" in emb.seen
    assert "Demonstrate teamwork. teamwork" in emb.seen          # c4: the v1 text
    c = out["competencies"]
    assert c["c3"]["text_compared"] == CV.USED_FORMULATED == "rumusan Indonesia"
    assert c["c4"]["text_compared"] == CV.USED_RULE
    assert c["c3"]["proposed"] == CV.COVERED and c["c3"]["matches"][0]["ref_id"] == "CP-F-RA-2"
    assert out["summary"]["all"]["text_compared"] == {CV.USED_RULE: 4, CV.USED_FORMULATED: 1}
    emb2 = _TopicEmbedder()
    rule = RC.compute(_comps(), _reference(), replace(CFG, text_source=CV.TEXT_RULE),
                      embedder=emb2, formulated={"c3": "Menerapkan testing"})
    assert "Menerapkan testing" not in emb2.seen
    assert rule["competencies"]["c3"]["proposed"] == CV.MISSING
    assert "text_compared" not in rule["competencies"]["c3"]


def test_the_best_part_of_an_element_beats_its_whole_text_and_the_title_is_a_switch():
    ref = _reference()
    by_part = RC.compute(_comps(), ref, CFG, embedder=_TopicEmbedder())
    whole = RC.compute(_comps(), ref, replace(CFG, match_on=CV.MATCH_ELEMENT),
                       embedder=_TopicEmbedder())
    a = by_part["competencies"]["c1"]["matches"][0]
    b = whole["competencies"]["c1"]["matches"][0]
    # the element names two topics; the competency one of them
    assert a["ref_id"] == b["ref_id"] == "CP-F-RA-1"
    assert a["similarity"] == 1.0 and 0.70 < b["similarity"] < 0.72
    assert "matched_text" in a and "matched_text" not in b
    # the element's title is a part only when switched on (an ablation since
    # reference-coverage-v2); off by default
    db = [_comp("d", "Design database", ["database"])]
    off = RC.compute(db, ref, CFG, embedder=_TopicEmbedder())["competencies"]["d"]["matches"][0]
    on = RC.compute(db, ref, replace(CFG, use_element_title=True),
                    embedder=_TopicEmbedder())["competencies"]["d"]["matches"][0]
    assert on["matched_on"] == RF.TITLE and off["matched_on"] == RF.OUTCOME
    assert on["states_capability"] is False and off["states_capability"] is True
    assert not CFG.use_element_title and RC.ReferenceCoverageConfig().use_element_title is False
    # the description of the element takes part only when asked for
    net = [_comp("n", "x", ["nothing"])]
    emb = _TopicEmbedder()
    RC.compute(net, ref, CFG, embedder=emb)
    assert "Meliputi network rekaan." not in emb.seen
    emb = _TopicEmbedder()
    RC.compute(net, ref, replace(CFG, use_element_description=True), embedder=emb)
    assert "Meliputi network rekaan." in emb.seen


def test_the_scope_switch_limits_the_units():
    ref = _reference()
    only_a = RC.compute(_comps(), ref, replace(CFG, konsentrasi_scope=("90.1.1",)),
                        embedder=_TopicEmbedder())
    assert only_a["scope"]["n_units"] == 3
    assert [e["ref_id"] for e in only_a["elements"]] == ["CP-E-DR-1", "CP-F-RA-1", "CP-F-RA-2"]
    no_basics = RC.compute(_comps(), ref, replace(CFG, konsentrasi_scope=("90.1.1",),
                                                  include_programme_basics=False),
                           embedder=_TopicEmbedder())
    assert [e["ref_id"] for e in no_basics["elements"]] == ["CP-F-RA-1", "CP-F-RA-2"]
    # the Fase E element was what covered c5
    assert no_basics["competencies"]["c5"]["proposed"] == CV.MISSING
    try:
        RC.compute(_comps(), ref, replace(CFG, konsentrasi_scope=("77.7.7",)),
                   embedder=_TopicEmbedder())
    except ValueError as exc:
        assert "77.7.7" in str(exc)
    else:
        raise AssertionError("a scope outside the index was accepted")
    # the default scope is the proposal's: RPL and Pengembangan Gim, with the programme basics
    d = RC.ReferenceCoverageConfig()
    assert d.konsentrasi_scope == ("4.1.1", "4.1.2") and d.include_programme_basics
    assert (d.text_source, d.match_on) == ("formulated_first", "sentence")
    assert d.reference_view and not d.delta_against_reference
    # reference-coverage-v2: title off, capability rule on, segments-v2, and "masukan
    # pembaruan" only from "kandidat tinjauan" up
    assert (d.use_element_title, d.capability_rule, d.segment_rule, d.update_input_from) == (
        False, True, "segments-v2", "kandidat_tinjauan")
    assert RC.VERSION == "reference-coverage-v2"
    for bad in ({"segment_rule": "segments-v9"}, {"update_input_from": "everyone"}):
        try:
            RC.ReferenceCoverageConfig(**bad)
        except ValueError:
            continue
        raise AssertionError(f"an unknown switch value was accepted: {bad}")


def _with_konsentrasi_without_cp() -> Path:
    """The invented reference plus a konsentrasi 90.1.3 that the index names and no CP
    element belongs to (like 4.1.3 or 4.2.1 of the tracked reference)."""
    tmp = Path(tempfile.mkdtemp(prefix="refcov_scope_"))
    for name in (RF.INDEX_FILE, RF.UNITS_FILE):
        doc = json.loads((FIXTURE / name).read_text(encoding="utf-8"))
        if name == RF.INDEX_FILE:
            doc["konsentrasi"].append({"code": "90.1.3", "name": "Konsentrasi Rekaan C",
                                       "programme": "90.1", "duration": "4 tahun", "page": 3,
                                       "verified": True})
        (tmp / name).write_text(json.dumps(doc), encoding="utf-8")
    return tmp


def test_a_scope_with_no_cp_element_is_refused_with_a_reason_not_a_traceback():
    """Finding of the review (2026-12-03): a valid index code whose konsentrasi has no keyed
    CP element (4.2.1, or 4.1.3 without the programme basics) crashed with KeyError."""
    ref = RF.load(_with_konsentrasi_without_cp())
    with_basics = RC.compute(_comps(), ref, replace(CFG, konsentrasi_scope=("90.1.3",)),
                             embedder=_TopicEmbedder())
    assert [e["ref_id"] for e in with_basics["elements"]] == ["CP-E-DR-1"]   # the Fase E basics
    for cfg in (replace(CFG, konsentrasi_scope=("90.1.3",), include_programme_basics=False),
                replace(CFG, konsentrasi_scope=())):
        try:
            RC.compute(_comps(), ref, cfg, embedder=_TopicEmbedder())
        except ValueError as exc:
            assert ("has no CP units" in str(exc) or "is empty" in str(exc)), str(exc)
        else:
            raise AssertionError(f"a scope without CP units was accepted: {cfg.konsentrasi_scope}")
    # the command says so and stops; it writes nothing
    import contextlib
    import io
    with tempfile.TemporaryDirectory() as tmp:
        run = _run_dir(tmp, _comps())
        real = RC.write

        def fake_write(run_dir, cfg=None, **kw):
            return real(run_dir, cfg, embedder=_TopicEmbedder(), strata={}, **kw)
        RC.write = fake_write
        try:
            for args in (["--scope", "90.1.3", "--no-programme-basics"], ["--scope", ""]):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    code = RC.main(["--run", str(run), "--reference-dir",
                                    str(_with_konsentrasi_without_cp())] + args)
                assert code == 1 and "reference coverage not computed" in buf.getvalue(), args
                assert not (run / RC.FILE_NAME).exists()
        finally:
            RC.write = real


def test_the_reference_view_counts_a_posting_once_and_never_calls_an_element_obsolete():
    comps = _comps()
    # c1 and c2 share two postings; each posting has a country group
    postings = {"c1": {"p1", "p2", "p3"}, "c2": {"p2", "p3", "p4"}, "c3": {"p5"},
                "c4": {"p6"}, "c5": {"p7", "p8"}}
    strata = {"p1": "indonesia", "p2": "indonesia", "p3": "asean", "p4": "oecd",
              "p5": "indonesia", "p6": "oecd", "p7": "indonesia", "p8": "asean"}
    totals = {"indonesia": 4, "asean": 2, "oecd": 2, "all": 8}
    out = RC.compute(comps, _reference(), CFG, embedder=_TopicEmbedder(), postings=postings,
                     strata=strata, denominators=totals)
    el = {e["ref_id"]: e for e in out["elements"]}
    ra1 = el["CP-F-RA-1"]                 # reached by c1 (clearly) and c2 (partly)
    assert ra1["working_list"]["n_competencies"] == 2
    assert (ra1["working_list"]["tercakup_jelas"], ra1["working_list"]["tercakup_sebagian"]) == (1, 1)
    assert ra1["working_list"]["n_postings"] == 4          # p1..p4, each once
    assert ra1["working_list"]["share_of_postings"] == 0.5
    by = ra1["working_list"]["by_stratum"]
    assert (by["indonesia"]["n_postings"], by["asean"]["n_postings"], by["oecd"]["n_postings"]) == (2, 1, 1)
    assert by["indonesia"]["share"] == 0.5                  # of the Indonesian postings
    assert [x["competency_id"] for x in ra1["competencies"]] == ["c1", "c2"]
    assert ra1["text"].startswith("Menerapkan perancangan database rekaan.") and ra1["pages"] == [3]
    # the Fase E element is reached only by an exploratory competency; the last by nothing
    assert el["CP-E-DR-1"]["seen"] == RC.ONLY_EXPLORATORY
    assert el["CP-E-DR-1"]["working_list"]["n_competencies"] == 0
    assert el["CP-E-DR-1"]["all"]["n_postings"] == 2
    assert el["CP-F-RB-1"]["seen"] == RC.NOT_SEEN == "tidak terlihat pada lowongan"
    assert el["CP-F-RA-1"]["seen"] == RC.SEEN
    assert out["summary"]["working_list"]["elements_not_reached"] == ["CP-E-DR-1", "CP-F-RB-1"]
    assert out["summary"]["all"]["elements_not_reached"] == ["CP-F-RB-1"]
    assert out["summary"]["all"]["elements_reached"] == 3
    text = json.dumps(out, ensure_ascii=False).lower()
    for word in ("usang", "obsolete", "kedaluwarsa", "tidak relevan"):
        assert word not in text.replace("never called obsolete", ""), word
    off = RC.compute(comps, _reference(), replace(CFG, reference_view=False),
                     embedder=_TopicEmbedder())
    assert "elements" not in off and "elements_not_reached" not in off["summary"]["all"]
    assert ra1["working_list"]["only_title_or_verbless_part"] == {"n_competencies": 0,
                                                                  "n_postings": 0,
                                                                  "share_of_postings": 0.0}


class _TitleWordEmbedder(_TopicEmbedder):
    """The toy embedding with one more axis, "uji": in the invented reference only the
    TITLE of element CP-F-RA-2 ("Uji rekaan") has it; its outcome speaks of "testing"."""
    AXES = _TopicEmbedder.AXES + ["uji"]


def test_a_title_alone_gives_at_most_partial_coverage_places_nothing_and_is_counted_apart():
    """capability-part-v1 (review of 2026-12-03): 55 of the 63 competencies placed in
    Pengembangan Gim rested on the title "Pemrograman gim" alone. A title names a topic;
    only a part of the outcome that states a capability may give "tercakup jelas" or place."""
    comps = [_comp("t", "Melakukan uji", ["uji"], n=5)]
    postings = {"t": {"t-p1", "t-p2"}}
    titled = replace(CFG, use_element_title=True)
    out = RC.compute(comps, _reference(), titled, embedder=_TitleWordEmbedder(),
                     postings=postings, denominators={"all": 10})
    e = out["competencies"]["t"]
    assert e["matches"][0]["ref_id"] == "CP-F-RA-2" and e["matches"][0]["similarity"] == 1.0
    assert e["matches"][0]["matched_on"] == RF.TITLE and e["matches"][0]["states_capability"] is False
    assert e["proposed"] == CV.PARTIAL                          # not "tercakup jelas"
    assert e["placement"] == {"code": None, "name": "tidak ditempatkan", "level": None}
    ra2 = next(x for x in out["elements"] if x["ref_id"] == "CP-F-RA-2")["working_list"]
    assert (ra2["n_competencies"], ra2["n_postings"]) == (0, 0)
    assert ra2["only_title_or_verbless_part"] == {"n_competencies": 1, "n_postings": 2,
                                                  "share_of_postings": 0.2}
    # the ablation without the rule: the title alone makes it "tercakup jelas" and places it
    # (what reference-coverage-v1 did); the title-only figure is then inside the reach
    loose = RC.compute(comps, _reference(), replace(titled, capability_rule=False),
                       embedder=_TitleWordEmbedder(), postings=postings,
                       denominators={"all": 10})
    assert loose["competencies"]["t"]["proposed"] == CV.COVERED
    assert loose["competencies"]["t"]["placement"]["code"] == "90.1.1"
    ra2 = next(x for x in loose["elements"] if x["ref_id"] == "CP-F-RA-2")["working_list"]
    assert ra2["n_competencies"] == 1 and ra2["only_title_or_verbless_part"]["n_competencies"] == 1
    # by default the title is not compared at all
    plain = RC.compute(comps, _reference(), CFG, embedder=_TitleWordEmbedder())
    assert plain["competencies"]["t"]["proposed"] == CV.MISSING


def test_masukan_pembaruan_of_the_cp_is_proposed_only_from_kandidat_tinjauan_up():
    """Review of 2026-12-03: since every competency of the working list is
    'eksploratif_menunggu_korpus', the v1 condition proposed every uncovered one of them as
    input for revising a national decree. Tabel 3.8: an exploratory item is 'hanya untuk
    pemantauan dan telaah awal'. The expert judges revision (sheet C-2, item M5)."""
    comps = _comps()
    comps[2]["contract"]["status"] = STATUS_CANDIDATE          # c3: nothing covers it
    out = RC.compute(comps, _reference(), CFG, embedder=_TopicEmbedder())
    assert out["competencies"]["c3"]["proposed"] == CV.UPDATE_INPUT
    comps[2]["contract"]["status"] = STATUS_AWAITING
    out = RC.compute(comps, _reference(), CFG, embedder=_TopicEmbedder())
    assert out["competencies"]["c3"]["proposed"] == CV.MISSING
    assert "only for a competency at 'kandidat tinjauan'" in out["rule"]
    # the v1 condition is a switch
    old = RC.compute(comps, _reference(), replace(CFG, update_input_from="working_list"),
                     embedder=_TopicEmbedder())
    assert old["competencies"]["c3"]["proposed"] == CV.UPDATE_INPUT
    assert old["competencies"]["c4"]["proposed"] == CV.MISSING        # exploratory: never
    assert CV.proposes_update_input(STATUS_AWAITING, "working_list") is True
    assert CV.proposes_update_input(STATUS_AWAITING, "kandidat_tinjauan") is False
    assert CV.proposes_update_input("siap_ditelaah_formal", "kandidat_tinjauan") is True
    assert CV.proposes_update_input(None, "kandidat_tinjauan") is False


def test_coverage_decides_no_status_and_no_order_and_kkni_plays_no_part():
    comps = _comps()
    order_before = [c["competency_id"] for c in DL.priority_order(comps)]
    status_before = {c["competency_id"]: c["contract"]["status"] for c in comps}
    a = RC.compute(comps, _reference(), CFG, embedder=_TopicEmbedder())
    assert [c["competency_id"] for c in DL.priority_order(comps)] == order_before
    assert {c["competency_id"]: c["contract"]["status"] for c in comps} == status_before
    assert all("coverage" not in c and "delta" not in c for c in comps)
    other = _comps()
    for c in other:
        c["kkni"] = {"level": 9, "confident": False}
    b = RC.compute(other, _reference(), CFG, embedder=_TopicEmbedder())
    assert a["competencies"] == b["competencies"] and a["summary"] == b["summary"]
    # neither the contract nor an order reads a coverage block
    for mod in ("contract.py",):
        src = (PROJECT_ROOT / "competency" / mod).read_text(encoding="utf-8")
        assert "coverage" not in src.lower(), mod
    # the delta against the national CP is a switch, off by default, and it is written
    # beside the competencies, labelled, never into them
    assert "delta" not in a
    on = RC.compute(comps, _reference(), replace(CFG, delta_against_reference=True),
                    embedder=_TopicEmbedder())
    assert on["delta"]["label"] == "terhadap CP nasional"
    # (delta-v2) nothing is proposed while a competency waits for a valid corpus: the action
    # is shown as a preview; from "kandidat tinjauan" on it is proposed
    for cid, action in (("c3", DL.ADD), ("c2", DL.DEEPEN)):
        d = on["delta"]["competencies"][cid]
        if d["effective_status"] == "eksploratif_menunggu_korpus":
            assert d["type"] == DL.MONITOR and d["when_corpus_valid"] == action
        else:
            assert d["type"] == action and d["when_corpus_valid"] is None
    assert all("delta" not in c for c in comps)


def _run_dir(tmp: Path, comps, name="run1", formulated=None) -> Path:
    import pandas as pd
    d = Path(tmp) / name
    d.mkdir(parents=True)
    (d / "competencies.json").write_text(json.dumps(comps), encoding="utf-8")
    rows = [{"evidence_id": e, "posting_id": f"{c['competency_id']}-p{i}"}
            for c in comps for i, e in enumerate(c["evidence"]["evidence_ids"])]
    pd.DataFrame(rows).to_parquet(d / "evidence.parquet", index=False)
    (d / "report.json").write_text(json.dumps({
        "evidence_source": "test", "denominators": {"n_postings": 100, "n_sentences": 900},
        "n_evidence": 50, "n_evidence_by_tag": {"SH": 50},
        "grouping": {"n_groups": 3, "status_distribution": {"sahih": 3}, "n_evidence_grouped": 50,
                     "n_evidence_left_ungrouped": 0},
        "statement_method": "deterministic-v1", "verb_table_version": "v", "grounding_version": "g",
        "contract": {},
        "coverage": {"run": True, "SKKNI": {"reference": "SKKNI", "n_reference_units": 2,
                                           "coverage_version": "coverage-v2",
                                           "thresholds": [0.45, 0.65]}}}), encoding="utf-8")
    if formulated:
        (d / "formulated.json").write_text(json.dumps({"statements": {
            k: {"accepted": True, "pernyataan": v, "flags": []} for k, v in formulated.items()}}),
            encoding="utf-8")
    return d


def _with_skkni(comps):
    for c in comps:
        c["coverage"] = {"SKKNI": {"proposed": CV.PARTIAL, "best_similarity": 0.5,
                                   "validated_by_expert": False,
                                   "matches": [{"ref_id": "J.1", "title": "Invented unit",
                                                "group": "x", "similarity": 0.5}]}}
    return comps


def test_the_side_file_is_written_beside_the_run_and_refused_where_it_must_be():
    with tempfile.TemporaryDirectory() as tmp:
        comps = _comps()
        run = _run_dir(tmp, comps, formulated={"c3": "Menerapkan testing"})
        before = {f.name: f.read_bytes() for f in run.iterdir()}
        strata = {f"{c['competency_id']}-p{i}": ("indonesia" if i % 2 else "oecd")
                  for c in comps for i in range(c["n_postings"])}
        out = RC.write(run, CFG, ref_dir=FIXTURE, embedder=_TopicEmbedder(), strata=strata)
        assert {f.name: f.read_bytes() for f in run.iterdir() if f.name != RC.FILE_NAME} == before
        saved = RC.load(run)
        assert saved["run"] == "run1" and saved["version"] == RC.VERSION
        # what it was computed from, so that a later change of the run is seen
        fp = saved["computed_from"]
        assert fp["run"] == "run1" and fp["reference_dir"].endswith("reference_invented")
        assert fp["competencies.json"] == RF.file_sha256(run / "competencies.json")
        assert fp["formulated.json"] == RF.file_sha256(run / "formulated.json")
        assert RC.staleness(saved, run) is None and RC.load_current(run) == (saved, None)
        assert saved["competencies"]["c3"]["text_compared"] == CV.USED_FORMULATED
        assert saved["denominators"]["all"] == 100
        assert saved["denominators"]["indonesia"] + saved["denominators"]["oecd"] == 33
        ra1 = next(e for e in saved["elements"] if e["ref_id"] == "CP-F-RA-1")
        assert ra1["working_list"]["n_postings"] == 20       # c1 (12) and c2 (8): no shared posting
        assert out["summary"] == saved["summary"]
        # an unchecked reference: refused, unless an engineering run asks by name; then labelled
        unv = _unverified_folder()
        try:
            RC.write(run, CFG, ref_dir=unv, embedder=_TopicEmbedder(), strata=strata,
                     out_name="x.json")
        except RF.ReferenceFileError as exc:
            assert "allow_unverified" in str(exc)
        else:
            raise AssertionError("an unchecked reference was used without being asked for")
        assert not (run / "x.json").exists()
        lab = RC.write(run, CFG, allow_unverified=True, ref_dir=unv, embedder=_TopicEmbedder(),
                       strata=strata, out_name="x.json")
        assert lab["reference"]["verified"] is False
        assert lab["reference"]["label"] == "rujukan belum diperiksa peneliti"
        # the step a pipeline run calls never raises and says what it did. A side file in the
        # folder belongs to an earlier run there: it is removed first, also when the step
        # is then skipped, so it can never be joined onto this run's competencies
        said: list[str] = []
        assert (run / RC.FILE_NAME).is_file()
        assert RC.after_run(run, ref_dir=Path(tmp) / "nowhere", log=said.append) is None
        assert "no reference folder" in said[-1] and "removed" in said[-2]
        assert not (run / RC.FILE_NAME).exists()
        RC.write(run, CFG, ref_dir=FIXTURE, embedder=_TopicEmbedder(), strata=strata)
        assert RC.after_run(run, ref_dir=unv, embedder=_TopicEmbedder(), log=said.append,
                            strata=strata) is None
        assert "REFERENCE COVERAGE NOT WRITTEN" in said[-1] and "--allow-unverified" in said[-1]
        assert not (run / RC.FILE_NAME).exists()
        done = RC.after_run(run, ref_dir=unv, allow_unverified=True, embedder=_TopicEmbedder(),
                            log=said.append, strata=strata, cfg=CFG)
        assert done is not None and "rujukan belum diperiksa peneliti" in said[-1]
        assert RC.load_current(run)[0] is not None
        broken = Path(tmp) / "broken"
        broken.mkdir()
        assert RC.after_run(broken, ref_dir=FIXTURE, embedder=_TopicEmbedder(),
                            log=said.append) is None and "NOT WRITTEN" in said[-1]
    try:
        RC.write(RC.GS_DIR / "anything", CFG, ref_dir=FIXTURE, embedder=_TopicEmbedder())
    except ValueError as exc:
        assert "gold_standard" in str(exc)
    else:
        raise AssertionError("the side file was accepted under DATA/gold_standard/")
    # the pipeline calls the step after a run on the pool, behind a parameter
    src = (PROJECT_ROOT / "competency" / "pipeline.py").read_text(encoding="utf-8")
    assert "reference_coverage.after_run(" in src and "--allow-unverified-reference" in src
    assert src.index("future.write(") < src.index("reference_coverage.after_run(")


def test_the_profile_carries_both_references_and_a_run_without_the_side_file_is_unchanged():
    with tempfile.TemporaryDirectory() as tmp:
        profiles = Path(tmp) / "profiles"
        run = _run_dir(tmp, _with_skkni(_comps()))
        plain = PF.build(run, "2026-1", profiles_dir=profiles)
        assert "references" not in plain["method"] and "by_coverage" not in plain["summary"]
        assert "reference_coverage" not in plain
        assert all(set(r["coverage"]) == {"SKKNI"} for r in plain["recommendations"])
        assert "Cakupan oleh rujukan resmi" not in (
            Path(plain["out_dir"]) / "profile.md").read_text(encoding="utf-8")
        # ... and with the side file, computed on an unchecked reference
        unv = _unverified_folder()
        RC.write(run, CFG, allow_unverified=True, ref_dir=unv, embedder=_TopicEmbedder(),
                 strata={})
        p = PF.build(run, "2026-2", profiles_dir=profiles)
        by = {r["competency_id"]: r["coverage"] for r in p["recommendations"]}
        assert all(set(c) == {"SKKNI", "SPEKTRUM_CP"} for c in by.values())
        assert by["c1"]["SPEKTRUM_CP"]["proposed"] == CV.COVERED
        assert by["c1"]["SKKNI"]["proposed"] == CV.PARTIAL          # the run's own, untouched
        refs = p["method"]["references"]
        assert [r["name"] for r in refs] == ["SKKNI", "SPEKTRUM_CP"]
        assert all(r["official"] is True and r["validated_by_expert"] is False for r in refs)
        assert refs[1]["verified"] is False and refs[1]["label"] == "rujukan belum diperiksa peneliti"
        assert "90/X/2000" in refs[1]["edition"] and len(refs[1]["files"]) == 2
        cov = p["summary"]["by_coverage"]
        assert cov["SKKNI"]["all"] == {CV.PARTIAL: 5}
        assert cov["SPEKTRUM_CP"]["working_list"] == {CV.COVERED: 1, CV.PARTIAL: 1,
                                                      CV.MISSING: 1}
        view = p["reference_coverage"]["SPEKTRUM_CP"]
        assert [e["ref_id"] for e in view["elements"]][-1] == "CP-F-RB-1"
        assert view["label"] == "usulan, belum divalidasi ahli" and view["validated_by_expert"] is False
        md = (Path(p["out_dir"]) / "profile.md").read_text(encoding="utf-8")
        assert "### Cakupan oleh rujukan resmi: SKKNI (usulan, belum divalidasi ahli)" in md
        assert ("### Cakupan oleh rujukan resmi: Spektrum Keahlian dan Capaian Pembelajaran "
                "(usulan, belum divalidasi ahli)") in md
        assert "rujukan belum diperiksa peneliti" in md
        # the order, the statuses and the change log pairing do not read the coverage
        assert [r["competency_id"] for r in p["recommendations"]] == [
            r["competency_id"] for r in plain["recommendations"]]
        assert p["summary"]["by_status"] == plain["summary"]["by_status"]
        # a profile for release refuses a reference nobody has checked
        try:
            PF.build(run, "2026-3", profiles_dir=profiles, valid_for_release=True)
        except PF.ProfileError as exc:
            assert "rujukan belum diperiksa peneliti" in str(exc)
        else:
            raise AssertionError("a release was built on an unchecked reference")
        assert not (profiles / "releases").exists()
        # with the checked (invented) reference a release carries it
        RC.write(run, CFG, ref_dir=FIXTURE, embedder=_TopicEmbedder(), strata={})
        rel = PF.build(run, "2026-3", profiles_dir=profiles, valid_for_release=True)
        assert rel["method"]["references"][1]["verified"] is True
        assert rel["method"]["references"][1]["label"] == ""


def _refused_by_profile(run: Path, profiles: Path, version: str, words: str) -> None:
    try:
        PF.build(run, version, profiles_dir=profiles)
    except PF.ProfileError as exc:
        assert words in str(exc), str(exc)
        assert "python -m competency.reference_coverage --run" in str(exc)
    else:
        raise AssertionError(f"a stale side file was carried into a profile ({words})")
    assert not (profiles / "drafts" / version).exists()


def test_a_side_file_that_is_no_longer_the_runs_own_never_reaches_a_profile():
    """Review of 2026-12-03: the side file recorded nothing of what it was computed from.
    (a) The pipeline computes it before competency.formulate writes formulated.json, so it
    compared the rule text everywhere while its config said formulated_first; (b) a run
    written into an existing folder kept the earlier side file whenever the step was
    skipped, and the profile joined it by id onto other competencies."""
    with tempfile.TemporaryDirectory() as tmp:
        profiles = Path(tmp) / "profiles"
        # (a) computed before formulated.json existed, then the run is formulated
        run = _run_dir(tmp, _comps(), name="a")
        early = RC.write(run, CFG, ref_dir=FIXTURE, embedder=_TopicEmbedder(), strata={})
        assert early["computed_from"]["formulated.json"] is None
        assert early["competencies"]["c3"].get("text_compared") == CV.USED_RULE
        said: list[str] = []
        RC.after_run(run, ref_dir=FIXTURE, embedder=_TopicEmbedder(), strata={},
                     log=said.append, cfg=CFG)
        assert any("computed before competency.formulate" in s for s in said)
        (run / "formulated.json").write_text(json.dumps({"statements": {"c3": {
            "accepted": True, "pernyataan": "Menerapkan testing", "flags": []}}}),
            encoding="utf-8")
        why = RC.staleness(RC.load(run), run)
        assert why and "before formulated.json was written" in why
        assert RC.load_current(run) == (None, why)
        _refused_by_profile(run, profiles, "a1", "before formulated.json was written")
        # computed again: current, carried, and c3 is now compared on its Indonesian statement
        RC.write(run, CFG, ref_dir=FIXTURE, embedder=_TopicEmbedder(), strata={})
        p = PF.build(run, "a2", profiles_dir=profiles)
        c3 = next(r for r in p["recommendations"] if r["competency_id"] == "c3")
        assert c3["coverage"]["SPEKTRUM_CP"]["text_compared"] == CV.USED_FORMULATED
        assert p["reference_coverage"]["SPEKTRUM_CP"]["computed_from"]["run"] == "a"
        # formulated.json changed again, or removed
        (run / "formulated.json").write_text("{\"statements\": {}}", encoding="utf-8")
        _refused_by_profile(run, profiles, "a3", "formulated.json has changed")
        (run / "formulated.json").unlink()
        _refused_by_profile(run, profiles, "a4", "no longer in the run folder")
        # (b) a later run into the same folder replaces competencies.json
        run = _run_dir(tmp, _comps(), name="b")
        RC.write(run, CFG, ref_dir=FIXTURE, embedder=_TopicEmbedder(), strata={})
        other = _comps()
        other[0]["statement"]["text"] = "Demonstrate teamwork"
        other[0]["evidence"]["members"] = [{"text": "teamwork", "tag": "SH", "n_postings": 1,
                                            "n_evidence": 1}]
        (run / "competencies.json").write_text(json.dumps(other), encoding="utf-8")
        _refused_by_profile(run, profiles, "b1", "competencies.json has changed")
        # ... and the step of that run is skipped (unchecked reference, not asked for): the
        # earlier file is gone, and the profile is the one a run without it gives
        RC.after_run(run, ref_dir=_unverified_folder(), embedder=_TopicEmbedder(),
                     log=lambda *_: None)
        assert not (run / RC.FILE_NAME).exists()
        p = PF.build(run, "b2", profiles_dir=profiles)
        assert "reference_coverage" not in p
        assert all("SPEKTRUM_CP" not in (r["coverage"] or {}) for r in p["recommendations"])
        # (c) a side file of another run copied in, and one written before
        # reference-coverage-v2 (no fingerprint at all)
        run_c = _run_dir(tmp, _comps(), name="c")
        side = RC.write(run_c, CFG, ref_dir=FIXTURE, embedder=_TopicEmbedder(), strata={})
        (run / RC.FILE_NAME).write_text(json.dumps(side), encoding="utf-8")
        _refused_by_profile(run, profiles, "c1", "computed for run 'c'")
        (run / RC.FILE_NAME).write_text(json.dumps({k: v for k, v in side.items()
                                                    if k != "computed_from"}), encoding="utf-8")
        _refused_by_profile(run, profiles, "c2", "records no fingerprint")
        # (d) the reference it rests on was changed afterwards (keyed again, or signed)
        unv = _unverified_folder()
        RC.write(run_c, CFG, allow_unverified=True, ref_dir=unv, embedder=_TopicEmbedder(),
                 strata={})
        assert RC.staleness(RC.load(run_c), run_c) is None
        doc = json.loads((unv / RF.UNITS_FILE).read_text(encoding="utf-8"))
        doc["units"][0]["text"] += " Menerapkan sesuatu yang lain."
        (unv / RF.UNITS_FILE).write_text(json.dumps(doc), encoding="utf-8")
        _refused_by_profile(run_c, profiles, "d1", "reference files have changed")
    # the run figures draw no chart from a side file that is not current
    src = (PROJECT_ROOT / "competency" / "figures.py").read_text(encoding="utf-8")
    assert "_refcov.load_current(run_dir)" in src and "_refcov.load(run_dir)" not in src


def test_no_released_profile_on_this_computer_rests_on_an_unchecked_reference():
    """`profile.build` refuses it; this catches a release that was placed by hand."""
    folder = PF.PROFILES_DIR / "releases"
    bad = []
    for f in sorted(folder.glob("*/profile.json")) if folder.is_dir() else []:
        prof = json.loads(f.read_text(encoding="utf-8"))
        for ref in (prof.get("method") or {}).get("references") or []:
            if "verified" in ref and not ref["verified"]:
                bad.append((f.parent.name, ref.get("name")))
    assert not bad, f"released profiles on an unchecked reference: {bad}"


def test_the_command_writes_the_side_file_and_refuses_an_unchecked_reference():
    import contextlib
    import io
    with tempfile.TemporaryDirectory() as tmp:
        run = _run_dir(tmp, _comps())
        unv = _unverified_folder()
        real = RC.write

        def fake_write(run_dir, cfg=None, **kw):       # the command, without loading a model
            return real(run_dir, cfg, embedder=_TopicEmbedder(), strata={}, **kw)
        RC.write = fake_write
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = RC.main(["--run", str(run), "--reference-dir", str(unv),
                                "--scope", "90.1.1,90.1.2"])
            assert code == 1 and "allow_unverified" in buf.getvalue()
            assert not (run / RC.FILE_NAME).exists()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = RC.main(["--run", str(run), "--reference-dir", str(unv),
                                "--scope", "90.1.1,90.1.2", "--allow-unverified"])
            printed = json.loads(buf.getvalue())
        finally:
            RC.write = real
        assert code == 0 and (run / RC.FILE_NAME).is_file()
        assert printed["reference"]["label"] == "rujukan belum diperiksa peneliti"
        assert printed["summary"]["working_list"]["n"] == 3
        assert [e["seen"] for e in printed["elements"]][-1] == "tidak terlihat pada lowongan"


def test_the_new_modules_call_no_paid_model_and_reach_no_network_or_legacy_code():
    for mod in ("reference.py", "reference_coverage.py"):
        src = (PROJECT_ROOT / "competency" / mod).read_text(encoding="utf-8")
        for banned in ("openrouter", "capped_caller", "requests.", "urllib", "httpx",
                       "from legacy", "import legacy", "acquisition"):
            assert banned not in src, (mod, banned)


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
