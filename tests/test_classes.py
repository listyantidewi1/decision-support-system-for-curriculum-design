"""Tests for competency/classes.py (classes-v1): the four classes of proposal Tabel 1.2.

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_classes.py

Every competency and phrase here is invented; no run, model or network is used. One test
compares the quotations of competency/classes/SOURCES.md with the local text extractions of
the proposal and the national CP when those (gitignored) files are present.
"""
from __future__ import annotations

import inspect
import json
import re
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from competency import classes as K                                        # noqa: E402

SOURCE_CODES = {"P27", "P427", "P427B", "CP455A", "CP455B", "CP456", "CP857", "CP858"}
PROPOSAL_TEXT = (PROJECT_ROOT / "DATA" / "competency" / "method_scripts_2026-11" /
                 "reviews_2026-12-02" / "source_texts" / "proposal_text.txt")
CP_TEXT = PROJECT_ROOT / "DATA" / "reference_sources" / "capaian_pembelajaran_all.txt"


def _comp(cid, status="eksploratif_menunggu_korpus", blockers=None, kkni=4, n=4):
    return {"competency_id": cid, "n_postings": n, "n_posting_groups": n,
            "statement": {"text": f"Statement {cid}", "grounding": 1.0},
            "contract": {"status": status, "blockers": blockers or []},
            "kkni": {"level": kkni, "confident": True},
            "evidence": {"evidence_ids": [], "soft_skills": [], "work_behaviours": []}}


def _classify(phrases_by_posting, cfg=None, comp=None):
    cfg = cfg or K.ClassConfig()
    m = K.Matcher(K.load_terms(cfg=cfg), cfg)
    units = [(pid, text) for pid, text in phrases_by_posting]
    return K.classify(comp or _comp("c1"), units, m, cfg)


def test_the_term_list_loads_in_both_languages_and_every_row_has_a_known_source():
    terms = K.load_terms()
    assert len(terms) >= 100
    assert {t.language for t in terms} == {"en", "id"}
    for t in terms:
        code = t.source.split(":", 1)[1] if t.source.startswith("DEV:") else t.source
        assert code == "DEV" or code in SOURCE_CODES, (t.term, t.source)
    facets = {t.facet for t in terms if t.kind == K.PROCESS_KIND}
    assert facets == set(K.FACETS)
    # every facet of the configuration is either on or off, never both
    cfg = K.ClassConfig()
    assert not set(cfg.facets_on) & set(cfg.facets_off)
    assert set(cfg.facets_on) | set(cfg.facets_off) == set(K.FACETS)


def test_the_loader_refuses_ambiguous_words_duplicates_and_rows_without_a_source():
    head = "term\tlanguage\tfacet\tkind\tposition\tsource\tnote\n"
    bad = {
        "process\ten\tplanning_method\tprocess\tany\tDEV\tx\n": "ambiguous",
        "code review\ten\treview\tprocess\tany\t\tx\n": "source",
        "code review\ten\treview\tprocess\tany\tP27\tx\ncode reviews\ten\treview\tprocess\tany\tP27\tx\n":
            "duplicate",
        "review code\ten\treview\tprocess\tverb\tP27\tx\n": "one word",
        "code review\tfr\treview\tprocess\tany\tP27\tx\n": "language",
        "code review\ten\tleadership\tprocess\tany\tP27\tx\n": "facet",
    }
    for body, why in bad.items():
        f = Path(tempfile.mkdtemp(prefix="terms_")) / "t.tsv"
        f.write_text(head + body, encoding="utf-8")
        try:
            K.load_terms(f)
        except K.TermListError as e:
            assert why in str(e), (why, str(e))
        else:
            raise AssertionError(f"accepted a list that should be refused ({why})")


def test_the_longest_match_wins_and_a_not_process_row_blocks_the_shorter_term():
    cfg = K.ClassConfig()
    m = K.Matcher(K.load_terms(cfg=cfg), cfg)
    hit = m.match("Build predictive maintenance models")
    assert [(t, k) for t, _f, k in hit] == [("predictive maintenance", K.NOT_PROCESS_KIND)]
    hit = m.match("Configure GitHub Actions workflows")
    assert [(t, f) for t, f, _k in hit] == [("github actions", "deployment")]
    hit = m.match("Manage code reviews")
    assert ("code review", "review", K.PROCESS_KIND) in hit


def test_a_verb_row_matches_only_the_verb_of_the_phrase():
    cfg = K.ClassConfig()
    m = K.Matcher(K.load_terms(cfg=cfg), cfg)
    assert any(t == "document" for t, _f, _k in m.match("Document APIs"))
    assert any(t == "document" for t, _f, _k in m.match("Develop and document APIs"))
    assert not any(t == "document" for t, _f, _k in m.match("Process documents"))
    assert not any(t == "review" for t, _f, _k in m.match("Write product reviews"))


def test_business_and_etl_processes_stay_technical_core():
    rec = _classify([("p1", "Automate business processes"), ("p2", "Develop ETL processes"),
                     ("p3", "Improve data processing"), ("p4", "Define quality standards")])
    assert rec["class"] == K.CORE and rec["mark"] is None
    assert rec["class_share"] == 0.0
    assert rec["ambiguous_only_share"] >= 0.5


def test_review_code_and_sprint_planning_are_engineering_process():
    rec = _classify([("p1", "Review code"), ("p2", "Participate in sprint planning"),
                     ("p3", "Review pull requests"), ("p4", "Write technical documentation")])
    assert rec["class"] == K.PROCESS and rec["class_share"] == 1.0
    assert {t["facet"] for t in rec["class_terms"]} >= {"review", "planning_method",
                                                         "documentation"}


def test_the_half_rule_and_the_mixed_band():
    core = [("p2", "Develop REST APIs"), ("p3", "Build web applications"),
            ("p4", "Design databases")]
    half = _classify([("p1", "Review code"), ("p2", "Review code")] + core[1:])
    assert half["class"] == K.PROCESS and half["class_share"] == 0.5
    quarter = _classify([("p1", "Review code")] + core)
    assert quarter["class"] == K.CORE and quarter["mark"] == K.MIXED
    assert quarter["class_share"] == 0.25
    none = _classify([("p1", "Write Python")] + core)
    assert none["class"] == K.CORE and none["mark"] is None
    # the share and the band are settings
    strict = K.ClassConfig(min_share=0.6)
    assert _classify([("p1", "Review code"), ("p2", "Review code")] + core[1:],
                     cfg=strict)["class"] == K.CORE


def test_a_facet_that_is_off_is_reported_with_what_it_would_move():
    units = [("p1", "Write unit tests"), ("p2", "Perform software testing")]
    rec = _classify(units)
    assert rec["class"] == K.CORE
    assert rec["would_change_with"]["testing=on"]["class"] == K.PROCESS
    assert rec["with_every_facet_on"]["class"] == K.PROCESS
    on = K.ClassConfig(facets_on=K.ClassConfig().facets_on + ("testing",),
                       facets_off=("deployment", "maintenance"))
    assert _classify(units, cfg=on)["class"] == K.PROCESS


def test_a_general_duty_is_other_signal_and_never_a_competency_class():
    duty = _comp("c9", blockers=[K.GENERAL_DUTY_BLOCKER])
    rec = _classify([("p1", "Review code")], comp=duty)
    assert rec["class"] == K.OTHER and rec["general_duty"] is True
    assert rec["content_class"] == K.PROCESS
    # held back for something else as well: not a general duty under the default rule
    two = _comp("c8", blockers=[K.GENERAL_DUTY_BLOCKER, "postings<5"])
    assert _classify([("p1", "Review code")], comp=two)["class"] == K.PROCESS
    assert _classify([("p1", "Review code")], comp=two,
                     cfg=K.ClassConfig(general_duty_rule="any_blocker"))["class"] == K.OTHER


def test_kkni_never_changes_a_class():
    units = [("p1", "Review code"), ("p2", "Develop REST APIs")]
    a = _classify(units, comp=_comp("c1", kkni=2))
    b = _classify(units, comp=_comp("c1", kkni=6))
    assert a == b


def test_the_contract_takes_no_class_and_the_class_module_never_decides_a_status():
    from competency import contract
    params = set(inspect.signature(contract.decide).parameters)
    assert not params & {"golongan", "competency_class", "klass", "class_", "score",
                         "priority"}, params
    src = inspect.getsource(contract)
    for banned in ("from .classes", "import classes", "from .priority", "import priority",
                   "golongan", "class_share"):
        assert banned not in src, banned
    ksrc = inspect.getsource(K)
    assert '["status"] =' not in ksrc and "contract.decide" not in ksrc.split('"""', 2)[2]


def _units_and_support():
    comps = [_comp("c1"), _comp("c2"),
             _comp("c3", status="eksploratif", blockers=[K.GENERAL_DUTY_BLOCKER]),
             _comp("c4", status="eksploratif")]
    comps[0]["evidence"]["evidence_ids"] = ["e1", "e2"]
    comps[1]["evidence"]["evidence_ids"] = ["e3", "e4"]
    comps[2]["evidence"]["evidence_ids"] = ["e5"]
    comps[3]["evidence"]["evidence_ids"] = ["e6"]
    comps[0]["evidence"]["soft_skills"] = [{"text": "communication"}]
    units = [("e1", "p1", "Review code"), ("e2", "p2", "Review pull requests"),
             ("e3", "p3", "Develop REST APIs"), ("e4", "p4", "Build web applications"),
             ("e5", "p5", "Develop solutions"), ("e6", "p6", "Write clean")]
    support = ([(f"p{i}", "SS", "communication", "communication") for i in range(1, 7)]
               + [("p1", "WB", "proactive", "proactive")]
               + [(f"p{i}", "KN", "sql", "SQL") for i in range(1, 7)])
    groups = [{"group_id": "g9", "status": K.SUPPORT_PROCESS_STATUS, "label": "team work",
               "n_postings": 9, "members": [{"text": "work in a team"}]}]
    return comps, units, support, groups


def test_compute_is_deterministic_and_keeps_the_two_lists_apart_from_the_competencies():
    comps, units, support, groups = _units_and_support()
    a = K.compute(comps, units, groups, 6, support_rows=support)
    b = K.compute(comps, units, groups, 6, support_rows=support)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    recs = a["competencies"]
    assert recs["c1"]["class"] == K.PROCESS and recs["c2"]["class"] == K.CORE
    assert recs["c3"]["class"] == K.OTHER
    # supporting skills are TERMS of the SS and WB tags only, above the floor of postings
    terms = a[K.SUPPORT]["terms"]
    assert [t["key"] for t in terms] == ["communication"]
    assert terms[0]["kind"] == "keterampilan_lunak" and terms[0]["n_postings"] == 6
    assert terms[0]["n_working_competencies_listing_it"] == 1
    assert not {t["key"] for t in terms} & set(recs)
    other = a[K.OTHER]
    assert [d["competency_id"] for d in other["general_duties"]["items"]] == ["c3"]
    assert [f["group_id"] for f in other["support_process_families"]["items"]] == ["g9"]
    assert other["experience_and_credential"]["available"] is False
    s = a["summary"]
    assert s["working_list"][K.PROCESS] == 1 and s["working_list"][K.CORE] == 1
    assert s["working_list"][K.OTHER] == 0 and s["general_duties_moved_to_sinyal_lain"] == 1
    assert set(s["switches"]) == {f"{f}=on" for f in K.ClassConfig().facets_off} | {
        f"{f}=off" for f in K.ClassConfig().facets_on}


def test_the_side_file_is_refused_under_the_gold_standard_and_goes_stale():
    try:
        K.write(K.GS_DIR / "anything")
    except ValueError as e:
        assert "gold_standard" in str(e)
    else:
        raise AssertionError("wrote classes under DATA/gold_standard/")
    run = Path(tempfile.mkdtemp(prefix="cls_run_"))
    (run / "competencies.json").write_text("[]", encoding="utf-8")
    (run / "groups.json").write_text("[]", encoding="utf-8")
    side = {"computed_from": K._hashes(run)}
    assert K.staleness(side, run) is None
    (run / "competencies.json").write_text("[ ]", encoding="utf-8")
    assert "competencies.json" in K.staleness(side, run)
    assert K.staleness({}, run)


def _tiny_run(folder: Path) -> Path:
    """An invented finished run with the files competency.classes reads."""
    import pandas as pd
    run = folder / "run"
    run.mkdir(parents=True)
    comps = [_comp("c1"), _comp("c2")]
    comps[0]["evidence"]["evidence_ids"] = ["e1", "e2"]
    comps[1]["evidence"]["evidence_ids"] = ["e3"]
    (run / "competencies.json").write_text(json.dumps(comps), encoding="utf-8")
    (run / "groups.json").write_text(json.dumps([
        {"group_id": "g1", "status": K.SUPPORT_PROCESS_STATUS, "label": "sprint", "n_postings": 2,
         "evidence_ids": ["e4", "e5"], "members": [{"text": "Facilitate sprint planning"}]}]),
        encoding="utf-8")
    (run / "report.json").write_text(json.dumps({"denominators": {"n_postings": 5}}),
                                     encoding="utf-8")
    pd.DataFrame([
        {"evidence_id": "e1", "posting_id": "p1", "tag": "SH", "key": "a", "text": "Review code"},
        {"evidence_id": "e2", "posting_id": "p2", "tag": "SH", "key": "b", "text": "Review pull requests"},
        {"evidence_id": "e3", "posting_id": "p3", "tag": "SH", "key": "c", "text": "Develop REST APIs"},
        {"evidence_id": "e4", "posting_id": "p4", "tag": "SH", "key": "d", "text": "Facilitate sprint planning"},
        {"evidence_id": "e5", "posting_id": "p5", "tag": "SH", "key": "d", "text": "Support sprint planning"},
    ]).to_parquet(run / "evidence.parquet", index=False)
    return run


def test_the_side_file_goes_stale_when_the_term_list_the_evidence_or_the_configuration_changes():
    folder = Path(tempfile.mkdtemp(prefix="cls_fresh_"))
    terms = folder / "terms"
    terms.mkdir()
    copy = terms / K.TERMS_FILE.name
    copy.write_bytes(K.TERMS_FILE.read_bytes())
    run = _tiny_run(folder)
    saved = K.TERMS_DIR
    K.TERMS_DIR = terms                              # the module reads the list from here
    try:
        side = K.write(run)
        key = K.TERMS_KEY + K.TERMS_FILE.name
        assert set(side["computed_from"]) == {"competencies.json", "groups.json",
                                              "evidence.parquet", key}
        assert K.staleness(side, run) is None
        assert side["competencies"]["c1"]["class"] == K.PROCESS
        # an edited term list: the labels came from another list
        original = copy.read_bytes()
        copy.write_bytes(original + b"pair programming\ten\treview\tprocess\tany\tDEV:P27\tx\n")
        assert key in K.staleness(side, run)
        copy.write_bytes(original)
        assert K.staleness(side, run) is None
        # other evidence (the phrases are read from evidence.parquet)
        ev = (run / "evidence.parquet").read_bytes()
        import pandas as pd
        df = pd.read_parquet(run / "evidence.parquet")
        df.loc[0, "text"] = "Develop REST APIs"
        df.to_parquet(run / "evidence.parquet", index=False)
        assert "evidence.parquet" in K.staleness(side, run)
        (run / "evidence.parquet").write_bytes(ev)
        assert K.staleness(side, run) is None
        # a file of an older version that lacks a checksum is not current either
        old = {**side, "computed_from": {k: v for k, v in side["computed_from"].items()
                                         if k != key}}
        assert key in K.staleness(old, run)
        # another configuration (an ablation, or an older default) is not the run's classes
        other = {**side, "config": {**side["config"], "min_share": 0.6}}
        assert "min_share" in K.staleness(other, run)
        # the score refuses to be computed on a stale class file
        from competency import priority as P
        copy.write_bytes(original + b"pair programming\ten\treview\tprocess\tany\tDEV:P27\tx\n")
        try:
            P.write(run)
        except ValueError as e:
            assert "not current" in str(e)
        else:
            raise AssertionError("scored on classes of another term list")
    finally:
        K.TERMS_DIR = saved


def test_a_support_process_family_is_labelled_as_excluded_by_the_cluster_audit():
    comps, units, support, groups = _units_and_support()
    groups = groups + [{"group_id": "g8", "status": K.SUPPORT_PROCESS_STATUS,
                        "label": "sprint", "n_postings": 2, "evidence_ids": ["e1", "e2"],
                        "members": [{"text": "Review code"}]}]
    out = K.compute(comps, units, groups, 6, support_rows=support)
    fam = out[K.OTHER]["support_process_families"]
    assert "cluster validity audit" in fam["excluded_by"] and "NOT by classes-v1" in fam["excluded_by"]
    assert "question 9" in fam["open_question"]
    by = {f["group_id"]: f["by_the_term_list"] for f in fam["items"]}
    assert by["g8"]["class"] == K.PROCESS and by["g9"]["class"] == K.CORE
    assert fam["n_proses_rekayasa_by_the_term_list"] == 1
    # reported only: the families stay out of the competency classes
    assert "g8" not in out["competencies"]


def _source_counts():
    from collections import Counter
    return Counter("DEV" if t.source == "DEV" else "DEV:" if t.source.startswith("DEV:")
                   else "quoted" for t in K.load_terms())


def test_the_counts_of_quoted_and_rendered_rows_are_stated_truly():
    c = _source_counts()
    n = sum(c.values())
    text = (K.TERMS_DIR / "SOURCES.md").read_text(encoding="utf-8")
    m = re.search(r"Of the (\d+) rows, (\d+) quote their source verbatim \(a bare code\), (\d+) "
                  r"are the developer's renderings \(`DEV:<code>`\) and (\d+) are the "
                  r"developer's own readings \(`DEV`\)", text)
    assert m, "the counts sentence is missing from SOURCES.md"
    assert tuple(map(int, m.groups())) == (n, c["quoted"], c["DEV:"], c["DEV"])
    pat = (r"(\d+) rows,? (\d+) quote a source word for word, (\d+) are the developer's "
           r"renderings and (\d+) the developer's own readings")
    for doc in (PROJECT_ROOT / "competency" / "README.md",
                PROJECT_ROOT / "docs" / "experiments" / "drafts" / "PREREG_priority_score_DRAFT.md"):
        found = re.findall(pat, _collapse(doc.read_text(encoding="utf-8")))
        assert found, doc.name
        assert all(tuple(map(int, f)) == (n, c["quoted"], c["DEV:"], c["DEV"]) for f in found)
    # a bare code means the term is in the passage word for word
    quoted = [t for t in K.load_terms() if t.source in SOURCE_CODES]
    assert all(t.language == "id" or t.term in {"code review", "version control",
                                                 "continuous integration",
                                                 "continuous deployment", "devops"}
               for t in quoted), [t.term for t in quoted]
    # CP858 places documentation in the core: it is the source of no process row
    assert not [t.term for t in K.load_terms()
                if t.kind == K.PROCESS_KIND and t.source.endswith("CP858")]


def test_the_pipeline_switch_is_off_by_default_and_adds_nothing_when_off():
    from competency import pipeline
    assert inspect.signature(pipeline.run).parameters["classes"].default is False
    src = inspect.getsource(pipeline.run)
    i_if = src.index("if classes:")
    assert all(m.start() > i_if for m in re.finditer(r'report\["classes"\]', src))
    assert "--classes" in inspect.getsource(pipeline.main)


def test_a_setting_other_than_the_default_needs_another_file_name():
    try:
        K.main(["--run", str(Path(tempfile.mkdtemp())), "--facet-on", "testing"])
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("an ablation setting overwrote the run's classes.json")


def _collapse(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def test_the_quotations_of_SOURCES_md_are_in_the_documents_at_the_place_given():
    text = (K.TERMS_DIR / "SOURCES.md").read_text(encoding="utf-8")
    rows = re.findall(r'^\| `(\w+)` \| ([^|]+) \| "(.+)" \|$', text, flags=re.M)
    assert {r[0] for r in rows} == SOURCE_CODES, sorted(r[0] for r in rows)
    checked = 0
    if PROPOSAL_TEXT.is_file():
        lines = PROPOSAL_TEXT.read_text(encoding="utf-8").splitlines()
        for code, where, quote in rows:
            m = re.search(r"line (\d+)", where)
            if code.startswith("P") and m:
                line = _collapse(lines[int(m.group(1)) - 1])
                assert _collapse(quote) in line, (code, quote[:60])
                checked += 1
    if CP_TEXT.is_file():
        pages = re.split(r"===== PAGE (\d+) =====", CP_TEXT.read_text(encoding="utf-8"))
        by_page = {int(pages[i]): _collapse(pages[i + 1]) for i in range(1, len(pages) - 1, 2)}
        for code, where, quote in rows:
            m = re.search(r"p\. (\d+)", where)
            if code.startswith("CP") and m:
                page = by_page[int(m.group(1))]
                for part in (p for p in quote.split("...") if p.strip()):
                    assert _collapse(part) in page, (code, part[:60])
                checked += 1
    if not checked:
        print("    (the local source texts are absent: only the table's form was checked)")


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
