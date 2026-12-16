"""Tests for the stricter join rule of EXP-077 (`GroupingConfig.rare_phrase_joins_its_line`,
`competency.structure.join_rare_to_lines`): a hard-skill phrase that is in no family joins
the LINE whose verb and object it writes, counts on that line only, and never changes a
statement. Every sentence, phrase and posting here is invented; the clusterer is a stand-in,
so no model is loaded.

Run:  .venv-ml\\Scripts\\python.exe tests\\test_line_join.py
"""
from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from competency import evidence as E                                         # noqa: E402
from competency import grouping as G                                         # noqa: E402
from competency import statement as ST                                       # noqa: E402
from competency import structure as S                                        # noqa: E402
from competency.grouping import GroupingConfig, group_evidence               # noqa: E402
from fivetag.base import make_pred                                           # noqa: E402

FAMILY = {"build rest apis": "rest_apis", "maintain rest apis": "rest_apis",
          "perform unit testing": "unit_testing"}
FREQUENT = [("Build REST APIs", range(0, 6)), ("Maintain REST APIs", range(6, 12)),
            ("Perform unit testing", range(12, 18))]
RARE = {30: "Build scalable REST APIs",           # the verb and the object of the create line
        31: "Build and maintain REST APIs",       # the verb and the object of both lines
        32: "Design and maintain REST APIs",      # the apply line's verb; not the create line's
        33: "Develop REST APIs",                  # the object with another verb
        34: "Build GraphQL APIs",                 # the verb with another object
        35: "Conduct unit testing",               # the work named by its noun
        36: "Automate unit testing",              # the same noun behind another verb
        37: "Conduct integration testing"}        # another object
BUILD, MAINTAIN, TESTING = "c_rest_apis@C6", "c_rest_apis@C3", "c_unit_testing@C5"


def _build(rows):
    sents, preds, count = {}, {}, defaultdict(int)
    for p, text, spans in rows:
        sid = f"u-{p:016x}#{count[p]:03d}"
        count[p] += 1
        sents[sid] = {"text": text, "posting_id": f"u-{p:016x}"}
        preds[sid] = [make_pred(text, text.index(s), text.index(s) + len(s), tag)
                      for s, tag in spans]
    return E.build_evidence(preds, sents), sents


def _clusterer(items, cfg):
    """The frequent phrases of one work are one cluster; no centre, so nothing is attached
    by embedding."""
    by = defaultdict(list)
    for it in items:
        by[FAMILY.get(it.key, it.key)].append(it)
    return [SimpleNamespace(id=f"c_{k.replace(' ', '_')}", stream="hard_plus_knowledge", items=v,
                            summary_label=k, top_terms=[k], cohesion_score=0.9, n_items=len(v),
                            n_unique_jobs=len({i.posting_id for i in v}), n_skill_items=len(v),
                            n_knowledge_items=0)
            for k, v in sorted(by.items())], {"stand_in": True}


def _rows(leave_out=()):
    rows = [(p, f"{phrase}.", [(phrase, "SH")]) for phrase, ps in FREQUENT for p in ps]
    rows += [(p, f"{phrase}.", [(phrase, "SH")]) for p, phrase in RARE.items()
             if p not in leave_out]
    return rows


def _lines(leave_out=()):
    ev, sents = _build(_rows(leave_out))
    n = len({r["posting_id"] for r in sents.values()})
    cfg = GroupingConfig(core_min_postings=3, rare_phrase_joins_its_line=True)
    groups, _ = group_evidence(ev, n, cfg, clusterer=_clusterer)
    S.annotate(groups, ev)
    parts, _ = S.split_by_level(groups, ev, n, cfg)
    return ev, n, cfg, groups, parts


def _joined(leave_out=()):
    ev, n, cfg, groups, parts = _lines(leave_out)
    families, lines, _, report = S.join_rare_to_lines(groups, parts, ev, n, cfg)
    where = defaultdict(set)
    for p in lines:
        for m in p.members:
            where[m["text"]].add(p.group_id)
    return families, parts, lines, report, where


def test_a_phrase_joins_only_the_lines_whose_verb_and_object_it_writes():
    _, _, _, report, where = _joined()
    assert where[RARE[30]] == {BUILD}
    assert where[RARE[31]] == {BUILD, MAINTAIN}
    # the old rule put a phrase on every level its verbs sit on: "design" is on the create
    # level, but the create line says "build", so the phrase is on the apply line only
    assert where[RARE[32]] == {MAINTAIN}
    assert where[RARE[35]] == {TESTING}
    for p in (33, 34, 36, 37):
        assert RARE[p] not in where, RARE[p]
    assert report["n_units_joined"] == 4 and report["n_lines_that_grew"] == 3
    assert report["n_units_joined_on_two_or_more_lines"] == 1
    assert "joined_evidence_ids" in report and len(report["joined_evidence_ids"]) == 4


def test_no_statement_changes_and_no_line_is_made():
    _, parts, lines, report, _ = _joined()
    before = {p.group_id: ST.deterministic_statement(p).text for p in parts}
    after = {p.group_id: ST.deterministic_statement(p).text for p in lines}
    assert before == after == {BUILD: "Build REST APIs", MAINTAIN: "Maintain REST APIs",
                               TESTING: "Perform unit testing"}
    assert report["lines_are_the_same"] is True
    assert {p.group_id: p.n_postings for p in lines} == {BUILD: 8, MAINTAIN: 8, TESTING: 7}


def test_the_family_holds_the_joined_phrases_and_marks_them():
    families, _, _, _, _ = _joined()
    api = next(g for g in families if g.group_id == "c_rest_apis")
    marked = {m["text"] for m in api.members if m["attached"]}
    assert marked == {RARE[30], RARE[31], RARE[32]}
    assert api.n_postings == 15


def test_where_a_phrase_goes_does_not_depend_on_another_loose_phrase():
    _, _, _, _, whole = _joined()
    for gone in RARE:
        _, _, _, _, rest = _joined(leave_out=(gone,))
        for p, phrase in RARE.items():
            if p != gone:
                assert rest.get(phrase, set()) == whole.get(phrase, set()), (gone, phrase)


def test_a_join_that_would_change_a_statement_is_undone():
    ev, n, cfg, groups, parts = _lines()
    real = ST.deterministic_statement

    def shifting(group, *a, **k):
        st = real(group, *a, **k)
        if group.group_id == BUILD and group.n_postings > 6:      # as if the object had changed
            st = dataclasses.replace(st, text="Build scalable REST APIs")
        return st
    ST.deterministic_statement = shifting
    try:
        _, lines, _, report = S.join_rare_to_lines(groups, parts, ev, n, cfg)
    finally:
        ST.deterministic_statement = real
    assert report["n_lines_whose_joins_were_undone_because_the_statement_would_change"] == 1
    assert report["rounds"] == 2
    by = {p.group_id: p for p in lines}
    assert by[BUILD].n_postings == 6 and real(by[BUILD]).text == "Build REST APIs"
    # the phrase that matched two lines stays on the one that kept its joins
    assert RARE[31] in {m["text"] for m in by[MAINTAIN].members}
    assert RARE[31] not in {m["text"] for m in by[BUILD].members}
    assert report["n_units_joined"] == 3 and report["n_units_that_matched_a_line"] == 4


def test_the_words_are_compared_without_case_plural_hyphen_and_language():
    assert S.match_words("RESTful APIs and back-end Services") == {"restful", "api", "backend",
                                                                  "service"}
    assert S.match_words("pengujian aplikasi") == S.match_words("Application testing")
    assert S.match_words("of the and") == frozenset()


def test_it_is_a_switch_that_is_off_by_default_and_never_on_with_the_older_join():
    cfg = GroupingConfig()
    assert cfg.rare_phrase_joins_its_line is False
    assert "rare_phrase_joins_its_line" in G.LATER_SWITCHES
    ev, sents = _build(_rows())
    both = GroupingConfig(core_min_postings=3, attach_rare_by_work=True,
                          rare_phrase_joins_its_line=True)
    try:
        group_evidence(ev, 26, both, clusterer=_clusterer)
    except ValueError as exc:
        assert "never both" in str(exc)
    else:
        raise AssertionError("both join rules were accepted together")


def test_a_run_names_the_switch_and_the_older_versions_keep_their_names():
    steady = GroupingConfig(steady_first_stage=True)
    chosen = dataclasses.replace(steady, verbs_of_one_process_are_one_word=True)
    line = dataclasses.replace(chosen, rare_phrase_joins_its_line=True)
    assert G.version_of(steady) == "grouping-v2.5"
    assert G.version_of(chosen) == "grouping-v2.4+steady-first-stage+verbs-of-one-process"
    assert G.version_of(line) == ("grouping-v2.4+steady-first-stage+verbs-of-one-process"
                                  "+rare-joins-its-line")
    work = dataclasses.replace(chosen, attach_rare_by_work=True)
    assert G.version_of(work) == "grouping-v2.6"


def test_the_chain_reports_the_join_and_without_the_switch_nothing_joins():
    from competency.pipeline import run
    ev, sents = _build(_rows())
    common = dict(evidence_source="test", mapping=False, clusterer=_clusterer,
                  log=lambda *_: None)
    with tempfile.TemporaryDirectory() as tmp:
        off = run(ev, sents, Path(tmp) / "off", **common,
                  grouping_cfg=GroupingConfig(core_min_postings=3))
        on = run(ev, sents, Path(tmp) / "on", **common,
                 grouping_cfg=GroupingConfig(core_min_postings=3,
                                             rare_phrase_joins_its_line=True))
        read = lambda r: {c["competency_id"]: c for c in json.loads(                 # noqa: E731
            (Path(r["out_dir"]) / "competencies.json").read_text(encoding="utf-8"))}
        a, b = read(off), read(on)
        rep_off = json.loads((Path(off["out_dir"]) / "report.json").read_text(encoding="utf-8"))
        rep_on = json.loads((Path(on["out_dir"]) / "report.json").read_text(encoding="utf-8"))
    assert set(a) == set(b)
    assert {k: c["statement"]["text"] for k, c in a.items()} == \
        {k: c["statement"]["text"] for k, c in b.items()}
    assert {k: c["n_postings"] for k, c in a.items()} == {
        "comp-" + BUILD: 6, "comp-" + MAINTAIN: 6, "comp-" + TESTING: 6}
    assert {k: c["n_postings"] for k, c in b.items()} == {
        "comp-" + BUILD: 8, "comp-" + MAINTAIN: 8, "comp-" + TESTING: 7}
    assert rep_off["grouping"]["later_switches"]["rare_phrase_joins_its_line"] is False
    assert rep_on["grouping"]["later_switches"]["rare_phrase_joins_its_line"] is True
    assert rep_on["grouping"]["grouping_version"].endswith("+rare-joins-its-line")
    found = json.dumps(rep_on)
    assert '"n_units_joined": 4' in found and "joined_evidence_ids" not in found
    assert '"rare_phrase_joins_its_line": null' in json.dumps(rep_off)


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
