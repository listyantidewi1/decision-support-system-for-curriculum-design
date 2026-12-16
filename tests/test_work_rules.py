"""Tests for the two work rules of the grouping (EXP-075): `attach_rare_by_work` (a phrase
that is in no family joins the family of the work it names) and
`verbs_of_one_process_are_one_word` (verbs of one cognitive process count as one word where
the same-work merge asks for a verb in common). Every sentence, phrase and posting here is
invented; the clusterer is a stand-in, so no model is loaded.

Run:  .venv-ml\\Scripts\\python.exe tests\\test_work_rules.py
"""
from __future__ import annotations

import dataclasses
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from competency import evidence as E                                         # noqa: E402
from competency import grouping as G                                         # noqa: E402
from competency.grouping import GroupingConfig, group_evidence               # noqa: E402
from fivetag.base import make_pred                                           # noqa: E402


def _build(rows):
    sents, preds, count = {}, {}, defaultdict(int)
    for p, text, spans in rows:
        sid = f"u-{p:016x}#{count[p]:03d}"
        count[p] += 1
        sents[sid] = {"text": text, "posting_id": f"u-{p:016x}"}
        preds[sid] = [make_pred(text, text.index(s), text.index(s) + len(s), tag)
                      for s, tag in spans]
    return E.build_evidence(preds, sents), len({r["posting_id"] for r in sents.values()})


def _clusterer(items, cfg):
    """One cluster per frequent phrase; no centre, so nothing is attached by embedding."""
    by = defaultdict(list)
    for it in items:
        by[it.key].append(it)
    return [SimpleNamespace(id=f"c_{k.replace(' ', '_')}", stream="hard_plus_knowledge", items=v,
                            summary_label=k, top_terms=[k], cohesion_score=0.9, n_items=len(v),
                            n_unique_jobs=len({i.posting_id for i in v}), n_skill_items=len(v),
                            n_knowledge_items=0)
            for k, v in sorted(by.items())], {"stand_in": True}


FREQUENT = [("Write unit tests", range(0, 5)), ("Develop dashboards", range(5, 10)),
            ("Build pipelines", range(10, 15)), ("Design pipelines", range(15, 20))]
RARE = {30: "Write thorough unit tests",          # the family's work and its modifier
        31: "Write integration tests",            # the same head, another modifier
        32: "Review unit tests",                  # the same work, another level
        33: "Develop applications",               # only a general noun
        34: "Develop dashboards for clients",     # a bare head, the family's own verb
        35: "Build dashboards for clients",       # a bare head, a verb of the same process
        36: "Design dashboards for clients"}      # a bare head, a verb of another process


def _rows(leave_out=()):
    rows = [(p, f"{phrase}.", [(phrase, "SH")]) for phrase, ps in FREQUENT for p in ps]
    rows += [(p, f"{phrase}.", [(phrase, "SH")]) for p, phrase in RARE.items()
             if p not in leave_out]
    return rows


def _run(leave_out=(), **switches):
    ev, n = _build(_rows(leave_out))
    cfg = GroupingConfig(core_min_postings=3, **switches)
    groups, report = group_evidence(ev, n, cfg, clusterer=_clusterer)
    where = {m["text"]: g.group_id for g in groups for m in g.members}
    return groups, report, where


def test_with_the_switches_off_no_rare_phrase_joins_and_nothing_is_reported():
    groups, report, where = _run()
    assert report["attach_by_work"] is None
    assert not any(phrase in where for phrase in RARE.values())
    assert report["later_switches"] == {"steady_first_stage": False,
                                        "attach_rare_by_work": False,
                                        "verbs_of_one_process_are_one_word": False,
                                        "rare_phrase_joins_its_line": False}
    assert report["grouping_version"] == G.GROUPING_VERSION


def test_a_rare_phrase_joins_the_family_of_the_work_it_names():
    groups, report, where = _run(attach_rare_by_work=True)
    tests = where["Write unit tests"]
    assert where["Write thorough unit tests"] == tests
    # another modifier, another level, a general noun: no family
    for phrase in ("Write integration tests", "Review unit tests", "Develop applications"):
        assert phrase not in where, phrase
    # a head without a leading modifier: only with a verb the family writes with it
    assert where["Develop dashboards for clients"] == where["Develop dashboards"]
    assert "Build dashboards for clients" not in where
    assert "Design dashboards for clients" not in where
    rep = report["attach_by_work"]
    assert rep["n_units_in_no_family"] == len(RARE) and rep["n_units_joined"] == 2
    assert rep["n_families_that_grew"] == 2
    assert sum(rep["units_by_outcome"].values()) == len(RARE)
    assert "joined_evidence_ids" not in rep          # no evidence id in a report
    joined = next(m for g in groups for m in g.members
                  if m["text"] == "Write thorough unit tests")
    assert joined["attached"] is True


def test_verbs_of_one_process_count_as_one_word_when_a_phrase_joins():
    _, report, where = _run(attach_rare_by_work=True, verbs_of_one_process_are_one_word=True)
    assert where["Build dashboards for clients"] == where["Develop dashboards"]
    assert "Design dashboards for clients" not in where     # create / planning
    assert report["attach_by_work"]["n_units_joined"] == 3


def test_where_a_phrase_joins_does_not_depend_on_the_other_phrases():
    _, _, whole = _run(attach_rare_by_work=True, verbs_of_one_process_are_one_word=True)
    for gone in RARE:
        _, _, rest = _run(leave_out=(gone,), attach_rare_by_work=True,
                          verbs_of_one_process_are_one_word=True)
        expected = {t: g for t, g in whole.items() if t != RARE[gone]}
        assert rest == expected, RARE[gone]


def _merge_rows():
    rows = []
    for phrase, ps in (("Develop dashboards", range(0, 5)), ("Build dashboards", range(5, 10)),
                       ("Design dashboards", range(10, 15))):
        rows += [(p, f"{phrase}.", [(phrase, "SH")]) for p in ps]
    return rows


def test_the_merge_joins_two_families_of_a_bare_head_only_through_verbs_of_one_process():
    ev, n = _build(_merge_rows())
    apart, rep = group_evidence(ev, n, GroupingConfig(), clusterer=_clusterer)
    assert len(apart) == 3
    assert rep["same_work_merge"]["n_families_kept_apart_for_no_word_in_common"] == 2
    cfg = GroupingConfig(verbs_of_one_process_are_one_word=True)
    joined, rep = group_evidence(ev, n, cfg, clusterer=_clusterer)
    texts = sorted(sorted(m["text"] for m in g.members) for g in joined)
    assert texts == [["Build dashboards", "Develop dashboards"], ["Design dashboards"]]
    merge = rep["same_work_merge"]
    assert merge["n_sets_joined_by_verbs_of_one_process"] == 1
    assert merge["sets"][0]["joined_by"] == "verbs of one cognitive process"


def test_the_process_of_a_verb_is_read_from_the_verb_table():
    assert G._verb_process("develop") == G._verb_process("build") == "create:producing"
    assert G._verb_process("design") == "create:planning"
    assert G._verb_process("no-such-verb") is None and G._verb_process(None) is None


def test_a_run_names_what_it_ran_with():
    base = GroupingConfig()
    steady = dataclasses.replace(base, steady_first_stage=True)
    full = dataclasses.replace(steady, attach_rare_by_work=True,
                               verbs_of_one_process_are_one_word=True)
    assert G.version_of(steady) == "grouping-v2.5"
    assert G.version_of(full) == G.GROUPING_VERSION_WORK == "grouping-v2.6"
    part = dataclasses.replace(steady, attach_rare_by_work=True)
    assert G.version_of(part) == "grouping-v2.4+steady-first-stage+attach-rare-by-work"
    assert G.version_of(dataclasses.replace(base, verbs_of_one_process_are_one_word=True)) == \
        "grouping-v2.4+verbs-of-one-process"


def test_the_two_rules_are_switches_that_are_off_by_default():
    cfg = GroupingConfig()
    assert cfg.attach_rare_by_work is False and cfg.verbs_of_one_process_are_one_word is False
    assert not set(G.LATER_SWITCHES) & set(G._SWITCHES)      # v1 is still "every switch off"


def test_an_object_that_is_only_a_joining_word_gives_no_object_and_no_crash():
    """The first trial run with `attach_rare_by_work` stopped in `structure.shared_objects`:
    a phrase attached by its work had an object chunk with no head word. Such a chunk names
    no object; the other rows are read as before."""
    from competency import structure as S
    rows = [("p1", ["build"], ["and"], False),
            ("p1", ["build"], ["web", "applications"], False),
            ("p2", ["develop"], ["web", "applications"], False)]
    assert S._gram(["and"], 1, False, True) is None
    got = S.shared_objects(rows, 2, S.StructureConfig())
    assert [(o["text"], o["n_postings"]) for o in got] == [("web applications", 2)]
    assert S.shared_objects(rows[:1], 1, S.StructureConfig()) == []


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
