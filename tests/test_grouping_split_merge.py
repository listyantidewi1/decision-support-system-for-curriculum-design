"""Tests for grouping-v2 (EXP-038): the work a hard-skill phrase names, the catch-all
check, the split of a catch-all, the same-work merge, and the size flag yielding to one
work. Every sentence, phrase and posting here is invented.

Run:  .venv-ml\\Scripts\\python.exe tests\\test_grouping_split_merge.py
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

from competency import VALID                                                 # noqa: E402
from competency import evidence as E                                         # noqa: E402
from competency import grouping as G                                         # noqa: E402
from competency.grouping import GroupingConfig, WorkKey, group_evidence      # noqa: E402
from fivetag.base import make_pred                                           # noqa: E402

OFF = dict(catch_all_audit=False, one_work_overrides_size=False, split_catch_alls=False,
           merge_same_work=False)


def _build(rows):
    """rows: (posting number, sentence, [(span, tag), ...]) -> (evidence, n_postings)."""
    sents, preds, count = {}, {}, defaultdict(int)
    for p, text, spans in rows:
        sid = f"u-{p:016x}#{count[p]:03d}"
        count[p] += 1
        sents[sid] = {"text": text, "posting_id": f"u-{p:016x}"}
        preds[sid] = [make_pred(text, text.index(s), text.index(s) + len(s), tag)
                      for s, tag in spans]
    return E.build_evidence(preds, sents), len({r["posting_id"] for r in sents.values()})


def _clusterer(assign, cohesion=None):
    """A stand-in clusterer: `assign(phrase) -> cluster id`; `cohesion`: id -> score. Its
    clusters carry the counts the real clusterer's do (items, postings, skill/knowledge)."""
    def run(items, cfg):
        by = defaultdict(list)
        for it in items:
            by[assign(it.text)].append(it)
        return [SimpleNamespace(id=k, stream="hard_plus_knowledge", items=v, summary_label=k,
                                top_terms=[k], cohesion_score=(cohesion or {}).get(k, 0.9),
                                n_items=len(v), n_unique_jobs=len({i.posting_id for i in v}),
                                n_skill_items=len(v), n_knowledge_items=0)
                for k, v in sorted(by.items())], {"stand_in": True}
    return run


def _posting(n):
    return f"u-{n:016x}"


# --------------------------------------------------------------- the work of a phrase
def _reader_corpus():
    rows = []
    for p in range(0, 3):          # Golang is asked for with backend services
        rows.append((p, "Build backend services in Golang.",
                     [("Build backend services", "SH"), ("Golang", "TT")]))
    for p in range(3, 6):          # Kotlin with mobile applications
        rows.append((p, "Develop mobile applications in Kotlin.",
                     [("Develop mobile applications", "SH"), ("Kotlin", "TT")]))
    rows.append((6, "PHP development is a plus.", [("PHP development", "SH"), ("PHP", "TT")]))
    rows.append((7, "We use PHP daily.", [("PHP", "TT")]))
    return _build(rows)[0]


def test_the_work_a_phrase_names():
    cfg = GroupingConfig(tool_area_min_postings=2)
    r = G.WorkReader(_reader_corpus(), cfg)
    k = r.key
    # the head of the object, with the verb, quality words and general nouns left out
    assert k("Develop scalable backend services") == WorkKey("object", "backend")
    assert k("maintain the web applications") == WorkKey("object", "web")
    assert k("design RESTful APIs") == WorkKey("object", "api")
    # only a general noun: the general noun, in English whatever the language
    assert k("develop applications") == k("mengembangkan aplikasi") == WorkKey("general",
                                                                               "application")
    # a noun made from a verb as the whole object names that work, in both languages
    assert k("create technical documentation") == k("membuat dokumentasi teknis") == \
        WorkKey("work", "document")
    # ... but before an English noun made from a verb it only says which
    assert k("integration testing") == WorkKey("object", "integration")
    assert k("unit testing") == WorkKey("object", "unit")
    # a verb that names specific work, with a general object
    assert k("troubleshoot issues") == WorkKey("work", "troubleshoot")
    # a noun made from a verb, standing alone
    assert k("programming") == k("pemrograman") == WorkKey("work", "program")
    # a tool named alone takes the area the corpus asks for with that tool
    assert k("Golang development") == WorkKey("object", "backend")
    assert k("Kotlin development") == WorkKey("object", "mobile")
    assert r.areas["golang"] == WorkKey("object", "backend")
    # a tool with no area stays a tool; a general verb with nothing after it names nothing
    assert k("PHP development") == WorkKey("tool", "php")
    assert k("Develop") == G.NO_WORK
    # the modifier most postings write is kept for the merge ("TEST plans")
    reading = r._reading("write test plans")
    assert reading[0] == WorkKey("object", "plan") and reading[-1] == "test"
    rep = r.report()["tool_areas"]
    assert rep["source"] == "corpus" and rep["n_tools_with_an_area"] == 2


def test_one_spelling_for_a_head():
    n = G._norm_word
    assert n("front-end") == n("frontend") == "frontend"
    assert n("APIs") == "api" and n("technologies") == "technology"
    assert n("processes") == "process" and n("analysis") == "analysis"
    assert n("DevOps") == "devops" and n("apps") == n("app") == "application"
    assert n("fitur-fitur") == "fitur"


def test_the_area_of_a_tool_can_come_from_onet():
    ev = _build([(0, "PHP development is a plus.", [("PHP development", "SH"), ("PHP", "TT")]),
                 (1, "PHP and more.", [("PHP", "TT")])])[0]
    r = G.WorkReader(ev, GroupingConfig(tool_area_source="onet"))
    assert r.key("PHP development") == WorkKey("area", "Web platform development software")
    none = G.WorkReader(ev, GroupingConfig(tool_area_source="none"))
    assert none.key("PHP development") == WorkKey("tool", "php")
    try:
        G.WorkReader(ev, GroupingConfig(tool_area_source="guess"))
        raise AssertionError("an unknown area source was accepted")
    except ValueError:
        pass


# ---------------------------------------------------------------- the catch-all check
def _catch_all_rows(start=0):
    """One family held together by the verb 'develop': ten works, two postings each."""
    works = ["plugins", "animations", "chatbots", "games", "dashboards", "widgets", "drivers",
             "kiosks", "simulators", "emulators"]
    rows, p = [], start
    for w in works:
        for _ in range(2):
            rows.append((p, f"Develop {w} for clients.", [(f"Develop {w}", "SH")]))
            p += 1
    return rows


def test_a_catch_all_is_perlu_dipecah_and_one_work_stays_valid():
    rows = _catch_all_rows()
    rows += [(100 + i, "Design REST APIs.", [("Design REST APIs", "SH")]) for i in range(12)]
    ev, n = _build(rows)
    cfg = GroupingConfig(catch_all_min_postings=10, split_catch_alls=False)
    groups, rep = group_evidence(ev, n, cfg, clusterer=_clusterer(
        lambda t: "apis" if "REST" in t else "develop"))
    by = {g.group_id: g for g in groups}
    mixed, api = by["develop"], by["apis"]
    assert mixed.work_profile["catch_all"] is True and mixed.work_profile["share"] == 0.1
    assert mixed.status == "perlu_dipecah" and "catch_all" in mixed.status_flags
    assert mixed.work_profile["held_by"]["verb"] == {"text": "develop", "share": 1.0}
    assert api.status == VALID and api.work_profile == {**api.work_profile, "main": "api",
                                                         "share": 1.0, "catch_all": False}
    c = rep["catch_all"]
    assert c["n_catch_alls"] == 1 and c["n_postings_in_catch_alls"] == 20
    assert c["catch_alls"][0]["group_id"] == "develop" and c["max_share"] == 0.5
    # too few postings to judge (10 of the default 20): not judged at all
    ev10, n10 = _build(_catch_all_rows()[:10])
    small, _ = group_evidence(ev10, n10, GroupingConfig(split_catch_alls=False),
                              clusterer=_clusterer(lambda t: "develop"))
    assert small[0].work_profile["catch_all"] is None and small[0].status == VALID
    assert small[0].work_profile["share"] == 0.2
    # the switch off: the earlier audit alone
    off, rep_off = group_evidence(ev, n, dataclasses.replace(cfg, catch_all_audit=False),
                                  clusterer=_clusterer(lambda t: "apis" if "REST" in t
                                                       else "develop"))
    assert {g.group_id: g.status for g in off}["develop"] == VALID


def test_a_family_of_one_work_is_not_split_for_its_number_of_phrases():
    # 36 distinct phrases, one work: the earlier audit says "too large"
    rows = [(i, f"Build REST APIs for domain {i}.", [(f"Build REST APIs for domain {i}", "SH")])
            for i in range(36)]
    ev, n = _build(rows)
    one = _clusterer(lambda t: "apis")
    (g,), rep = group_evidence(ev, n, GroupingConfig(), clusterer=one)
    assert g.work_profile["main"] == "api" and g.work_profile["share"] == 1.0
    assert g.status == VALID and "large_cluster" in g.status_flags
    assert "one_work_despite_size" in g.status_flags
    assert rep["catch_all"]["n_one_work_despite_size"] == 1
    (old,), _ = group_evidence(ev, n, GroupingConfig(one_work_overrides_size=False), clusterer=one)
    assert old.status == "perlu_dipecah" and old.status_flags == ["large_cluster"]


# ------------------------------------------------------------------------- the split
def _split_rows():
    rows = []
    for p in range(0, 4):
        rows.append((p, "Develop web applications for shops.",
                     [("Develop web applications", "SH")]))
    for p in range(4, 8):
        rows.append((p, "Plugin development for editors.", [("Plugin development", "SH")]))
    for p in range(8, 11):
        rows.append((p, "Golang development is needed.", [("Golang development", "SH"),
                                                            ("Golang", "TT")]))
    for p, w in zip(range(11, 15), ["animations", "chatbots", "kiosks", "widgets"]):
        rows.append((p, f"Create {w} quickly.", [(f"Create {w}", "SH")]))
    # elsewhere in the corpus: Golang with backend services (its area), in its own family
    for p in range(20, 24):
        rows.append((p, "Develop backend services in Golang.",
                     [("Develop backend services", "SH"), ("Golang", "TT")]))
    return rows


SPLIT_CFG = GroupingConfig(catch_all_max_share=0.3, catch_all_min_postings=10,
                           split_min_part_postings=3, split_min_part_posting_groups=2,
                           tool_area_min_postings=2)


def _split_assign(t):
    return "cluster_h0002" if t.startswith("Develop backend") else "cluster_h0001"


def test_a_catch_all_is_split_by_the_work_its_phrases_name():
    ev, n = _build(_split_rows())
    keep: dict = {}
    groups, rep = group_evidence(ev, n, dataclasses.replace(SPLIT_CFG, merge_same_work=False),
                                 clusterer=_clusterer(_split_assign), keep_clusters=keep)
    by = {g.group_id: g for g in groups}
    assert set(by) == {"cluster_h0001", "cluster_h0001.web", "cluster_h0001.plugin",
                       "cluster_h0001.backend", "cluster_h0002"}
    web, plugin, backend = (by[f"cluster_h0001.{w}"] for w in ("web", "plugin", "backend"))
    assert (web.n_postings, plugin.n_postings, backend.n_postings) == (4, 4, 3)
    assert web.split_from == plugin.split_from == "cluster_h0001"
    assert {web.status, plugin.status, backend.status} == {VALID}
    # "Golang development" names only a tool: it went to the part of the tool's area
    assert {m["text"] for m in backend.members} == {"Golang development"}
    # what is left keeps the family's id and stays "perlu_dipecah"
    rest = by["cluster_h0001"]
    assert rest.n_postings == 4 and rest.status == "perlu_dipecah"
    assert "catch_all_remainder" in rest.status_flags
    assert sorted(rest.split_into) == ["cluster_h0001.backend", "cluster_h0001.plugin",
                                       "cluster_h0001.web"]
    s = rep["split"]
    assert (s["n_families_split"], s["n_parts"]) == (1, 3)
    assert s["families"][0]["remainder"] == {"group_id": "cluster_h0001", "n_postings": 4,
                                             "n_evidence": 4}
    assert rep["work_status_after"]["n_remainders"] == 1
    assert rep["work_status_after"]["n_parts_of_catch_alls"] == 3
    # every count of a part is counted again from its own evidence
    assert web.share_of_postings == 4 / n and set(web.tag_counts) == {"SH"}
    # the v2 generator bridge: the remainder gets a cluster holding exactly its items; a
    # part is left out, its cohesion was never measured (the prompt states the cohesion)
    assert set(keep) == {"cluster_h0001", "cluster_h0002"}
    assert {it.evidence_id for it in keep["cluster_h0001"].items} == set(rest.evidence_ids)
    assert keep["cluster_h0001"].n_items == len(rest.evidence_ids)
    assert rep["work_status_after"]["n_parts_left_out_of_the_generator_bridge"] == 3


def test_a_work_written_by_one_employer_template_does_not_stand_alone():
    ev, n = _build(_split_rows())
    one_voice = {_posting(p): "employer-A" for p in range(4, 8)}      # the plugin postings
    groups, rep = group_evidence(ev, n, dataclasses.replace(SPLIT_CFG, merge_same_work=False),
                                 clusterer=_clusterer(_split_assign), posting_group=one_voice)
    ids = {g.group_id for g in groups}
    assert "cluster_h0001.plugin" not in ids and "cluster_h0001.web" in ids
    rest = next(g for g in groups if g.group_id == "cluster_h0001")
    assert "Plugin development" in {m["text"] for m in rest.members}


def test_split_off_leaves_the_catch_all_whole():
    ev, n = _build(_split_rows())
    groups, rep = group_evidence(ev, n, dataclasses.replace(SPLIT_CFG, split_catch_alls=False,
                                                            merge_same_work=False),
                                 clusterer=_clusterer(_split_assign))
    whole = next(g for g in groups if g.group_id == "cluster_h0001")
    assert whole.n_postings == 15 and whole.status == "perlu_dipecah" and not whole.split_into
    assert rep["split"] is None and rep["catch_all"]["n_catch_alls"] == 1


# ---------------------------------------------------------------- the same-work merge
def test_a_part_joins_the_family_of_its_work():
    ev, n = _build(_split_rows())
    groups, rep = group_evidence(ev, n, SPLIT_CFG, clusterer=_clusterer(_split_assign))
    by = {g.group_id: g for g in groups}
    assert "cluster_h0001.backend" not in by
    backend = by["cluster_h0002"]
    assert backend.merged_from == ["cluster_h0001.backend"] and backend.n_postings == 7
    assert {m["text"] for m in backend.members} == {"Develop backend services",
                                                    "Golang development"}
    m = rep["same_work_merge"]
    assert m["n_merged_sets"] == 1 and m["n_parts_of_catch_alls_merged_into_a_family"] == 1
    assert m["sets"][0]["work"] == "backend" and m["sets"][0]["kept"] == "cluster_h0002"
    # "backend" stands without a leading modifier: the two are joined by the verb they share
    assert m["sets"][0]["joined_by"] == "a verb or general noun in common"
    assert m["sets"][0]["words_in_common"] == ["verb: develop"]
    # the remainder names where its parts are now: the backend part is in cluster_h0002
    rest = by["cluster_h0001"]
    assert rest.split_into == ["cluster_h0001.plugin", "cluster_h0001.web", "cluster_h0002"]


def _merge_rows():
    rows = []
    for p in range(0, 4):
        rows.append((p, "Develop mobile applications for Android and iOS.",
                     [("Develop mobile applications", "SH"), ("Android", "TT"), ("iOS", "TT")]))
    for p in range(10, 13):
        rows.append((p, "Android development for retail.", [("Android development", "SH"),
                                                             ("Android", "TT")]))
    for p in range(13, 15):
        rows.append((p, "Develop iOS applications for banks.", [("Develop iOS applications", "SH"),
                                                                ("iOS", "TT")]))
    for p in range(20, 24):
        rows.append((p, "Create technical documentation.",
                     [("Create technical documentation", "SH")]))
    for p in range(24, 26):
        rows.append((p, "Membuat dokumentasi teknis.", [("Membuat dokumentasi teknis", "SH")]))
    for p in range(30, 33):
        rows.append((p, "Develop REST APIs.", [("Develop REST APIs", "SH")]))
    for p in range(33, 36):
        rows.append((p, "Integrate REST APIs.", [("Integrate REST APIs", "SH")]))
    return rows


def _merge_assign(t):
    return {"Develop mobile applications": "mobile", "Android development": "android",
            "Develop iOS applications": "ios", "Create technical documentation": "doc_en",
            "Membuat dokumentasi teknis": "doc_id", "Develop REST APIs": "rest_dev",
            "Integrate REST APIs": "rest_int"}[t]


def test_families_that_differ_only_by_tools_or_language_are_one_family():
    ev, n = _build(_merge_rows())
    cfg = GroupingConfig(tool_area_min_postings=2)
    groups, rep = group_evidence(ev, n, cfg, clusterer=_clusterer(_merge_assign))
    by = {g.group_id: g for g in groups}
    # Android and iOS development read as the area of their tools: mobile applications
    assert set(by) == {"mobile", "doc_en", "rest_dev", "rest_int"}
    mobile = by["mobile"]
    assert sorted(mobile.merged_from) == ["android", "ios"] and mobile.n_postings == 9
    assert {t["text"] for t in mobile.technologies} >= {"Android", "iOS"}   # tools stay listed
    # English and Indonesian: one family
    assert by["doc_en"].merged_from == ["doc_id"] and by["doc_en"].n_postings == 6
    # "develop REST APIs" (create) and "integrate REST APIs" (apply) share no level
    assert by["rest_dev"].n_postings == by["rest_int"].n_postings == 3
    assert all(g.status == VALID for g in groups)
    sets = {s["work"]: s for s in rep["same_work_merge"]["sets"]}
    assert set(sets) == {"mobile", "work: document"}
    assert sets["mobile"]["n_postings_after"] == 9
    # the switch off: seven families
    off, rep_off = group_evidence(ev, n, dataclasses.replace(cfg, merge_same_work=False),
                                  clusterer=_clusterer(_merge_assign))
    assert len(off) == 7 and rep_off["same_work_merge"] is None


def test_a_general_object_merges_only_when_allowed_and_a_catch_all_never():
    rows = [(p, "Develop applications.", [("Develop applications", "SH")]) for p in range(4)]
    rows += [(p, "Mengembangkan aplikasi.", [("Mengembangkan aplikasi", "SH")])
             for p in range(4, 7)]
    ev, n = _build(rows)

    def assign(t):
        return "en" if t.startswith("Develop") else "id"
    merged, _ = group_evidence(ev, n, GroupingConfig(), clusterer=_clusterer(assign))
    assert len(merged) == 1 and merged[0].n_postings == 7
    apart, _ = group_evidence(ev, n, GroupingConfig(merge_general_objects=False),
                              clusterer=_clusterer(assign))
    assert len(apart) == 2
    # a catch-all whose most common work is "plugin" is never merged into the plugin family
    rows = _catch_all_rows() + [(200 + i, "Develop plugins.", [("Develop plugins", "SH")])
                                for i in range(6)]
    ev, n = _build(rows)
    groups, rep = group_evidence(ev, n, GroupingConfig(catch_all_min_postings=10,
                                                       split_catch_alls=False),
                                 clusterer=_clusterer(lambda t: "plug" if t == "Develop plugins"
                                                      else "mixed"))
    by = {g.group_id: g for g in groups}
    assert set(by) == {"plug", "mixed"} and by["mixed"].status == "perlu_dipecah"
    assert by["plug"].merged_from == [] and rep["same_work_merge"]["n_merged_sets"] == 0


# ------------------------------------------------------------- general nouns, reading
def test_a_general_noun_is_the_work_of_a_family_only_when_most_postings_say_it():
    # "develop applications" in 8 of 20 postings (40%), six other works in the rest
    def rows_with(first):
        rows = [(p, f"{first} for clients.", [(first, "SH")]) for p in range(8)]
        p = 8
        for w in ["plugins", "animations", "chatbots", "games", "dashboards", "widgets"]:
            for _ in range(2):
                rows.append((p, f"Build {w} quickly.", [(f"Build {w}", "SH")]))
                p += 1
        return _build(rows)
    one = _clusterer(lambda t: "mixed")
    # the bars of v2 to v2.3: a quarter for a specific work, half for a general noun
    cfg = GroupingConfig(catch_all_max_share=0.25, catch_all_min_postings=10,
                         split_catch_alls=False, merge_same_work=False)
    ev, n = rows_with("Develop applications")
    (g,), rep = group_evidence(ev, n, cfg, clusterer=one)
    p = g.work_profile
    assert (p["kind"], p["main"], p["share"]) == ("general", "application", 0.4)
    assert p["catch_all"] is True and p["catch_all_rule"] == "general_noun_share"
    assert g.status == "perlu_dipecah" and "catch_all" in g.status_flags
    assert rep["catch_all"]["n_catch_alls_by_rule"] == {"general_noun_share": 1}
    assert rep["catch_all"]["catch_alls"][0]["rule"] == "general_noun_share"
    # the same share for a specific work makes it the family's work
    ev_w, n_w = rows_with("Develop web applications")
    (w,), _ = group_evidence(ev_w, n_w, cfg, clusterer=one)
    assert w.work_profile["main"] == "web" and w.work_profile["catch_all"] is False
    assert w.status == VALID
    # the bar of a general noun lowered to that of any work: one work again
    (g2,), _ = group_evidence(ev, n, dataclasses.replace(cfg, catch_all_general_min_share=0.25),
                              clusterer=one)
    assert g2.work_profile["catch_all"] is False and g2.status == VALID
    # v2.4 (EXP-043): one bar for every work, a majority. The specific work named by 40%
    # of the postings is no longer the family's one work
    now = dataclasses.replace(cfg, catch_all_max_share=GroupingConfig().catch_all_max_share)
    (w4,), rep4 = group_evidence(ev_w, n_w, now, clusterer=one)
    assert w4.work_profile["catch_all"] is True and w4.status == "perlu_dipecah"
    assert w4.work_profile["catch_all_rule"] == "main_work_share"
    assert rep4["catch_all"]["max_share"] == 0.5


def test_phrases_that_name_only_general_words_stay_in_the_remainder():
    rows = _catch_all_rows() + [(300 + i, "Develop applications for clients.",
                                 [("Develop applications", "SH")]) for i in range(10)]
    ev, n = _build(rows)
    cfg = GroupingConfig(catch_all_min_postings=10, split_min_part_postings=2,
                         split_min_part_posting_groups=2, merge_same_work=False)
    groups, rep = group_evidence(ev, n, cfg, clusterer=_clusterer(lambda t: "mixed"))
    by = {g.group_id: g for g in groups}
    rest = by["mixed"]
    # ten specific works became parts; "develop applications" names no work: it stays
    assert len(rest.split_into) == 10 and "mixed.plugin" in by
    assert {m["text"] for m in rest.members} == {"Develop applications"}
    assert not any("application" in gid for gid in by) and rest.status == "perlu_dipecah"
    assert rep["split"]["families"][0]["remainder"]["n_postings"] == 10


def test_a_general_noun_joins_families_only_with_the_same_verb():
    rows = [(p, "Develop applications.", [("Develop applications", "SH")]) for p in range(4)]
    rows += [(p, "Mengembangkan aplikasi.", [("Mengembangkan aplikasi", "SH")])
             for p in range(4, 7)]
    rows += [(p, "Design applications.", [("Design applications", "SH")]) for p in range(7, 10)]
    ev, n = _build(rows)
    names = {"Develop applications": "en", "Mengembangkan aplikasi": "id",
             "Design applications": "design"}
    groups, rep = group_evidence(ev, n, GroupingConfig(), clusterer=_clusterer(names.get))
    by = {g.group_id: g for g in groups}
    # same verb, two languages: one family; same noun, another verb of the same level: not
    assert set(by) == {"en", "design"} and by["en"].merged_from == ["id"]
    assert by["en"].work_profile["compound"] == "general: develop application"
    assert by["design"].work_profile["compound"] == "general: design application"
    # a merge on a general noun is reported in its own block (the researcher's decision on
    # it is open), apart from the merges on a specific work
    m = rep["same_work_merge"]
    assert m["sets"] == [] and m["n_merged_sets_by_kind"] == {"general": 1}
    assert [s["work"] for s in m["general_noun_sets"]] == ["general: develop application"]
    assert m["n_postings_in_general_noun_sets"] == 7
    # no verb used by more than half of the postings: the noun alone is not a work to merge on
    rows = [(p, "Develop applications.", [("Develop applications", "SH")]) for p in range(2)]
    rows += [(p, "Build applications.", [("Build applications", "SH")]) for p in range(2, 4)]
    rows += [(p, "Mengembangkan aplikasi.", [("Mengembangkan aplikasi", "SH")])
             for p in range(4, 7)]
    ev, n = _build(rows)
    groups, rep = group_evidence(ev, n, GroupingConfig(), clusterer=_clusterer(
        lambda t: "id" if t.startswith("Meng") else "mix"))
    by = {g.group_id: g for g in groups}
    assert set(by) == {"mix", "id"} and by["mix"].work_profile["compound"] is None
    assert rep["same_work_merge"]["n_merged_sets"] == 0


def test_reading_leaves_out_adverbs_and_manner_words_and_reads_compound_adjectives():
    r = G.WorkReader(_reader_corpus(), GroupingConfig(tool_area_min_postings=2))
    k = r.key
    # an adverb, a particle or a word of time says how or when, not what
    assert k("scale globally") == k("scale up") == k("build next") == G.NO_WORK
    assert k("rapid development") == k("continuous development") == WorkKey("general",
                                                                            "development")
    # how thoroughly is not what: "thorough testing" is testing, "proper documentation" is
    # documenting
    assert k("perform thorough testing") == k("perform testing") == WorkKey("work", "test")
    assert k("write proper documentation") == WorkKey("work", "document")
    # "X-based", "X-powered", "X-level": X is the area of the work
    assert k("building LLM-powered applications") == WorkKey("object", "llm")
    assert k("design enterprise-level systems") == WorkKey("object", "enterprise")
    assert G._norm_word("cloud-based") == "cloud"
    # an acronym that ends in s is not a plural
    assert k("SaaS development") == k("develop SaaS products") == WorkKey("object", "saas")
    assert k("full-stack development") == WorkKey("object", "fullstack")


def test_the_domain_count_flag_yields_to_one_work():
    # one work (REST APIs) whose phrases touch five of the audit's domain word lists
    rows, p = [], 0
    for tail in ["for cloud services", "for mobile clients", "for data platforms",
                 "with security controls"]:
        for _ in range(5):
            rows.append((p, f"Design REST APIs {tail}.", [(f"Design REST APIs {tail}", "SH")]))
            p += 1
    ev, n = _build(rows)
    one = _clusterer(lambda t: "apis")
    (g,), rep = group_evidence(ev, n, GroupingConfig(), clusterer=one)
    assert g.work_profile["main"] == "api" and g.work_profile["catch_all"] is False
    assert "many_domain_families" in g.status_flags and g.status == VALID
    assert "one_work_despite_size" in g.status_flags
    (old,), _ = group_evidence(ev, n, GroupingConfig(one_work_overrides_size=False),
                               clusterer=one)
    assert old.status == "perlu_dipecah" and old.status_flags == ["many_domain_families"]


def test_a_merged_family_keeps_the_cohesion_that_was_measured():
    # the part cut from the catch-all carries its family's cohesion (0.4), which was not
    # measured on the part; the family it joins was measured (0.9)
    ev, n = _build(_split_rows())
    groups, _ = group_evidence(ev, n, SPLIT_CFG, clusterer=_clusterer(
        _split_assign, {"cluster_h0001": 0.4, "cluster_h0002": 0.9}))
    backend = next(g for g in groups if g.group_id == "cluster_h0002")
    assert backend.merged_from == ["cluster_h0001.backend"] and backend.cohesion == 0.9
    part = next(g for g in groups if g.group_id == "cluster_h0001.web")
    assert part.cohesion == 0.4 and part.status == VALID      # not judged on it


# ---------------------------------------------------------------- switches and report
def test_every_switch_off_is_grouping_v1():
    ev, n = _build(_split_rows())
    groups, rep = group_evidence(ev, n, GroupingConfig(**OFF), clusterer=_clusterer(_split_assign))
    assert [g.group_id for g in groups] == ["cluster_h0001", "cluster_h0002"]
    assert all(g.work_profile == {} and not g.split_from and not g.split_into for g in groups)
    assert {g.status for g in groups} == {VALID}            # the catch-all is not seen
    for key in ("catch_all", "split", "same_work_merge", "work_reading"):
        assert rep[key] is None
    assert "work_status_after" not in rep
    # the report says what ran: grouping-v1, and the switches it ran with
    assert rep["grouping_version"] == G.GROUPING_V1 == "grouping-v1"
    assert rep["switches"] == {**OFF, "merge_general_objects": True,
                               "general_work_takes_tool_area": True}


def test_the_split_needs_the_catch_all_check():
    # with the check off nothing is a catch-all, so nothing is split, although the measure
    # (still shown in the report) would find one
    ev, n = _build(_split_rows())
    cfg = dataclasses.replace(SPLIT_CFG, catch_all_audit=False, merge_same_work=False)
    groups, rep = group_evidence(ev, n, cfg, clusterer=_clusterer(_split_assign))
    assert [g.group_id for g in groups] == ["cluster_h0001", "cluster_h0002"]
    assert next(g for g in groups if g.group_id == "cluster_h0001").status == VALID
    assert rep["catch_all"]["n_catch_alls"] == 1 and rep["catch_all"]["acted"] is False
    assert rep["split"]["acted"] is False and rep["split"]["n_catch_alls_seen"] == 0
    assert rep["grouping_version"] == G.GROUPING_VERSION
    assert rep["switches"]["catch_all_audit"] is False and rep["switches"]["split_catch_alls"]


def test_the_report_and_the_groups_record_each_step():
    ev, n = _build(_split_rows())
    groups, rep = group_evidence(ev, n, SPLIT_CFG, clusterer=_clusterer(_split_assign))
    assert (rep["grouping_version"] == G.GROUPING_VERSION == GroupingConfig().version
            == "grouping-v2.4")
    assert rep["status_before_split_and_merge"] == {"perlu_dipecah": 1, VALID: 1}
    # the tool -> area table names tools: the report counts it, the groups hold it
    assert rep["work_reading"]["tool_areas"]["n_tools_by_area"] == {"backend": 1}
    backend = next(g for g in groups if g.group_id == "cluster_h0002")
    assert backend.work_profile["tools_read_as_their_area"] == [
        {"tool": "golang", "area": "backend", "n_postings": 3}]
    d = next(g for g in groups if g.group_id == "cluster_h0001.web").to_dict()
    assert d["split_from"] == "cluster_h0001" and d["work_profile"]["main"] == "web"
    assert d["work_profile"]["levels"] == {"create": 1.0}
    # what made the work keys is recorded with the run
    dep = rep["work_reading"]["depends_on"]
    assert dep["reading_version"] == "deterministic-v2.3" and dep["word_lists_sha256"] == \
        G.word_lists_sha256() and len(dep["quality_terms_sha256"]) == 64
    assert {"verb_table_version", "verb_table_sha256", "nominals_version",
            "statement_rule_method"} <= set(dep)
    # the defaults are the registered starting values
    c = GroupingConfig()
    assert (c.catch_all_max_share, c.catch_all_general_min_share, c.catch_all_min_postings,
            c.one_work_min_share, c.split_min_part_postings, c.split_min_part_posting_groups,
            c.merge_min_share, c.merge_min_level_share, c.merge_word_min_share,
            c.tool_area_source, c.tool_area_min_postings, c.tool_area_min_share,
            c.tool_min_postings) == (
        0.5, 0.5, 20, 0.5, 10, 3, 0.5, 0.2, 0.25, "corpus", 5, 0.2, 2)
    assert all((c.catch_all_audit, c.one_work_overrides_size, c.split_catch_alls,
                c.merge_same_work, c.merge_general_objects))


def test_grouping_is_deterministic():
    ev, n = _build(_split_rows() + _merge_rows())

    def assign(t):
        try:
            return _merge_assign(t)
        except KeyError:
            return _split_assign(t)
    a, ra = group_evidence(ev, n, SPLIT_CFG, clusterer=_clusterer(assign))
    b, rb = group_evidence(list(reversed(ev)), n, SPLIT_CFG, clusterer=_clusterer(assign))
    assert [(g.group_id, g.n_postings, g.status) for g in a] == \
        [(g.group_id, g.n_postings, g.status) for g in b]
    assert ra["same_work_merge"]["sets"] == rb["same_work_merge"]["sets"]


# ------------------------------------------------- grouping-v2.1: the review of grouping-v2
def test_a_noun_phrase_is_read_in_the_language_of_its_own_words():
    rows = [(p, "Develop mobile applications in Kotlin.",
             [("Develop mobile applications", "SH"), ("Kotlin", "TT")]) for p in range(3)]
    r = G.WorkReader(_build(rows)[0], GroupingConfig(tool_area_min_postings=2))
    k = r.key
    # an Indonesian verb with an English noun phrase: read head-last, as in English
    for en, idn in [("build REST APIs", "membangun REST API"),
                    ("write unit tests", "membuat unit test"),
                    ("write test cases", "membuat test case"),
                    ("manage database servers", "mengelola database server")]:
        assert k(en) == k(idn) and r._reading(en)[-1] == r._reading(idn)[-1], (en, idn)
    assert k("membangun REST API") == WorkKey("object", "api")
    # an Indonesian noun phrase is still read head-first
    assert k("membuat laporan keuangan") == WorkKey("object", "report")
    # "berbasis X" is "X-based": X names the area, in both languages
    assert k("mengembangkan aplikasi berbasis web") == k("develop web-based applications") == \
        WorkKey("object", "web")
    assert k("dashboard berbasis web") == k("build web-based dashboards") == \
        WorkKey("object", "dashboard")
    # "X-based" is read before tool names are matched: the tool's area
    assert k("develop Kotlin-based applications") == k("mengembangkan aplikasi berbasis Kotlin") \
        == k("develop Kotlin applications") == WorkKey("object", "mobile")
    # every Indonesian verb has an English name: one work in both languages
    assert k("menciptakan aplikasi") == k("create applications") == WorkKey("general",
                                                                            "application")
    assert r._reading("menciptakan aplikasi")[4] == r._reading("create applications")[4] == "create"


def test_every_indonesian_verb_of_the_verb_table_has_an_english_name():
    from competency.statement import VERB_INFO
    rows = {v: row for v, row in VERB_INFO.items() if row["lang"] == "id"}
    missing = sorted(v for v in rows if v not in G.ID_VERB_EN)
    assert not missing, missing
    # a name that is a row of the table sits on the level of the Indonesian row, or on one
    # of the other levels either row lists
    off = []
    for v, row in rows.items():
        en = VERB_INFO.get(G.ID_VERB_EN[v])
        if en is not None and en["level"] != row["level"] and en["level"] not in row["also"] \
                and row["level"] not in en["also"]:
            off.append((v, G.ID_VERB_EN[v]))
    assert not off, off


def test_a_compound_adjective_and_a_spaced_compound_name_one_area():
    r = G.WorkReader(_reader_corpus(), GroupingConfig(tool_area_min_postings=2))
    k = r.key
    # the degree a "-level" leaves is vague: no object of its own, no modifier
    assert k("develop low-level software") == WorkKey("general", "software")
    assert k("build top-level services") == WorkKey("general", "service")
    reading = r._reading("create high-level designs")
    assert reading[0] == WorkKey("object", "design") and reading[-1] is None
    # "front end" is one word, however it is written
    assert k("front end development") == k("front-end development") == \
        k("frontend development") == WorkKey("object", "frontend")
    assert k("full stack development") == k("full-stack development")
    # how the work is done is not what it is: "automated testing" is testing
    assert k("automated testing") == k("write automated tests") == WorkKey("work", "test")


def test_a_specific_verb_names_its_work_also_as_a_noun_made_from_it():
    r = G.WorkReader(_reader_corpus(), GroupingConfig(tool_area_min_postings=2))
    k = r.key
    # with no object word left, a noun made from a verb that names specific work names that
    # work as the verb does, in both languages, before a general noun or a tool's area
    for noun_form, verb_form in [("application monitoring", "monitor applications"),
                                 ("performance testing", "test performance"),
                                 ("system integration", "integrate systems"),
                                 ("pemantauan aplikasi", "memantau aplikasi"),
                                 ("Golang troubleshooting", "troubleshoot Golang")]:
        assert k(noun_form) == k(verb_form) and k(noun_form).kind == "work", (noun_form, verb_form)
    assert k("melakukan pengujian sistem") == k("menguji sistem") == WorkKey("work", "test")
    # a noun made from a general verb with a tool still takes the tool's area
    assert k("Golang development") == WorkKey("object", "backend")
    # with an object word, the object is the work, as before
    assert k("unit testing") == WorkKey("object", "unit")


def test_a_framework_is_a_container_not_a_work():
    r = G.WorkReader(_reader_corpus(), GroupingConfig(tool_area_min_postings=2))
    k = r.key
    assert k("develop frameworks") == k("framework development") == WorkKey("general", "framework")
    reading = r._reading("build test automation frameworks")
    assert reading[0] == WorkKey("object", "automation") and reading[-1] == "test"
    # a tool asked for only with frameworks gets no area from them; with test frameworks the
    # area is what is tested
    only = [(p, "Build frameworks in Gadgetry.", [("Build frameworks", "SH"), ("Gadgetry", "TT")])
            for p in range(4)]
    r1 = G.WorkReader(_build(only)[0], GroupingConfig(tool_area_min_postings=2))
    assert "gadgetry" not in r1.areas and r1.key("Gadgetry development") == WorkKey("tool", "gadgetry")
    tests = [(p, "Build test frameworks in Gadgetry.", [("Build test frameworks", "SH"),
                                                         ("Gadgetry", "TT")]) for p in range(4)]
    r2 = G.WorkReader(_build(tests)[0], GroupingConfig(tool_area_min_postings=2))
    assert r2.areas["gadgetry"] == WorkKey("object", "test")


def _merge_pair(a, b, n_a=4, n_b=4):
    rows = [(p, f"{a}.", [(a, "SH")]) for p in range(n_a)]
    rows += [(100 + p, f"{b}.", [(b, "SH")]) for p in range(n_b)]
    ev, n = _build(rows)
    return group_evidence(ev, n, GroupingConfig(), clusterer=_clusterer(
        lambda t: "a" if t == a else "b"))


def test_different_leading_modifiers_are_different_works():
    # the modifier a quarter of the postings write is part of the work
    for a, b in [("Define test strategies", "Define product strategy"),
                 ("Write stored procedures", "Write operational procedures")]:
        groups, rep = _merge_pair(a, b)
        assert len(groups) == 2 and rep["same_work_merge"]["n_merged_sets"] == 0, (a, b)
    groups, _ = _merge_pair("Define test strategies", "Define product strategy")
    assert {g.work_profile["compound"] for g in groups} == {"test strategy", "strategy"}
    # the same leading modifier with another verb of the same level: one work
    groups, rep = _merge_pair("Write unit tests", "Create unit tests")
    assert len(groups) == 1 and groups[0].n_postings == 8
    assert rep["same_work_merge"]["sets"][0]["joined_by"] == "the same work"


def test_a_head_without_a_modifier_joins_only_through_a_word_written_with_it():
    rows = [(p, "Integrate data from many sources.", [("Integrate data", "SH")])
            for p in range(4)]
    rows += [(p, "Deliver data solutions.", [("Deliver data solutions", "SH")])
             for p in range(4, 9)]
    rows += [(p, "Implement data solutions.", [("Implement data solutions", "SH")])
             for p in range(9, 12)]
    ev, n = _build(rows)
    names = {"Integrate data": "integrate", "Deliver data solutions": "deliver",
             "Implement data solutions": "implement"}
    groups, rep = group_evidence(ev, n, GroupingConfig(), clusterer=_clusterer(names.get))
    by = {g.group_id: g for g in groups}
    # all three: object "data", no modifier, one level (apply); "solution" joins two of them
    assert set(by) == {"deliver", "integrate"} and by["deliver"].merged_from == ["implement"]
    m = rep["same_work_merge"]
    assert m["sets"][0]["words_in_common"] == ["noun: solution"]
    assert m["n_families_kept_apart_for_no_word_in_common"] == 1
    assert by["integrate"].work_profile["said_with"] == {"verbs": ["integrate"],
                                                         "general_nouns": []}


def test_a_bare_head_joins_the_largest_family_it_shares_a_word_with_never_a_chain():
    # three families of the head "kiosk" on one level: A says "develop", B "develop" and
    # "build", C "build". B joins A (a word in common); C shares no word with A and is not
    # joined to it through B
    rows = [(p, "Develop kiosks.", [("Develop kiosks", "SH")]) for p in range(6)]
    rows += [(p, "Develop new kiosks.", [("Develop new kiosks", "SH")]) for p in range(10, 12)]
    rows += [(p, "Build new kiosks.", [("Build new kiosks", "SH")]) for p in range(12, 14)]
    rows += [(p, "Build kiosks.", [("Build kiosks", "SH")]) for p in range(20, 23)]
    ev, n = _build(rows)
    names = {"Develop kiosks": "a", "Develop new kiosks": "b", "Build new kiosks": "b",
             "Build kiosks": "c"}
    apart, _ = group_evidence(ev, n, GroupingConfig(merge_same_work=False),
                              clusterer=_clusterer(names.get))
    said = {g.group_id: g.work_profile["said_with"]["verbs"] for g in apart}
    assert said == {"a": ["develop"], "b": ["build", "develop"], "c": ["build"]}
    assert {g.work_profile["compound"] for g in apart} == {"kiosk"}
    groups, rep = group_evidence(ev, n, GroupingConfig(), clusterer=_clusterer(names.get))
    by = {g.group_id: g for g in groups}
    assert set(by) == {"a", "c"} and by["a"].merged_from == ["b"] and by["a"].n_postings == 10
    m = rep["same_work_merge"]
    assert m["n_merged_sets"] == 1 and m["n_families_kept_apart_for_no_word_in_common"] == 1
    assert m["sets"][0]["words_in_common"] == ["verb: develop"]


def test_the_size_flag_yields_only_to_a_specific_work_named_by_half_the_postings():
    # 40 distinct phrases (the audit's "too large"), web named in 16 postings (40%): not a
    # catch-all at the bar of v2.3 (25%), but not one work either
    rows = [(i, f"Develop web applications for shop {i}.",
             [(f"Develop web applications for shop {i}", "SH")]) for i in range(16)]
    rows += [(100 + i, f"Build gadget{i} daily.", [(f"Build gadget{i}", "SH")])
             for i in range(24)]
    ev, n = _build(rows)
    one = _clusterer(lambda t: "web")
    v23 = GroupingConfig(split_catch_alls=False, catch_all_max_share=0.25)
    (g,), rep = group_evidence(ev, n, v23, clusterer=one)
    assert g.work_profile["main"] == "web" and g.work_profile["share"] == 0.4
    assert g.work_profile["catch_all"] is False and "large_cluster" in g.status_flags
    assert g.status == "perlu_dipecah" and "one_work_despite_size" not in g.status_flags
    (g2,), _ = group_evidence(ev, n, dataclasses.replace(v23, one_work_min_share=0.4,
                                                         split_catch_alls=True), clusterer=one)
    assert g2.status == VALID and "one_work_despite_size" in g2.status_flags
    # a general noun said by every posting is not a specific work: flagged, not promoted
    rows = [(i, f"Develop software for domain {i}.",
             [(f"Develop software for domain {i}", "SH")]) for i in range(36)]
    ev, n = _build(rows)
    (s,), rep = group_evidence(ev, n, GroupingConfig(), clusterer=_clusterer(lambda t: "sw"))
    assert s.work_profile["kind"] == "general" and s.work_profile["share"] == 1.0
    assert s.status == "perlu_dipecah" and "general_noun_work" in s.status_flags
    c = rep["catch_all"]
    assert c["n_general_noun_work"] == 1 and c["n_postings_in_general_noun_work"] == 36
    assert c["n_one_work_despite_size"] == 0 and rep["work_status_after"]["n_general_noun_work"] == 1


def test_a_remainder_keeps_a_stronger_verdict_of_the_audit():
    # a catch-all of backend APIs and team-process phrases; once the APIs are cut out, the
    # remainder names only support processes: the audit's own verdict stands
    rows = [(p, "Build backend APIs for shops.", [("Build backend APIs", "SH")]) for p in range(4)]
    support = ["Support agile ceremonies", "Facilitate scrum rituals",
               "Coordinate stakeholder meetings", "Mentor junior colleagues",
               "Improve team communication", "Foster collaboration habits",
               "Lead sprint planning", "Practice problem solving"]
    p = 10
    for s in support:
        for _ in range(2):
            rows.append((p, f"{s} weekly.", [(s, "SH")]))
            p += 1
    ev, n = _build(rows)
    cfg = GroupingConfig(catch_all_min_postings=10, split_min_part_postings=3,
                         split_min_part_posting_groups=2, merge_same_work=False)
    groups, rep = group_evidence(ev, n, cfg, clusterer=_clusterer(lambda t: "mixed"))
    by = {g.group_id: g for g in groups}
    assert rep["status_before_split_and_merge"] == {"perlu_dipecah": 1}
    rest = by["mixed"]
    assert rest.split_into == ["mixed.api"] and rest.status_code == "support_process_cluster"
    assert rest.status == "penampung_proses_penunjang" and "catch_all_remainder" in rest.status_flags
    assert rep["work_status_after"]["n_remainders_by_status"] == {"penampung_proses_penunjang": 1}


def test_the_report_carries_no_text_from_the_postings():
    # the framework summary (and the public profile) takes every grouping key it does not
    # name: no phrase, label or tool name may travel in them
    from competency import framework as FW
    ev, n = _build(_merge_rows() + _split_rows())
    # ids as a real clusterer gives them (the stand-in names of other tests are words)
    names = sorted(set(_merge_assign(t) for t in ("Develop mobile applications",
                                                  "Android development",
                                                  "Develop iOS applications",
                                                  "Create technical documentation",
                                                  "Membuat dokumentasi teknis",
                                                  "Develop REST APIs", "Integrate REST APIs")))
    ids = {name: f"cluster_h{100 + i:04d}" for i, name in enumerate(names)}

    def assign(t):
        try:
            return ids[_merge_assign(t)]
        except KeyError:
            return _split_assign(t)
    groups, rep = group_evidence(ev, n, dataclasses.replace(SPLIT_CFG, tool_area_min_postings=2),
                                 clusterer=_clusterer(assign))
    assert rep["split"]["n_parts"] >= 3 and rep["same_work_merge"]["n_merged_sets"] >= 2
    with tempfile.TemporaryDirectory() as d:
        summary = FW.summary(d, {"grouping": rep})
    texts = {e.text for e in ev} | {g.label for g in groups if " " in g.label}
    tools = {e.text for e in ev if e.tag == "TT"}
    for blob in (json.dumps(rep, ensure_ascii=False).lower(),
                 json.dumps(summary, ensure_ascii=False).lower()):
        leaked = sorted(t for t in texts | tools if t.lower() in blob)
        assert not leaked, leaked


def test_the_generator_bridge_gets_the_cohesion_that_was_measured():
    ev, n = _build(_split_rows())
    keep: dict = {}
    groups, rep = group_evidence(ev, n, SPLIT_CFG, clusterer=_clusterer(
        _split_assign, {"cluster_h0001": 0.4, "cluster_h0002": 0.9}), keep_clusters=keep)
    backend = next(g for g in groups if g.group_id == "cluster_h0002")
    c = keep["cluster_h0002"]
    # the merged family: its own items, its own (measured) cohesion, items counted as items
    assert {it.evidence_id for it in c.items} == set(backend.evidence_ids)
    assert c.cohesion_score == backend.cohesion == 0.9 and c.n_unique_jobs == 7
    # the parts that stand alone (web, plugin) are not handed to the paid writer
    assert "cluster_h0001.web" not in keep and "cluster_h0001.plugin" not in keep
    assert rep["work_status_after"]["n_parts_left_out_of_the_generator_bridge"] == 2


def test_the_reading_rules_of_the_structure_step_reach_the_work_reader():
    from competency.statement import LEGACY_READING
    ev, n = _build([(p, "Troubleshoot and resolve issues daily.",
                     [("Troubleshoot and resolve issues", "SH")]) for p in range(3)])
    now = G.WorkReader(ev, GroupingConfig())
    old = G.WorkReader(ev, GroupingConfig(), reading=LEGACY_READING)
    assert now.key("troubleshoot and resolve issues") == WorkKey("work", "troubleshoot")
    assert old.key("troubleshoot and resolve issues") == WorkKey("object", "resolve")
    _, rep = group_evidence(ev, n, GroupingConfig(), clusterer=_clusterer(lambda t: "x"),
                            reading=LEGACY_READING)
    assert rep["work_reading"]["depends_on"]["reading_version"] == "deterministic-v1"


# ----------------------------------- grouping-v2.2: a general phrase takes its tools' area
def _area_rows():
    """Invented postings. The corpus writes "mobile applications" and "web applications";
    Kotlin and Swift are named with mobile work, React with web work. One family says only
    "application development": with Kotlin or Swift around it, with React, with both, or
    with no tool at all."""
    rows = []
    for p in range(0, 6):                       # mobile work, its tools in the sentence
        rows.append((p, "Develop mobile applications with Kotlin and Swift.",
                     [("Develop mobile applications", "SH"), ("Kotlin", "TT"), ("Swift", "TT")]))
    for p in range(6, 12):                      # web work
        rows.append((p, "Develop web applications with React.",
                     [("Develop web applications", "SH"), ("React", "TT")]))
    for p in range(20, 24):                     # general, a mobile tool in the SENTENCE
        rows.append((p, "Experience in application development with Kotlin.",
                     [("application development", "SH"), ("Kotlin", "TT")]))
    for p in range(24, 28):                     # general, TWO mobile tools elsewhere in the POSTING
        rows.append((p, "Experience in application development.",
                     [("application development", "SH")]))
        rows.append((p, "Swift and Kotlin are a plus.", [("Swift", "TT"), ("Kotlin", "TT")]))
    rows.append((45, "Experience in application development.",       # one tool elsewhere: too few
                 [("application development", "SH")]))
    rows.append((45, "Swift is a plus.", [("Swift", "TT")]))
    rows.append((46, "Experience with Kotlin and React in application development.",
                 [("application development", "SH"), ("Kotlin", "TT"), ("React", "TT")]))
    rows.append((46, "React is used daily.", [("React", "TT")]))      # the sentence named two areas
    for p in range(28, 32):                     # general, a web tool in the sentence
        rows.append((p, "Experience in application development with React.",
                     [("application development", "SH"), ("React", "TT")]))
    for p in range(32, 35):                     # general, one mobile and one web tool: no majority
        rows.append((p, "Experience in application development with Kotlin and React.",
                     [("application development", "SH"), ("Kotlin", "TT"), ("React", "TT")]))
    for p in range(35, 45):                     # general, no tool anywhere
        rows.append((p, "Experience in application development.",
                     [("application development", "SH")]))
    return rows


AREA_CFG = GroupingConfig(catch_all_min_postings=10, split_min_part_postings=3,
                          split_min_part_posting_groups=2, tool_area_min_postings=2,
                          context_area_min_compound_postings=3, merge_same_work=False)


def _area_assign(t):
    low = t.lower()
    return ("cluster_h0001" if low.startswith("application")
            else "cluster_h0002" if "mobile" in low else "cluster_h0003")


def test_a_general_phrase_takes_the_area_most_of_its_tools_point_to():
    """The researcher, 2026-11-22: general duties must not stay general; "if the tools
    suggest mobile or web, they should be rewritten or grouped into develop mobile
    application or develop web application"."""
    ev, n = _build(_area_rows())
    reader = G.WorkReader(ev, AREA_CFG)
    assert reader.areas["kotlin"].value == "mobile" and reader.areas["react"].value == "web"
    hard = [e for e in ev if e.tag == "SH" and e.text == "application development"]
    keys = {}
    for e in hard:
        keys.setdefault(int(e.posting_id[2:], 16), reader.unit_key(e))
    general = G.WorkKey("general", "application")
    assert reader.key("application development") == general
    assert keys[20] == G.WorkKey("object", "mobile")          # a tool of its sentence
    assert keys[28] == G.WorkKey("object", "web")
    assert keys[32] == general                                # one each: no majority
    assert keys[35] == general                                # no tool: it stays general
    # the default reads the tools of the SENTENCE only (the review of v2.2: tools elsewhere
    # in the posting agreed with the phrase about half the time)
    assert AREA_CFG.tool_area_context == "sentence" and keys[24] == general
    counts = reader.report()["general_work_by_tool_area"]
    assert counts["placed_by_sentence_tools"] == 8 and "placed_by_posting_tools" not in counts
    assert counts["placements_by_area"] == {"mobile": 4, "web": 4} and counts["acts"]
    # asked for, the posting speaks: with at least two tools, and only where the sentence
    # names none (a sentence that names two areas is not overruled)
    wide = G.WorkReader(ev, dataclasses.replace(AREA_CFG, tool_area_context="posting"))
    by_posting = {int(e.posting_id[2:], 16): wide.unit_key(e) for e in hard}
    assert by_posting[24] == G.WorkKey("object", "mobile")
    assert by_posting[45] == general and by_posting[46] == general
    # the area must be one the corpus writes with that noun: no "mobile solutions" here;
    # and only a noun that names a kind of artefact takes an area
    assert reader._context_area({"kotlin"}, "solution") is None
    assert reader._context_area({"kotlin"}, "experience") is None
    assert "experience" not in G.AREA_TAKING_NOUNS and "application" in G.AREA_TAKING_NOUNS
    # switched off, a general phrase stays general
    off = G.WorkReader(ev, dataclasses.replace(AREA_CFG, general_work_takes_tool_area=False))
    assert all(off.unit_key(e).kind == "general" for e in hard)


def test_a_general_family_is_cut_by_area_and_what_no_tool_places_stays_general():
    ev, n = _build(_area_rows())
    groups, rep = group_evidence(ev, n, AREA_CFG, clusterer=_clusterer(_area_assign))
    by = {g.group_id: g for g in groups}
    assert {"cluster_h0001", "cluster_h0001.mobile", "cluster_h0001.web"} <= set(by)
    mobile, web, rest = by["cluster_h0001.mobile"], by["cluster_h0001.web"], by["cluster_h0001"]
    assert (mobile.n_postings, web.n_postings, rest.n_postings) == (4, 4, 19)
    # the area came from the tools: the statement will write it with the noun
    assert mobile.tool_area == "mobile" and web.tool_area == "web"
    # what is left is still the one general work, not a catch-all's remainder
    assert rest.divided_by_tool_area and rest.split_into == ["cluster_h0001.mobile",
                                                             "cluster_h0001.web"]
    assert rest.status == VALID and "general_work_divided_by_tool_area" in rest.status_flags
    assert "catch_all_remainder" not in rest.status_flags
    row = next(r for r in rep["split"]["families"] if r["family"] == "cluster_h0001")
    assert row["rule"] == "general_noun_cut_by_tool_area"
    # with the same-work merge on, the parts join the families that say the area themselves,
    # and those need no area from the tools
    merged, _ = group_evidence(ev, n, dataclasses.replace(AREA_CFG, merge_same_work=True),
                               clusterer=_clusterer(_area_assign))
    m = {g.group_id: g for g in merged}
    assert "cluster_h0001.mobile" not in m and m["cluster_h0002"].n_postings == 10
    assert m["cluster_h0002"].tool_area == ""
    # the family is judged on what its phrases say: placing some of its units does not make
    # it a catch-all, and what is left is not a catch-all's remainder (review of v2.2)
    left = m["cluster_h0001"]
    assert left.work_profile["kind"] == "general" and left.work_profile["catch_all"] is False
    assert left.status == VALID
    # switched off: the family stays whole
    whole, _ = group_evidence(ev, n, dataclasses.replace(
        AREA_CFG, general_work_takes_tool_area=False), clusterer=_clusterer(_area_assign))
    assert next(g for g in whole if g.group_id == "cluster_h0001").n_postings == 27


def test_the_rule_statement_writes_the_area_read_from_the_tools():
    from competency.statement import Statement, with_tool_area

    def st(text, obj, lang="en"):
        return Statement(text=text, verb=text.split()[0].lower(), object=obj, technologies=[],
                         krathwohl="create", language=lang, method="deterministic-v2",
                         verb_source="evidence")
    a = with_tool_area(st("Develop applications", "applications"), "mobile")
    assert a.text == "Develop mobile applications" and a.area_from_tools == "mobile"
    assert a.object == "applications"                     # what the phrases wrote stays
    assert "read from the tools" in a.notes[-1]
    # right before the head noun; right after it in Indonesian; an acronym in capitals
    assert with_tool_area(st("Develop scalable applications", "scalable applications"),
                          "web").text == "Develop scalable web applications"
    assert with_tool_area(st("Mengembangkan aplikasi", "aplikasi", "id"),
                          "mobile").text == "Mengembangkan aplikasi mobile"
    assert with_tool_area(st("Deliver solutions", "solutions"), "api").text == "Deliver API solutions"
    # nothing is written when the statement already says the area, in any form
    for text, obj, lang in (("Develop mobile-first applications", "mobile-first applications", "en"),
                            ("Develop mobile applications", "mobile applications", "en"),
                            ("Mengembangkan aplikasi seluler", "aplikasi seluler", "id")):
        same = with_tool_area(st(text, obj, lang), "mobile")
        assert same.text == text and same.area_from_tools == ""
    assert with_tool_area(st("Develop applications", "applications"), "").text == "Develop applications"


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
