"""Tests for the future relevance of a competency (competency/future.py, future-v1), the
time analysis that takes it as a prior (temporal-v2) and the second order (priority-v2).

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_future.py

Every competency, posting, tool, report row and figure in the fixtures is invented. The only
real files read are the two tracked reference files and the lexicon's derivation file, to
check that the DRAFT says what it is. No model, no network, nothing under DATA/.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from competency import (STATUS_AWAITING, STATUS_CANDIDATE, STATUS_EXPLORATORY,   # noqa: E402
                        STATUS_READY, VALID, WORKING_STATUSES)
from competency import delta as DL                                              # noqa: E402
from competency import future as F                                              # noqa: E402
from competency import temporal as T                                            # noqa: E402

WEF = "WEF_FutureOfJobs_2027"
WEF_V1 = "WEF_FutureOfJobs_2025"
P_COLS = ["row_id", "source", "report_skill", "direction", "published_figure", "locator",
          "score", "score_rule", "checked", "horizon_year", "note"]
C_COLS = ["term", "kind", "row_id", "author", "reviewed", "note"]


# ------------------------------------------------------------------ invented fixtures
def _prior_row(rid, source, skill, direction="rising", figure="", locator="", score="0.5",
               rule=F.LEGACY_RULE, checked="no"):
    return {"row_id": rid, "source": source, "report_skill": skill, "direction": direction,
            "published_figure": figure, "locator": locator, "score": score, "score_rule": rule,
            "checked": checked, "horizon_year": "2030", "note": ""}


def _link(term, rid, kind=F.LINK_TERM, reviewed="no"):
    return {"term": term, "kind": kind, "row_id": rid, "author": "invented", "reviewed": reviewed,
            "note": ""}


PRIOR = [
    _prior_row("A1", WEF, "Invented skill A", figure="80", locator="p. 1", score="0.8",
               rule=F.FIGURE_RULE, checked="yes"),
    _prior_row("A2", WEF, "Invented skill B", figure="60", locator="fig. 2", score="0.6",
               rule=F.FIGURE_RULE, checked="yes"),
    _prior_row("B1", "Another_Report_2024", "Invented skill C", score="0.9"),
    _prior_row("D1", WEF, "Invented declining skill", direction="declining", figure="70",
               locator="p. 3", score="0.7", rule=F.FIGURE_RULE, checked="yes"),
    _prior_row("S1", "Expert_consensus", "Invented suggestion", score="0.95"),
    _prior_row("S2", "", "Invented row without a source", score="0.99"),
]
LINKS = [
    _link("machine learning", "A1"), _link("dockish", "A2"), _link("testing", "B1"),
    _link("data entry", "D1"), _link("magic tool", "S1"), _link("wonder kit", "S2"),
    _link("cloud-based management software", "A2", F.LINK_ONET),
    _link("0612", "B1", F.LINK_ESCO),
    _link("ab/cd", "A2"),                    # a compound term: one token, two runs of letters
]
# the settings of the first version of the step, for the tests of one rule at a time
SHARE_ONLY = F.FutureConfig(min_member_postings=1)
EXERCISE = F.FutureConfig(checked_rows_only=False)
CATEGORIES = {
    "skyformation": [(F.LINK_ONET, "cloud-based management software",
                      "Cloud-based management software")],
    "basekeeper": [(F.LINK_ESCO, "0612", "0612 database and network design and administration")],
}


def _write_tsv(path: Path, cols, rows) -> Path:
    path.write_text("# an invented file\n" + "\t".join(cols) + "\n"
                    + "\n".join("\t".join(str(r[c]) for c in cols) for r in rows) + "\n",
                    encoding="utf-8")
    return path


def _reference(prior=PRIOR, links=LINKS) -> F.Reference:
    tmp = Path(tempfile.mkdtemp(prefix="future_ref_"))
    return F.load_reference(_write_tsv(tmp / "prior.tsv", P_COLS, prior),
                            _write_tsv(tmp / "concordance.tsv", C_COLS, links))


def _comp(cid, n_postings, phrases, *, status=STATUS_AWAITING, objects=(), statement="Do work"):
    """A competency whose posting i has the hard-skill phrase phrases[i % len(phrases)]."""
    ids = [f"{cid}-p{i}#001:0-9:SH" for i in range(n_postings)]
    return {"competency_id": cid, "n_postings": n_postings,
            "share_of_postings": n_postings / 1000,
            "statement": {"text": statement, "verb": "do", "object": "work"},
            "contract": {"status": status, "blockers": []},
            "evidence": {"evidence_ids": ids,
                         "knowledge_objects": [{"text": t, "n_postings": n} for t, n in objects]},
            "_phrases": phrases}


def _rows(comp, tools=None, knowledge=None):
    """Evidence rows of one invented competency: one sentence per posting, with the tools
    (`tools[name]` = how many of its postings name it in that sentence) beside the phrase."""
    out = []
    n = comp["n_postings"]
    cid = comp["competency_id"]
    for i in range(n):
        sid, pid = f"{cid}-p{i}#001", f"{cid}-p{i}"
        phrase = comp["_phrases"][i % len(comp["_phrases"])]
        out.append((f"{sid}:0-9:SH", sid, pid, "SH", phrase))
        for tag, bag in (("TT", tools or {}), ("KN", knowledge or {})):
            for name, k in bag.items():
                if i < k:
                    out.append((f"{sid}:20-29:{tag}:{name}", sid, pid, tag, name))
    return out


def _one(comp, rows, cfg=None, reference=None, categories=CATEGORIES):
    out = F.compute([comp], rows, reference or _reference(), cfg, categories=categories)
    return out["competencies"][comp["competency_id"]]


def _by_member(rec):
    return {(e["member"], e["row_id"]): e for e in rec["basis"]}


# ------------------------------------------------------------------ 1. reference files
def test_version_1_of_the_reference_stays_the_draft_it_was():
    ref = F.load_reference(F.PRIOR_FILE_V1, F.CONCORDANCE_FILE_V1)
    assert ref.is_draft and len(ref.rows) == 24
    for r in ref.rows.values():
        # nothing checked, no figure, no page: the developer had no report at hand
        assert not r.checked and r.published_figure is None and r.locator == "", r
        assert r.score_rule == F.LEGACY_RULE and 0.0 <= r.score <= 1.0, r
    by_source = {}
    for r in ref.rows.values():
        by_source[r.source] = by_source.get(r.source, 0) + 1
    assert by_source == {WEF_V1: 12, "ONET_BrightOutlook_2024": 6, "McKinsey_FutureOfWork_2025": 3,
                         "ESCO_v1.2_2024": 2, "Expert_consensus": 1}
    assert all(not k.reviewed for k in ref.links)
    assert ref.files["external_prior"]["n_rows_checked_against_the_report"] == 0
    # only the WEF report is in the order by default; the one row of "Expert_consensus" is a
    # suggestion; the three decline rows are labels
    assert F.FutureConfig().sources_in_order == (WEF,)
    cfg = F.FutureConfig(sources_in_order=(WEF_V1,))
    exercise = F.FutureConfig(sources_in_order=(WEF_V1,), checked_rows_only=False)
    assert not cfg.allow_lowering and not cfg.use_embedding
    # BY DEFAULT NO ROW OF THE DRAFT ORDERS: none has been compared with its report (the
    # review of 2026-12-03: the row whose own note doubts it carried most of the first
    # exercise). The rule is for every row, not a list of doubted ones
    assert cfg.checked_rows_only
    assert all(F.why_not_ordering(r, cfg) for r in ref.rows.values())
    assert "belum diperiksa" in F.why_not_ordering(ref.rows["WEF04"], cfg)
    assert "check that the report lists it" in ref.rows["WEF04"].note
    # the exercise that must be asked for by name: the ten rising rows that cite the report
    ordering = [r for r in ref.rows.values() if not F.why_not_ordering(r, exercise)]
    assert len(ordering) == 10 and all(r.source == WEF_V1 and r.direction == F.RISING for r in ordering)
    assert ref.rows["DEC02"].is_suggestion
    assert F.why_not_ordering(ref.rows["DEC02"], cfg) == F.SUGGESTION
    assert F.why_not_ordering(ref.rows["DEC02"], EXERCISE) == F.SUGGESTION
    assert "menurun" in F.why_not_ordering(ref.rows["DEC01"], exercise)
    assert "sumber lain" in F.why_not_ordering(ref.rows["ONET01"], cfg)
    text = (F.REF_DIR / "SOURCES.md").read_text(encoding="utf-8")
    assert "DRAFT" in text and "invented none" in text and "not in the repository" in text


def test_the_tracked_reference_is_the_2027_report_and_nothing_of_it_is_checked_yet():
    from competency import build_future_v2 as B
    ref = F.load_reference()
    wef = {k: r for k, r in ref.rows.items() if r.source == WEF}
    # 34 skills in the figure, two of them with a net increase of 0: no row
    assert len(B.SKILLS) == 34 and len(wef) == 32 and all(r.score > 0 for r in wef.values())
    assert all(r.locator == "Figure 3.6, p. 43" and r.score_rule == F.FIGURE_RULE
               and r.horizon_year == "2032" for r in wef.values())
    prog = next(r for r in wef.values() if r.report_skill == "Programming")
    assert prog.score == 0.12 and "Programming (+27)" in prog.note
    # nobody has compared a row with the report: it orders nothing
    assert ref.is_draft and not any(r.checked for r in ref.rows.values())
    assert all(F.why_not_ordering(r, F.FutureConfig()) for r in ref.rows.values())
    assert not any(k.reviewed for k in ref.links)
    # the 2025 edition is no source here, so it cannot win under the maximum
    assert WEF_V1 not in {r.source for r in ref.rows.values()}
    # the rows of other reports are those of version 1
    old = F.load_prior_rows(F.PRIOR_FILE_V1)
    assert {k: r for k, r in ref.rows.items() if r.source != WEF} == {
        k: r for k, r in old.items() if r.source != WEF_V1}
    # the tracked files are what the builder makes, and it never marks a row
    for name, text in B.texts().items():
        assert (F.REF_DIR / name).read_text(encoding="utf-8") == text, name
    # no skill of the report is about cloud tools: those terms reach no row of it
    assert "docker" in B.not_carried()["WEF04"]


def test_the_2025_edition_is_a_label_and_a_sensitivity_check_never_a_lift():
    ref = F.load_reference()
    by = {r.report_skill: r for r in ref.rows.values() if r.source == WEF}
    assert by["Cybersecurity and networks"].editions == F.EDITIONS_BOTH
    assert by["Analytical and systems thinking"].editions == F.EDITIONS_BOTH     # both parts rose
    assert by["AI literacy"].editions == F.EDITIONS_NEW
    assert by["Mathematical and statistical thinking"].editions == F.EDITIONS_DIFFER  # was -4
    assert by["Verbal and written communication"].editions == F.EDITIONS_UNCLEAR
    assert not any(r.editions_checked for r in by.values())
    loose = F.FutureConfig(checked_rows_only=False)
    strict = F.FutureConfig(checked_rows_only=False, editions_must_agree=True)
    assert not F.FutureConfig().editions_must_agree
    for r in by.values():
        assert not F.why_not_ordering(r, loose)
        assert bool(F.why_not_ordering(r, strict)) == (r.editions != F.EDITIONS_BOTH)
        # a checked figure with an unchecked match does not pass the strict check
        seen = replace(r, checked=True)
        assert not F.why_not_ordering(seen, F.FutureConfig())
        assert F.why_not_ordering(seen, F.FutureConfig(editions_must_agree=True))
    # an invented reference knows no editions: the strict check lifts nothing
    assert all(r.editions == "" for r in _reference().rows.values())


def test_the_draft_adds_nothing_to_what_future_domains_csv_says():
    """Version 1 is `draft_rows()` of the pre-approval file plus the developer's category
    links, and that file itself is read, never written."""
    legacy_sha = hashlib.sha256(F.LEGACY_DOMAINS.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    head = F.PRIOR_FILE_V1.read_text(encoding="utf-8").splitlines()[1]
    if legacy_sha[:16] not in head:
        print("    (future_domains.csv has changed since the draft was made: not compared)")
        return
    prior, links = F.draft_rows()
    tracked = F._read_tsv(F.PRIOR_FILE_V1)
    assert [{c: r[c] for c in P_COLS} for r in tracked] == [
        {c: str(r[c]) for c in P_COLS} for r in prior]
    conc = F._read_tsv(F.CONCORDANCE_FILE_V1)
    from_file = [r for r in conc if r["author"] == F.DRAFT_AUTHOR]
    assert [{c: r[c] for c in C_COLS} for r in from_file] == links
    # everything else is a category link the developer proposes, marked as such, and its
    # category exists in the lexicon's derivation file
    rest = [r for r in conc if r["author"] != F.DRAFT_AUTHOR]
    assert rest and all(r["author"].startswith("developer draft") and r["reviewed"] == "no"
                        and r["kind"] == F.LINK_ONET for r in rest)
    titles = {value for items in F.category_index("v3").values()
              for kind, value, _shown in items if kind == F.LINK_ONET}
    assert {r["term"] for r in rest} <= titles
    assert "draft_rows" in inspect.getsource(F) and "write_text" not in inspect.getsource(F.draft_rows)


def test_a_term_points_to_one_skill_per_source_and_ids_are_unique():
    ref = F.load_reference(F.PRIOR_FILE_V1, F.CONCORDANCE_FILE_V1)
    seen = {}
    for k in ref.links + F.load_reference().links:
        if k.row_id.startswith("WEF27"):
            continue                         # the loader itself refuses a doubled term
        key = (k.kind, k.term, ref.rows[k.row_id].source)
        assert seen.setdefault(key, k.row_id) == k.row_id, key
    # the one term that sits in two rows does so under two different sources
    twice = {}
    for k in ref.links:
        twice.setdefault((k.kind, k.term), set()).add(k.row_id)
    assert {t for (_k, t), rows in twice.items() if len(rows) > 1} == {"digital payments"}


def test_the_loader_refuses_what_must_not_be_used():
    tmp = Path(tempfile.mkdtemp(prefix="future_bad_"))

    def refused(prior, links=()):
        try:
            F.load_reference(_write_tsv(tmp / "p.tsv", P_COLS, prior),
                             _write_tsv(tmp / "c.tsv", C_COLS, list(links)))
        except F.ReferenceFileError:
            return True
        return False

    ok = _prior_row("A1", WEF, "x", figure="80", locator="p. 1", score="0.8",
                    rule=F.FIGURE_RULE, checked="yes")
    assert not refused([ok])
    # a checked row needs its source, its figure and its page
    assert refused([{**ok, "locator": ""}])
    assert refused([{**ok, "published_figure": "", "score_rule": F.LEGACY_RULE}])
    assert refused([{**ok, "source": ""}]) and refused([{**ok, "source": "Expert_consensus"}])
    # the score is the written rule applied to the figure, nothing else
    assert refused([{**ok, "score": "0.9"}])
    assert F.SCORE_RULES[F.FIGURE_RULE](80) == 0.8 and F.SCORE_RULES[F.FIGURE_RULE](140) == 1.0
    assert refused([ok, dict(ok)])                                  # duplicate id
    assert refused([{**ok, "score": "1.4", "published_figure": "140"}])
    assert refused([{**ok, "direction": "sideways"}])
    assert refused([ok], [_link("a", "ZZ")])                         # unknown row
    two = [ok, {**ok, "row_id": "A9"}]
    assert refused(two, [_link("same term", "A1"), _link("same term", "A9")])
    # ... but two rows of DIFFERENT sources may share a term
    assert not refused([ok, _prior_row("B1", "Another_Report_2024", "y")],
                       [_link("same term", "A1"), _link("same term", "B1")])
    # a row that is not yet checked may lack figure and page (the draft), and a row without
    # a source is loaded as a suggestion
    ref = _reference()
    assert ref.rows["S2"].is_suggestion and ref.rows["S1"].is_suggestion
    assert not ref.rows["B1"].is_suggestion and ref.is_draft


def test_the_registry_records_both_file_hashes_and_every_setting_as_a_starting_value():
    from governance import config_registry as R
    rows = [r for r in R.collect() if "future relevance" in r["name"] or "priority-v2" in r["name"]
            or "time analysis v2" in r["name"]]
    assert len(rows) >= 11 and all(r["status"] == R.STARTING for r in rows)
    values = " ".join(r["value"] for r in rows)
    for sha in F.reference_sha256().values():
        assert len(sha) == 64 and sha in values
    assert F.file_sha256(F.PRIOR_FILE) == F.reference_sha256()[F.PRIOR_FILE.name]
    assert '"lambda_future": 0.25' in values and '"direction_cut": 0.05' in values
    assert '"min_member_share": 0.1' in values and WEF in values


# ------------------------------------------------------------------ 2. matching, aggregation
def test_an_exact_key_matches_and_a_single_word_never_matches_inside_a_phrase():
    c = _comp("c1", 10, ["perform automated testing"])
    rec = _one(c, _rows(c, knowledge={"testing": 4}))
    # "testing" inside "perform automated testing" is not a match; the knowledge term
    # "testing" named in the same sentence is, by its exact key
    hit = _by_member(rec)[("testing", "B1")]
    assert hit["match"] == F.KIND_EXACT and hit["scopes"] == [F.SCOPE_KNOWLEDGE]
    assert hit["n_postings"] == 4 and hit["share"] == 0.4
    alone = _one(c, _rows(c))
    assert alone["n_matched_members"] == 0 and alone["basis"] == []
    # the same word as the competency's own knowledge object IS an exact key
    obj = _comp("c2", 10, ["perform testing on things"], objects=[("Testing", 7)])
    e = _by_member(_one(obj, _rows(obj)))[("testing", "B1")]
    assert e["scopes"] == [F.SCOPE_OBJECT] and e["n_postings"] == 7 and e["share"] == 0.7


def test_a_phrase_of_two_words_matches_as_whole_words():
    c = _comp("c1", 10, ["develop machine learning models", "build things"])
    rec = _one(c, _rows(c))
    e = _by_member(rec)[("machine learning", "A1")]
    assert e["match"] == F.KIND_PHRASE and e["scopes"] == [F.SCOPE_PHRASE]
    assert e["n_postings"] == 5 and rec["lift"] == 0.8
    # glued to a letter on either side it is another word
    glued = _comp("c2", 10, ["develop machine learnings", "use xmachine learning"])
    assert _one(glued, _rows(glued))["n_matched_members"] == 0
    # a mark between the words of the phrase's neighbours does not hide it
    slash = _comp("c3", 10, ["apply ai/machine learning, daily"])
    assert _one(slash, _rows(slash))["lift"] == 0.8
    # the phrase as the whole key is an exact match
    whole = _comp("c4", 10, ["machine learning"])
    assert _by_member(_one(whole, _rows(whole)))[("machine learning", "A1")]["match"] == F.KIND_EXACT


def test_a_tool_reaches_a_report_skill_through_its_category():
    c = _comp("c1", 10, ["deploy services"])
    rec = _one(c, _rows(c, tools={"skyformation": 3, "basekeeper": 3}))
    by = _by_member(rec)
    sky = by[("skyformation", "A2")]
    assert sky["match"] == F.KIND_CATEGORY and "Cloud-based management software" in sky["via"]
    assert sky["orders"] and rec["lift"] == 0.6 and rec["decided_by"]["member"] == "skyformation"
    base = by[("basekeeper", "B1")]
    assert base["match"] == F.KIND_CATEGORY and base["via"].startswith(F.LINK_ESCO)
    assert not base["orders"]
    # the switch: no category links, no match
    off = _one(c, _rows(c, tools={"skyformation": 3}), F.FutureConfig(use_category_links=False))
    assert off["lift"] is None and off["n_matched_members"] == 0
    # a category is asked of tools and knowledge terms, never of the competency's own phrase
    own = _comp("c2", 10, ["skyformation"])
    assert _one(own, _rows(own))["n_matched_members"] == 0
    # the real derivation file gives a category to a tool the lexicon knows
    assert any(kind == F.LINK_ONET for kind, _v, _s in F.category_index("v3").get("mysql", []))


def test_a_member_under_the_floor_does_not_set_the_maximum():
    c = _comp("c1", 20, ["build things"])
    # "machine learning" (0.8) is named in 1 of 20 postings, "dockish" (0.6) in 6 of 20
    rec = _one(c, _rows(c, tools={"dockish": 6}, knowledge={"machine learning": 1}))
    assert rec["lift"] == 0.6 and rec["max"] == 0.6
    assert rec["decided_by"]["member"] == "dockish" and rec["decided_by"]["share"] == 0.3
    under = _by_member(rec)[("machine learning", "A1")]
    assert not under["above_floor"] and under["orders"] and not under["counts"]
    assert _by_member(rec)[("dockish", "A2")]["counts"]
    # the share part of the floor alone: exactly at it counts (2 of 20 = 10%)
    at = _one(c, _rows(c, knowledge={"machine learning": 2}), SHARE_ONLY)
    assert at["lift"] == 0.8
    # only members under the floor: the mean over the listed members exists (and is the
    # full score, however rare the member), the maximum, the weighted mean and the lift do not
    low = _one(c, _rows(c, knowledge={"machine learning": 1}))
    assert low["lift"] is None and low["max"] is None and low["label"] == F.NOT_LISTED
    assert low["mean_over_listed_members"] == 0.8 and low["prevalence_weighted_mean"] is None
    assert low["decided_by"] is None and low["decided_by_members"] == []


def test_a_member_needs_a_number_of_postings_beside_the_share():
    """The review of 2026-12-03: 34 of the 76 lifts of the first exercise rested on a member
    named in one or two postings, because 10% of a small competency is one or two postings
    ("Design UI/UX" through a cloud platform named in 2 of its 17). A competency HOLDS a
    listed skill only when enough of its postings name it, as a share and as a number."""
    cfg = F.FutureConfig()
    assert cfg.min_member_share == 0.10 and cfg.min_member_postings == 3
    small = _comp("c1", 17, ["design screens"])
    two = _one(small, _rows(small, tools={"dockish": 2}))             # 2 of 17 = 11.8%
    assert two["lift"] is None and two["label"] == F.NOT_LISTED
    e = _by_member(two)[("dockish", "A2")]
    assert e["share"] >= 0.10 and e["n_postings"] == 2 and not e["above_floor"] and not e["counts"]
    assert _one(small, _rows(small, tools={"dockish": 2}), SHARE_ONLY)["lift"] == 0.6
    three = _one(small, _rows(small, tools={"dockish": 3}))
    assert three["lift"] == 0.6 and three["decided_by"]["n_postings"] == 3
    # the number alone is not enough either: 3 of 60 postings is 5%
    big = _comp("c2", 60, ["design screens"])
    assert _one(big, _rows(big, tools={"dockish": 3}))["lift"] is None
    assert _one(big, _rows(big, tools={"dockish": 6}))["lift"] == 0.6
    # a knowledge object carries the count the run stored for it, and is asked the same
    obj = _comp("c3", 20, ["do things"], objects=[("Dockish", 2)])
    assert _one(obj, _rows(obj))["lift"] is None
    assert _one(obj, _rows(obj), SHARE_ONLY)["lift"] == 0.6
    # asked of the report skill, the number is the postings of all its members together
    ref = _reference(links=LINKS + [_link("dockish two", "A2")])
    c = _comp("c4", 20, ["build things"])
    rows = _rows(c, tools={"dockish": 2})
    rows += [(f"c4-p{i}#001:30-39:TT:x", f"c4-p{i}#001", f"c4-p{i}", "TT", "dockish two")
             for i in (10, 11)]
    assert _one(c, rows, reference=ref)["lift"] is None
    assert _one(c, rows, F.FutureConfig(floor_level="report_skill"), reference=ref)["lift"] == 0.6


def test_maximum_weighted_mean_and_coverage_are_the_hand_computed_values():
    c = _comp("c1", 20, ["build things"])
    rows = _rows(c, tools={"dockish": 10}, knowledge={"machine learning": 4})
    rec = _one(c, rows)
    assert rec["max"] == 0.8 and rec["lift"] == 0.8 and rec["aggregation"] == "max"
    # the mean over the LISTED members only: (0.8 x 0.2 + 0.6 x 0.5) / (0.2 + 0.5)
    assert abs(rec["mean_over_listed_members"] - 0.46 / 0.7) < 1e-6
    # the prevalence-weighted mean of the proposal is over ALL member skills. This
    # competency has three: its phrase (every posting, listed by no report, weight nothing),
    # "dockish" (half) and "machine learning" (a fifth): 0.46 / (1.0 + 0.5 + 0.2)
    assert rec["n_member_skills"] == 3 and rec["sum_of_member_shares"] == 1.7
    assert abs(rec["prevalence_weighted_mean"] - 0.46 / 1.7) < 1e-6
    assert rec["prevalence_weighted_mean"] < rec["mean_over_listed_members"] < rec["max"]
    # postings 0..9 name "dockish", postings 0..3 "machine learning": 10 of 20 are covered
    assert rec["coverage"] == 0.5 and rec["n_postings"] == 20
    mean = _one(c, rows, F.FutureConfig(aggregation="prevalence_weighted_mean"))
    assert abs(mean["lift"] - 0.46 / 1.7) < 1e-6 and mean["max"] == 0.8
    assert T.aggregate([(0.8, 0.2), (0.6, 0.5)])["max"] == 0.8      # the kernel of temporal.py
    try:
        _one(c, rows, F.FutureConfig(aggregation="median"))
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown aggregation was accepted")


def test_the_weighted_mean_is_diluted_by_the_members_no_report_lists():
    """The review of 2026-12-03: as first built, the "weighted mean" was a mean over the
    matched members only. It could not fall below the smallest listed score, so a
    competency of 2,631 postings got 0.87 from a tool named in 3% of them, and the mean rule
    amounted to having no floor. The proposal's rule is the mean over the member skills of
    the competency ("agregasi bobot tren keterampilan penyusunnya")."""
    mean_rule = F.FutureConfig(aggregation="prevalence_weighted_mean")
    c = _comp("c1", 100, ["review things"])
    # one listed tool in 30 of 100 postings, beside five tools no report lists
    plain = {f"plain{i}": 80 for i in range(5)}
    rec = _one(c, _rows(c, tools={"dockish": 30, **plain}), mean_rule)
    # 0.6 x 0.3 / (1.0 phrase + 0.3 + 5 x 0.8)
    assert abs(rec["lift"] - 0.18 / 5.3) < 1e-6 and rec["mean_over_listed_members"] == 0.6
    assert rec["n_member_skills"] == 7
    # more unlisted members, a lower mean; the maximum does not move
    fewer = _one(c, _rows(c, tools={"dockish": 30}), mean_rule)
    assert abs(fewer["lift"] - 0.18 / 1.3) < 1e-6 and fewer["lift"] > rec["lift"]
    assert fewer["max"] == rec["max"] == 0.6
    # the mean is never above the maximum, and equals it only when every member is listed
    # at the top score
    only = _comp("c2", 10, ["machine learning"])
    whole = _one(only, _rows(only), mean_rule)
    assert whole["lift"] == whole["max"] == 0.8 and whole["n_member_skills"] == 1
    for r in (rec, fewer, whole):
        assert r["prevalence_weighted_mean"] <= r["max"]


def test_every_lift_names_its_member_under_both_rules():
    """The review of 2026-12-03: under the mean rule a competency got a value from a member
    under the floor and named no member, so the dashboard said "tidak tercantum" beside a
    value that ordered it. A value never comes without the member, the row and the source
    it rests on, and under the mean rule the floor is honoured (a switch)."""
    mean_rule = F.FutureConfig(aggregation="prevalence_weighted_mean")
    assert mean_rule.mean_honours_floor
    c = _comp("c1", 20, ["build things"])
    rows = _rows(c, knowledge={"machine learning": 1})          # 1 of 20 postings: 5%
    # the floor is honoured: the competency does not hold the skill, under either rule
    for cfg in (F.FutureConfig(), mean_rule):
        rec = _one(c, rows, cfg)
        assert rec["lift"] is None and rec["label"] == F.NOT_LISTED and rec["decided_by"] is None
    # the switch: under the mean every listed member adds its part, and the one that adds
    # it is named
    loose = _one(c, rows, F.FutureConfig(aggregation="prevalence_weighted_mean",
                                         mean_honours_floor=False))
    assert abs(loose["lift"] - 0.8 * 0.05 / 1.05) < 1e-6 and loose["label"] == F.LISTED
    d = loose["decided_by"]
    assert d["member"] == "machine learning" and d["row_id"] == "A1" and d["source"] == WEF
    assert d["counts"] and not d["above_floor"] and d in loose["basis"]
    assert loose["decided_by_members"][0]["part_of_the_mean"] == loose["lift"]
    # several members: the one that adds most is named first, and the parts add up
    rows = _rows(c, tools={"dockish": 10}, knowledge={"machine learning": 4})
    rec = _one(c, rows, mean_rule)
    assert [m["member"] for m in rec["decided_by_members"]] == ["dockish", "machine learning"]
    assert rec["decided_by"]["member"] == "dockish"                 # 0.6 x 0.5 > 0.8 x 0.2
    assert abs(sum(m["part_of_the_mean"] for m in rec["decided_by_members"]) - rec["lift"]) < 1e-5
    assert _one(c, rows)["decided_by"]["member"] == "machine learning"      # the maximum
    # on many invented competencies, under every setting: a value names member, row, source
    import random
    rng = random.Random(11)
    comps, all_rows = [], []
    for i in range(60):
        x = _comp(f"k{i}", rng.choice([4, 9, 17, 40, 120]), ["build things", "ship ab/cd flows"])
        comps.append(x)
        n = x["n_postings"]
        all_rows += _rows(x, tools={"dockish": rng.randint(0, n), "plain": rng.randint(0, n),
                                    "skyformation": rng.randint(0, n)},
                          knowledge={"machine learning": rng.randint(0, n),
                                     "data entry": rng.randint(0, n)})
    for cfg in (F.FutureConfig(), SHARE_ONLY, mean_rule,
                F.FutureConfig(aggregation="prevalence_weighted_mean", mean_honours_floor=False),
                F.FutureConfig(floor_level="report_skill"),
                F.FutureConfig(allow_lowering=True), F.FutureConfig(min_member_postings=5)):
        out = F.compute(comps, all_rows, _reference(), cfg, categories=CATEGORIES)
        n_lifted = 0
        for cid, rec in out["competencies"].items():
            if rec["lift"] is None:
                assert rec["decided_by"] is None and rec["label"] == F.NOT_LISTED, (cfg, cid)
                continue
            n_lifted += 1
            d = rec["decided_by"]
            assert d and d["member"] and d["row_id"] and d["source"] == WEF, (cfg, cid)
            assert d["counts"] and d in rec["basis"] and rec["decided_by_members"], (cfg, cid)
            assert rec["label"] == F.LISTED
        assert n_lifted and out["summary"]["all_competencies"]["n_lifted_without_a_named_member"] == 0


def test_a_compound_term_is_found_inside_a_key_and_a_term_of_one_run_is_not():
    """The rule for a term written with a slash or a hyphen (the review of 2026-12-03: the
    object "CI/CD pipelines" did not reach the row that the object "CI/CD" reached, so three
    competencies were traced to a tool of the sentence instead of their own object)."""
    assert F.found_inside("machine learning") and F.found_inside("ci/cd")
    assert F.found_inside("e-commerce") and F.found_inside("tcp/ip")
    assert not F.found_inside("testing") and not F.found_inside("c++")
    assert not F.found_inside("ci/cd", compound=False) and F.found_inside("a b", compound=False)
    c = _comp("c1", 10, ["maintain ab/cd pipelines"])
    rec = _one(c, _rows(c))
    e = _by_member(rec)[("ab/cd", "A2")]
    assert e["match"] == F.KIND_PHRASE and e["scopes"] == [F.SCOPE_PHRASE] and rec["lift"] == 0.6
    # as whole words only: glued to a letter or a digit on either side it is another word
    for phrase in ("maintain ab/cde pipelines", "maintain xab/cd pipelines", "maintain ab cd"):
        other = _comp("c2", 10, [phrase])
        assert _one(other, _rows(other))["n_matched_members"] == 0, phrase
    # a mark around it does not hide it
    marked = _comp("c3", 10, ["maintain (ab/cd)-based pipelines"])
    assert _one(marked, _rows(marked))["lift"] == 0.6
    # the switch: only the exact key, as in the first version
    off = F.FutureConfig(match_compound_terms_inside=False)
    assert _one(c, _rows(c), off)["n_matched_members"] == 0
    exact = _comp("c4", 10, ["do things"], objects=[("AB/CD", 6)])
    assert _one(exact, _rows(exact), off)["lift"] == 0.6
    # the competency's own object decides before a tool of the sentence with the same score
    both = _one(c, _rows(c, tools={"dockish": 4}))
    assert both["decided_by"]["member"] == "ab/cd" and both["decided_by"]["share"] == 1.0
    s = F.compute([c], _rows(c, tools={"dockish": 4}), _reference(), categories=CATEGORIES)
    assert s["summary"]["all_competencies"]["lifted_per_deciding_scope"] == {
        "the competency's own phrase or object": 1}
    assert "one compound token" in s["rule"]


def test_the_floor_can_be_asked_of_the_report_skill_instead_of_one_member():
    ref = _reference(links=LINKS + [_link("dockish two", "A2"), _link("dockish three", "A2")])
    c = _comp("c1", 30, ["build things"])
    rows = _rows(c, tools={"dockish": 2})
    cid = c["competency_id"]
    # three tools of the same report skill, each in 2 of 30 postings, in different postings
    for name, start in (("dockish two", 10), ("dockish three", 20)):
        for i in range(start, start + 2):
            sid = f"{cid}-p{i}#001"
            rows.append((f"{sid}:30-39:TT:{name}", sid, f"{cid}-p{i}", "TT", name))
    assert _one(c, rows, reference=ref)["lift"] is None                  # each 6.7%
    together = _one(c, rows, F.FutureConfig(floor_level="report_skill"), reference=ref)
    assert together["lift"] == 0.6                                         # together 20%


def test_not_listed_gives_no_value_and_never_a_half():
    c = _comp("c1", 10, ["write documentation"])
    rec = _one(c, _rows(c, tools={"plainthing": 9}))
    assert rec["lift"] is None and rec["max"] is None and rec["prevalence_weighted_mean"] is None
    assert rec["label"] == F.NOT_LISTED == "tidak tercantum" and rec["coverage"] == 0.0
    assert rec["decided_by"] is None and 0.5 not in (rec["lift"], rec["max"])
    assert rec["evidence_status"] == "prior eksternal global, bukan bukti kebutuhan Indonesia"


def test_a_declining_row_is_a_label_and_never_lowers():
    c = _comp("c1", 10, ["do data entry for forms"])
    rec = _one(c, _rows(c))
    e = _by_member(rec)[("data entry", "D1")]
    assert rec["lift"] is None and not e["orders"] and "menurun" in e["label_only_because"]
    assert rec["other_listings"][0]["report_skill"] == "Invented declining skill"
    # beside a rising member the declining one changes nothing
    both = _one(c, _rows(c, tools={"dockish": 5}))
    assert both["lift"] == 0.6
    # the ablation switch: only then a negative value, and only without a rising member
    low = _one(c, _rows(c), F.FutureConfig(allow_lowering=True))
    assert low["lift"] == -0.7
    assert _one(c, _rows(c, tools={"dockish": 5}), F.FutureConfig(allow_lowering=True))["lift"] == 0.6


def test_another_report_is_shown_with_its_name_and_gives_no_lift():
    c = _comp("c1", 10, ["build things"])
    rec = _one(c, _rows(c, knowledge={"testing": 8}))
    assert rec["lift"] is None and rec["label"] == F.NOT_LISTED
    assert rec["other_listings"] == [{"source": "Another_Report_2024",
                                      "report_skill": "Invented skill C",
                                      "label_only_because": "sumber lain, tidak mengurutkan"}]
    # the switch that lets it order (a decision for the researcher and the promotors). The
    # invented row of that report is not checked, so naming its source is not enough: it
    # stays a label, now for that reason, until the exercise on unchecked rows is asked for
    named = _one(c, _rows(c, knowledge={"testing": 8}),
                 F.FutureConfig(sources_in_order=(WEF, "Another_Report_2024")))
    assert named["lift"] is None
    assert named["other_listings"][0]["label_only_because"] == \
        "baris belum diperiksa terhadap laporan"
    wide = _one(c, _rows(c, knowledge={"testing": 8}),
                F.FutureConfig(sources_in_order=(WEF, "Another_Report_2024"),
                               checked_rows_only=False))
    assert wide["lift"] == 0.9 and wide["decided_by"]["source"] == "Another_Report_2024"


def test_a_suggestion_never_orders_whatever_the_configuration_says():
    c = _comp("c1", 10, ["build things"])
    rows = _rows(c, tools={"magic tool": 9, "wonder kit": 9})
    for cfg in (F.FutureConfig(),
                F.FutureConfig(sources_in_order=(WEF, "Expert_consensus", ""))):
        rec = _one(c, rows, cfg)
        assert rec["lift"] is None
        assert {e["label_only_because"] for e in rec["basis"]} == {F.SUGGESTION}
    assert F.SUGGESTION == "saran, bukan bukti"


def test_checked_rows_only_stops_a_draft_row_and_embedding_matching_is_not_built():
    ref = _reference(prior=PRIOR + [_prior_row("U1", WEF, "Invented unchecked skill", score="0.7")],
                     links=LINKS + [_link("drafty", "U1")])
    c = _comp("c1", 10, ["build things"])
    rows = _rows(c, tools={"drafty": 9})
    # the default: a row nobody compared with its report is a label, shown with its reason
    strict = _one(c, rows, reference=ref)
    assert strict["lift"] is None and strict["label"] == F.NOT_LISTED
    assert "belum diperiksa" in strict["basis"][0]["label_only_because"]
    assert strict["other_listings"] == [{"source": WEF, "report_skill": "Invented unchecked skill",
                                         "label_only_because":
                                             "baris belum diperiksa terhadap laporan"}]
    # the exercise, asked for by name, says what it is in its first line
    assert _one(c, rows, EXERCISE, reference=ref)["lift"] == 0.7
    out = F.compute([c], rows, ref, EXERCISE, categories=CATEGORIES)
    assert out["unchecked_rows_give_a_lift"] and out["notice"].startswith(
        "ENGINEERING EXERCISE ON UNCHECKED ROWS")
    assert "ROWS NOT YET CHECKED" in out["rule"]
    plain = F.compute([c], rows, ref, categories=CATEGORIES)
    assert not plain["unchecked_rows_give_a_lift"] and "give NO lift" in plain["notice"]
    # every row travels with its note and with whether it may order
    assert plain["rows"]["U1"] == {
        "source": WEF, "report_skill": "Invented unchecked skill", "direction": "rising",
        "score": 0.7, "score_rule": F.LEGACY_RULE, "checked": False, "note": "",
        "may_order": False, "label_only_because": "baris belum diperiksa terhadap laporan"}
    assert plain["rows"]["A1"]["may_order"] and out["rows"]["U1"]["may_order"]
    # with the default, the tracked draft lifts nothing at all
    real = F.load_reference()
    assert all(F.why_not_ordering(r, F.FutureConfig()) for r in real.rows.values())
    try:
        _one(c, rows, F.FutureConfig(use_embedding=True))
    except NotImplementedError:
        return
    raise AssertionError("embedding matching ran although it is not built")


def test_members_are_the_tools_of_the_same_sentence_never_of_the_whole_posting():
    c = _comp("c1", 10, ["build things"])
    rows = _rows(c)
    cid = c["competency_id"]
    # the same postings name "dockish" in ANOTHER sentence: not a member
    rows += [(f"{cid}-p{i}#002:0-7:TT", f"{cid}-p{i}#002", f"{cid}-p{i}", "TT", "dockish")
             for i in range(10)]
    assert _one(c, rows)["n_matched_members"] == 0
    # soft skills and work behaviours of the sentence are not members either
    rows += [(f"{cid}-p{i}#001:40-49:SS", f"{cid}-p{i}#001", f"{cid}-p{i}", "SS", "machine learning")
             for i in range(10)]
    assert _one(c, rows)["n_matched_members"] == 0
    # the member scopes are a switch
    with_tool = _rows(c, tools={"dockish": 5})
    assert _one(c, with_tool)["lift"] == 0.6
    assert _one(c, with_tool, F.FutureConfig(member_scopes=(F.SCOPE_PHRASE,)))["lift"] is None


def test_every_lifted_competency_names_its_member_its_report_skill_and_its_source():
    comps = [_comp("c1", 10, ["develop machine learning models"]),
             _comp("c2", 10, ["build things"]),
             _comp("c3", 10, ["build other things"], status=STATUS_EXPLORATORY),
             _comp("c4", 10, ["ship things"], status=STATUS_CANDIDATE)]
    rows = (_rows(comps[0]) + _rows(comps[1], tools={"dockish": 5})
            + _rows(comps[2], tools={"dockish": 5}) + _rows(comps[3]))
    out = F.compute(comps, rows, _reference(), categories=CATEGORIES)
    assert out["version"] == "future-v2" == F.FUTURE_VERSION
    assert out["evidence_status"] == F.EVIDENCE_STATUS
    assert out["reference_is_a_draft"] and "Not a finding" in out["notice"]
    for cid, rec in out["competencies"].items():
        if rec["lift"] is None:
            continue
        d = rec["decided_by"]
        assert d["member"] and d["report_skill"] and d["source"] == WEF and d["row_id"], cid
        assert d in rec["basis"] and 0 < d["share"] <= 1 and d["match"] in F._KIND_RANK
    # the working list is every status of WORKING_STATUSES (today eksploratif_menunggu_korpus),
    # not the exploratory competency
    s = out["summary"]
    assert s["working_list"]["n"] == 3 and s["all_competencies"]["n"] == 4
    assert s["working_list"]["n_with_a_lift"] == 2 and s["all_competencies"]["n_with_a_lift"] == 3
    assert s["working_list"]["competencies_per_source"]["a member at or above the floor"] == {WEF: 2}
    assert s["working_list"]["competencies_per_match_kind"]["the deciding member"] == {
        F.KIND_EXACT: 1, F.KIND_PHRASE: 1}
    assert STATUS_AWAITING in WORKING_STATUSES and s["working_list_statuses"][0] == STATUS_AWAITING
    assert out["sources"][WEF]["role"] == "mengurutkan"
    assert out["sources"]["Expert_consensus"]["role"] == F.SUGGESTION


def _run_dir(comps, rows, name="run_x") -> Path:
    import pandas as pd
    run = Path(tempfile.mkdtemp(prefix="future_run_")) / name
    run.mkdir()
    stored = [{k: v for k, v in c.items() if k != "_phrases"} for c in comps]
    (run / "competencies.json").write_text(json.dumps(stored, indent=2), encoding="utf-8")
    pd.DataFrame(rows, columns=["evidence_id", "sentence_id", "posting_id", "tag", "key"]
                 ).to_parquet(run / "evidence.parquet", index=False)
    return run


def test_the_side_file_changes_no_file_of_the_run_and_never_goes_under_the_gold_tree():
    comps = [_comp("c1", 10, ["build things"], statement="Build things"),
             _comp("c2", 12, ["develop machine learning models"],
                   statement="Develop machine learning models")]
    run = _run_dir(comps, _rows(comps[0], tools={"siem": 6}) + _rows(comps[1]))
    before = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in run.iterdir()}
    out = F.write(run)                    # the tracked draft reference; invented evidence
    after = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in run.iterdir()}
    assert set(after) - set(before) == {"future_relevance.json"} and F.FILE_NAME in after
    assert all(after[k] == v for k, v in before.items())
    stored = F.load(run)
    assert stored["run"] == "run_x" and stored["competencies"].keys() == {"c1", "c2"}
    assert stored["files"]["external_prior"]["sha256"] == F.file_sha256(F.PRIOR_FILE)
    # THE DRAFT LIFTS NOTHING: the side file a profile carries holds labels only
    assert not stored["unchecked_rows_give_a_lift"] and stored["config"]["checked_rows_only"]
    assert all(r["lift"] is None for r in stored["competencies"].values())
    c1 = stored["competencies"]["c1"]
    assert c1 == json.loads(json.dumps(out["competencies"]["c1"]))
    assert c1["other_listings"][0]["label_only_because"] == "baris belum diperiksa terhadap laporan"
    assert stored["summary"]["order"]["n_lifted"] == 0
    assert stored["summary"]["order"]["with_against_without_the_lift"]["n_that_change_rank"] == 0
    # the exercise on unchecked rows is refused under the name a profile reads, and is
    # written beside it under its own name
    try:
        F.write(run, EXERCISE)
    except ValueError as exc:
        assert F.EXERCISE_FILE_NAME in str(exc)
    else:
        raise AssertionError("an exercise on unchecked rows was written as the profile's file")
    assert hashlib.sha256((run / F.FILE_NAME).read_bytes()).hexdigest() == after[F.FILE_NAME]
    ex = F.write(run, EXERCISE, out_name=F.EXERCISE_FILE_NAME)
    assert ex["unchecked_rows_give_a_lift"] and ex["notice"].startswith("ENGINEERING EXERCISE")
    # the basis names the tool; the statement of the competency still names none
    x1 = ex["competencies"]["c1"]
    assert x1["decided_by"]["member"] == "siem" and x1["lift"] == 0.63
    assert F.load(run)["competencies"]["c1"]["lift"] is None      # the profile's file is unmoved
    # the same members under other settings, one changed at a time, computed in memory
    v = stored["summary"]["variants"]
    assert v["as configured"]["n_lifted_in_the_working_list"] == 0
    assert v["checked_rows_only=False"]["n_lifted_in_the_working_list"] == 2
    assert {"min_member_postings=1 (the share alone)", "min_member_postings=3",
            "min_member_postings=5", "aggregation=prevalence_weighted_mean"} <= set(v)
    assert ex["summary"]["variants"]["checked_rows_only=True"]["n_lifted_in_the_working_list"] == 0
    statements = json.loads((run / "competencies.json").read_text(encoding="utf-8"))
    assert [c["statement"]["text"] for c in statements] == ["Build things",
                                                            "Develop machine learning models"]
    assert "siem" not in json.dumps([c["statement"] for c in statements]).lower()
    assert stored["summary"]["order"]["n_working_list"] == 2
    try:
        F.write(F.GS_DIR / "_future_should_not_exist")
    except ValueError:
        assert not (F.GS_DIR / "_future_should_not_exist").exists()
    else:
        raise AssertionError("future relevance was allowed under DATA/gold_standard/")
    assert F.load(run.parent / "no_such_run") is None


def test_the_pipeline_writes_the_side_file_after_a_pool_run_and_the_module_stays_free():
    from competency import pipeline as PL
    src = inspect.getsource(PL.main)
    assert src.index("strata.write(") < src.index("future.write(")
    # the step calls no paid model, no network and no collection
    mod = inspect.getsource(F)
    for banned in ("capped_caller", "run_llm", "call_model", "requests", "urllib", "openrouter",
                   "acquisition", "SentenceTransformer"):
        assert banned not in mod, banned
    # ... and it does not read the pre-approval mapper or anything quarantined
    assert "future_weight_mapping" not in mod and "from legacy" not in mod


# ------------------------------------------------------------------ 3. temporal-v2
def _months(n_per_window=300, windows=4):
    return {f"p{w}_{i}": 2025 * 12 + 6 * w + (i % 6) for w in range(windows)
            for i in range(n_per_window)}


def _item(share_by_window, n_per_window=300):
    return {f"p{w}_{i}" for w, s in enumerate(share_by_window)
            for i in range(int(round(s * n_per_window)))}


ITEMS = {"a": _item([0.40, 0.42, 0.44, 0.46]), "b": _item([0.30, 0.20, 0.12, 0.08]),
         "c": _item([0.10, 0.12, 0.20, 0.30])}


def test_a_run_that_passes_no_prior_keeps_the_numbers_of_temporal_v1():
    cfg = T.TemporalConfig()
    assert cfg.version == "temporal-v3" and cfg.direction_cut == 0.05
    r = T.analyse(ITEMS, _months())
    assert r["config"]["version"] == "temporal-v3" and r["prior"].startswith("none passed")
    current = T._percentile_rank([x["current_share"] for x in r["items"]])
    slope = T._percentile_rank([x["relative_slope"] for x in r["items"]])
    for x, a, b in zip(r["items"], current, slope):
        # the formula of temporal-v1, bit for bit: the prior part is 0.5 for every item
        assert x["persistence_weight"] == 0.50 * a + 0.25 * b + 0.25 * 0.5
        assert x["prior"] == 0.5 and not x["prior_matched"] and x["prior_source"] == ""
        parts = x["persistence_parts"]
        assert set(parts) == {"prevalence", "trend", "prior"} and parts["prior"] == 0.125
        assert abs(sum(parts.values()) - x["persistence_weight"]) < 1e-12


def test_the_prior_reaches_an_item_with_its_source_and_is_kept_inside_zero_to_one():
    by_item = {"a": (0.8, WEF, "Invented skill A"), "b": (-0.6, WEF), "c": (None, "")}
    r = T.analyse(ITEMS, _months(), prior_by_item=by_item)
    by = {x["item"]: x for x in r["items"]}
    assert r["prior"].startswith("per item") and r["n_prior_matched"] == 2
    assert by["a"]["prior"] == 0.8 and by["a"]["prior_source"] == WEF
    assert by["a"]["prior_domain"] == "Invented skill A" and by["a"]["prior_matched"]
    assert abs(by["a"]["persistence_parts"]["prior"] - 0.25 * 0.8) < 1e-12
    # a negative prior is kept at 0: a listing never gives a negative part
    assert by["b"]["prior"] == 0.0 and by["b"]["persistence_parts"]["prior"] == 0.0
    # not listed: no prior at all, never the neutral 0.5
    assert by["c"]["prior"] is None and not by["c"]["prior_matched"]
    assert by["c"]["persistence_parts"]["prior"] == 0.0
    for x in r["items"]:
        assert abs(sum(x["persistence_parts"].values()) - x["persistence_weight"]) < 1e-12
    # a value above 1 is kept at 1, in the label-keyed path as well
    big = T.analyse(ITEMS, _months(), prior={"a": (1.7, "dom", "Some_Source"), "b": (-0.4, "d")})
    by = {x["item"]: x for x in big["items"]}
    assert by["a"]["prior"] == 1.0 and by["a"]["prior_source"] == "Some_Source"
    assert by["b"]["prior"] == 0.0 and by["c"]["prior"] == 0.5
    assert "status" not in by["a"]


def test_the_direction_cut_is_a_setting_and_the_prior_file_keeps_its_source():
    r = T.analyse(ITEMS, _months())
    assert {x["item"]: x["direction"] for x in r["items"]} == {"a": "datar", "b": "turun", "c": "naik"}
    wide = T.analyse(ITEMS, _months(), T.TemporalConfig(direction_cut=0.01))
    assert {x["item"]: x["direction"] for x in wide["items"]}["a"] == "naik"
    # load_prior reads the versioned reference: the source is kept, only the sources that may
    # order are read, and no declining row gives an entry
    # (temporal-v3) a row no person has compared with its report gives nothing
    assert set(T.load_prior()) <= set(T.load_prior(checked_only=False))
    if not any(r.checked for r in F.load_prior_rows().values()):
        assert T.load_prior() == {}
    prior = T.load_prior(checked_only=False)
    assert prior["machine learning"] == (0.75, "AI, automation and data application", WEF)
    assert all(src == WEF and 0.0 < value <= 1.0 for value, _skill, src in prior.values())
    assert "data entry" not in prior and "sql" not in prior and "legacy php" not in prior
    assert "sql" in T.load_prior(sources=("ONET_BrightOutlook_2024",), checked_only=False)
    # the pre-approval layout can still be read, with its source and without negative priors
    old = T.load_prior(T.FUTURE_DOMAINS)
    assert old["sql"][2] == "ONET_BrightOutlook_2024" and "data entry" not in old
    assert all(0.0 < v[0] <= 1.0 for v in old.values())


def test_the_three_part_persistence_weight_of_a_competency_is_reported_and_orders_nothing():
    """Proposal 3.3.4 and Tabel 1.2: a persistence weight that joins current prevalence,
    the corpus trend and the external prior. The run passes no prior to its time analysis
    (the prior enters one order once), so the weight with all three parts is computed after
    the run, with the lift as the prior, and REPORTED beside the weight of the run."""
    months = _months()
    r = T.analyse(ITEMS, months)                               # what a run stores
    by = {x["item"]: x for x in r["items"]}
    comps = []
    for cid, n, phrase in (("a", 10, "develop machine learning models"), ("b", 10, "build things"),
                           ("c", 10, "ship things")):
        c = _comp(cid, n, [phrase])
        c["temporal"] = {k: by[cid][k] for k in ("current_share", "relative_slope",
                                                 "persistence_weight")}
        comps.append(c)
    extra = _comp("d", 10, ["build other things"])              # no time row
    extra["temporal"] = None
    rows = _rows(comps[0]) + _rows(comps[1], tools={"dockish": 5}) + _rows(comps[2]) + _rows(extra)
    out = F.compute(comps + [extra], rows, _reference(), categories=CATEGORIES)
    recs = out["competencies"]
    assert recs["a"]["lift"] == 0.8 and recs["b"]["lift"] == 0.6 and recs["c"]["lift"] is None
    # the helper is the formula of the time analysis with a prior per item, bit for bit
    again = {x["item"]: x for x in T.analyse(ITEMS, months, prior_by_item={
        "a": (0.8, WEF), "b": (0.6, WEF)})["items"]}
    parts = T.persistence_parts([by[k]["current_share"] for k in "abc"],
                                [by[k]["relative_slope"] for k in "abc"], [0.8, 0.6, None])
    for k, p in zip("abc", parts):
        assert p["weight"] == again[k]["persistence_weight"]
        assert p["parts"] == again[k]["persistence_parts"]
    for k in "abc":
        p = recs[k]["persistence"]
        assert abs(p["weight_with_the_prior"] - again[k]["persistence_weight"]) < 1e-6
        assert abs(sum(p["parts"].values()) - p["weight_with_the_prior"]) < 1e-5
        # the weight the run stored is reproduced from the stored figures, and kept beside
        assert p["weight_of_the_run"] == by[k]["persistence_weight"] and p["run_weight_reproduced"]
    assert recs["a"]["persistence"]["prior"] == 0.8 and recs["a"]["persistence"]["prior_source"] == WEF
    assert abs(recs["a"]["persistence"]["parts"]["prior"] - 0.25 * 0.8) < 1e-9
    # not listed: no prior part, never the neutral half
    assert recs["c"]["persistence"]["prior"] is None and recs["c"]["persistence"]["parts"]["prior"] == 0.0
    assert recs["d"]["persistence"] is None                     # no time row, no weight
    block = out["persistence_with_the_prior"]
    assert block["n_with_a_time_row"] == 3 and block["n_with_a_prior"] == 2
    assert block["n_whose_run_weight_is_reproduced"] == 3 and block["version"] == "temporal-v3"
    assert "orders nothing" in block["role"]
    # NO ORDER READS IT: putting any number there changes neither order
    listed = [dict(c, future=recs[c["competency_id"]]) for c in comps]
    turned = [dict(c, future={**c["future"], "persistence": {"weight_with_the_prior": 9.9 - i}})
              for i, c in enumerate(listed)]
    assert _ids(DL.priority_order(listed)) == _ids(DL.priority_order(turned))
    assert _ids(DL.priority_order_v2(listed)) == _ids(DL.priority_order_v2(turned))
    for fn in (DL.priority_order, DL.priority_order_v2, DL.priority_scores_v2):
        assert "weight_with_the_prior" not in inspect.getsource(fn)


def test_the_run_report_stores_the_settings_of_the_time_analysis():
    from competency import pipeline as PL
    src = inspect.getsource(PL.run)
    assert '"config": t["config"]' in src and '"persistence_parts"' in src
    # the pipeline passes no prior: the competencies' numbers stay those of temporal-v1
    assert "T.analyse(items, months, temporal_cfg)" in src and "prior_by_item" not in src


# ------------------------------------------------------------------ 4. priority-v2
def _c(cid, status, n, lift=None, weight=None, slope=None, kkni=None):
    c = {"competency_id": cid, "n_postings": n, "share_of_postings": n / 1000,
         "contract": {"status": status, "blockers": []}, "kkni": kkni,
         "future": {"lift": lift}}
    if weight is not None or slope is not None:
        c["temporal"] = {"persistence_weight": weight, "relative_slope": slope}
    return c


def _ids(comps):
    return [c["competency_id"] for c in comps]


def test_status_always_comes_first_in_the_second_order():
    comps = [_c("ready", STATUS_READY, 1), _c("cand", STATUS_CANDIDATE, 5),
             _c("wait", STATUS_AWAITING, 50), _c("expl", STATUS_EXPLORATORY, 9999, lift=1.0),
             _c("wait2", STATUS_AWAITING, 5, lift=1.0)]
    got = _ids(DL.priority_order_v2(comps))
    assert got[0] == "ready" and got[1] == "cand" and got[-1] == "expl"
    assert set(got[2:4]) == {"wait", "wait2"}
    # the largest demand and the highest lift together do not lift an exploratory one
    for cfg in (DL.PriorityConfig(), DL.PriorityConfig(lambda_future=1.0),
                DL.PriorityConfig(use_future=False), DL.PriorityConfig(percentile_within_status=False)):
        assert _ids(DL.priority_order_v2(comps, cfg))[-1] == "expl"
    # an effective status capped by a delta is the status that orders, as in the first order
    capped = [dict(_c("x", STATUS_CANDIDATE, 99, lift=1.0),
                   delta={"effective_status": STATUS_EXPLORATORY}), _c("y", STATUS_AWAITING, 1)]
    assert _ids(DL.priority_order_v2(capped)) == ["y", "x"]


def test_without_the_future_weight_the_second_order_is_exactly_the_demand_order():
    import random
    rng = random.Random(3)
    statuses = [STATUS_EXPLORATORY, STATUS_AWAITING, STATUS_CANDIDATE]
    comps = [_c(f"c{i:03d}", rng.choice(statuses), rng.choice([1, 2, 5, 5, 9, 40, 40, 300]),
                lift=rng.choice([None, 0.6, 0.85, 1.0]), weight=rng.random()) for i in range(200)]
    from competency import STATUS_RANK
    demand = sorted(comps, key=lambda c: (-STATUS_RANK[c["contract"]["status"]], -c["n_postings"],
                                         c["competency_id"]))
    off = DL.PriorityConfig(use_future=False)
    assert _ids(DL.priority_order_v2(comps, off)) == _ids(demand)
    assert _ids(DL.priority_order_v2(comps, off, future={c["competency_id"]: 1.0 for c in comps})) \
        == _ids(demand)
    assert _ids(DL.priority_order_v2(comps)) != _ids(demand)        # the lift does order
    # no lift anywhere: the default configuration gives the demand order as well
    assert _ids(DL.priority_order_v2(comps, future={})) == _ids(demand)


def test_a_listed_competency_moves_up_only_inside_its_status():
    comps = [_c(f"w{i}", STATUS_AWAITING, 100 - i) for i in range(10)]
    comps += [_c(f"e{i}", STATUS_EXPLORATORY, 500 - i) for i in range(5)]
    base = _ids(DL.priority_order_v2(comps, future={}))
    lifted = _ids(DL.priority_order_v2(comps, future={"w6": 1.0, "e4": 1.0}))
    assert base.index("w6") == 6 and lifted.index("w6") < 6
    assert lifted.index("e4") < base.index("e4") and lifted.index("e4") >= 10
    assert [x for x in lifted if x != "w6" and x.startswith("w")] == [
        x for x in base if x != "w6" and x.startswith("w")]
    # the hand-computed score: 0.75 x percentile of the demand + 0.25 x lift
    s = DL.priority_scores_v2(comps, future={"w6": 1.0})
    assert abs(s["w6"]["score"] - (0.75 * (3 / 9) + 0.25 * 1.0)) < 1e-12
    assert abs(s["w0"]["score"] - 0.75) < 1e-12 and s["w0"]["trend_percentile"] is None
    # raise-only: a listed competency is never below an unlisted one of the same demand
    pair = [_c("a", STATUS_AWAITING, 7, lift=0.01), _c("b", STATUS_AWAITING, 7)]
    assert _ids(DL.priority_order_v2(pair)) == ["a", "b"]
    assert _ids(DL.priority_order_v2(list(reversed(pair)))) == ["a", "b"]


def test_a_competency_without_a_time_row_is_no_longer_pushed_to_the_end():
    big = _c("big", STATUS_AWAITING, 2000)                     # no time row
    small = _c("small", STATUS_AWAITING, 30, weight=0.9, slope=0.5)
    assert _ids(DL.priority_order([big, small])) == ["small", "big"]        # the first order
    assert _ids(DL.priority_order_v2([big, small])) == ["big", "small"]
    # the corpus trend enters only behind its switch AND adequate time data
    a = _c("a", STATUS_AWAITING, 10, slope=0.9)
    b = _c("b", STATUS_AWAITING, 11, slope=-0.9)
    c = _c("c", STATUS_AWAITING, 12)
    on = DL.PriorityConfig(use_trend=True, lambda_trend=0.9, lambda_future=0.0)
    assert _ids(DL.priority_order_v2([a, b, c])) == ["c", "b", "a"]
    assert _ids(DL.priority_order_v2([a, b, c], on)) == ["c", "b", "a"]      # data not adequate
    assert _ids(DL.priority_order_v2([a, b, c], on, time_data_adequate=True)) == ["a", "c", "b"]
    assert not DL.PriorityConfig().use_trend and DL.PriorityConfig().lambda_future == 0.25
    assert DL.PRIORITY_VERSION == "priority-v2"


def test_the_external_prior_never_enters_one_order_twice():
    """The persistence weight holds a prior of its own; priority-v2 holds the lift. Each
    order reads one of them and not the other."""
    v2 = inspect.getsource(DL.priority_scores_v2) + inspect.getsource(DL.priority_order_v2)
    v1 = inspect.getsource(DL.priority_order)
    assert "persistence" not in v2 and '"prior' not in v2 and "prior_" not in v2
    assert "future" not in v1 and "lift" not in v1
    comps = [_c(f"c{i}", STATUS_AWAITING, 10 + i, lift=[None, 0.9, 0.6, 1.0][i % 4],
                weight=0.1 * i, slope=0.01 * i) for i in range(12)]
    # changing every persistence weight (and so any prior inside it) leaves order v2 as it is
    other = [dict(c, temporal={"persistence_weight": 1.0 - c["temporal"]["persistence_weight"],
                               "relative_slope": c["temporal"]["relative_slope"]}) for c in comps]
    assert _ids(DL.priority_order_v2(comps)) == _ids(DL.priority_order_v2(other))
    assert _ids(DL.priority_order(comps)) != _ids(DL.priority_order(other))
    # changing every lift leaves the first order as it is
    relifted = [dict(c, future={"lift": 1.0 if c["future"]["lift"] is None else None})
                for c in comps]
    assert _ids(DL.priority_order(comps)) == _ids(DL.priority_order(relifted))
    assert _ids(DL.priority_order_v2(comps)) != _ids(DL.priority_order_v2(relifted))
    # the pipeline passes no prior into the persistence weight of a competency, and the
    # profile gives the lift to the second order only
    from competency import pipeline as PL, profile as PF
    assert "prior_by_item" not in inspect.getsource(PL.run)
    build = inspect.getsource(PF.build)
    assert "ordered = priority_order(comps)" in build and "priority_order_v2(" in build


def test_neither_kkni_nor_the_lift_reaches_the_contract():
    from competency import contract as CT
    params = set(inspect.signature(CT.decide).parameters)
    assert not params & {"kkni", "future", "lift", "prior", "future_weight", "temporal",
                         "persistence_weight"}
    src = inspect.getsource(CT).replace("__future__", "")
    assert "future" not in src and "lift" not in src and "persistence" not in src
    ok = dict(group_status=VALID, n_postings=50, grounding=1.0, okupasi_mapped=True)
    assert CT.decide(**ok)["status"] == STATUS_AWAITING
    # a competency with the highest lift and one with none get the same status and reasons
    low = dict(group_status=VALID, n_postings=2, grounding=1.0, okupasi_mapped=True)
    assert CT.decide(**low)["status"] == STATUS_EXPLORATORY
    # KKNI orders nothing in the second order either
    a = [_c("a", STATUS_AWAITING, 9, lift=0.6, kkni={"level": 3, "confident": True}),
         _c("b", STATUS_AWAITING, 9, lift=0.6, kkni={"level": 7, "confident": True}),
         _c("c", STATUS_AWAITING, 8, kkni=None)]
    b = [dict(c, kkni={"level": 5, "confident": False}) for c in a]
    assert _ids(DL.priority_order_v2(a)) == _ids(DL.priority_order_v2(b)) == ["a", "b", "c"]
    # the future module writes no status and does not import the contract
    mod = inspect.getsource(F)
    assert "contract import" not in mod and "decide(" not in mod


def test_orders_with_and_without_the_lift_are_compared_on_the_working_list_only():
    comps = [_c(f"w{i}", STATUS_AWAITING, 100 - i) for i in range(30)]
    comps += [_c("e0", STATUS_EXPLORATORY, 900)]
    for c in comps:
        c["statement"] = {"text": "Do " + c["competency_id"]}
    records = {c["competency_id"]: {"lift": None, "decided_by": None} for c in comps}
    records["w29"] = {"lift": 1.0, "decided_by": {"member": "dockish", "row_id": "A2",
                                                   "report_skill": "Invented skill B",
                                                   "share": 0.5}}
    idn = {c["competency_id"]: 9 for c in comps}
    idn["w29"] = 2
    o = F.order_comparison(comps, records, indonesian_postings=idn, top_ks=(5, 25))
    assert o["n_working_list"] == 30 and o["n_lifted"] == 1
    w = o["with_against_without_the_lift"]
    up = w["largest_moves_up"][0]
    assert up["competency_id"] == "w29" and up["rank_without_the_lift"] == 30
    # its score is 0.25 x 1.0; an unlisted one scores 0.75 x (29 - i) / 29, above 0.25 for
    # i = 0..19: twenty stay in front
    assert up["rank_with_the_lift"] == 21 and up["places_moved_up"] == 9
    assert up["indonesian_postings"] == 2 and "Invented skill B" in up["through"]
    assert len(w["largest_moves_up"]) == 1 and w["n_that_change_rank"] == 10
    assert all(m["places_moved_up"] == -1 for m in w["largest_moves_down"])
    assert w["top_k_overlap"]["5"] == {"shared": 5, "jaccard": 1.0}
    assert w["top_k_overlap"]["25"]["shared"] == 24 and w["n_entering_the_top"] == {"5": 0, "25": 1}
    assert 0.0 < w["spearman_of_ranks"] < 1.0
    assert o["lifted_and_indonesian_postings"] == {
        "n_lifted": 1, "n_with_a_known_count": 1, "n_with_no_indonesian_posting": 0,
        "n_with_fewer_than_5_indonesian_postings": 1, "in_the_top_50_with_fewer_than_5": 1}
    assert o["priority"] == asdict(DL.PriorityConfig())


# ------------------------------------------------------------------ profile
def _profile_comp(cid, text, status, n, members):
    return {"competency_id": cid, "stream": "technical", "n_postings": n,
            "share_of_postings": n / 100, "n_posting_groups": n, "group_status": "sahih",
            "n_evidence": n,
            "statement": {"text": text, "verb": text.split()[0].lower(), "krathwohl": "apply",
                          "language": "en", "grounding": 1.0, "notes": [],
                          "object": " ".join(text.split()[1:]).lower()},
            "contract": {"status": status, "blockers": []},
            "kkni": None, "cognitive": None, "okupasi": [], "coverage": None,
            "temporal": {"shares": [0.1, 0.2, 0.3], "direction": "naik", "volatility": "sedang",
                         "trend": "tidak_terdeteksi", "persistence_weight": 0.9 if cid == "c2" else 0.2},
            "evidence": {"group_id": cid, "label": text,
                         "members": [{"text": m, "tag": "SH", "n_postings": n, "n_evidence": n}
                                     for m in members],
                         "technologies": [], "knowledge_context": [], "tag_counts": {"SH": n},
                         "cohesion": 0.8,
                         "evidence_ids": [f"{cid}-p{i}#001:0-9:SH" for i in range(n)],
                         "knowledge_objects": [], "samples": []}}


def _profile_run():
    comps = [_profile_comp("c1", "Deploy cloud services", STATUS_AWAITING, 12, ["deploy cloud services"]),
             _profile_comp("c2", "Review unit tests", STATUS_AWAITING, 10, ["review unit tests"]),
             _profile_comp("c3", "Maintain data pipelines", STATUS_AWAITING, 11, ["maintain data pipelines"])]
    rows = []
    for c in comps:
        fake = {"competency_id": c["competency_id"], "n_postings": c["n_postings"],
                "_phrases": [m["text"] for m in c["evidence"]["members"]]}
        rows += _rows(fake, tools={"aws": 6, "siem": 6} if c["competency_id"] == "c1" else None)
    run = _run_dir(comps, rows, "run_p")
    (run / "report.json").write_text(json.dumps({
        "notice": "ENGINEERING RUN: test", "evidence_source": "test", "seconds": 1.0,
        "denominators": {"n_postings": 100, "n_sentences": 900}, "n_evidence": 33,
        "n_evidence_by_tag": {"SH": 33}, "n_competencies": 3,
        "status_distribution": {STATUS_AWAITING: 3},
        "grouping": {"n_groups": 3, "status_distribution": {"sahih": 3},
                     "n_evidence_grouped": 33, "n_evidence_left_ungrouped": 0},
        "statement_method": "deterministic-v1", "verb_table_version": "v", "grounding_version": "g",
        "contract": {"min_postings": 5}}), encoding="utf-8")
    return run


def test_the_profile_carries_the_future_block_and_both_ranks_and_keeps_the_first_rank():
    from competency import profile as PF
    run = _profile_run()
    root = run.parent / "profiles"
    before = PF.build(run, "2026-t1", profiles_dir=root)
    assert before["future"] is None
    assert all(r["future"] is None and "rank_v2" in r for r in before["recommendations"])
    first = {r["competency_id"]: r["rank"] for r in before["recommendations"]}
    # without the side file the second rank is the demand order inside the status
    assert {r["competency_id"]: r["rank_v2"] for r in before["recommendations"]} == {
        "c1": 1, "c3": 2, "c2": 3}
    assert before["method"]["priority_v2"] == asdict(DL.PriorityConfig())
    # with the tracked DRAFT reference the side file holds labels only, and the second rank
    # of the profile is still the demand order: no reader is shown an order made from rows
    # nobody compared with the report
    F.write(run)
    draft = PF.build(run, "2026-t2", profiles_dir=root)
    d_recs = {r["competency_id"]: r for r in draft["recommendations"]}
    assert all(r["future"]["lift"] is None for r in d_recs.values())
    assert {k: r["rank_v2"] for k, r in d_recs.items()} == {"c1": 1, "c3": 2, "c2": 3}
    assert draft["future"]["reference_is_a_draft"] and not draft["future"]["unchecked_rows_give_a_lift"]
    assert draft["future"]["rows"]["WEF27_03"]["note"] and not draft["future"]["rows"]["WEF27_03"]["may_order"]
    assert any(o["report_skill"].startswith("Cybersecurity") and "belum diperiksa" in o["label_only_because"]
               for o in d_recs["c1"]["future"]["other_listings"])
    # ... and a side file made by the exercise on unchecked rows is refused by the profile
    good = (run / F.FILE_NAME).read_bytes()
    ex = F.write(run, EXERCISE, out_name=F.EXERCISE_FILE_NAME)
    assert ex["competencies"]["c1"]["lift"] == 0.63
    (run / F.FILE_NAME).write_bytes((run / F.EXERCISE_FILE_NAME).read_bytes())
    try:
        PF.build(run, "2026-t-exercise", profiles_dir=root)
    except PF.ProfileError as exc:
        assert "unchecked rows" in str(exc)
    else:
        raise AssertionError("a profile carried an order made from unchecked rows")
    assert not (root / "drafts" / "2026-t-exercise").exists()
    (run / F.FILE_NAME).write_bytes(good)
    # with rows a person has checked (an invented reference), the lift reaches the profile
    checked = _reference(
        prior=[_prior_row("K1", WEF, "Invented cloud skill", figure="85", locator="p. 9",
                          score="0.85", rule=F.FIGURE_RULE, checked="yes"),
               _prior_row("K2", WEF, "Invented data skill", figure="90", locator="p. 9",
                          score="0.9", rule=F.FIGURE_RULE, checked="yes")],
        links=[_link("aws", "K1"), _link("data pipelines", "K2")])
    assert not checked.is_draft
    fut = F.write(run, reference=checked)
    after = PF.build(run, "2026-t3", profiles_dir=root)
    recs = {r["competency_id"]: r for r in after["recommendations"]}
    # `rank` is what it was (status, then the persistence weight): c2 first
    assert {k: r["rank"] for k, r in recs.items()} == first and first["c2"] == 1
    assert recs["c1"]["future"] == json.loads(json.dumps(fut["competencies"]["c1"]))
    assert recs["c1"]["future"]["lift"] == 0.85 and recs["c1"]["rank_v2"] == 1
    # "data pipelines" is inside c3's own phrase: listed through the phrase
    assert recs["c3"]["future"]["decided_by"]["match"] == F.KIND_PHRASE and recs["c3"]["rank_v2"] == 2
    assert recs["c2"]["future"]["lift"] is None and recs["c2"]["future"]["label"] == F.NOT_LISTED
    head = after["future"]
    assert head["version"] == F.FUTURE_VERSION and not head["reference_is_a_draft"]
    assert not head["unchecked_rows_give_a_lift"] and "Not a finding" in head["notice"]
    assert head["evidence_status"] == F.EVIDENCE_STATUS
    assert head["priority"] == asdict(DL.PriorityConfig()) == after["method"]["priority_v2"]
    assert head["summary"] == {"n": 3, "n_with_a_lift": 2, "n_not_listed": 1}
    assert len(head["files"]["concordance"]["sha256"]) == 64 and head["rows"]["K1"]["checked"]
    assert head["persistence_with_the_prior"]["role"].startswith("reported quantity")
    # the framework summary shows the step with counts only
    fw = next(s for s in after["framework"]["steps"] if s["key"] == "weighting")
    assert fw["numbers"]["future"]["n_with_a_lift"] == 2 and F.FUTURE_VERSION in fw["rule"]
    assert fw["numbers"]["future"]["min_member_postings"] == 3
    assert fw["numbers"]["future"]["lifted_per_deciding_scope"] == {
        "the competency's own phrase or object": 1, "a tool or term of the same sentence only": 1}
    assert "aws" not in json.dumps(after["framework"]).lower()
    # no statement gained a tool through this step
    assert [recs[c]["statement"]["text"] for c in ("c1", "c2", "c3")] == [
        "Deploy cloud services", "Review unit tests", "Maintain data pipelines"]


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
