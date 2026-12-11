"""Lexicon versions v4 and v5: successors of v2 and v3 from named, local source files.

v4 = v1 + O*NET 31.0 (was v2 = v1 + O*NET 30.2); v5 = v4 + ESCO v1.2.1 (was v3 = v2 + an
unrecorded ESCO version read through the web service). The researcher agreed to the build
on 2026-12-11. The tests hold five things:
- no existing version changed: the hash of every version is pinned here;
- the new builders use the SAME rule objects as the old ones, and v5's three added rules
  are switches that give v3's rules back when off;
- the readers of the source files take what the old ones took, and refuse a file that is
  not what they expect;
- a build is deterministic and never writes into its base version;
- no default moved: fivetag still loads v1, the competency chain v2, the time analysis and
  the future weight v3. Switching one is the researcher's decision.

The raw downloads are gitignored (`docs/skill-taxonomy/`); the tests that rebuild from them
are skipped where they are absent. Every example below is invented or is a product name.

Run: .venv-ml\\Scripts\\python.exe tests\\test_lexicon_versions.py
"""
from __future__ import annotations

import csv
import inspect
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fivetag import build_lexicon_v2 as B2                                  # noqa: E402
from fivetag import build_lexicon_v3 as B3                                  # noqa: E402
from fivetag import build_lexicon_v4 as B4                                  # noqa: E402
from fivetag import build_lexicon_v5 as B5                                  # noqa: E402
from fivetag import lexicon as LX                                           # noqa: E402


class Skip(Exception):
    pass


PINNED = {
    "v1": "dadafcd01247411643ef5f9402cee245717ab560179e52a8bc125987f4439416",
    "v2": "e026212f872080a985d443d9ab26698bacf146210da659144e4ac40fae46c808",
    "v3": "07492a1b2cf4eed44bfc8daf7df8c0b2ec1f4ba2eaedc2d0e23067f38291611f",
    "v4": "117b1d8f5e6251c2d05655aa11a2a01a3f7f9d93602d8d364090aea1ebb84fdd",
    "v5": "ce520a6849bf6f2c2305eef29f44d2c3f95a8f9b8ed823293b7298731629760a",
}
ESCO = "http://data.europa.eu/esco/"


def _row(title, alt=(), parent="0613"):
    return {"uri": ESCO + "skill/x", "title": title, "alt_en": list(alt),
            "skill_type": "knowledge", "parent_code": parent, "parent_title": "group"}


def _tmp_root() -> Path:
    root = Path(tempfile.mkdtemp(prefix="lexver_"))
    shutil.copytree(LX.LEXICON_ROOT / "v1", root / "v1")
    return root


def _onet_file(folder: Path) -> Path:
    path = folder / "software_skills.csv"
    rows = [
        ("15-1252.00", "Software Developers", "Atlassian JIRA", "2.E.4.a", "Project management software", "Y", "N"),
        ("15-1252.00", "Software Developers", "Zorblat query engine ZQE", "2.E.4.b", "Data base software", "N", "Y"),
        ("15-1252.00", "Software Developers", "Web application framework software", "2.E.4.c", "Web platform software", "Y", "Y"),
        ("15-1252.00", "Software Developers", "Quuxly", "2.E.4.d", "Other software", "N", "N"),
        ("29-1141.00", "Registered Nurses", "Frobnicate Charting", "2.E.4.e", "Medical software", "Y", "Y"),
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["O*NET-SOC Code", "Title", "Workplace Example", "Element ID", "Element Name",
                    "Hot Technology", "In Demand"])
        w.writerows(rows)
    return path


def _esco_dir(folder: Path, two_parents: bool = False) -> Path:
    d = folder / "esco"
    d.mkdir()
    g = ESCO + "isced-f/"
    with (d / "skillGroups_en.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["conceptType", "conceptUri", "preferredLabel"])
        w.writerow(["SkillGroup", g + "061", "information and communication technologies (icts)"])
        w.writerow(["SkillGroup", g + "0613", "software and applications development and analysis"])
        w.writerow(["SkillGroup", g + "0612", "database and network design and administration"])
        w.writerow(["SkillGroup", g + "0711", "chemical engineering and processes"])
    rel = [("SkillGroup", g + "0613", g + "061"), ("SkillGroup", g + "0612", g + "061"),
           ("KnowledgeSkillCompetence", ESCO + "skill/a1", g + "0613"),
           ("KnowledgeSkillCompetence", ESCO + "skill/a2", g + "0613"),
           ("KnowledgeSkillCompetence", ESCO + "skill/a3", g + "0612"),
           ("KnowledgeSkillCompetence", ESCO + "skill/a4", g + "0711"),      # not ICT
           ("KnowledgeSkillCompetence", ESCO + "skill/a5", ESCO + "skill/a1")]  # a grandchild
    if two_parents:
        rel.append(("KnowledgeSkillCompetence", ESCO + "skill/a1", g + "0612"))
    with (d / "broaderRelationsSkillPillar_en.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["conceptType", "conceptUri", "conceptLabel", "broaderType", "broaderUri",
                    "broaderLabel"])
        for t, c, b in rel:
            w.writerow([t, c, "", "", b, ""])
    skills = [(ESCO + "skill/a1", "ZorBlat (computer programming)", "ZorBlat 2\ncoding in ZorBlat\nZorBlat applications"),
              (ESCO + "skill/a1", "ZorBlat (computer programming)", "ZorBlat 2"),      # a repeated row
              (ESCO + "skill/a2", "quuxly testing principles", ""),
              (ESCO + "skill/a3", "adobe frobnicate suite", ""),
              (ESCO + "skill/a4", "distillation", ""),
              (ESCO + "skill/a5", "ZorBlat internals", "")]
    with (d / "skills_en.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["conceptType", "conceptUri", "skillType", "reuseLevel", "preferredLabel",
                    "altLabels"])
        for uri, title, alt in skills:
            w.writerow(["KnowledgeSkillCompetence", uri, "knowledge", "sector-specific", title, alt])
    return d


# ------------------------------------------------------------------ nothing old changed
def test_every_version_has_the_pinned_hash():
    for v, want in PINNED.items():
        got = LX.lexicon_sha256(LX.LEXICON_ROOT / v)
        assert got == want, f"lexicon {v} changed: a change is a NEW version, never an edit"


def test_the_whole_project_reads_one_version():
    """The researcher's decisions of 2026-12-11: the competency chain uses v5 ("alright lets
    use the dictionary"), and so does the rule-based baseline of the benchmark ("let's use
    version 5 there too"). One value, `fivetag.lexicon.DEFAULT_VERSION`, which
    `competency.CHAIN_LEXICON` IS, so no two steps can read different dictionaries. The
    older versions stay loadable by name for the numbers made with them."""
    import competency
    from competency import endtoend, future, grouping, pipeline, structure, temporal
    from fivetag import benchmark, e0_rules, router, typing_d
    assert LX.DEFAULT_VERSION == "v5" and competency.CHAIN_LEXICON is LX.DEFAULT_VERSION
    assert e0_rules.E0Rules().lexicon.sha256 == PINNED["v5"]
    assert typing_d.D1LexiconRegexPriority().lexicon.sha256 == PINNED["v5"]
    assert "E0Rules()" in Path(benchmark.__file__).read_text(encoding="utf-8")
    for mod in (e0_rules, router, typing_d):
        assert "DEFAULT_VERSION" in Path(mod.__file__).read_text(encoding="utf-8")
    c = competency.CHAIN_LEXICON
    assert inspect.signature(temporal.esco_parents).parameters["lexicon_version"].default == c
    assert inspect.signature(temporal.run_pool).parameters["lexicon"].default == c
    assert inspect.signature(future.category_index).parameters["lexicon_version"].default == c
    assert future.FutureConfig().lexicon_version == c
    assert inspect.signature(endtoend.extract).parameters["lexicon"].default == c
    assert grouping.ONET_DERIVATION == LX.LEXICON_ROOT / c / "ONET_DERIVATION.tsv"
    assert structure.ONET_DERIVATION == f"fivetag/lexicons/{c}/ONET_DERIVATION.tsv"
    assert structure._tool_words() == frozenset(LX.load(c).words("technologies"))
    # no step names a version of its own
    for mod in (pipeline, endtoend, temporal, future, grouping, structure):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        for old in ('default="v2"', 'default="v3"', 'lexicon: str = "v',
                    'lexicon_version: str = "v', '"lexicons" / "v2"',
                    'LEXICON_ROOT / "v2"', 'LEXICON_ROOT / "v3"', 'lexicons/v2/', 'lexicons/v3/'):
            assert old not in src, f"{mod.__name__} still names a dictionary version: {old}"
    # every tool both O*NET releases list keeps its class, so the area rules read as before
    def classes(v):
        out = {}
        with (LX.LEXICON_ROOT / v / "ONET_DERIVATION.tsv").open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                out.setdefault(r["onet_example"].lower(), r["onet_commodity_title"])
        return out
    old, new = classes("v2"), classes(c)
    shared = set(old) & set(new)
    assert len(shared) >= 170 and all(old[k] == new[k] for k in shared)
    left_out = set(structure.StructureConfig().area_classes_left_out)
    assert left_out <= set(new.values()) | set(old.values())


# ------------------------------------------------------------------ v4: O*NET 31.0
def test_v4_uses_the_rule_objects_of_v2():
    assert B4.derive is B2.derive and B4.is_generic_kind is B2.is_generic_kind
    assert B4.SOC_PREFIX is B2.SOC_PREFIX
    assert B4.ONET_VERSION == "31.0" and B2.ONET_VERSION == "30.2"


def test_v4_reader_takes_what_the_filter_of_v2_takes():
    with tempfile.TemporaryDirectory() as td:
        rows = B4.read_onet_31(_onet_file(Path(td)))
    assert [r["Example"] for r in rows] == ["Atlassian JIRA", "Zorblat query engine ZQE"]
    # the element name stands where 30.2 had the commodity title
    assert rows[0]["Commodity Title"] == "Project management software"


def test_v4_reader_refuses_another_file():
    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "technology_skills.csv"
        bad.write_text("O*NET-SOC Code,Example,Commodity Title,Hot Technology,In Demand\n",
                       encoding="utf-8")
        try:
            B4.read_onet_31(bad)
        except ValueError as e:
            assert "columns missing" in str(e)
            return
    raise AssertionError("a file without the 31.0 columns must be refused")


def test_v4_build_is_deterministic_and_leaves_its_base_alone():
    root_a, root_b = _tmp_root(), _tmp_root()
    try:
        onet = _onet_file(root_a)
        before = LX.lexicon_sha256(root_a / "v1")
        ra = B4.build(onet, root=root_a)
        B4.build(onet, root=root_b)
        assert LX.lexicon_sha256(root_a / "v1") == before == PINNED["v1"]
        for f in sorted(p.name for p in (root_a / "v4").iterdir()):
            assert (root_a / "v4" / f).read_bytes() == (root_b / "v4" / f).read_bytes(), f
        assert ra["n_onet_names"] == 2
        tech = (root_a / "v4" / "technologies.txt").read_text(encoding="utf-8")
        assert "Zorblat query engine\n" in tech and "ZQE !cs\n" in tech
        with (root_a / "v4" / "ONET_DERIVATION.tsv").open(encoding="utf-8", newline="") as fh:
            head = fh.readline().rstrip("\n").split("\t")
        assert head == ["onet_example", "onet_commodity_title", "entry", "rule", "status"]
        assert B4.file_sha256(onet) in (root_a / "v4" / "SOURCES.md").read_text(encoding="utf-8")
    finally:
        shutil.rmtree(root_a, ignore_errors=True)
        shutil.rmtree(root_b, ignore_errors=True)


# ------------------------------------------------------------------ v5: ESCO v1.2.1
def test_v5_uses_the_rule_objects_of_v3():
    assert B5.derive is B3.derive and B5.is_name is B3.is_name
    assert B5.split_title is B3.split_title
    assert B5.STOPLIST is B2.STOPLIST and B5.VENDORS is B2.VENDORS


def test_v5_rules_all_off_is_v3():
    rows = [_row("ZorBlat (computer programming)", ["coding in ZorBlat", "ZorBlat applications",
                                                    "ZorBlat 2"]),
            _row("adobe frobnicate suite"), _row("web services"),
            _row("quuxly testing principles"), _row("Oracle Frobnicate Development Framework")]
    for r in rows:
        assert B5.derive_v5(r, B5.Rules.off()) == B3.derive(r)
    assert B5.Rules() == B5.Rules(True, True, True)


def test_v5_alt_label_must_be_a_name():
    r = _row("ZorBlat (computer programming)",
             ["coding in ZorBlat", "ZorBlat applications", "ZorBlat 2", "DB2 for i"])
    got = [e for _, e, _ in B5.derive_v5(r)]
    assert "ZorBlat !cs" in got and "ZorBlat 2" in got and "DB2 for i" in got
    assert "coding in ZorBlat" not in got and "ZorBlat applications" not in got
    off = [e for _, e, _ in B5.derive_v5(r, B5.Rules(alt_label_must_be_a_name=False))]
    assert "coding in ZorBlat" in off and "ZorBlat applications" in off
    assert B5.is_description("knowledge of ZorBlat") and not B5.is_description("ZorBlat Server")


def test_v5_vendor_led_title_is_a_product():
    r = _row("adobe frobnicate suite")
    assert B3.derive(r)[0][0] == "knowledge"
    assert B5.derive_v5(r) == [("technology", "adobe frobnicate suite",
                                "title, vendor-led product name")]
    assert B5.kind_of(r) == "technology" and B5.kind_of(r, B5.Rules.off()) == "knowledge"
    assert B5.derive_v5(_row("frobnicate suite principles"))[0][0] == "knowledge"


def test_v5_stoplist_bars_knowledge_terms():
    r = _row("web services")
    assert B3.derive(r) == [("knowledge", "web services", "title, common-noun phrase")]
    assert B5.derive_v5(r) == []
    assert B5.derive_v5(r, B5.Rules(stoplist_bars_knowledge_terms=False)) == B3.derive(r)


def test_v5_reader_takes_the_direct_children_of_the_ict_groups():
    with tempfile.TemporaryDirectory() as td:
        rows = B5.read_esco(_esco_dir(Path(td)))
    assert [r["uri"].rsplit("/", 1)[1] for r in rows] == ["a1", "a2", "a3"]
    a1 = rows[0]
    assert a1["alt_en"] == ["ZorBlat 2", "coding in ZorBlat", "ZorBlat applications"]
    assert a1["parent_code"] == "0613" and a1["parent_title"].startswith("software and")
    assert a1["skill_type"] == "knowledge"


def test_v5_reader_refuses_a_concept_under_two_ict_groups():
    with tempfile.TemporaryDirectory() as td:
        try:
            B5.read_esco(_esco_dir(Path(td), two_parents=True))
        except ValueError as e:
            assert "two ICT groups" in str(e)
            return
    raise AssertionError("two parents must stop the build")


def test_v5_build_is_deterministic_and_reports_each_rule():
    root_a, root_b = _tmp_root(), _tmp_root()
    try:
        for root in (root_a, root_b):
            B4.build(_onet_file(root), root=root)
        esco = _esco_dir(root_a)
        before = LX.lexicon_sha256(root_a / "v4")
        ra = B5.build(esco, root=root_a)
        B5.build(esco, root=root_b)
        assert LX.lexicon_sha256(root_a / "v4") == before
        for f in sorted(p.name for p in (root_a / "v5").iterdir()):
            assert (root_a / "v5" / f).read_bytes() == (root_b / "v5" / f).read_bytes(), f
        assert ra["n_esco_concepts"] == 3
        assert ra["rule_effects"] == {"alt_label_must_be_a_name": 2,
                                      "vendor_led_title_is_product": 1,
                                      "stoplist_bars_knowledge_terms": 0}
        lx = LX.load("v5", root_a)                       # the result loads as a lexicon
        assert "zorblat 2" in lx.words("technologies")
        assert "adobe frobnicate suite" in lx.words("technologies")
        assert "quuxly testing principles" in lx.words("knowledge", "terms")
        src = (root_a / "v5" / "SOURCES.md").read_text(encoding="utf-8")
        assert "version 1.2.1" in src and B4.file_sha256(esco / "skills_en.csv") in src
        with (root_a / "v5" / "ESCO_ICT.tsv").open(encoding="utf-8", newline="") as fh:
            kinds = {r["name"]: r["kind"] for r in csv.DictReader(fh, delimiter="\t")}
        assert kinds == {"ZorBlat": "technology", "adobe frobnicate suite": "technology",
                         "quuxly testing principles": "knowledge"}
    finally:
        shutil.rmtree(root_a, ignore_errors=True)
        shutil.rmtree(root_b, ignore_errors=True)


# ------------------------------------------------------------------ the versions in the repo
def test_the_readers_of_v3_can_read_v5():
    from competency import future, temporal
    parents = temporal.esco_parents("v5")
    assert len(parents) >= 300 and parents["python"][0] == "0613"
    index = future.category_index("v5")
    assert any(k == future.LINK_ONET for k, _, _ in index["jira"])
    assert any(k == future.LINK_ESCO for k, _, _ in index["python"])
    for v, files in (("v4", ("ONET_DERIVATION.tsv", "SOURCES.md")),
                     ("v5", ("ONET_DERIVATION.tsv", "ESCO_DERIVATION.tsv", "ESCO_ICT.tsv",
                             "SOURCES.md"))):
        for f in files:
            assert (LX.LEXICON_ROOT / v / f).is_file(), f"{v}/{f}"
    assert ((LX.LEXICON_ROOT / "v5" / "ONET_DERIVATION.tsv").read_bytes()
            == (LX.LEXICON_ROOT / "v4" / "ONET_DERIVATION.tsv").read_bytes())


def test_v4_and_v5_differ_from_their_base_only_where_they_say():
    for f in LX.FILES:
        if f != "technologies":
            assert ((LX.LEXICON_ROOT / "v4" / f"{f}.txt").read_bytes()
                    == (LX.LEXICON_ROOT / "v1" / f"{f}.txt").read_bytes()), f
        if f not in ("technologies", "knowledge"):
            assert ((LX.LEXICON_ROOT / "v5" / f"{f}.txt").read_bytes()
                    == (LX.LEXICON_ROOT / "v4" / f"{f}.txt").read_bytes()), f
    v1 = LX.load("v1").words("technologies")
    v4 = LX.load("v4").words("technologies")
    v5 = LX.load("v5")
    assert v1 < v4 < v5.words("technologies")
    assert LX.load("v4").words("knowledge", "terms") < v5.words("knowledge", "terms")
    # the entry the trial build showed to be wrong is not there
    assert "web services" not in v5.words("knowledge", "terms")
    assert "cobol applications" not in v5.words("technologies")


def test_rebuilding_from_the_local_downloads_gives_the_versions_in_the_repo():
    if not B4.DEFAULT_ONET.is_file() or not (B5.DEFAULT_ESCO / "skills_en.csv").is_file():
        raise Skip("the raw O*NET 31.0 and ESCO v1.2.1 downloads are not on this computer")
    root = _tmp_root()
    try:
        B4.build(root=root)
        B5.build(root=root)
        assert LX.lexicon_sha256(root / "v4") == PINNED["v4"]
        assert LX.lexicon_sha256(root / "v5") == PINNED["v5"]
        for v in ("v4", "v5"):
            for p in (root / v).iterdir():
                assert p.read_bytes() == (LX.LEXICON_ROOT / v / p.name).read_bytes(), p.name
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_the_comparison_reads_the_pool_only_through_the_guarded_sample():
    src = (ROOT / "fivetag" / "compare_lexicons.py").read_text(encoding="utf-8")
    assert "pool_sentences(" in src and "holdback_report" in src
    assert "read_parquet" not in src and "sentence_pool" not in src
    from fivetag import compare_lexicons as CL
    res = CL.compare("v4", "v4", n_sentences=0)
    assert res["pool"] == {} and res["development_sets"]
    assert all(d["same_spans"] for d in res["development_sets"].values())


def _run_standalone() -> None:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed = skipped = 0
    failed = []
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"PASS  {name}")
        except Skip as e:
            skipped += 1
            print(f"SKIP  {name}: {e}")
        except Exception as e:                                    # noqa: BLE001
            failed.append(name)
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(tests)} passed, {skipped} skipped")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    _run_standalone()
