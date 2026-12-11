"""Tests for competency/themes.py (the demand-theme audit, "theme-audit-v2").

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_themes.py

Everything is invented (tests/fixtures/review_run.py) except the tracked theme list, whose
checksum is compared with the registry. No file under DATA/ is read.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from competency import themes as TH                                           # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "review_run", PROJECT_ROOT / "tests" / "fixtures" / "review_run.py")
FX = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FX)

CFG = TH.ThemeAuditConfig(min_postings=3, min_share_of_postings=0.0, min_employer_groups=2)
REGISTRY_NAME = "theme audit: marker-theme list v1 (SHA-256; rehearsal list)"


def _themes():
    path = Path(tempfile.mkdtemp(prefix="themes_")) / "list.tsv"
    path.write_text(FX.THEMES_TSV, encoding="utf-8")
    return TH.load_themes(path)


def _audit(cfg=CFG, parts=None, sentences="pool"):
    p = parts or FX.build_parts()
    postings = [FX.pid(i) for i in range(FX.N_POSTINGS)]
    pool = [(FX.pid(i), "We build web applications" if i < 30 else "Daily standups")
            for i in range(FX.N_POSTINGS)]
    return TH.audit(_themes(), p["evidence"], p["comps"], p["groups"], run_postings=postings,
                    sentences=pool if sentences == "pool" else None,
                    formulated=p["formulated"],
                    posting_group={x: f"g{i % 20}" for i, x in enumerate(postings)},
                    posting_stratum={x: ("indonesia", "asean", "oecd")[i % 3]
                                     for i, x in enumerate(postings)}, cfg=cfg)


def test_one_theme_of_each_verdict():
    out = _audit()
    v = {t["theme_id"]: t["verdict"] for t in out["themes"]}
    assert v == {"web": TH.WORK, "laravel": TH.TOOL, "standup": TH.WEAK, "quantum": TH.NONE}, v
    assert out["verdicts"] == {TH.WORK: 1, TH.CHAIN: 0, TH.TOOL: 1, TH.WEAK: 1, TH.NONE: 1}
    assert [x["theme_id"] for x in out["not_recommended"]] == ["standup", "quantum"]
    by = {t["theme_id"]: t for t in out["themes"]}
    assert by["quantum"]["recommended_label"] == TH.NOT_RECOMMENDED_LABEL
    assert by["web"]["carried_by"][0]["competency_id"] == "comp-cluster_h0001@C3"
    # the list is labelled as the developer's rehearsal list on every output
    assert out["list_label"].startswith("Daftar GLADI pengembang")
    assert all(t["list_label"] == out["list_label"] for t in out["themes"])


def test_the_stages_add_up_to_mentioned_and_to_the_run():
    out = _audit()
    for t in out["themes"]:
        p = t["postings"]
        parts = sum(p[s]["n_postings"] for s in TH.STAGES)
        assert t["parts_add_up"] and parts == p["mentioned"]["n_postings"], t["theme_id"]
        assert p["mentioned"]["n_postings"] + p["not_mentioned"] == p["denominator"] == \
            FX.N_POSTINGS
        assert sum(t["by_stratum"][s]["denominator"] for s in t["by_stratum"]) == FX.N_POSTINGS
    web = next(t for t in out["themes"] if t["theme_id"] == "web")
    assert web["postings"]["in_hard_skill_phrase"]["n_postings"] == 30


def test_a_theme_named_only_as_a_tool_is_never_supported_as_work():
    # a written statement of a working competency names Laravel, and the bars are as low as
    # they go: the theme has no hard-skill phrase, so it stays a tool
    out = _audit(TH.ThemeAuditConfig(min_postings=0, min_share_of_postings=0.0,
                                     min_employer_groups=0))
    lar = next(t for t in out["themes"] if t["theme_id"] == "laravel")
    assert lar["postings"]["in_hard_skill_phrase"]["n_postings"] == 0
    assert lar["verdict"] == TH.TOOL and not lar["bar"]["hard_skill_passes"]
    # nor "supported by the corpus, lost in the chain": no hard-skill posting, no such claim
    assert all(t["verdict"] != TH.CHAIN for t in out["themes"]
               if t["postings"]["in_hard_skill_phrase"]["n_postings"] == 0)
    assert "comp-cluster_h0001@C3" in lar["listed_beside_working_competencies"]


def _lose_web_in_the_chain(p):
    """The web competencies leave the working list and every family forgets their units: the
    hard-skill evidence stays above the bars, but nothing on the working list carries it."""
    p = copy.deepcopy(p)
    for c in p["comps"]:
        if c["family"]["id"] == "cluster_h0001":
            c["contract"]["status"] = "eksploratif"
    for g in p["groups"]:
        if g["group_id"] == "cluster_h0001":
            g["evidence_ids"] = []
    return p


def test_a_theme_the_corpus_supports_and_the_chain_lost_is_not_called_unsupported():
    out = _audit(parts=_lose_web_in_the_chain(FX.build_parts()))
    web = next(t for t in out["themes"] if t["theme_id"] == "web")
    assert web["bar"]["hard_skill_passes"] and web["carried_by"] == []
    assert web["verdict"] == TH.CHAIN
    assert web["recommended_label"] != TH.NOT_RECOMMENDED_LABEL
    assert web["recommended_from_this_corpus"] and "web" not in [x["theme_id"] for x in
                                                                 out["not_recommended"]]
    # Laravel, a tool of those competencies only, is listed beside no working competency now
    assert [x["theme_id"] for x in out["lost_in_chain"]] == ["web", "laravel"]
    lar = next(t for t in out["themes"] if t["theme_id"] == "laravel")
    assert "tidak dicantumkan di samping kompetensi daftar kerja" in lar["reason"]
    # the reason says which condition failed, with the counts beside their bars
    assert "di atas ambang" in web["reason"] and "tidak dibawa kompetensi daftar kerja" in \
        web["reason"] and "kompetensi di luar daftar kerja" in web["reason"]
    # the switch off gives the v1 cascade
    v1 = _audit(TH.ThemeAuditConfig(min_postings=3, min_share_of_postings=0.0,
                                    min_employer_groups=2, chain_loss_verdict=False),
                parts=_lose_web_in_the_chain(FX.build_parts()))
    assert next(t for t in v1["themes"] if t["theme_id"] == "web")["verdict"] == TH.WEAK


def test_a_weak_theme_says_which_bar_it_missed():
    out = _audit(TH.ThemeAuditConfig(min_postings=40, min_share_of_postings=0.0,
                                     min_employer_groups=2))
    web = next(t for t in out["themes"] if t["theme_id"] == "web")
    assert web["verdict"] == TH.WEAK and "30 lowongan (ambang 40)" in web["reason"]


def test_a_unit_held_by_several_working_competencies_counts_for_each():
    p = FX.build_parts()
    by = {c["competency_id"]: c for c in p["comps"]}
    web_units = by["comp-cluster_h0001@C3"]["evidence"]["evidence_ids"]
    # the data-pipeline competency (statement does not name "web") is moved first in the file
    # and holds the web units too; a non-working competency holds them as well
    by["comp-cluster_h0002@C4"]["evidence"]["evidence_ids"] += web_units
    by["comp-cluster_h0004@C3"]["evidence"]["evidence_ids"] += web_units
    p["comps"] = [by["comp-cluster_h0004@C3"], by["comp-cluster_h0002@C4"]] + \
        [c for c in p["comps"] if c["competency_id"] not in ("comp-cluster_h0004@C3",
                                                             "comp-cluster_h0002@C4")]
    web = next(t for t in _audit(parts=p)["themes"] if t["theme_id"] == "web")
    carried = {x["competency_id"]: x for x in web["carried_by"]}
    assert carried["comp-cluster_h0001@C3"]["n_units"] == 30
    assert carried["comp-cluster_h0001@C3"]["statement_names_it"]
    assert carried["comp-cluster_h0002@C4"]["n_units"] == 30
    assert not carried["comp-cluster_h0002@C4"]["statement_names_it"]
    # never a competency off the working list
    assert "comp-cluster_h0004@C3" not in carried
    assert web["n_working_competencies_naming_it"] == 2          # @C3 and @C6


def test_missing_employer_groups_stop_the_audit_unless_the_ablation_is_set():
    paths = FX.make_run(Path(tempfile.mkdtemp(prefix="themes_run_")), write_side_files=False)
    (paths["gs"] / "leakage_groups.parquet").unlink()
    try:
        TH.write(paths["run"], CFG, paths["themes"], paths["gs"])
    except TH.EmployerGroupsUnavailable as exc:
        assert "Nothing was written" in str(exc)
    else:
        raise AssertionError("an audit without employer groups must be refused")
    assert not (paths["run"] / TH.FILE_NAME).exists()
    ablation = TH.ThemeAuditConfig(min_postings=3, min_share_of_postings=0.0,
                                   min_employer_groups=2, require_employer_groups=False)
    out = TH.write(paths["run"], ablation, paths["themes"], paths["gs"])
    assert out["employer_groups_read"] is False
    # a readable file that covers too few of the run's postings is refused the same way
    import pandas as pd
    pd.DataFrame({"posting_id": [FX.pid(0)], "group_id": ["g0"]}).to_parquet(
        paths["gs"] / "leakage_groups.parquet")
    try:
        TH.write(paths["run"], CFG, paths["themes"], paths["gs"])
    except TH.EmployerGroupsUnavailable as exc:
        assert "covers 1 of" in str(exc)
    else:
        raise AssertionError("groups covering one posting must be refused")


def test_the_audit_records_its_inputs_and_notices_a_changed_one():
    paths = FX.make_run(Path(tempfile.mkdtemp(prefix="themes_run_")))
    out = TH.load(paths["run"])
    assert set(out["inputs"]) == set(TH.RUN_INPUTS) | {f"gs/{n}" for n in TH.GS_INPUTS}
    assert TH.stale_inputs(out, paths["run"], paths["gs"]) == []
    import pandas as pd
    ev = pd.read_parquet(paths["run"] / "evidence.parquet")
    ev[ev["tag"] != "SH"].to_parquet(paths["run"] / "evidence.parquet")
    assert TH.stale_inputs(out, paths["run"], paths["gs"]) == ["evidence.parquet"]
    # an audit that recorded nothing (v1) is stale in every input
    assert len(TH.stale_inputs({}, paths["run"], paths["gs"])) == 7


def test_mentions_from_evidence_only_is_the_ablation():
    out = _audit(TH.ThemeAuditConfig(min_postings=3, min_share_of_postings=0.0,
                                     min_employer_groups=2, mention_source="evidence"),
                 sentences=None)
    assert out["mention_basis_label"] == TH.MENTION_BASIS["evidence"][1]
    standup = next(t for t in out["themes"] if t["theme_id"] == "standup")
    assert standup["verdict"] == TH.NONE        # the pool sentences are not read


def test_matching_is_whole_word_and_bilingual():
    pat = TH.compile_terms(["rest", "api", "debug*", "pengujian", "data pipeline*"])
    assert pat.search("Design a REST service") and pat.search("Write APIs") is None
    assert pat.search("RESTful services") is None and pat.search("rapid delivery") is None
    assert pat.search("debugging code") and pat.search("Melakukan pengujian unit")
    assert pat.search("build data   pipelines") and pat.search("datapipeline") is None
    themes = TH.load_themes(TH.THEME_FILE)
    test = next(t for t in themes if t.theme_id == "testing")
    assert test.pattern.search("otomasi pengujian") and test.pattern.search("unit testing")


def test_the_list_file_is_checked_when_read():
    bad = Path(tempfile.mkdtemp(prefix="themes_")) / "bad.tsv"
    head = "\t".join(TH.COLUMNS)
    for body in ("a\tA\tA\tx\t\tgladi\t\t2026-12-03\t",            # no source
                 "a\tA\tA\t\t\tgladi\tsrc\t2026-12-03\t",           # no term
                 "a\tA\tA\tx\t\tother\tsrc\t2026-12-03\t",          # unknown list kind
                 "a\tA\tA\tx\t\tgladi\tsrc\t2026-12-03\t\na\tB\tB\ty\t\tgladi\tsrc\t\t"):
        bad.write_text(head + "\n" + body + "\n", encoding="utf-8")
        try:
            TH.load_themes(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted: {body!r}")


def test_a_changed_row_changes_the_hash_and_the_registered_hash_is_the_tracked_file():
    d = Path(tempfile.mkdtemp(prefix="themes_"))
    a, b, c = d / "a.tsv", d / "b.tsv", d / "c.tsv"
    a.write_bytes(FX.THEMES_TSV.encode("utf-8"))
    b.write_bytes(FX.THEMES_TSV.replace("quantum\t", "kuantum\t", 1).encode("utf-8"))
    c.write_bytes(FX.THEMES_TSV.replace("\n", "\r\n").encode("utf-8"))
    assert TH.theme_list_sha256(a) != TH.theme_list_sha256(b)
    assert TH.theme_list_sha256(a) == TH.theme_list_sha256(c)     # line endings do not count
    rows = json.loads((PROJECT_ROOT / "docs" / "config_registry.json").read_text(encoding="utf-8"))
    hit = [r for r in rows if r["name"] == REGISTRY_NAME]
    assert len(hit) == 1, "the theme list's checksum is not in the registry"
    assert hit[0]["value"] == TH.theme_list_sha256(TH.THEME_FILE)[:16]
    assert all(t.list == "gladi" for t in TH.load_themes(TH.THEME_FILE))


def test_themes_are_probes_never_seeds():
    """No step that builds or words a competency reads the theme list."""
    for name in ("grouping", "structure", "statement", "formulate", "qualifiers", "pipeline",
                 "evidence", "contract", "delta"):
        src = (PROJECT_ROOT / "competency" / f"{name}.py").read_text(encoding="utf-8")
        for needle in ("marker_themes", "competency.themes", "from .themes", "from . import themes",
                       "import themes", "theme_audit", "THEME_FILE"):
            assert needle not in src, f"competency/{name}.py mentions {needle!r}"


def test_the_side_file_records_its_list_and_its_checksum():
    paths = FX.make_run(Path(tempfile.mkdtemp(prefix="themes_run_")))
    out = TH.load(paths["run"])
    assert out["run"] == FX.RUN_NAME and out["employer_groups_read"] is True
    assert out["theme_file"]["sha256"] == TH.theme_list_sha256(paths["themes"])
    assert out["denominators"]["all"] == FX.N_POSTINGS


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
