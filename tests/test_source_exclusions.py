"""Tests for sources taken out of the study by a recorded decision
(`source-exclusions-v1`, governance/source_exclusions.py).

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_source_exclusions.py

Everything runs on invented postings in temporary directories. Nothing under
DATA/ or results/ is read or written; the register is always a temporary file or
a dict, except in the one test that reads the tracked register (read only).
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd                                                       # noqa: E402

from governance import source_exclusions as SX                            # noqa: E402

DRAFT_LI = {"site": "linkedin", "decision": "K13", "status": "draft",
            "agreed_on": None, "agreed_by": None}
AGREED_LI = {"site": "linkedin", "decision": "K13", "status": "agreed",
             "agreed_on": "2026-12-20", "agreed_by": "peneliti dan promotor (lisan)"}


def _reg(*entries) -> dict:
    return {"version": SX.VERSION, "entries": [dict(e) for e in entries]}


def _write_reg(tmp: Path, *entries) -> Path:
    path = tmp / "source_exclusions.json"
    path.write_text(json.dumps(_reg(*entries)), encoding="utf-8")
    return path


def _refused(fn) -> str:
    try:
        fn()
    except SX.SourceExclusionRefusal as e:
        return str(e)
    raise AssertionError("expected a SourceExclusionRefusal")


class _Register:
    """Point the module's default register at a temporary file for one block."""

    def __init__(self, path: Path):
        self.path, self.old = path, None

    def __enter__(self):
        self.old, SX.REGISTER = SX.REGISTER, self.path
        return self

    def __exit__(self, *exc):
        SX.REGISTER = self.old
        return False


# ------------------------------------------------------------------ the register
def test_the_tracked_register_holds_linkedin_as_a_draft_that_excludes_nothing():
    reg = SX.load()
    assert reg["version"] == SX.VERSION
    assert SX.active() == {}, "nothing may be excluded until a decision is agreed"
    assert SX.drafts()["linkedin"]["decision"] == "K13"
    doc = PROJECT_ROOT / SX.drafts()["linkedin"]["draft_document"]
    assert doc.is_file(), f"the draft decision named by the register is missing: {doc}"


def test_an_agreed_entry_needs_a_date_and_who_agreed():
    no_date = {**AGREED_LI, "agreed_on": None}
    assert "agreed_on" in _refused(lambda: SX.load(_reg(no_date)))
    bad_date = {**AGREED_LI, "agreed_on": "20 Desember 2026"}
    assert "agreed_on" in _refused(lambda: SX.load(_reg(bad_date)))
    nobody = {**AGREED_LI, "agreed_by": " "}
    assert "agreed_by" in _refused(lambda: SX.load(_reg(nobody)))
    assert set(SX.active(_reg(AGREED_LI))) == {"linkedin"}


def test_malformed_registers_are_refused():
    assert "version" in _refused(lambda: SX.load({"version": "v0", "entries": []}))
    assert "status" in _refused(lambda: SX.load(_reg({**DRAFT_LI, "status": "on"})))
    assert "decision" in _refused(lambda: SX.load(_reg({**DRAFT_LI, "decision": "13"})))
    assert "twice" in _refused(lambda: SX.load(_reg(DRAFT_LI, AGREED_LI)))
    assert "lower-case" in _refused(lambda: SX.load(_reg({**DRAFT_LI, "site": "LinkedIn"})))


# ------------------------------------------------------------- flag, drop, collect
def test_flag_and_drop_act_on_agreed_sources_only():
    df = pd.DataFrame({"posting_id": ["p1", "p1", "p2", "p3"],
                       "site": ["LinkedIn", "linkedin ", "indeed", None]})
    assert not SX.flag(df["site"], _reg(DRAFT_LI)).any()
    kept, rep = SX.drop(df, register=_reg(DRAFT_LI))
    assert len(kept) == 4 and rep["n_rows_dropped"] == 0
    assert SX.flag(df["site"], _reg(AGREED_LI)).tolist() == [True, True, False, False]
    kept, rep = SX.drop(df, register=_reg(AGREED_LI), where="test")
    assert kept["posting_id"].tolist() == ["p2", "p3"]
    assert rep["n_rows_dropped"] == 2 and rep["n_postings_dropped"] == 1
    assert rep["n_rows_dropped_by_site"] == {"linkedin": 2}
    assert "site" in _refused(lambda: SX.drop(df[["posting_id"]], register=_reg(AGREED_LI)))


def test_collection_is_refused_only_for_an_agreed_source():
    SX.refuse_collection(["linkedin"], _reg(DRAFT_LI))          # a draft refuses nothing
    SX.refuse_collection(["indeed", "jobstreet"], _reg(AGREED_LI))
    msg = _refused(lambda: SX.refuse_collection(["indeed", "LinkedIn"], _reg(AGREED_LI)))
    assert "linkedin" in msg and "K13" in msg


def test_the_batch_runner_refuses_before_any_query():
    from acquisition import run_batch
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        cfg = tmp / "batch.json"
        cfg.write_text(json.dumps({
            "batch_id": "batch-test", "query_plan_version": "qp-test",
            "defaults": {"sites": ["linkedin"], "fetch_description": True},
            "strata": [{"name": "indonesia", "results_wanted": 1,
                        "countries": [{"iso": "ID", "location": "Indonesia",
                                       "country_indeed": "Indonesia"}],
                        "terms": [{"term": "programmer", "family": "software_developer"}]}]}),
            encoding="utf-8")
        old_argv = sys.argv
        try:
            sys.argv = ["run_batch", "--config", str(cfg), "--dry-run",
                        "--out-root", str(tmp / "out")]
            with _Register(_write_reg(tmp, DRAFT_LI)):
                run_batch.main()                                   # draft: the dry run prints
            with _Register(_write_reg(tmp, AGREED_LI)):
                assert "K13" in _refused(run_batch.main)
        finally:
            sys.argv = old_argv
        assert not (tmp / "out").exists(), "a refused batch must write nothing"


# ------------------------------------------------------------------ the ladder
def _raw_batch(root: Path) -> None:
    rows = []
    for i, site in enumerate(["indeed", "jobstreet", "linkedin"]):
        rows.append({
            "source_record_id": f"u-00000000000000{i:02d}", "batch_id": "batch-test",
            "stratum": "indonesia", "country_iso": "ID", "site": site,
            "date_posted": "2026-10-01", "acquisition_timestamp": "2026-10-05T00:00:00+00:00",
            "title": "Software Engineer",
            "description": (f"Posting {i} {site}: build and test web applications with "
                            f"Python and SQL, review code, write unit tests number {i * 7}."),
            "query_term": "software engineer", "query_family": "software_developer",
            "employer_hash": f"e{i}"})
    d = root / "batch-test"
    d.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(d / "records.parquet", index=False)


def _run_ladder(raw: Path, out: Path, register: Path) -> tuple[dict, pd.DataFrame]:
    from governance import ladder
    old = (ladder.RAW_ROOT, ladder.OUT_ROOT, sys.argv)
    try:
        ladder.RAW_ROOT, ladder.OUT_ROOT = raw, out
        sys.argv = ["ladder", "--no-minhash", "--no-langdetect"]
        with _Register(register):
            ladder.main()
    finally:
        ladder.RAW_ROOT, ladder.OUT_ROOT, sys.argv = old
    report = json.loads(sorted(out.glob("governance_ladder_*.json"))[-1].read_text("utf-8"))
    flags = pd.read_parquet(sorted(out.glob("record_flags_*.parquet"))[-1])
    for f in out.iterdir():
        f.unlink()                       # the next run gets the same time stamp otherwise
    return report, flags


def test_the_ladder_counts_agreed_sources_out_of_eligible_and_says_so():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        raw, out = tmp / "corpus_raw", tmp / "audits"
        _raw_batch(raw)
        rep, flags = _run_ladder(raw, out, _write_reg(tmp, DRAFT_LI))
        assert rep["ladder"]["N_eligible"] == 3
        assert rep["ladder"]["N_excluded_by_source_decision"] == 0
        assert rep["source_exclusions"]["drafts_not_applied"] == {"linkedin": "K13"}
        assert (flags["source_excluded"] == "False").all()

        rep, flags = _run_ladder(raw, out, _write_reg(tmp, AGREED_LI))
        assert rep["ladder"]["N_eligible"] == 2
        assert rep["ladder"]["N_excluded_by_source_decision"] == 1
        assert rep["source_exclusions"]["applied"]["linkedin"]["decision"] == "K13"
        li = flags[flags["site"] == "linkedin"].iloc[0]
        assert li["source_excluded"] == "True" and li["eligible"] == "False"
        assert li["domain_ok"] == "True", "the posting passes Tabel 3.9; only the decision takes it out"


def test_the_corpus_profile_names_the_decision_as_the_outcome():
    from governance import corpus_profile as CP
    assert "sumber_dikecualikan" in CP.OUTCOMES
    args = dict(row_checked=True, near_exact=False, minhash=False, domain_ok=True,
                content_ok=True, language_ok=True, eligible=False, seen_after_audit=False)
    assert CP.outcome_of(**args, source_excluded=True) == "sumber_dikecualikan"
    assert CP.outcome_of(**{**args, "eligible": True}) == "lolos"
    # a posting that fails an earlier rule keeps that rule as its outcome
    assert CP.outcome_of(**{**args, "domain_ok": False}, source_excluded=True) == "bukan_domain_rpl"
    from dashboard_v3 import explorer_view as EV
    assert set(CP.OUTCOMES) <= set(EV.OUTCOME_TEXT), "every outcome needs its Indonesian label"


# ------------------------------------------------------------------ the samples
def test_main_draw_takes_no_sentence_of_an_agreed_source_and_the_pilot_is_kept():
    from gold_standard import groups as groups_mod
    from gold_standard import posting_keys as keys_mod
    from gold_standard import sample as sample_mod
    from gold_standard import synth_fixture
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        meta = synth_fixture.build_fixture(tmp, n_postings=420, sents_per_posting=5,
                                           holdout_extra_sentences=3)
        gs, raw = tmp / "DATA" / "gold_standard", tmp / "DATA" / "corpus_raw"
        keys_mod.build_posting_keys(raw_root=raw, flags_path=Path(meta["flags"]),
                                    pool_path=gs / "sentence_pool.parquet", out_dir=gs,
                                    verbose=False)
        groups_mod.build_groups(raw_root=raw, keys_path=gs / "posting_keys.parquet",
                                pool_path=gs / "sentence_pool.parquet", out_dir=gs,
                                verbose=False)
        pool_sites = pd.read_parquet(gs / "sentence_pool.parquet", columns=["site"])["site"]
        assert (pool_sites == "linkedin").any(), "the fixture must hold LinkedIn sentences"

        saved = {k: getattr(sample_mod, k) for k in ("GS_DIR", "POOL_PATH", "PILOT_N", "MAIN_N")}
        old_argv = sys.argv
        try:
            sample_mod.GS_DIR, sample_mod.POOL_PATH = gs, gs / "sentence_pool.parquet"
            sample_mod.PILOT_N, sample_mod.MAIN_N = 25, 200
            with _Register(_write_reg(tmp, DRAFT_LI)):
                sys.argv = ["sample", "--practice", "10"]
                sample_mod.main()
                pilot_before = pd.read_parquet(gs / "pilot_100.parquet")["sentence_id"].tolist()
                untouched = sample_mod.draw_sample(200, exclude_ids=set(),
                                                   exclude_sites=None)
            with _Register(_write_reg(tmp, AGREED_LI)):
                sys.argv = ["sample", "--practice", "10", "--main"]
                sample_mod.main()          # refuses if the pilot or practice draw changed
                pilot_after = pd.read_parquet(gs / "pilot_100.parquet")["sentence_id"].tolist()
                # the plain draw never reads the register
                assert sample_mod.draw_sample(200, exclude_ids=set())["sentence_id"].tolist() \
                    == untouched["sentence_id"].tolist()
        finally:
            sys.argv = old_argv
            for k, v in saved.items():
                setattr(sample_mod, k, v)
        assert pilot_after == pilot_before, "the pilot must never be redrawn"
        main = pd.read_parquet(gs / "main_1200.parquet")
        assert len(main) > 0 and not (main["site"] == "linkedin").any()
        man = json.loads((gs / "main_1200_manifest.json").read_text(encoding="utf-8"))
        sx = man["source_exclusions"]
        assert sx["version"] == SX.VERSION and "linkedin" in sx["applied"]
        assert sx["n_candidate_sentences_removed"] > 0
        assert sx["n_candidate_postings_removed"] > 0


def test_no_reader_of_the_register_writes_it():
    """The register is changed by a person with a recorded decision, never by code."""
    for rel in ("governance/source_exclusions.py", "governance/ladder.py",
                "gold_standard/sample.py", "acquisition/run_batch.py",
                "governance/corpus_profile.py"):
        src = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert "source_exclusions.json\").write" not in src and "REGISTER.write" not in src, rel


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
