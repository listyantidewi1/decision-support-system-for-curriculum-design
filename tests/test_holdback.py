"""Tests for the time window held back from all development (`holdback-v1`,
docs/experiments/PREREG_temporal_holdback.md §8).

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_holdback.py

Everything runs on invented postings (ids such as `p-old`, `p-new`) in temporary
directories. Nothing under DATA/ is read or written; the opening log is always a
temporary file.
"""
from __future__ import annotations

import json
import sys
import tempfile
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd                                                       # noqa: E402

from governance import holdback as HB                                     # noqa: E402

DOC = (PROJECT_ROOT / "docs" / "experiments" / "PREREG_temporal_holdback.md"
       ).read_text(encoding="utf-8")

OLD, NEW, LATE, UNDATED_NEW, UNDATED_OLD = (
    "p-old", "p-new", "p-late",
    "p-undated-new", "p-undated-old")
DATES = {OLD: "2026-11-15", NEW: "2027-02-03T08:00:00Z", LATE: "2027-08-01",
         UNDATED_NEW: None, UNDATED_OLD: None}
COLLECTED = {OLD: "2026-11-20T00:00:00+00:00", NEW: "2027-02-05T00:00:00+00:00",
             LATE: "2027-08-02T00:00:00+00:00", UNDATED_NEW: "2027-01-02T00:00:00+00:00",
             UNDATED_OLD: "2026-12-10T00:00:00+00:00"}


def _raises(exc, fn, *a, **k) -> str:
    try:
        fn(*a, **k)
    except exc as e:
        return str(e)
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def _pool(gs: Path, ids=(OLD, NEW, LATE)) -> Path:
    rows = []
    for k, pid in enumerate(ids):
        for i in range(2):
            rows.append({"sentence_id": f"{pid}#{i:03d}", "posting_id": pid,
                         "sentence_text": f"Develop web applications with Python {k}{i}.",
                         "sent_index": i, "country_iso": "ID", "site": "site_a",
                         "is_indonesian_sentence": False, "stratum": "indonesia",
                         "date_posted": DATES[pid], "batch_id": "batch-900"})
    gs.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(gs / "sentence_pool.parquet", index=False)
    return gs


def _opened_cfg(td: Path) -> HB.HoldbackConfig:
    cfg = HB.HoldbackConfig(open_log=str(td / "open_log.jsonl"))
    rec = td / "receipt.json"
    rec.write_text(json.dumps({"configuration": "P1 frozen, invented"}), encoding="utf-8")
    HB.open_once(rec, cfg, today=date(2027, 7, 15))
    return cfg


# ----------------------------------------------------------- the rule
def test_status_at_the_boundaries():
    c = HB.classify
    assert c("2026-12-31") == HB.DEVELOPMENT
    assert c("2027-01-01") == HB.HELD_BACK and c("2027-06-30") == HB.HELD_BACK
    assert c("2027-07-01") == HB.AFTER_WINDOW
    assert c(pd.Timestamp("2027-03-01", tz="UTC")) == HB.HELD_BACK
    # either reading counts: written 2027-01-01 (UTC 2026-12-31) and written
    # 2026-12-31 (UTC 2027-01-01) are both held back
    assert c("2027-01-01T03:00:00+07:00") == HB.HELD_BACK
    assert c("2026-12-31T20:00:00-05:00") == HB.HELD_BACK
    written = HB.HoldbackConfig(date_basis="written")
    assert c("2026-12-31T20:00:00-05:00", cfg=written) == HB.DEVELOPMENT
    assert HB.is_held_back("2027-04-04") and not HB.is_held_back("2026-04-04")


def test_an_undated_posting_counts_by_the_day_it_was_collected():
    assert HB.classify(None, "2027-01-01T00:00:00Z") == HB.HELD_BACK
    assert HB.classify("", "2026-12-31") == HB.DEVELOPMENT
    assert HB.classify("not a date", "2027-05-01") == HB.HELD_BACK
    assert HB.classify(None, "2027-09-01") == HB.HELD_BACK      # collected after the window
    # no date and no collection date: cannot be shown to be old
    assert HB.classify(None, None) == HB.HELD_BACK
    lax = HB.HoldbackConfig(undated_without_collection_date=HB.DEVELOPMENT)
    assert HB.classify(None, None, lax) == HB.DEVELOPMENT


def test_the_dates_in_the_code_and_the_registration_are_identical():
    d = HB.DEFAULT
    assert f"(`{HB.HOLDBACK_VERSION}`)" in DOC.splitlines()[0]
    assert f"**{d.window_start} to {d.window_end}**" in DOC
    assert f"every posting dated up to {d.development_end}" in DOC
    assert f"the last development window, {d.comparison_start} to {d.comparison_end}" in DOC
    y, m = d.opening_month.split("-")
    assert m == "07" and f"**once, in July {y}**" in DOC
    assert f"collected on or after {d.window_start} with no readable posting" in DOC
    assert f"| {' and '.join(str(k) for k in d.top_k)} |" in DOC                 # 20 and 50
    assert f"| {d.min_postings_in_window} postings in the window" in DOC         # 200
    assert "| Pass mark for stability between the two windows | none" in DOC
    assert d.stability_pass_mark is None and d.indonesian_minimum is None
    assert "| A minimum for the Indonesian figure | none" in DOC
    assert d.guard_enabled is True and "a switch that is on by default" in " ".join(DOC.split())
    # the floor is the one the time analysis already applies
    from competency.temporal import TemporalConfig
    assert TemporalConfig().min_postings_per_window == d.min_postings_in_window


def test_the_dates_of_this_registration_do_not_move_and_an_institution_sets_its_own():
    assert "do not move" in _raises(HB.HoldbackRefusal, HB.HoldbackConfig,
                                    window_start="2027-02-01")
    other = HB.HoldbackConfig(registration="their_registration.md", window_start="2028-01-01",
                              window_end="2028-06-30", development_end="2027-12-31",
                              comparison_start="2027-07-01", comparison_end="2027-12-31",
                              opening_month="2028-07")
    assert HB.classify("2028-02-02", cfg=other) == HB.HELD_BACK
    assert HB.classify("2027-02-02", cfg=other) == HB.DEVELOPMENT
    _raises(HB.HoldbackRefusal, HB.HoldbackConfig, registration="x", window_start="2028-01-01",
            window_end="2027-06-30")
    _raises(HB.HoldbackRefusal, HB.HoldbackConfig, date_basis="local")


# ----------------------------------------------------------- the guard
def test_a_posting_in_the_window_never_reaches_a_development_read_and_is_counted():
    df = pd.DataFrame({"posting_id": [OLD, OLD, NEW, LATE, UNDATED_NEW, UNDATED_OLD],
                       "date_posted": [DATES[OLD], DATES[OLD], DATES[NEW], DATES[LATE],
                                       None, None],
                       "collected": [COLLECTED[p] for p in
                                     (OLD, OLD, NEW, LATE, UNDATED_NEW, UNDATED_OLD)]})
    kept, rep = HB.guard(df, where="test", collected_col="collected")
    assert set(kept["posting_id"]) == {OLD, UNDATED_OLD}
    assert rep["n_postings_read"] == 5 and rep["n_postings_withheld"] == 3
    assert rep["withheld_by_status"] == {HB.HELD_BACK: 2, HB.AFTER_WINDOW: 1}
    assert rep["n_undated_postings"] == 2 and rep["n_rows_kept"] == 3
    # after-window postings stay out by default; a switch lets them in
    kept2, _ = HB.guard(df, collected_col="collected",
                        cfg=HB.HoldbackConfig(drop_after_window=False))
    assert LATE in set(kept2["posting_id"]) and NEW not in set(kept2["posting_id"])
    # the switch: off keeps everything, and says so
    kept3, rep3 = HB.guard(df, collected_col="collected",
                           cfg=HB.HoldbackConfig(guard_enabled=False))
    assert len(kept3) == len(df) and "OFF" in rep3["warning"]


def test_a_read_that_cannot_date_its_postings_is_refused():
    msg =_raises(HB.HoldbackRefusal, HB.guard, pd.DataFrame({"posting_id": [OLD]}))
    assert "date_posted" in msg
    _raises(HB.HoldbackRefusal, HB.guard, pd.DataFrame({"date_posted": ["2026-01-01"]}))


def test_the_pool_readers_of_the_competency_chain_go_through_the_guard():
    from competency import endtoend, pipeline, temporal
    with tempfile.TemporaryDirectory() as td:
        gs = _pool(Path(td) / "gs")
        rep: dict = {}
        sents = pipeline.pool_sentences(None, gs_dir=gs, holdback_report=rep)
        assert {s["posting_id"] for s in sents.values()} == {OLD}
        assert rep["n_postings_withheld"] == 2 and rep["where"].endswith("pool_sentences")
        sample = pipeline.pool_sentences(3, gs_dir=gs)
        assert {s["posting_id"] for s in sample.values()} == {OLD}
        assert set(temporal.posting_months(gs_dir=gs)) == {OLD}
        assert {s["posting_id"] for s in endtoend.sample_postings(1, gs_dir=gs).values()} == {OLD}
        _raises(ValueError, endtoend.sample_postings, 2, gs_dir=gs)   # only one is readable
        # the run report carries the count (the command line passes it through)
        src = (PROJECT_ROOT / "competency" / "pipeline.py").read_text(encoding="utf-8")
        assert "holdback=holdback_report or None" in src and '"holdback": holdback or' in src
        assert '"holdback": hb' in src                             # the zone filter's own read


def test_the_pool_builder_drops_and_counts_held_back_postings():
    from gold_standard import build_pool as BP
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        flags_dir, out_dir = td / "flags", td / "gs"
        flags_dir.mkdir()
        ids = [OLD, NEW, LATE, UNDATED_NEW, UNDATED_OLD]
        pd.DataFrame({"source_record_id": ids, "stratum": "indonesia", "country_iso": "ID",
                      "site": "site_a", "language": "en", "eligible": "True"}).to_parquet(
            flags_dir / "record_flags_20270101.parquet", index=False)
        raw = pd.DataFrame({
            "source_record_id": ids, "batch_id": "batch-900",
            "title": "Engineer", "employer_hash": "e0", "query_family": "software",
            "description": ["We need a developer. You will build web applications in Python. "
                            "Experience with SQL databases is required."] * len(ids),
            "date_posted": [DATES[p] for p in ids],
            "acquisition_timestamp": [COLLECTED[p] for p in ids]})
        saved = (BP.FLAGS_DIR, BP.OUT_DIR, BP.load_all_batches)
        try:
            BP.FLAGS_DIR, BP.OUT_DIR = flags_dir, out_dir
            BP.load_all_batches = lambda: raw.copy()
            pool = BP.build_pool()
        finally:
            BP.FLAGS_DIR, BP.OUT_DIR, BP.load_all_batches = saved
        assert set(pool["posting_id"]) == {OLD, UNDATED_OLD}
        man = json.loads((out_dir / "posting_shingles_manifest.json").read_text("utf-8"))
        assert man["holdback"]["n_postings_withheld"] == 3
        assert man["holdback"]["withheld_by_status"] == {HB.HELD_BACK: 2, HB.AFTER_WINDOW: 1}


# ----------------------------------------------------------- the opening
def test_an_opening_needs_the_selection_receipt_and_its_month():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        cfg = HB.HoldbackConfig(open_log=str(td / "open_log.jsonl"))
        july = date(2027, 7, 2)
        assert "selection receipt" in _raises(HB.HoldbackRefusal, HB.open_once, None, cfg,
                                              today=july)
        assert "no selection receipt" in _raises(HB.HoldbackRefusal, HB.open_once,
                                                 td / "missing.json", cfg, today=july)
        bad = td / "bad.json"
        bad.write_text(json.dumps({"note": "no configuration"}), encoding="utf-8")
        assert "names no configuration" in _raises(HB.HoldbackRefusal, HB.open_once, bad,
                                                   cfg, today=july)
        bad.write_text("{not json", encoding="utf-8")
        _raises(HB.HoldbackRefusal, HB.open_once, bad, cfg, today=july)
        good = td / "receipt.json"
        good.write_text(json.dumps({"configuration": "P1 frozen, invented"}), encoding="utf-8")
        assert "opens in 2027-07" in _raises(HB.HoldbackRefusal, HB.open_once, good, cfg,
                                             today=date(2027, 6, 30))
        assert not (td / "open_log.jsonl").exists()          # nothing was logged
        e = HB.open_once(good, cfg, today=july)
        assert e["second_look"] is False and e["in_registered_month"] is True
        assert HB.is_opened(cfg) and HB.opening(cfg)["opening_id"] == e["opening_id"]


def test_a_second_opening_is_refused_and_a_forced_one_is_a_second_look():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        cfg = _opened_cfg(td)
        rec = td / "receipt.json"
        assert "opened once" in _raises(HB.HoldbackRefusal, HB.open_once, rec, cfg,
                                        today=date(2027, 7, 20))
        e = HB.open_once(rec, cfg, today=date(2027, 8, 1), force_reason="the run crashed")
        assert e["second_look"] is True and e["reason"] == "the run crashed"
        assert e["in_registered_month"] is False
        log = [json.loads(x) for x in (td / "open_log.jsonl").read_text("utf-8").splitlines()]
        assert len(log) == 2 and HB.opening(cfg)["second_look"] is False


def test_after_the_opening_the_window_can_be_read_and_before_it_cannot():
    df = pd.DataFrame({"posting_id": [OLD, NEW, "p-other"],
                       "date_posted": ["2026-08-01", "2027-03-01", "2026-03-01"]})
    _raises(HB.HoldbackRefusal, HB.guard, df, window=HB.HELD_BACK)
    cmp_, _ = HB.guard(df, window="comparison")
    assert list(cmp_["posting_id"]) == [OLD]                   # 2026-07-01 .. 2026-12-31
    with tempfile.TemporaryDirectory() as td:
        cfg = _opened_cfg(Path(td))
        held, rep = HB.guard(df, cfg=cfg, window=HB.HELD_BACK)
        assert list(held["posting_id"]) == [NEW] and rep["opened"]
        # the opening is for the validation run only: development still does not read it
        dev, rep = HB.guard(df, cfg=cfg)
        assert NEW not in list(dev["posting_id"]) and rep["n_postings_withheld"] == 1
        assert rep["opened"] and not rep["released_to_development"]


def test_development_reads_the_window_only_after_a_release_with_a_reason_and_a_name():
    df = pd.DataFrame({"posting_id": [OLD, NEW], "date_posted": ["2026-08-01", "2027-03-01"]})
    with tempfile.TemporaryDirectory() as td:
        shut = HB.HoldbackConfig(open_log=str(Path(td) / "none.jsonl"))
        assert "not been opened" in _raises(HB.HoldbackRefusal, HB.release_to_development,
                                            "final corpus", "R", shut)
        cfg = _opened_cfg(Path(td))
        assert "written reason" in _raises(HB.HoldbackRefusal, HB.release_to_development,
                                           " ", "R", cfg)
        HB.release_to_development("the validation is reported", "R", cfg)
        dev, rep = HB.guard(df, cfg=cfg)
        assert len(dev) == 2 and "released to development" in rep["warning"]
        assert "already released" in _raises(HB.HoldbackRefusal, HB.release_to_development,
                                             "again", "R", cfg)
        assert HB.opening(cfg)["event"] == "open"             # the opening stays the opening


def test_the_window_comparison_reports_per_group_with_the_mix_and_no_pass_mark():
    from competency import robustness as R

    def comp(cid, share, phrases):
        return {"competency_id": cid, "share_of_postings": share, "n_postings": 10,
                "contract": {"status": "eksploratif_menunggu_korpus"},
                "statement": {"text": cid}, "cognitive": {"code": "C3"},
                "evidence": {"evidence_ids": [], "members": [{"text": t} for t in phrases]}}
    runs = {g: [comp(f"{g}-a", 0.5, ["build web apps"]), comp(f"{g}-b", 0.3, ["write sql"])]
            for g in ("all", "oecd", "indonesia")}
    posts = {g: {OLD} for g in runs}
    meta = {OLD: {"country_iso": "ID", "site": "site_a"}}
    _raises(HB.HoldbackRefusal, R.window_comparison, runs, runs, posts, posts, meta)
    with tempfile.TemporaryDirectory() as td:
        cfg = _opened_cfg(Path(td))
        r = R.window_comparison(runs, runs, posts, posts, meta, cfg)
        assert list(r["groups"]) == ["indonesia", "oecd", "all"]         # Indonesia first
        assert r["top_k"] == [20, 50] and r["pass_mark"] is None
        assert r["exploratory"] is True and r["n_postings_held_back_window"] == 1
        g = r["groups"]["indonesia"]
        assert g["n_postings"] == {"held_back": 1, "comparison": 1}
        assert g["country_mix"]["held_back"] == {"ID": 1.0}
        assert set(g["comparison_window_formed_again_in_held_back"]
                   ["paired_by_phrases_or_unique_statement"]["top_k_overlap"]) == {"20", "50"}
        _raises(HB.HoldbackRefusal, R.window_comparison, runs, {"all": runs["all"]}, posts,
                posts, meta, cfg)
    assert R.TOP_KS == (25, 50, 100)                                 # unchanged


# ----------------------------------------------------------- what must never happen
def test_the_dashboards_gain_no_path_to_the_window():
    banned = ("sentence_pool", "corpus_raw", "records.parquet", "load_all_batches",
              "posting_keys", "holdback", "open_once", "registry.parquet")
    for p in sorted((PROJECT_ROOT / "dashboard_v3").glob("*.py")):
        src = p.read_text(encoding="utf-8")
        hits = [b for b in banned if b in src]
        assert not hits, f"{p.name} names {hits}"


def test_collection_and_the_corpus_audit_are_never_stopped_by_the_guard():
    for p in [*sorted((PROJECT_ROOT / "acquisition").glob("*.py")),
              PROJECT_ROOT / "governance" / "ladder.py"]:
        assert "holdback" not in p.read_text(encoding="utf-8"), p.name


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
