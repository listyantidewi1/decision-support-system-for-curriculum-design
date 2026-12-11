"""The corpus profile (governance.corpus_profile) and the "Jelajah data" page.

Built on a small synthetic raw store in a temporary folder: no real posting, no real
id (ids are invented, as tests/test_public_repo_hygiene.py requires).

Run: .venv-ml\\Scripts\\python.exe tests\\test_corpus_profile.py
"""
from __future__ import annotations

import ast
import json
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from governance import corpus_profile as CP                                # noqa: E402
from governance import warning_signs as WS                                  # noqa: E402

IDS = {k: f"u-{i:016x}" for i, k in enumerate(
    ["ok", "exact", "near", "dom", "content", "lang", "nometa", "late", "held", "twice"], 1)}


def _store(tmp: Path) -> tuple[Path, Path]:
    raw, audit = tmp / "corpus_raw", tmp / "audits"
    raw.mkdir()
    audit.mkdir()
    rows_a = []
    for k in ("ok", "exact", "near", "dom", "content", "lang", "nometa", "held", "twice"):
        rows_a.append({"source_record_id": IDS[k], "site": "indeed", "stratum": "indonesia",
                       "country_iso": "ID", "title": f"Developer {k}", "job_type": "fulltime",
                       "is_remote": "False", "query_family": "software_developer",
                       "query_term": "software developer", "location": "Jakarta",
                       "description": {"twice": "<p>Kirim CV via WA ke 0812-3456-7890.</p>",
                                       "held": "<p>Peserta wajib membayar biaya pelatihan.</p>"}
                       .get(k, f"<p>Build web applications ({k}).</p>"),
                       "company": {"dom": "", "twice": "Private Advertiser"}.get(k, "An Employer"),
                       "min_amount": "1000" if k == "ok" else "", "max_amount": "",
                       "job_url": "https://example.invalid/x", "emails": "a@example.invalid",
                       "date_posted": "2027-03-01" if k == "held" else "2026-10-01",
                       "acquisition_timestamp": "2026-11-01T00:00:00Z", "batch_id": "batch-a"})
    rows_b = [dict(rows_a[-1], acquisition_timestamp="2026-11-20T00:00:00Z", batch_id="batch-b"),
              dict(rows_a[0], source_record_id=IDS["late"], title="Developer late",
                   acquisition_timestamp="2026-11-15T20:00:00Z", batch_id="batch-b")]
    for name, rows in (("batch-a", rows_a), ("batch-b", rows_b)):
        (raw / name).mkdir()
        pd.DataFrame(rows).to_parquet(raw / name / "records.parquet", index=False)
    reg = pd.DataFrame(rows_a + rows_b)[["source_record_id", "batch_id", "acquisition_timestamp",
                                          "date_posted", "site", "country_iso", "stratum"]]
    reg.to_parquet(raw / "registry.parquet", index=False)
    # the ladder ran on 2026-11-15 at 16:44 UTC; "late" was collected the same day, later
    flag = {"batch_id": "batch-a", "stratum": "indonesia", "country_iso": "ID", "site": "indeed",
            "meta_valid": "True", "date_in_window": "True", "domain_status": "include_title",
            "domain_ok": "True", "content_ok": "True", "near_exact_dup": "False",
            "near_dup_minhash": "False", "language": "en", "language_allowed": "True",
            "conditional_platform": "False", "desc_signals": "3", "eligible": "True"}
    change = {"ok": {}, "held": {}, "twice": {},
              "exact": {"near_exact_dup": "True", "eligible": "False"},
              "near": {"near_dup_minhash": "True", "eligible": "False"},
              "dom": {"domain_ok": "False", "domain_status": "exclude_no_signal",
                      "eligible": "False"},
              "content": {"content_ok": "False", "eligible": "False"},
              "lang": {"language_allowed": "False", "language": "xx", "eligible": "False"}}
    pd.DataFrame([dict(flag, source_record_id=IDS[k], **v) for k, v in change.items()]) \
        .to_parquet(audit / "record_flags_20261115T164444Z.parquet", index=False)
    (audit / "governance_ladder_20261115T164444Z.json").write_text(json.dumps({
        "created_utc": "20261115T164444Z", "ladder": {"N_raw": 11, "N_eligible": 3},
        "eligible_by_stratum": {"indonesia": 3},
        "coverage_gate": {"min_unique_eligible_per_country": 1000,
                          "per_country": {"ID": {"n_eligible": 3, "passes_gate": False}}}}),
        encoding="utf-8")
    return raw, audit


def _built():
    tmp = Path(tempfile.mkdtemp())
    raw, audit = _store(tmp)
    man = CP.build(raw_root=raw, audit_dir=audit, out_dir=tmp / "profile", with_pool=False)
    df = pd.read_parquet(tmp / "profile" / "postings.parquet").set_index("posting_id")
    return tmp, raw, audit, man, df


def test_one_row_per_posting_from_its_first_sighting():
    _, _, _, man, df = _built()
    assert len(df) == len(IDS) == man["counts"]["n_postings"]
    tw = df.loc[IDS["twice"]]
    assert (tw.first_batch, tw.n_sightings, tw.n_batches) == ("batch-a", 2, 2)
    assert (tw.first_seen, tw.last_seen) == ("2026-11-01", "2026-11-20")


def test_outcome_is_the_first_rule_failed_in_ladder_order():
    _, _, _, _, df = _built()
    want = {"ok": "lolos", "exact": "duplikat_persis", "near": "duplikat_mirip",
            "dom": "bukan_domain_rpl", "content": "bukan_lowongan",
            "lang": "bahasa_di_luar_aturan", "nometa": "metadata_atau_periode",
            "late": "belum_diperiksa", "held": "lolos", "twice": "lolos"}
    got = {k: df.loc[i, "tabel39_outcome"] for k, i in IDS.items()}
    assert got == want, got
    assert set(df["tabel39_outcome"]) <= set(CP.OUTCOMES)


def test_same_day_collection_after_the_ladder_is_not_yet_checked():
    """Collected on the ladder's day but after it ran: 'belum diperiksa', not a
    metadata failure (the comparison uses full time stamps)."""
    _, _, _, _, df = _built()
    assert df.loc[IDS["late"], "first_seen"] == "2026-11-15"
    assert df.loc[IDS["late"], "tabel39_outcome"] == "belum_diperiksa"


def test_profile_holds_no_text_and_no_identity():
    _, _, _, _, df = _built()
    for col in ("description", "company", "job_url", "emails", "company_description"):
        assert col not in df.columns, col
    assert df.loc[IDS["ok"], "desc_chars"] == len("<p>Build web applications (ok).</p>")
    assert bool(df.loc[IDS["ok"], "salary_given"]) and not bool(df.loc[IDS["exact"], "salary_given"])
    assert not bool(df.loc[IDS["dom"], "employer_known"]) and bool(df.loc[IDS["ok"], "employer_known"])


def test_holdback_status_and_months():
    _, _, _, man, df = _built()
    assert df.loc[IDS["held"], "holdback_status"] == "held_back"
    assert df.loc[IDS["ok"], "holdback_status"] == "development"
    assert df.loc[IDS["ok"], "month_posted"] == "2026-10"
    assert man["counts"]["by_holdback_status"]["held_back"] == 1


def test_the_title_of_a_withheld_posting_is_blanked():
    """corpus-profile-v1.1: a title is text, and no dashboard reads the text of a
    held-back posting; the guard itself decides which postings are withheld."""
    _, _, _, man, df = _built()
    assert bool(df.loc[IDS["held"], "text_withheld"]) and df.loc[IDS["held"], "title"] == ""
    assert not bool(df.loc[IDS["ok"], "text_withheld"])
    assert df.loc[IDS["ok"], "title"].startswith("Developer")
    assert man["counts"]["n_text_withheld"] == int(df["text_withheld"].sum()) >= 1
    assert man["inputs"]["title_guard"]["version"] == "holdback-v1"
    assert man["version"] == CP.PROFILE_VERSION == "corpus-profile-v2"


def test_warning_signs_are_flags_counted_on_readable_postings_only():
    """warning-signs-v1 in corpus-profile-v2: flags beside the outcome, never a removal;
    the text of a withheld posting is neither scanned nor measured."""
    _, raw, _, man, df = _built()
    assert bool(df.loc[IDS["twice"], "ws_chat_application"])
    assert bool(df.loc[IDS["twice"], "ws_no_employer"])
    assert df.loc[IDS["twice"], "ws_codes"] == ("no_employer:placeholder,"
                                                "chat_application:app_named")
    assert df.loc[IDS["twice"], "tabel39_outcome"] == "lolos"      # a flag removes nothing
    assert bool(df.loc[IDS["dom"], "ws_no_employer"])               # empty company field
    held = df.loc[IDS["held"]]
    assert not bool(held["ws_checked"]) and not bool(held["ws_payment_request"])
    assert int(held["desc_chars"]) == -1 and int(held["ws_n"]) == 0
    assert int(df.loc[IDS["ok"], "ws_n"]) == 0 and bool(df.loc[IDS["ok"], "ws_checked"])
    ws = man["counts"]["warning_signs"]
    assert ws["config"]["version"] == WS.VERSION
    assert ws["eligible_by_sign"]["chat_application"] == 1 and ws["eligible_with_any"] == 1
    ev = CP.posting_warning_signs(IDS["twice"], "batch-a", raw_root=raw)
    assert {e["sign"] for e in ev} == {"no_employer", "chat_application"}
    assert all("0812" not in e["snippet"] and "Private" not in e["snippet"] for e in ev)
    assert CP.posting_warning_signs(IDS["held"], "batch-a", raw_root=raw) is None


def test_posting_record_shows_text_but_withholds_the_held_back_window():
    _, raw, _, _, _ = _built()
    rec = CP.posting_record(IDS["ok"], "batch-a", raw_root=raw)
    assert "Build web applications" in rec["description"]
    for hidden in ("company", "job_url", "emails"):
        assert hidden not in rec
    held = CP.posting_record(IDS["held"], "batch-a", raw_root=raw)
    assert held.get("withheld") is True and "description" not in held
    assert CP.posting_record("u-0123456789abcdef", "batch-a", raw_root=raw) == {"missing": True}


def test_stale_when_the_registry_or_the_ladder_changes():
    tmp, raw, audit, man, _ = _built()
    assert CP.is_stale(man, raw_root=raw, audit_dir=audit) == []
    reg = pd.read_parquet(raw / "registry.parquet")
    import time
    time.sleep(1.1)
    reg.to_parquet(raw / "registry.parquet", index=False)
    assert "registry" in CP.is_stale(man, raw_root=raw, audit_dir=audit)
    (audit / "record_flags_20261201T000000Z.parquet").write_bytes(
        (audit / "record_flags_20261115T164444Z.parquet").read_bytes())
    assert "ladder" in CP.is_stale(man, raw_root=raw, audit_dir=audit)
    assert "version" in CP.is_stale(dict(man, version="corpus-profile-v1"),
                                    raw_root=raw, audit_dir=audit)


# ------------------------------------------------------------------ the page
def _view_src() -> str:
    return (ROOT / "dashboard_v3" / "explorer_view.py").read_text(encoding="utf-8")


def test_every_explanation_used_exists_and_is_complete():
    from dashboard_v3 import explorer_view as EV
    used = set(re.findall(r'_exp\(st, "([a-z0-9_]+)"\)', _view_src()))
    assert used and used <= set(EV.EXPLAIN), used - set(EV.EXPLAIN)
    assert set(EV.EXPLAIN) <= used, f"explanations never shown: {set(EV.EXPLAIN) - used}"
    for k, e in EV.EXPLAIN.items():
        for part in ("what", "how", "source", "limits"):
            assert str(e.get(part, "")).strip(), (k, part)


def test_every_result_on_the_page_has_an_explanation():
    """Each tab function that draws a result (metric, chart or table) also calls _exp."""
    tree = ast.parse(_view_src())
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name.startswith("_tab_"):
            src = ast.get_source_segment(_view_src(), fn)
            draws = len(re.findall(r"st\.(metric|bar_chart|dataframe)\(", src))
            explains = len(re.findall(r"_exp\(st, ", src))
            assert explains >= 1 and draws >= 1, (fn.name, draws, explains)


def test_explain_refuses_an_incomplete_entry():
    from dashboard_v3 import common as C
    try:
        C.explain(None, {"what": "x", "how": "", "source": "y"})
    except ValueError:
        return
    raise AssertionError("an explanation without 'how' was accepted")


def test_dimensions_are_profile_columns():
    from dashboard_v3 import explorer_view as EV
    _, _, _, _, df = _built()
    cols = set(df.reset_index().columns) | {"desc_band", "ws_summary"}
    assert set(EV.DIMS) <= cols, set(EV.DIMS) - cols


def test_clean_text_view_only_strips_markup():
    from dashboard_v3.explorer_view import readable
    assert readable("<ul><li>Fix bugs &amp; test</li><li>B</li></ul>") == "• Fix bugs & test\n• B"
    assert readable("plain text") == "plain text"


def test_page_renders_every_tab_on_the_synthetic_profile():
    from streamlit.testing.v1 import AppTest
    tmp, raw, audit, _, _ = _built()
    run = tmp / "run"
    run.mkdir()
    pd.DataFrame([{"evidence_id": "e1", "sentence_id": "s1", "posting_id": IDS["ok"], "tag": "SH",
                   "start": 0, "end": 22, "text": "Build web applications", "key": "build web applications",
                   "score": 1.0, "source": "E0",
                   "sentence_text": "Build web applications (ok)."}]).to_parquet(run / "evidence.parquet")
    (run / "report.json").write_text(json.dumps({"evidence_source": "E0 test", "zone_filter": {
        "n_sentences": 2, "n_kept": 1, "n_dropped": 1, "evidence_before": {"SH": 1},
        "evidence_after": {"SH": 1}, "evidence_dropped_share": {"SH": 0.0}}}), encoding="utf-8")
    saved = (CP.PROFILE_DIR, CP.RAW_ROOT, CP.AUDIT_DIR)
    CP.PROFILE_DIR, CP.RAW_ROOT, CP.AUDIT_DIR = tmp / "profile", raw, audit
    try:
        def app(run_dir):
            import streamlit as st
            from pathlib import Path
            from dashboard_v3 import explorer_view
            explorer_view.render(st, Path(run_dir))
        at = AppTest.from_function(app, args=(str(run),), default_timeout=120).run()
        assert not at.exception, [e.value for e in at.exception]
        labels = {m.label: m.value for m in at.metric}
        assert labels["Lowongan unik"] == f"{len(IDS):,}"
        assert labels["Lolos Tabel 3.9"] == "3"
        assert len(at.tabs) == 7
        at.selectbox(key="komp::dim").set_value("tabel39_outcome").run()
        assert not at.exception, [e.value for e in at.exception]
    finally:
        CP.PROFILE_DIR, CP.RAW_ROOT, CP.AUDIT_DIR = saved


def _run_standalone() -> None:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:                                       # noqa: BLE001
            failed.append(name)
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    _run_standalone()
