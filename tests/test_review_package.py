"""Tests for competency/review_package.py (the expert review package, "review-package-v2").

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_review_package.py

Everything is invented (tests/fixtures/review_run.py): the run, the sentence pool, the
employer names. Packages are written to temporary folders; nothing under DATA/ is read or
written.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openpyxl import load_workbook                                            # noqa: E402

from competency import dacum as DC                                            # noqa: E402
from competency import review_forms as RF                                     # noqa: E402
from competency import review_package as RP                                   # noqa: E402
from competency import themes as TH                                           # noqa: E402
from governance import leak_check as LC                                       # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "review_run", PROJECT_ROOT / "tests" / "fixtures" / "review_run.py")
FX = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FX)

REL = "GLADI-fx-1"
SMALL = dict(c1_sample_n=3, c3_other_families_n=1)
FX_THEME_CFG = TH.ThemeAuditConfig(min_postings=3, min_share_of_postings=0.0,
                                   min_employer_groups=2)


def _package(cfg=None, release=REL, sheets=True, paths=None):
    paths = paths or FX.make_run(Path(tempfile.mkdtemp(prefix="rp_")))
    m = RP.freeze(paths["run"], release, cfg or RP.ReviewPackageConfig(**SMALL),
                  packages_dir=paths["packages"], today="2026-12-03", gs_dir=paths["gs"])
    log = None
    if sheets:
        log = RP.sheets(release, paths["packages"], employers=paths["employers"],
                        gs_dir=paths["gs"])
    return paths, m, log


def _books(paths, release=REL, step=3):
    out = paths["packages"] / release / RP.OUT_DIR
    return {r: load_workbook(out / RP.WORKBOOK_NAME[step].format(release=release, reviewer=r))
            for r in ("R1", "R2", "R3")}


def _cells(wb, sheet=None):
    for ws in wb.worksheets:
        if sheet and ws.title != sheet:
            continue
        for row in ws.iter_rows():
            for c in row:
                if c.value is not None:
                    yield ws.title, c.coordinate, c.value


def _strings(wb, sheet=None):
    return [v for _s, _c, v in _cells(wb, sheet) if isinstance(v, str)]


def _raises(fn, exc, words=()):
    try:
        fn()
    except exc as e:
        for w in words:
            assert w in str(e), f"{w!r} not in {e}"
        return e
    raise AssertionError(f"{exc.__name__} expected")


def _rewrite_side_files(paths):
    DC.write(paths["run"])
    TH.write(paths["run"], FX_THEME_CFG, paths["themes"], paths["gs"])


def test_freeze_writes_the_manifest_and_the_local_key_once():
    paths, m, _ = _package(sheets=False)
    pkg = paths["packages"] / REL
    man = json.loads((pkg / RP.MANIFEST).read_text(encoding="utf-8"))
    assert man["gladi"] and man["kind"] == "GLADI" and man["frozen_on"] == "2026-12-03"
    assert man["version"] == "review-package-v2"
    assert set(man["run_files"]) >= set(RP.RUN_FILES + RP.SIDE_FILES)
    assert set(man["inputs"]) >= set(RP.GS_INPUTS) and all(man["inputs"][n] for n in RP.GS_INPUTS)
    assert man["versions"]["review_forms"] == RF.FORMS_VERSION
    assert man["forms_sha256"] == RF.forms_sha256()
    # the researcher's permissions are recorded, both off
    assert man["permissions"]["unique_phrases"] is False
    assert man["permissions"]["verbatim_sentences"] is False
    key = json.loads((pkg / RP.KEY).read_text(encoding="utf-8"))
    assert key["competencies"]["K-001"]["competency_id"].startswith("comp-cluster_")
    assert "group_status" in key["families"]["G-001"]
    assert key["duty_areas"]["A-001"].startswith("cluster_")
    _raises(lambda: RP.freeze(paths["run"], REL, packages_dir=paths["packages"],
                              gs_dir=paths["gs"]), RP.PackageError, ["frozen once"])


def test_a_rehearsal_needs_a_gladi_release_code():
    paths = FX.make_run(Path(tempfile.mkdtemp(prefix="rp_")))
    _raises(lambda: RP.freeze(paths["run"], "REL-1", packages_dir=paths["packages"],
                              gs_dir=paths["gs"]), RP.PackageError, ["GLADI"])
    assert not (paths["packages"] / "REL-1").exists()
    _raises(lambda: RP.freeze(paths["run"], "../escape", packages_dir=paths["packages"],
                              gs_dir=paths["gs"]), RP.PackageError, ["release code"])


def test_freeze_needs_current_side_files():
    paths = FX.make_run(Path(tempfile.mkdtemp(prefix="rp_")))
    chart = json.loads((paths["run"] / "dacum_chart.json").read_text(encoding="utf-8"))
    chart["counts"]["n_tasks"] = 99
    (paths["run"] / "dacum_chart.json").write_text(json.dumps(chart), encoding="utf-8")
    _raises(lambda: RP.freeze(paths["run"], REL, packages_dir=paths["packages"],
                              gs_dir=paths["gs"]), RP.PackageError, ["compute it again"])
    (paths["run"] / "dacum_chart.json").unlink()
    _raises(lambda: RP.freeze(paths["run"], REL, packages_dir=paths["packages"],
                              gs_dir=paths["gs"]), RP.PackageError, ["python -m competency.dacum"])


def test_freeze_refuses_a_theme_audit_computed_from_other_run_files():
    import pandas as pd
    paths = FX.make_run(Path(tempfile.mkdtemp(prefix="rp_")))
    ev = pd.read_parquet(paths["run"] / "evidence.parquet")
    ev[ev["tag"] != "SH"].to_parquet(paths["run"] / "evidence.parquet")
    _raises(lambda: RP.freeze(paths["run"], REL, packages_dir=paths["packages"],
                              gs_dir=paths["gs"]), RP.PackageError,
            ["evidence.parquet", "python -m competency.themes"])
    # a changed read-only input counts as well
    paths = FX.make_run(Path(tempfile.mkdtemp(prefix="rp_")))
    pool = pd.read_parquet(paths["gs"] / "sentence_pool.parquet")
    pool.iloc[::-1].to_parquet(paths["gs"] / "sentence_pool.parquet")
    _raises(lambda: RP.freeze(paths["run"], REL, packages_dir=paths["packages"],
                              gs_dir=paths["gs"]), RP.PackageError, ["sentence_pool.parquet"])
    assert not (paths["packages"] / REL).exists()


def test_freeze_refuses_a_theme_audit_made_without_employer_groups():
    paths = FX.make_run(Path(tempfile.mkdtemp(prefix="rp_")), write_side_files=False)
    (paths["gs"] / "leakage_groups.parquet").unlink()
    DC.write(paths["run"])
    TH.write(paths["run"], TH.ThemeAuditConfig(min_postings=3, min_share_of_postings=0.0,
                                               min_employer_groups=2,
                                               require_employer_groups=False),
             paths["themes"], paths["gs"])
    _raises(lambda: RP.freeze(paths["run"], REL, packages_dir=paths["packages"],
                              gs_dir=paths["gs"]), RP.PackageError, ["employer/template groups"])


def test_sheets_refuse_a_changed_run_file_and_a_second_writing():
    paths, _m, _log = _package()
    _raises(lambda: RP.sheets(REL, paths["packages"], employers=paths["employers"],
                              gs_dir=paths["gs"]), RP.PackageError, ["written once"])
    paths, _m, _ = _package(sheets=False)
    f = paths["run"] / "competencies.json"
    f.write_text(f.read_text(encoding="utf-8") + " ", encoding="utf-8")
    _raises(lambda: RP.sheets(REL, paths["packages"], employers=paths["employers"],
                              gs_dir=paths["gs"]), RP.PackageError, ["competencies.json"])
    assert not (paths["packages"] / REL / RP.OUT_DIR).exists()


def test_sheets_refuse_a_sentence_pool_changed_after_the_freeze():
    import pandas as pd
    paths, _m, _ = _package(sheets=False)
    pool = pd.read_parquet(paths["gs"] / "sentence_pool.parquet")
    pool["site"] = "rekaanjobs"
    pool["country_iso"] = "XX"
    pool.to_parquet(paths["gs"] / "sentence_pool.parquet")
    _raises(lambda: RP.sheets(REL, paths["packages"], employers=paths["employers"],
                              gs_dir=paths["gs"]), RP.PackageError, ["sentence_pool.parquet"])
    assert not (paths["packages"] / REL / RP.OUT_DIR).exists()


def test_a_missing_employer_list_stops_the_sheets():
    paths, _m, _ = _package(sheets=False)
    empty = Path(tempfile.mkdtemp(prefix="rp_raw_"))
    _raises(lambda: RP.sheets(REL, paths["packages"], raw_root=empty, gs_dir=paths["gs"]),
            LC.EmployerListUnavailable)
    out = paths["packages"] / REL / RP.OUT_DIR
    assert not out.exists() or not any(out.iterdir())


def test_a_readable_raw_folder_that_holds_other_postings_stops_the_sheets():
    import pandas as pd
    paths, _m, _ = _package(cfg=RP.ReviewPackageConfig(**SMALL, allow_verbatim_sentences=True),
                            sheets=False)
    raw = Path(tempfile.mkdtemp(prefix="rp_raw_"))
    (raw / "batch-000").mkdir()
    pd.DataFrame({"source_record_id": ["u-" + "13579bdf" * 2],
                  "acquisition_timestamp": ["2026-01-01"],
                  "company": ["Rekaan Lain"]}).to_parquet(raw / "batch-000" / "records.parquet")
    _raises(lambda: RP.sheets(REL, paths["packages"], raw_root=raw, gs_dir=paths["gs"]),
            LC.EmployerListUnavailable, ["cover 0 of"])
    out = paths["packages"] / REL / RP.OUT_DIR
    assert not out.exists() or not any(out.iterdir())


def test_c3_is_its_own_workbook_and_every_sheet_is_stamped():
    paths, m, log = _package()
    mh = RP.manifest_hash(paths["packages"] / REL)
    for step, names in ((2, RP.STEP2_SHEETS), (3, RP.STEP3_SHEETS)):
        for wb in _books(paths, step=step).values():
            assert wb.sheetnames == list(names)
            assert wb["Pilihan"].sheet_state == "hidden"
            for ws in wb.worksheets:
                assert ws["A1"].value == RP.GLADI_BANNER
                assert REL in ws["A2"].value and mh in ws["A2"].value
                assert "2026-12-03" in ws["A2"].value
    c3 = set(_strings(_books(paths, step=2)["R1"]))
    paket = set(_strings(_books(paths, step=3)["R1"]))
    assert RF.C3["title"] in c3 and RF.C3["title"] not in paket
    for must in (RF.C1["title"], RF.C2["title"], RF.C4["title"],
                 *[t for _c, t in RF.C1["k_items"]], *[t for _c, t in RF.C4["risks"]]):
        assert must in paket, must
    assert len(log["written"]) == 6 and all(w["n_cells_checked"] > 10 for w in log["written"])


def test_the_three_reviewers_get_the_same_items_in_the_same_order():
    paths, _m, _ = _package()

    def codes(wb, sheet):
        return [v for _s, c, v in _cells(wb, sheet) if c.startswith("A") and isinstance(v, str)
                and v[:2] in ("G-", "K-")]
    for step, sheet in ((2, "C-3"), (3, "C-1 ringkas"), (3, "C-2")):
        seq = [codes(wb, sheet) for wb in _books(paths, step=step).values()]
        assert seq[0] and seq[0] == seq[1] == seq[2], sheet
    c4 = [[v for _s, c, v in _cells(wb, "C-4") if c.startswith("B") and isinstance(v, str)
           and v[:2] == "K-"] for wb in _books(paths).values()]
    assert c4[0] and c4[0] == c4[1] == c4[2]


def test_c3_is_blind_to_the_system_status_unless_switched():
    paths, _m, _ = _package()
    vals = _strings(_books(paths, step=2)["R1"], "C-3")
    assert "Status sistem" not in vals and not {"sahih", "perlu_dipecah"} & set(vals)
    paths, _m, _ = _package(RP.ReviewPackageConfig(**SMALL, show_system_status_c3=True))
    vals = _strings(_books(paths, step=2)["R1"], "C-3")
    assert "Status sistem" in vals and "sahih" in vals


def _synthetic(n_chart=30, n_other=30, status_of=None, reverse=False):
    """A chart of n_chart one-task families and n_other families off the chart."""
    fids = [f"cluster_s{i:03d}" for i in range(n_chart + n_other)]
    duties = [{"family_id": f, "tasks": [{"competency_id": f"comp-{f}@C3", "okupasi": "O",
                                           "level_code": "C3"}]} for f in fids[:n_chart]]
    if reverse:
        duties = duties[::-1]
    chart = {"okupasi": [{"okupasi": "O", "duty_areas": duties}], "general_duties": []}
    comps = [{"competency_id": f"comp-{f}@C3", "n_postings": i,
              "contract": {"status": "eksploratif_menunggu_korpus"}}
             for i, f in enumerate(fids[:n_chart])]
    groups = [{"group_id": f, "n_postings": 10,
               "status": (status_of or {}).get(f, "sahih" if f in fids[:n_chart] else "perlu_dipecah")}
              for f in fids]
    return chart, comps, groups, set(fids[:n_chart])


def test_c3_codes_say_nothing_about_the_chart_or_the_group_status():
    cfg = RP.ReviewPackageConfig(c3_other_families_n=30, c1_sample_n=5)
    chart, comps, groups, on_chart = _synthetic()
    sel = RP.select(chart, comps, groups, cfg)
    codes = sorted(sel["fam_code"].items(), key=lambda kv: kv[1])
    first = {f for f, _c in codes[:len(on_chart)]}
    # the chart's families are not numbered first (v1 numbered them G-001 to G-030)
    assert first != on_chart and 5 < len(first & on_chart) < 25
    assert [f for f, _c in codes] == sel["c3"] == RP.c3_order(sel["c3"], cfg.seed)
    # the codes depend on the set of families and the seed only: not on the group status,
    # not on the order of the chart
    flipped = {g["group_id"]: "penampung_proses_penunjang" for g in groups}
    for other in (_synthetic(status_of=flipped), _synthetic(reverse=True)):
        assert RP.select(other[0], other[1], other[2], cfg)["fam_code"] == sel["fam_code"]
    # the duty areas of the step-3 package have codes of their own
    assert set(sel["duty_code"].values()) == {f"A-{i:03d}" for i in range(1, 31)}


def test_no_c3_code_reaches_the_step_3_package_and_no_task_is_listed_twice():
    paths, _m, _ = _package()
    for wb in _books(paths, step=3).values():
        assert not any(v.startswith("G-") or " G-0" in v for v in _strings(wb))
        ws = wb["Bagan DACUM"]
        head = next(r for r in range(1, ws.max_row + 1) if ws.cell(r, 6).value == "Kode tugas")
        k = [ws.cell(r, 6).value for r in range(head + 1, ws.max_row + 1)
             if isinstance(ws.cell(r, 6).value, str) and ws.cell(r, 6).value.startswith("K-")]
        assert k and len(k) == len(set(k)), k
        areas = {ws.cell(r, 3).value for r in range(head + 1, ws.max_row + 1)} - {None, ""}
        assert areas and all(a.startswith("A-") for a in areas)
    for wb in _books(paths, step=2).values():
        assert "Bagan DACUM" not in wb.sheetnames and "C-1 bukti" not in wb.sheetnames
    # the working task marked too general is a task, and its mark stays in the local key
    key = json.loads((paths["packages"] / REL / RP.KEY).read_text(encoding="utf-8"))
    marked = key["working_marked_too_general"]
    assert [key["competencies"][c]["competency_id"] for c in marked] == ["comp-cluster_h0006@C3"]
    tab = _strings(_books(paths)["R1"], "Bagan DACUM")
    assert "terlalu_umum" not in " ".join(tab)


def test_c3_names_a_family_by_the_groupings_own_label():
    paths, _m, _ = _package()
    rows = [v for v in _strings(_books(paths, step=2)["R1"], "C-3") if " — anggota utama:" in v]
    assert rows and all(v.startswith("label of ") for v in rows)
    # a part of the label that quotes a phrase of one employer group is shown as "…"
    assert any(v.startswith("label of 0006: …, maintain net applications —") for v in rows)
    assert not any("maintain legacy" in v for v in rows)
    allowed, _m, _ = _package(RP.ReviewPackageConfig(**SMALL, allow_unique_phrases=True))
    rows = _strings(_books(allowed, step=2)["R1"], "C-3")
    assert any(v.startswith("label of 0006: maintain legacy .NET applications, ") for v in rows)
    paths, _m, _ = _package(RP.ReviewPackageConfig(**SMALL, c3_name="main_work"))
    rows = [v for v in _strings(_books(paths, step=2)["R1"], "C-3") if " — anggota utama:" in v]
    assert rows and not any(v.startswith("label of ") for v in rows)


def test_c1_cards_withhold_sentences_by_default():
    paths, _m, log = _package()
    vals = _strings(_books(paths)["R1"])
    assert not any("We at" in v or "You will build" in v for v in vals)
    assert any(v.startswith("(kalimat tidak disertakan; frasa:") for v in vals)
    assert any("menunggu korpus valid" in v and "☒ Eksploratif" in v for v in vals)
    assert any("belum tersedia" in v for v in vals)
    assert log["verbatim_sentences"] is False and log["unique_phrases"] is False


def test_a_phrase_of_one_employer_group_is_withheld_unless_the_researcher_allows_it():
    paths, _m, log = _package()
    for step in (2, 3):
        text = " ".join(_strings(_books(paths, step=step)["R1"]))
        assert "maintain legacy .NET applications" not in text     # one posting
        assert "PT Rekaan Maju Sentosa" not in text and "Rekaan Maju" not in text
    tab = " ".join(_strings(_books(paths)["R1"], "Bagan DACUM"))
    assert "maintain net applications" in tab                       # eight employer groups
    counts = next(w for w in log["written"] if w["file"].endswith("paket_R1.xlsx"))["phrases"]
    assert counts["Bagan DACUM"]["withheld"] >= 1
    assert counts["Bagan DACUM"]["withheld_one_posting"] >= 1
    allowed, man, _ = _package(RP.ReviewPackageConfig(**SMALL, allow_unique_phrases=True))
    assert man["permissions"]["unique_phrases"] is True
    tab = " ".join(_strings(_books(allowed)["R1"], "Bagan DACUM"))
    assert "maintain legacy .NET applications" in tab


def test_with_the_permission_the_cards_show_three_to_five_masked_sentences_from_different_postings():
    paths, _m, log = _package(RP.ReviewPackageConfig(**SMALL, allow_verbatim_sentences=True))
    ws = _books(paths)["R1"]["C-1 bukti"]
    rows = [(ws.cell(r, 1).value, ws.cell(r, 2).value) for r in range(1, ws.max_row + 1)]
    cards = [i for i, (a, _b) in enumerate(rows) if isinstance(a, str) and a.startswith("K-")]
    assert len(cards) == 3
    for start, end in zip(cards, cards[1:] + [len(rows)]):
        sents = [(a, b) for a, b in rows[start:end] if isinstance(a, str) and a[:1].isdigit()
                 and a[1:3] == ". "]
        assert 3 <= len(sents) <= 5, sents
        for a, b in sents:
            assert a.count("·") == 2 and "2026-" in a              # platform · country · month
            assert "Rekaan Maju" not in b
            assert "https://" not in b and "@" not in b
    assert log["masked"]["R1"]["employer"] > 0 and log["masked"]["R1"]["url"] > 0


def test_no_id_internal_code_or_employer_name_leaves_in_any_workbook():
    for cfg in (None, RP.ReviewPackageConfig(**SMALL, allow_verbatim_sentences=True)):
        paths, _m, _ = _package(cfg)
        for step in (2, 3):
            for wb in _books(paths, step=step).values():
                for sheet, cell, v in _cells(wb):
                    if not isinstance(v, str):
                        continue
                    assert LC.find_leaks(v, [FX.EMPLOYER, FX.EMPLOYER_LOOSE]) == [], (sheet, cell)
                    assert "cluster_" not in v and "u-" + "0" not in v, (sheet, cell)


def test_nothing_is_saved_when_the_check_finds_something():
    # with sentences allowed, the invented sentences hold a link, an e-mail and the employer
    paths, _m, _ = _package(RP.ReviewPackageConfig(**SMALL, allow_verbatim_sentences=True),
                            sheets=False)
    original = LC.Scrubber.scrub
    LC.Scrubber.scrub = lambda self, text, posting_id=None: text          # a broken masker
    try:
        _raises(lambda: RP.sheets(REL, paths["packages"], employers=paths["employers"],
                                  gs_dir=paths["gs"]), LC.LeakError, ["Nothing was written"])
    finally:
        LC.Scrubber.scrub = original
    assert not list((paths["packages"] / REL / RP.OUT_DIR).glob("*.xlsx"))


def test_r2_fills_m2_and_m5_only_on_c2():
    paths, _m, _ = _package()
    for r, wb in _books(paths).items():
        ws = wb["C-2"]
        first = next(i for i in range(1, ws.max_row + 1) if ws.cell(i, 1).value == "Kode") + 1
        grey = [ws.cell(first, j).value for j in range(5, 10)]
        assert grey == (["—", None, "—", "—", None] if r == "R2" else [None] * 5), (r, grey)


def test_the_selection_is_seeded_and_the_same_for_the_same_run():
    a, _m, _ = _package(sheets=False)
    ka = json.loads((a["packages"] / REL / RP.KEY).read_text(encoding="utf-8"))
    b, _m, _ = _package(sheets=False)
    kb = json.loads((b["packages"] / REL / RP.KEY).read_text(encoding="utf-8"))
    for k in ("c1", "c3", "c4", "families", "duty_areas"):
        assert ka[k] == kb[k]
    assert len(ka["c1"]) == 3 and len(ka["c3"]) == 4       # three chart families + one other
    # a general duty gets a code (it is on the chart's own list) but is never sampled for C-1
    general = [c for c, v in ka["competencies"].items()
               if v["competency_id"] == "comp-cluster_h0004@C3"]
    assert general and general[0] not in ka["c1"]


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
