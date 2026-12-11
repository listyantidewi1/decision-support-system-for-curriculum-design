"""genuineness-check-v1: the registered draw, the blind sheet, the refusals and the scoring.

Synthetic data only (ids are made at run time). The registration is
docs/experiments/PREREG_posting_genuineness_check.md; a test keeps its values and the
code's identical.

Run: .venv-ml\\Scripts\\python.exe tests\\test_genuineness_check.py
"""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from governance import genuineness_check as GC                                # noqa: E402
from governance import warning_signs as WS                                    # noqa: E402

PREREG = ROOT / "docs" / "experiments" / "PREREG_posting_genuineness_check.md"


def _pid(i: int) -> str:
    return "u-" + format(0x5000 + i, "016x")


def _profile(n_per_stratum=100, scarce_sign="payment_request", n_scarce=1) -> pd.DataFrame:
    """Every third posting carries one sign in turn; the scarce sign is kept on only
    `n_scarce` postings per stratum."""
    rows, i = [], 0
    for stratum in ("indonesia", "asean", "oecd"):
        n_kept = 0
        for k in range(n_per_stratum):
            i += 1
            row = {"posting_id": _pid(i), "first_batch": "batch-a", "stratum": stratum,
                   "eligible": True, "ws_checked": True, "text_withheld": False}
            for s in WS.SIGNS:
                row[f"ws_{s}"] = False
            sign = WS.SIGNS[(k // 3) % 4] if k % 3 == 0 else None
            if sign == scarce_sign:
                n_kept += 1
                sign = sign if n_kept <= n_scarce else None
            if sign:
                row[f"ws_{sign}"] = True
            rows.append(row)
    # excluded: not eligible, withheld, not checked
    for j, extra in enumerate(({"eligible": False}, {"text_withheld": True, "ws_checked": False},
                               {"ws_checked": False})):
        i += 1
        rows.append(dict(rows[0], posting_id=_pid(i), **extra))
    df = pd.DataFrame(rows)
    df["ws_n"] = df[[f"ws_{s}" for s in WS.SIGNS]].sum(axis=1).astype(int)
    return df


def _raw(tmp: Path, df: pd.DataFrame) -> Path:
    raw = tmp / "corpus_raw"
    (raw / "batch-a").mkdir(parents=True)
    pd.DataFrame({"source_record_id": df["posting_id"], "title": "Software Developer",
                  "company": "An Employer", "site": "indeed", "country_iso": "ID",
                  "location": "Jakarta", "date_posted": "2026-10-01",
                  "job_url": "https://example.invalid/x",
                  "description": "<p>Build web applications.</p><ul><li>Write tests</li></ul>",
                  "emails": ""}).to_parquet(raw / "batch-a" / "records.parquet", index=False)
    return raw


MANIFEST = {"version": "corpus-profile-v2", "created_utc": "2026-12-10T00:00:00Z",
            "inputs": {"ladder_utc": "2026-12-10T00:00:00Z"}}


def test_registration_and_code_agree():
    text = PREREG.read_text(encoding="utf-8")
    assert f"`{GC.VERSION}`" in text and str(GC.SEED) in text
    assert "80 postings: Indonesia 40, ASEAN without Indonesia 20, OECD 20" in text
    assert GC.RANDOM_PART == {"indonesia": 40, "asean": 20, "oecd": 20}
    assert f"{GC.FLAGGED_PART} further postings" in text and f"{GC.PER_SIGN} per sign" in text
    assert "`" + "`, `".join(WS.SIGNS) + "`" in text.replace("`, `", "`, `")
    for a in GC.ANSWERS:
        assert f"**{a}**" in text, a
    assert "no pass mark" in text.lower()
    assert "fewer than 5 judged postings" in text and GC.MIN_FOR_INTERVAL == 5


def test_population_leaves_out_ineligible_withheld_and_unchecked():
    df = _profile()
    pop = GC._population(df)
    assert len(pop) == 300
    assert pop["eligible"].all() and pop["ws_checked"].all() and not pop["text_withheld"].any()


def test_the_draw_is_registered_deterministic_and_fills_a_scarce_sign():
    df = _profile()
    a, b = GC.select(df), GC.select(df)
    assert [i["posting_id"] for i in a] == [i["posting_id"] for i in b]
    assert len(a) == 100 and len({i["posting_id"] for i in a}) == 100
    rnd = [i for i in a if i["part"] == "acak"]
    assert {s: sum(1 for i in rnd if i["stratum"] == s) for s in GC.RANDOM_PART} == GC.RANDOM_PART
    fl = [i for i in a if i["part"] == "bertanda"]
    assert len(fl) == 20 and all(i["signs"] for i in fl)
    per = {s: sum(1 for i in fl if s in i["signs"]) for s in WS.SIGNS}
    pool_left = GC._population(df)
    pool_left = pool_left[~pool_left["posting_id"].isin([i["posting_id"] for i in rnd])]
    # a scarce sign gives what it has left; the others fill the twenty
    assert per["payment_request"] == min(5, int(pool_left["ws_payment_request"].sum()))
    assert sum(per.values()) == 20
    assert sorted(i["no"] for i in a) == list(range(1, 101))


def test_sheet_is_blind_and_redraw_is_refused_once_answered():
    from openpyxl import load_workbook
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        df = _profile()
        raw = _raw(tmp, df)
        out = tmp / "checks"
        rec = GC.draw(df, MANIFEST, out_dir=out, raw_root=raw)
        assert rec["n_items"] == 100 and rec["text_missing_for"] == []
        wb = load_workbook(out / GC.SHEET)
        head = [c.value for c in wb["Lembar"][1]]
        assert tuple(head) == GC.COLUMNS
        flat = " ".join(str(c.value) for row in wb["Lembar"].iter_rows() for c in row if c.value)
        for hidden in ("acak", "bertanda", "no_employer", "chat_application", "indonesia", "oecd"):
            assert hidden not in flat, hidden
        assert "• Write tests" in flat                     # list items kept readable
        try:
            GC.draw(df, MANIFEST, out_dir=out, raw_root=raw)
            raise AssertionError("a second draw was accepted")
        except GC.Refusal:
            pass
        GC.draw(df, MANIFEST, out_dir=out, raw_root=raw, redraw=True)      # no answer yet
        ws = wb["Lembar"]
        ws["J2"] = "asli"
        wb.save(out / GC.SHEET)
        try:
            GC.draw(df, MANIFEST, out_dir=out, raw_root=raw, redraw=True)
            raise AssertionError("a redraw over answers was accepted")
        except GC.Refusal as e:
            assert "answers" in str(e)


def test_an_older_profile_is_refused():
    try:
        GC.draw(_profile(), dict(MANIFEST, version="corpus-profile-v1"),
                out_dir=Path(tempfile.mkdtemp()) / "x")
        raise AssertionError("a profile without warning signs was accepted")
    except GC.Refusal:
        pass


def test_scoring_shares_precision_and_refusals():
    from openpyxl import load_workbook
    from gold_standard.metrics import wilson_ci
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        df = _profile()
        raw = _raw(tmp, df)
        out = tmp / "checks"
        rec = GC.draw(df, MANIFEST, out_dir=out, raw_root=raw)
        by_no = {i["no"]: i for i in rec["items"]}
        wb = load_workbook(out / GC.SHEET)
        ws = wb["Lembar"]
        for r in range(2, ws.max_row + 1):
            item = by_no[ws.cell(row=r, column=1).value]
            # every flagged posting doubtful; every Indonesian random one genuine; the rest
            # genuine except one OECD posting that cannot be judged
            if item["signs"]:
                ans = "meragukan"
            elif item["stratum"] == "oecd" and item["no"] == min(
                    i["no"] for i in rec["items"] if i["stratum"] == "oecd" and not i["signs"]
                    and i["part"] == "acak"):
                ans = "tidak dapat dinilai"
            else:
                ans = "asli"
            ws.cell(row=r, column=10, value=ans)
            ws.cell(row=r, column=11, value="ya" if r % 2 else "tidak diperiksa")
        wb.save(out / GC.SHEET)
        res = GC.score(out)
        assert res["complete"] and res["n_answered"] == 100 and res["n_cannot_judge"] == 1
        idn = [i for i in rec["items"] if i["part"] == "acak" and i["stratum"] == "indonesia"]
        k_ok = sum(1 for i in idn if not i["signs"])
        assert res["random_part_by_stratum"]["indonesia"]["asli"]["k"] == k_ok
        assert res["random_part_by_stratum"]["indonesia"]["asli"]["n"] == 40
        lo, hi = wilson_ci(k_ok, 40)
        assert res["random_part_by_stratum"]["indonesia"]["asli"]["ci95"] == [round(lo, 4),
                                                                             round(hi, 4)]
        for s in WS.SIGNS:
            p = res["sign_precision"][s]
            if p["n"] >= 5:
                assert p["share"] == 1.0
            else:
                assert p["share"] is None and "counts only" in p["note"]
        assert res["doubtful_among_unflagged_random"]["k"] == 0
        assert res["overall"]["asli"]["weighted"] is not None
        ws.cell(row=2, column=10, value="palsu")
        wb.save(out / GC.SHEET)
        try:
            GC.score(out)
            raise AssertionError("an answer outside the rubric was accepted")
        except GC.Refusal:
            pass


def test_the_sheet_folder_is_gitignored():
    import subprocess
    r = subprocess.run(["git", "check-ignore", "-q", "DATA/corpus_checks/genuineness_v1/x.xlsx"],
                       cwd=ROOT)
    assert r.returncode == 0
    assert re.search(r"genuineness_v1", GC.OUT_DIR.as_posix())


def _run_standalone() -> None:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:                                    # noqa: BLE001
            failed.append(name)
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    _run_standalone()
