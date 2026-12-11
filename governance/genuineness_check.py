"""Manual check that collected postings are genuine vacancies (genuineness-check-v1).

Registered in docs/experiments/PREREG_posting_genuineness_check.md (written 2026-12-10,
before any posting was drawn; approved by the researcher the same day). The researcher agreed on
2026-12-09 to "manual checks and flags warning signs"; the flags are
governance/warning_signs.py, this is the check.

    python -m governance.genuineness_check draw            # sample + checking sheet
    python -m governance.genuineness_check draw --redraw   # refused once any answer exists
    python -m governance.genuineness_check score           # answers -> results.json

The sheet and the key are written to DATA/corpus_checks/genuineness_v1/ (gitignored: the
sheet holds posting text and company names). The sheet shows no flag, no sample part and
no stratum, in a shuffled order, so the reader judges each posting blind to why it was
drawn. Nothing here removes a posting or changes a rule: the numbers go to the researcher.
"""
from __future__ import annotations

import argparse
import html
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

VERSION = "genuineness-check-v1"
REGISTRATION = "docs/experiments/PREREG_posting_genuineness_check.md"
REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "DATA" / "corpus_checks" / "genuineness_v1"
SHEET = "LEMBAR_PERIKSA_keaslian_v1.xlsx"
SEED = 20261210
RANDOM_PART = {"indonesia": 40, "asean": 20, "oecd": 20}
FLAGGED_PART = 20
PER_SIGN = 5
MIN_FOR_INTERVAL = 5
NEEDS_PROFILE = "corpus-profile-v2"

ANSWERS = ("asli", "meragukan", "tidak asli", "tidak dapat dinilai")
DOUBTFUL = ("meragukan", "tidak asli")
EMPLOYER = ("ya", "tidak", "tidak diperiksa")
RUBRIC = (
    ("asli", "Lowongan untuk pekerjaan yang jelas, dari pemberi kerja yang disebut namanya atau "
             "dari perekrut untuk kliennya, dengan tugas atau persyaratan yang konkret, dan tidak "
             "ada yang mengarah ke penipuan."),
    ("meragukan", "Lowongan masuk akal, tetapi ada hal pokok yang tidak dapat dipastikan: tanpa "
                  "nama pemberi kerja dan teksnya umum; lamaran hanya lewat aplikasi pesan atau "
                  "nomor ponsel pribadi; templat tanpa posisi yang jelas."),
    ("tidak asli", "Bukan lowongan (kursus, pelatihan yang dibayar pelamar, artikel, promosi "
                   "perusahaan, perekrutan agen atau MLM, skema penghasilan), atau ada tanda jelas "
                   "penipuan (pelamar diminta membayar biaya atau jaminan, gaji jauh tidak sepadan "
                   "dengan yang diminta)."),
    ("tidak dapat dinilai", "Teks tidak ada, atau ditulis dalam bahasa yang tidak dapat Anda nilai."),
)
COLUMNS = ("No", "Jabatan", "Perusahaan", "Portal", "Negara", "Lokasi", "Tanggal tayang",
           "Tautan", "Deskripsi", "Penilaian", "Perusahaan ditemukan", "Catatan")
SHOWN = ("title", "company", "site", "country_iso", "location", "date_posted", "job_url",
         "description")
XLSX_CELL_MAX = 32000


class Refusal(RuntimeError):
    pass


# ------------------------------------------------------------------ draw
def _population(df):
    if "ws_n" not in df or "text_withheld" not in df:
        raise Refusal(f"the corpus profile has no warning signs; build {NEEDS_PROFILE} first "
                      "(python -m governance.corpus_profile build)")
    return df[df["eligible"] & df["ws_checked"] & ~df["text_withheld"]].sort_values("posting_id")


def select(df, seed: int = SEED) -> list[dict]:
    """The registered draw: the random part per stratum, then the flagged part."""
    from governance import warning_signs as WS
    pop = _population(df)
    picked: list[dict] = []
    taken: set[str] = set()
    for i, (stratum, n) in enumerate(RANDOM_PART.items()):
        part = pop[pop["stratum"] == stratum]
        draw = part.sample(n=min(n, len(part)), random_state=seed + i) if len(part) else part
        for r in draw.itertuples():
            picked.append({"posting_id": r.posting_id, "first_batch": r.first_batch,
                           "part": "acak", "stratum": stratum})
            taken.add(r.posting_id)
    flagged = pop[(pop["ws_n"] > 0) & ~pop["posting_id"].isin(taken)]
    got: list[str] = []
    for rnd in range(FLAGGED_PART):                   # round 0: 5 per sign; later: fill
        before = len(got)
        for j, sgn in enumerate(WS.SIGNS):
            if len(got) >= FLAGGED_PART:
                break
            cand = flagged[flagged[f"ws_{sgn}"] & ~flagged["posting_id"].isin(got)]
            want = PER_SIGN if rnd == 0 else 1
            want = min(want, FLAGGED_PART - len(got), len(cand))
            if want:
                got += cand.sample(n=want, random_state=seed + 100 + 10 * rnd + j)[
                    "posting_id"].tolist()
        if len(got) >= FLAGGED_PART or len(got) == before:
            break
    by_id = flagged.set_index("posting_id")
    for pid in got:
        picked.append({"posting_id": pid, "first_batch": by_id.loc[pid, "first_batch"],
                       "part": "bertanda", "stratum": by_id.loc[pid, "stratum"]})
    for item in picked:
        row = pop[pop["posting_id"] == item["posting_id"]].iloc[0]
        item["signs"] = [s for s in WS.SIGNS if bool(row[f"ws_{s}"])]
    random.Random(seed).shuffle(picked)
    for no, item in enumerate(picked, 1):
        item["no"] = no
    return picked


def _clean(text) -> str:
    s = "" if text is None else str(text)
    if s.lower() in ("nan", "none", "<na>"):
        return ""
    s = re.sub(r"(?i)<\s*(br|/p|/div|/h\d)\s*/?\s*>", "\n", s)
    s = re.sub(r"(?i)<\s*li[^>]*>", "\n• ", s)
    s = html.unescape(re.sub(r"<[^>]+>", "", s)).replace("\\n", "\n")
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def _texts(items: list[dict], raw_root: Path | None) -> dict[str, dict]:
    """The shown fields of each drawn posting, read through the hold-back guard."""
    import pandas as pd
    import pyarrow.parquet as pq
    from governance import corpus_profile as CP
    from governance import holdback
    root = Path(raw_root or CP.RAW_ROOT)
    out: dict[str, dict] = {}
    for batch in sorted({i["first_batch"] for i in items}):
        ids = {i["posting_id"] for i in items if i["first_batch"] == batch}
        f = root / batch / "records.parquet"
        have = set(pq.ParquetFile(f).schema_arrow.names)
        cols = ["source_record_id"] + [c for c in SHOWN if c in have]
        df = pd.read_parquet(f, columns=cols, filters=[("source_record_id", "in", sorted(ids))])
        df = df.drop_duplicates("source_record_id").rename(columns={"source_record_id": "posting_id"})
        if "date_posted" not in df:
            df["date_posted"] = None
        kept, _ = holdback.guard(df, where="governance.genuineness_check: the checking sheet")
        for r in kept.to_dict("records"):
            out[str(r["posting_id"])] = {k: ("" if r.get(k) is None or str(r.get(k)) in
                                             ("nan", "None", "<NA>") else str(r.get(k)))
                                         for k in SHOWN}
    return out


def _write_sheet(path: Path, items: list[dict], texts: dict[str, dict]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    info = wb.active
    info.title = "Petunjuk"
    lines = [
        ("Lembar pemeriksaan keaslian lowongan", True),
        (f"Versi {VERSION}; rancangan: {REGISTRATION}.", False),
        ("Bacalah setiap lowongan pada lembar «Lembar», lalu isi kolom «Penilaian» dengan salah "
         "satu dari empat jawaban di bawah. Urutan lowongan diacak; lembar ini tidak menunjukkan "
         "mengapa sebuah lowongan terpilih.", False),
        ("Kolom «Perusahaan ditemukan» boleh diisi: ya, tidak, atau tidak diperiksa (dicari di "
         "situs resminya atau profil profesionalnya). Cukup jawabannya; tautan tidak perlu dicatat.",
         False),
        ("Kolom «Catatan» boleh diisi pada setiap lowongan.", False),
        ("", False),
    ] + [(f"{a}: {t}", False) for a, t in RUBRIC]
    for r, (text, bold) in enumerate(lines, 1):
        c = info.cell(row=r, column=1, value=text)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        c.font = Font(bold=bold, size=12 if bold else 11)
    info.column_dimensions["A"].width = 120

    ws = wb.create_sheet("Lembar")
    ws.append(list(COLUMNS))
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="EAF0F7")
    for item in items:
        t = texts.get(item["posting_id"], {})
        desc = _clean(t.get("description", ""))
        if len(desc) > XLSX_CELL_MAX:
            desc = desc[:XLSX_CELL_MAX] + " … [dipotong; buka tautannya untuk teks lengkap]"
        ws.append([item["no"], t.get("title", ""), t.get("company", ""), t.get("site", ""),
                   t.get("country_iso", ""), t.get("location", ""), t.get("date_posted", "")[:10],
                   t.get("job_url", ""), desc, "", "", ""])
    widths = (5, 28, 22, 11, 8, 18, 12, 30, 90, 16, 16, 30)
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "B2"
    n = len(items) + 1
    dv1 = DataValidation(type="list", formula1='"' + ",".join(ANSWERS) + '"', allow_blank=True)
    dv2 = DataValidation(type="list", formula1='"' + ",".join(EMPLOYER) + '"', allow_blank=True)
    ws.add_data_validation(dv1)
    ws.add_data_validation(dv2)
    dv1.add(f"J2:J{n}")
    dv2.add(f"K2:K{n}")
    wb.save(path)


def read_answers(path: Path) -> dict[int, dict]:
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True)
    try:
        rows = list(wb["Lembar"].iter_rows(values_only=True))
    finally:
        wb.close()                    # a read-only workbook keeps the file open on Windows
    head = None
    out: dict[int, dict] = {}
    for row in rows:
        if head is None:
            head = list(row)
            continue
        rec = dict(zip(head, row))
        if rec.get("No") is None:
            continue
        out[int(rec["No"])] = {
            "answer": str(rec.get("Penilaian") or "").strip().lower(),
            "employer": str(rec.get("Perusahaan ditemukan") or "").strip().lower(),
            "note": str(rec.get("Catatan") or "").strip()}
    return out


def draw(df=None, manifest: dict | None = None, out_dir: Path | None = None,
         raw_root: Path | None = None, redraw: bool = False) -> dict:
    from governance import corpus_profile as CP
    from governance import warning_signs as WS
    out_dir = Path(out_dir or OUT_DIR)
    key, sheet = out_dir / "sample.json", out_dir / SHEET
    if key.exists():
        if not redraw:
            raise Refusal(f"a sample exists ({key}); use --redraw to replace it before any answer")
        if sheet.exists() and any(a["answer"] or a["employer"] or a["note"]
                                  for a in read_answers(sheet).values()):
            raise Refusal("the sheet already holds answers: a redraw is refused "
                          "(a changed design is a new version on a new sample)")
    df = CP.load_postings() if df is None else df
    manifest = CP.load_manifest() if manifest is None else manifest
    if df is None or manifest is None:
        raise Refusal("no corpus profile: run python -m governance.corpus_profile build")
    if manifest.get("version") != NEEDS_PROFILE:
        raise Refusal(f"the corpus profile is {manifest.get('version')}, not {NEEDS_PROFILE}")
    items = select(df)
    texts = _texts(items, raw_root)
    missing = [i["no"] for i in items if i["posting_id"] not in texts]
    pop = _population(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_sheet(sheet, items, texts)
    record = {
        "version": VERSION, "registration": REGISTRATION, "seed": SEED,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "profile": {**{k: manifest.get(k) for k in ("version", "created_utc")},
                    "warning_signs": (((manifest.get("counts") or {}).get("warning_signs") or {})
                                      .get("config") or {}).get("version")},
        "ladder_utc": manifest.get("inputs", {}).get("ladder_utc"),
        "population_by_stratum": {k: int(v) for k, v in pop["stratum"].value_counts().items()},
        "population_flagged_by_sign": {s: int(pop[f"ws_{s}"].sum()) for s in WS.SIGNS},
        "n_items": len(items), "text_missing_for": missing,
        "items": items,
    }
    key.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return record


# ------------------------------------------------------------------ score
def _share(k: int, n: int) -> dict:
    from gold_standard.metrics import wilson_ci
    if n == 0:
        return {"k": 0, "n": 0, "share": None, "ci95": None}
    lo, hi = wilson_ci(k, n)
    return {"k": int(k), "n": int(n), "share": round(k / n, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def score(out_dir: Path | None = None) -> dict:
    from governance import warning_signs as WS
    out_dir = Path(out_dir or OUT_DIR)
    key = json.loads((out_dir / "sample.json").read_text(encoding="utf-8"))
    answers = read_answers(out_dir / SHEET)
    bad = {no: a["answer"] for no, a in answers.items()
           if a["answer"] and a["answer"] not in ANSWERS}
    bad.update({no: a["employer"] for no, a in answers.items()
                if a["employer"] and a["employer"] not in EMPLOYER})
    if bad:
        raise Refusal(f"answers outside the rubric on rows {sorted(bad)}: {sorted(set(bad.values()))}")
    items = [dict(i, **answers.get(i["no"], {"answer": "", "employer": "", "note": ""}))
             for i in key["items"]]
    judged = [i for i in items if i["answer"] in ANSWERS[:3]]
    res: dict = {"version": VERSION, "registration": REGISTRATION,
                 "scored_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "n_items": len(items), "n_answered": sum(1 for i in items if i["answer"]),
                 "n_cannot_judge": sum(1 for i in items if i["answer"] == "tidak dapat dinilai"),
                 "complete": all(i["answer"] for i in items)}
    rnd = [i for i in judged if i["part"] == "acak"]
    per = {}
    for stratum in RANDOM_PART:
        part = [i for i in rnd if i["stratum"] == stratum]
        per[stratum] = {a: _share(sum(1 for i in part if i["answer"] == a), len(part))
                        for a in ANSWERS[:3]}
    res["random_part_by_stratum"] = per
    weights = key["population_by_stratum"]
    tot = sum(weights.get(s, 0) for s in RANDOM_PART if per[s]["asli"]["n"])
    res["overall"] = {}
    for a in ANSWERS[:3]:
        w = (sum(weights.get(s, 0) * per[s][a]["share"] for s in RANDOM_PART if per[s][a]["n"])
             / tot) if tot else None
        res["overall"][a] = {"weighted": None if w is None else round(w, 4),
                             "unweighted": _share(sum(1 for i in rnd if i["answer"] == a),
                                                  len(rnd))}
    res["sign_precision"] = {}
    for s in WS.SIGNS:
        flagged = [i for i in judged if s in i["signs"]]
        k = sum(1 for i in flagged if i["answer"] in DOUBTFUL)
        res["sign_precision"][s] = (_share(k, len(flagged)) if len(flagged) >= MIN_FOR_INTERVAL
                                    else {"k": k, "n": len(flagged), "share": None, "ci95": None,
                                          "note": f"fewer than {MIN_FOR_INTERVAL}: counts only"})
    unflagged = [i for i in rnd if not i["signs"]]
    res["doubtful_among_unflagged_random"] = _share(
        sum(1 for i in unflagged if i["answer"] in DOUBTFUL), len(unflagged))
    checked = [i for i in items if i["employer"] in ("ya", "tidak")]
    res["employer_found"] = _share(sum(1 for i in checked if i["employer"] == "ya"), len(checked))
    (out_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    return res


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["draw", "score"])
    ap.add_argument("--redraw", action="store_true")
    a = ap.parse_args()
    try:
        if a.command == "draw":
            r = draw(redraw=a.redraw)
            print(json.dumps({k: r[k] for k in ("version", "n_items", "population_by_stratum",
                                                "population_flagged_by_sign", "text_missing_for")},
                             indent=2))
            print(f"sheet: {OUT_DIR / SHEET}")
        else:
            print(json.dumps(score(), indent=2, ensure_ascii=False))
    except Refusal as e:
        print(f"refused: {e}")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
