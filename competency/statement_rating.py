"""The forms for the expert rating of written competency statements (a DRAFT study).

    python -m competency.statement_rating check
    python -m competency.statement_rating rules --name jan2027 --seed <seed>
    python -m competency.statement_rating build --name gladi --seed 1 --draft
    python -m competency.statement_rating read --name gladi

The design is `docs/experiments/drafts/DRAFT_PREREG_statement_rating.md`
(`statement-rating-v1`, NOT registered). It compares three statements of one
competency, all made from the same evidence:

    R  the rule statement         (`structure.deterministic_statement`)
    W  the writer's FIRST answer  (read back from the call log, no new call)
    F  the statement the run kept (after the checker and the confirmation; the rule
                                   statement when the writer was refused twice)

`check` is free: it finds W for every statement, applies the development exclusions and
counts what is left. `rules` writes the drawn rule statements that a person must put into
Indonesian. `build` draws the sample and writes two workbooks per rater and a key. `read`
reads the filled workbooks back. Values the researcher has not decided are parameters of
`RatingConfig`; its defaults are the draft's recommendations, not decisions.

Rules the code keeps:
  * Without a registration that names the seed and the sample size the package is a
    rehearsal: every sheet says so, and `--draft` must be given.
  * The key (which statement is which condition) is written to another folder, never
    beside the forms, and no form carries a condition, a mark or a run name.
  * A text that two conditions share is shown ONCE and its rating counts for both. Shown
    twice, a rater who answers two identical lines differently would create a difference
    between conditions that does not exist.
  * The chain writes the rule statement in the postings' language, mostly English, and the
    other two in Indonesian. A real package is refused until a person has given the rule
    statements an Indonesian text: the language alone would tell the condition.
  * Part 1 (is it work, is it one work) and part 2 (the statements) are separate files:
    the second is handed out when the first is back.
  * Posting ids, employer names, links, e-mails and telephone numbers are masked
    (`governance.leak_check`), and nothing is saved when one is left. An employer called by
    a short form of its recorded name cannot be recognised, so the forms stay confidential.
  * The forms quote postings: they stay under DATA/competency/, which git ignores.

It sets no study fact, changes no run and computes no hypothesis test.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

from competency import formulate as F

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "DATA" / "competency" / "runs"
FORMS_DIR = REPO_ROOT / "DATA" / "competency" / "rating_forms"
KEYS_DIR = REPO_ROOT / "DATA" / "competency" / "rating_keys"
REGISTRATION = REPO_ROOT / "docs" / "experiments" / "PREREG_statement_rating.md"
RATING_VERSION = "statement-rating-v1"

REFUSED = "\n\nJAWABAN SEBELUMNYA DITOLAK karena:"      # how a second prompt begins its feedback
LEVELS = ("C3", "C4", "C5", "C6")
LEVEL_NAMES = {"C1": "mengingat", "C2": "memahami", "C3": "menerapkan", "C4": "menganalisis",
               "C5": "mengevaluasi", "C6": "mencipta"}

# The samples the prompts and the checker were developed on (EXP-042 to EXP-045).
DEVELOPMENT = (("e0_pool_all_v10", "formulated_v6_check40.json"),
               ("e0_pool_all_v10", "formulated_v6_check40b.json"),
               ("e0_pool_all_v10", "formulated_v6_check40c.json"),
               ("e0_pool_all_v11", "formulated_v6_check40d.json"),
               ("e0_pool_all_v13", "formulated_v6_check40e.json"))


@dataclass(frozen=True)
class RatingConfig:
    run: str = "e0_pool_all_v19"
    n: int = 120
    n_content: int | None = 80       # option B: this many whose first answer was refused
                                     # for its content; None = option A (no such stratum)
    content_kinds: tuple = ("menambah standar", "menambah mutu", "menyebut alat",
                            "menyebut angka", "objek diganti (b)",
                            "kata kerja di luar tingkat", "kata kerja lain dari lowongan")
    overlap: float = 0.5             # share of a competency's phrases also in a development one
    same_object: bool = True         # ... whose rule statement names the same object
    min_sentences: int = 3
    max_sentences: int = 12
    n_training: int = 10
    raters: tuple = ("P1", "P2", "P3")
    merge_identical: bool = True


class RatingError(RuntimeError):
    """The package cannot be built or read as asked."""


# ---------------------------------------------------------------- the stored answers
def _statements(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    data = data.get("statements", data) if isinstance(data, dict) else data
    return data if isinstance(data, dict) else {e["competency_id"]: e for e in data}


def _answer(raw: str | None) -> dict:
    try:
        a = json.loads(raw or "")
    except ValueError:
        return {}
    return a if isinstance(a, dict) else {}


def read_calls(run_dir: Path) -> list[dict]:
    """Every writer call of a run, in order, with what identifies its competency."""
    out = []
    for path in sorted(run_dir.glob("*llm_log.jsonl")):
        with path.open(encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                rec = json.loads(line)
                head, again, feedback = rec["messages"][1]["content"].partition(REFUSED)
                ask = json.loads(head)
                k = ask["kompetensi"]
                out.append({"file": path.name, "line": i, "first": not again,
                            "feedback": feedback,
                            "key": (k["pernyataan_aturan_en"], k["n_lowongan"],
                                    ask["tingkat_kognitif"].split()[0]),
                            "units": [u.get("kode") for u in ask["kandidat_skkni"]],
                            "ask": ask, "answer": _answer(rec.get("raw")),
                            "model": rec.get("model"), "system_sha256": hashlib.sha256(
                                rec["messages"][0]["content"].encode("utf-8")).hexdigest()})
    return out


def first_answers(run: str, runs_dir: Path = RUNS_DIR) -> dict[str, dict]:
    """For every statement of `run`: the call that gave the writer's first answer.

    A carried statement is followed to the run that wrote it. A call belongs to a statement
    when the rule statement, the number of postings, the level and the candidate units of
    its prompt are the statement's, and when what happened next is what the statement
    stores: the same line when the first answer passed, the same stated problems in the
    following prompt when it was refused. A competency asked in two rounds keeps the LAST
    matching round, because that round's result is the one stored.
    """
    files: dict[str, tuple[dict, list]] = {}

    def load(r):
        if r not in files:
            files[r] = (_statements(runs_dir / r / "formulated.json"), read_calls(runs_dir / r))
        return files[r]

    out = {}
    for cid, entry in load(run)[0].items():
        r, e = run, entry
        while e.get("carried_from"):
            link = e["carried_from"]
            r, e = link["run"], load(link["run"])[0][link["competency_id"]]
        calls = load(r)[1]
        key = (e["pernyataan_aturan"], e["n_postings"], e["code"])
        units = [u["kode"] for u in e.get("kandidat_skkni") or []]
        problems = (e.get("attempts") or [{}])[0].get("problems") or []
        found = []
        for i, c in enumerate(calls):
            if not c["first"] or c["key"] != key or (units and c["units"] != units):
                continue
            if problems:
                nxt = calls[i + 1] if i + 1 < len(calls) else None
                ok = (nxt is not None and nxt["file"] == c["file"] and not nxt["first"]
                      and nxt["key"] == key
                      and all(f"\n- {p}" in nxt["feedback"] for p in problems))
            else:
                ok = (F.same_key(str(c["answer"].get("pernyataan") or ""))
                      == F.same_key(e.get("pernyataan_pasar") or e.get("pernyataan") or ""))
            if ok:
                found.append(c)
        out[cid] = {"run": r, "problems": problems, "n_found": len(found),
                    "n_different": len({F.same_key(str(c["answer"].get("pernyataan") or ""))
                                        for c in found}),
                    "call": found[-1] if found else None}
    return out


def written_line(call: Mapping) -> dict:
    """The statement the writer's raw answer gives when nothing checks it: its SKKNI
    wording where it called a unit the same, its own line otherwise."""
    a = call["answer"]
    link = a.get("skkni") if isinstance(a.get("skkni"), dict) else {}
    if link.get("hubungan") == "sama":
        unit = next((u for u in call["ask"]["kandidat_skkni"] if u["kode"] == link.get("kode")),
                    None)
        if unit:
            return {"text": str(a.get("pernyataan_skkni") or "").strip() or unit["judul"],
                    "unit": {"kode": unit["kode"], "judul": unit["judul"]}}
    return {"text": str(a.get("pernyataan") or "").strip(), "unit": None}


def kept_line(entry: Mapping) -> dict:
    """The statement the run kept, with its unit when it stands in SKKNI wording."""
    if not entry.get("accepted"):
        return {"text": entry["pernyataan_aturan"], "unit": None}
    link, unit = entry.get("skkni") or {}, None
    if entry.get("sumber_rumusan") != "pasar" and link.get("kode"):
        title = next((u["judul"] for u in entry.get("kandidat_skkni") or []
                      if u["kode"] == link["kode"]), "")
        unit = {"kode": link["kode"], "judul": link.get("judul") or title}
    return {"text": entry["pernyataan"], "unit": unit}


# ------------------------------------------------------------------- the population
def _phrases(c: Mapping) -> set[str]:
    return {" ".join(m["text"].lower().split()) for m in c["evidence"]["members"]}


def _object(c: Mapping) -> frozenset:
    return frozenset(F.object_words(c["statement"].get("object") or ""))


def development_matches(comps: Mapping[str, dict], ids: Sequence[str], dev: Sequence[dict],
                        cfg: RatingConfig) -> set[str]:
    """The ids whose evidence was already read during development: matched on phrases and
    object, because ids change from run to run."""
    known = [(_object(d), _phrases(d)) for d in dev]
    out = set()
    for cid in ids:
        own, obj = _phrases(comps[cid]), _object(comps[cid])
        if own and any((not cfg.same_object or obj == o)
                       and len(own & p) >= cfg.overlap * len(own) for o, p in known):
            out.add(cid)
    return out


def load_development(runs_dir: Path = RUNS_DIR, samples=DEVELOPMENT) -> list[dict]:
    cache, out = {}, []
    for run, name in samples:
        if run not in cache:
            cache[run] = {c["competency_id"]: c for c in json.loads(
                (runs_dir / run / "competencies.json").read_text(encoding="utf-8"))}
        out += [cache[run][i] for i in _statements(runs_dir / run / name)]
    return out


def population(cfg: RatingConfig, runs_dir: Path = RUNS_DIR) -> dict:
    """Every statement of the run with its three lines, and why it is in or out."""
    from competency.qualifiers import load_run
    run_dir = runs_dir / cfg.run
    comps, rows = load_run(run_dir)
    comps = {c["competency_id"]: c for c in comps}
    entries = _statements(run_dir / "formulated.json")
    firsts = first_answers(cfg.run, runs_dir)
    dev = development_matches(comps, list(entries), load_development(runs_dir), cfg)
    median = statistics.median(e["n_postings"] for e in entries.values())
    items = {}
    for cid, e in entries.items():
        found, call = firsts[cid], firsts[cid]["call"]
        kinds = sorted({F.problem_kind(p) for p in found["problems"]})
        w = written_line(call) if call else {"text": "", "unit": None}
        n_sentences = len({r["sentence_text"] for r in rows[cid]})
        why = ("no first answer found" if not w["text"] else
               "used in development" if cid in dev else
               "level outside C3 to C6" if e["code"] not in LEVELS else
               "too few example sentences" if n_sentences < cfg.min_sentences else None)
        source = {"run": found["run"], "n_found": found["n_found"],
                  "n_different": found["n_different"]}
        if call:
            source.update({k: call[k] for k in ("file", "line", "model", "system_sha256")})
        marks = e.get("tanda") or {}
        items[cid] = {
            "competency_id": cid, "out": why, "level": e["code"],
            "high_demand": e["n_postings"] > median, "refused_kinds": kinds,
            "content_refused": bool(set(kinds) & set(cfg.content_kinds)),
            "accepted": bool(e.get("accepted")), "writer_rules": e.get("aturan_penulis"),
            "marks": {k: marks.get(k) for k in ("bukan_pekerjaan", "keluarga_campuran")},
            "rule_language": comps[cid]["statement"].get("language"), "first_answer": source,
            "lines": {"R": {"text": e["pernyataan_aturan"], "unit": None}, "W": w,
                      "F": kept_line(e)}}
    return {"items": items, "comps": comps, "rows": rows, "median_postings": median,
            "asks": {cid: f["call"]["ask"] for cid, f in firsts.items() if f["call"]}}


def summary(pop: Mapping) -> dict:
    """The counts the draft registration asks for. Free, and no competency is named."""
    items = list(pop["items"].values())
    left = [x for x in items if not x["out"]]

    def same(a, b):
        return sum(F.same_key(x["lines"][a]["text"]) == F.same_key(x["lines"][b]["text"])
                   for x in left)

    def found(x):
        n, d = x["first_answer"]["n_found"], x["first_answer"]["n_different"]
        return ("not found" if not n else "one call" if n == 1 else
                "more rounds, the same line" if d == 1 else
                "more rounds, different lines: the last one")

    return {"statements": len(items), "first_answer": dict(Counter(map(found, items))),
            "writer_models": dict(Counter(x["first_answer"].get("model") for x in items)),
            "system_prompts": len({x["first_answer"].get("system_sha256") for x in items}),
            "out": dict(Counter(x["out"] for x in items if x["out"])),
            "left": len(left),
            "left_first_answer_refused": sum(bool(x["refused_kinds"]) for x in left),
            "left_refused_for_content": sum(x["content_refused"] for x in left),
            "left_refusal_kinds": dict(Counter(k for x in left for k in x["refused_kinds"])),
            "left_refused_twice": sum(not x["accepted"] for x in left),
            "left_w_equals_f": same("W", "F"), "left_w_equals_r": same("W", "R"),
            "left_standard_wording": {c: sum(bool(x["lines"][c]["unit"]) for x in left)
                                      for c in "WF"},
            "left_rule_language": dict(Counter(x["rule_language"] for x in left)),
            "left_writer_rules": dict(Counter(x["writer_rules"] for x in left)),
            "left_marked": sum(any(x["marks"].values()) for x in left),
            "left_cells": {f"{lv} {'above' if hi else 'not above'} the median": sum(
                x["level"] == lv and x["high_demand"] == hi for x in left)
                for lv in LEVELS for hi in (True, False)}}


# ------------------------------------------------------------------------ the draw
def allocate(sizes: Mapping, n: int) -> dict:
    """`n` over the cells in proportion to their size (largest remainder), never more than
    a cell holds."""
    total = sum(sizes.values())
    if n > total:
        raise RatingError(f"{n} items asked, {total} available")
    if not n:
        return {k: 0 for k in sizes}
    exact = {k: n * v / total for k, v in sizes.items()}
    out = {k: int(v) for k, v in exact.items()}
    for k in sorted(sizes, key=lambda k: (out[k] - exact[k], str(k)))[:n - sum(out.values())]:
        out[k] += 1
    return out


def draw(pop: Mapping, cfg: RatingConfig, seed: int) -> dict:
    """The sampled ids with their weights, and the training items (from the development
    matches, which are never rated)."""
    left = [x for x in pop["items"].values() if not x["out"]]
    stratified = cfg.n_content is not None
    groups = defaultdict(list)
    for x in left:
        groups[x["content_refused"] if stratified else None].append(x)
    want = ({True: cfg.n_content, False: cfg.n - cfg.n_content} if stratified
            else {None: cfg.n})
    rng, sample = random.Random(f"{RATING_VERSION}:{seed}:draw"), {}
    for g in sorted(want, key=str):
        if want[g] < 0 or want[g] > len(groups[g]):
            what = {True: " refused for their content first", False: " not refused for it",
                    None: ""}[g]
            raise RatingError(f"{want[g]} items{what} asked, {len(groups[g])} available")
        cells = defaultdict(list)
        for x in groups[g]:
            cells[(x["level"], x["high_demand"])].append(x["competency_id"])
        take = allocate({k: len(v) for k, v in cells.items()}, want[g])
        for k in sorted(cells):
            for cid in rng.sample(sorted(cells[k]), take[k]):
                sample[cid] = {"stratum": [g, *k], "weight": len(cells[k]) / take[k]}
    spare = sorted(x["competency_id"] for x in pop["items"].values()
                   if x["out"] == "used in development")
    return {"sample": sample, "training": rng.sample(spare, min(cfg.n_training, len(spare)))}


# ------------------------------------------------------------------------ the card
def card(cid: str, pop: Mapping, cfg: RatingConfig, seed: int) -> dict:
    """What the writer was given, from its own prompt, with example sentences beside it.

    The sentences and the tools were NOT in the writer's prompt (it saw example phrases);
    they are the evidence those phrases and numbers come from.
    """
    ask, c = pop["asks"][cid], pop["comps"][cid]
    k = ask["kompetensi"]
    n = k["n_lowongan"]

    def share(m):
        return f"{m} dari {n} lowongan ({100 * m / n:.0f}%)"

    seen, sentences = set(), []
    rows = sorted(pop["rows"][cid], key=lambda r: r["evidence_id"])
    random.Random(f"{RATING_VERSION}:{seed}:{cid}").shuffle(rows)
    for r in rows:
        key = " ".join(r["sentence_text"].lower().split())
        if key not in seen and len(sentences) < cfg.max_sentences:
            seen.add(key)
            sentences.append((r["sentence_text"].strip(), r["posting_id"]))
    none = ["(tidak ada)"]
    level = ask["tingkat_kognitif"].split()[0]
    return {"Tingkat": f"{level} ({LEVEL_NAMES.get(level, 'tidak dinyatakan')})",
            "Kata kerja dalam lowongan": [f"{v['verb']}: {share(v['n'])}"
                                           for v in k["kata_kerja_lowongan"]] or none,
            "Objek kerja": [f"{o['teks']}: {share(o['n'])}" for o in k["objek_kerja"]] or none,
            "Contoh frasa": list(k["contoh_frasa"]) or none,
            "Standar, mutu, atau hasil yang disebut lowongan": [
                f"{q['teks']}: {share(q['n_lowongan'])}" for q in ask["kualifikasi"]] or none,
            "Alat dan teknologi": [t["text"] for t in (c["evidence"].get("technologies")
                                                       or [])[:8]] or none,
            "Contoh kalimat": sentences}


# ------------------------------------------------------------------------ the forms
BANNER = "GLADI: rancangan awal untuk uji coba, bukan untuk diisi penilai"
CONFIDENTIAL = ("Rahasia: memuat kutipan lowongan kerja. Mohon tidak disalin, difoto, atau "
                "diteruskan.")
PART1 = (("Q1", "Apakah ini pekerjaan yang dapat diajarkan dan dinilai?", ("ya", "tidak")),
         ("Q2", "Apakah bukti di kartu ini menggambarkan satu pekerjaan atau beberapa "
                "pekerjaan yang berbeda?", ("satu", "beberapa")))
KINDS = ("alat", "standar", "mutu", "hasil", "objek", "tingkat")
PART2 = (("tambahan", "Adakah isi rumusan yang tidak didukung kartu?", ("ya", "tidak")),
         ("jenis_tambahan", "Bila ya, apa jenisnya? (" + ", ".join(KINDS) + "; boleh lebih "
                            "dari satu, pisahkan dengan koma)", None),
         ("objek", "Apakah objek pekerjaannya sesuai dengan kartu?",
          ("sesuai", "sebagian", "tidak sesuai")),
         ("dapat_dinilai", "Dapatkah guru merancang tugas penilaian dari rumusan ini saja? "
                           "(1 = tidak dapat, 4 = sangat dapat)", ("1", "2", "3", "4")),
         ("bahasa", "Apakah bahasanya wajar dan baku? (1 = tidak, 4 = sangat)",
          ("1", "2", "3", "4")),
         ("unit_sama", "Hanya bila unit SKKNI ditampilkan: apakah unit itu kompetensi yang sama "
                       "pada tingkat yang sama?", ("ya", "tidak")))
INTRO = {
    1: ("Terima kasih atas kesediaan Bapak/Ibu membantu penelitian ini.",
        "Setiap kartu merangkum bukti dari sejumlah lowongan kerja tentang satu kompetensi. "
        "Mohon baca kartunya, lalu jawab dua pertanyaan di bawahnya.",
        "Jawablah hanya berdasarkan isi kartu, bukan berdasarkan pengetahuan tentang pasar "
        "kerja. Tidak ada jawaban benar atau salah.",
        "Mulailah dari lembar Latihan, lalu lanjutkan ke lembar Penilaian.",
        "Isilah sel berwarna kuning. Catatan boleh dikosongkan.",
        "Bagian 2 akan diberikan setelah bagian 1 ini Bapak/Ibu kembalikan."),
    2: ("Bagian ini memuat kartu yang sama, kali ini dengan rumusan kompetensinya.",
        "Setiap kartu diikuti satu sampai tiga rumusan. Mohon nilai setiap rumusan secara "
        "terpisah, dengan membandingkannya dengan isi kartu.",
        "Isi yang tidak didukung kartu adalah alat, standar, mutu, hasil, objek, atau tingkat "
        "pekerjaan yang tertulis di rumusan tetapi tidak ada di kartu.",
        "Urutan rumusan diacak dan tidak mengandung arti apa pun.",
        "Mulailah dari lembar Latihan, lalu lanjutkan ke lembar Penilaian.",
        "Isilah sel berwarna kuning. Pertanyaan tentang unit SKKNI hanya diisi bila unitnya "
        "ditampilkan.")}
_YELLOW, _HEAD = "FFF9DB", "D9E1F2"
_NOTE_COL = 3 + len(PART2)


def shown_statements(lines: Mapping[str, dict], rng: random.Random, merge: bool) -> list[dict]:
    """The statements of one competency in a random order; the conditions each one stands
    for go to the key, never to the form."""
    out: list[dict] = []
    for cond in "RWF":
        key = (F.same_key(lines[cond]["text"]), (lines[cond]["unit"] or {}).get("kode"))
        hit = next((s for s in out if merge and s["key"] == key), None)
        if hit:
            hit["conditions"].append(cond)
        else:
            out.append({"key": key, "conditions": [cond], **lines[cond]})
    rng.shuffle(out)
    return [{k: s[k] for k in ("text", "unit", "conditions")} for s in out]


def _workbook(part: int, rater: str, blocks: Sequence[dict], scrub, stamp: Sequence[str]):
    """One workbook, and the cells that hold the form's own words (these are not searched
    for leaks). `blocks`: code, training, card, statements."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    wb.remove(wb.active)
    own: set[str] = set()

    def put(ws, row, col, value, mine=False, bold=False, fill=None, posting_id=None):
        if not mine:
            value = scrub.scrub(value, posting_id=posting_id)
        cell = ws.cell(row, col, value)
        if isinstance(value, str):
            cell.data_type = "s"                     # a posting's text is never a formula
        if mine:
            own.add(f"{ws.title}!{cell.coordinate}")
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        cell.font = Font(bold=bold)
        if fill:
            cell.fill = PatternFill("solid", fgColor=fill)

    def answer_cell(ws, row, col, options):
        put(ws, row, col, None, mine=True, fill=_YELLOW)
        if options:
            dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"',
                                allow_blank=True, showErrorMessage=True)
            ws.add_data_validation(dv)
            dv.add(ws.cell(row, col))

    ws = wb.create_sheet("Petunjuk")
    ws.column_dimensions["A"].width = 110
    for i, t in enumerate([*stamp, CONFIDENTIAL, "", f"Bagian {part} · Penilai {rater}", "",
                           *INTRO[part]], 1):
        put(ws, i, 1, t, mine=True, bold=i == 1)
    for title, training in (("Latihan", True), ("Penilaian", False)):
        ws = wb.create_sheet(title)
        for col, width in zip("ABCDEFGHI", (16, 62, 18, 26, 18, 22, 18, 24, 30)):
            ws.column_dimensions[col].width = width
        row = 1
        for t in stamp:
            put(ws, row, 1, t, mine=True, bold=True)
            ws.cell(row, 1).alignment = Alignment(wrap_text=False)
            row += 1
        for b in (x for x in blocks if x["training"] == training):
            code, row = b["code"], row + 1
            put(ws, row, 1, code, mine=True, bold=True, fill=_HEAD)
            put(ws, row, 2, "Kartu bukti", mine=True, bold=True, fill=_HEAD)
            row += 1
            for label, value in b["card"].items():
                put(ws, row, 1, label, mine=True, bold=True)
                for v in [value] if isinstance(value, str) else value:
                    text, pid = v if isinstance(v, tuple) else (v, None)
                    put(ws, row, 2, text, posting_id=pid)
                    lines = max(1 + len(text) // 60, 1 + len(label) // 15 if v == value or
                                v is value[0] else 1)
                    ws.row_dimensions[row].height = 15 * lines
                    row += 1
            if part == 1:
                for q, question, options in PART1:
                    put(ws, row, 1, f"{code}.{q}", mine=True)
                    put(ws, row, 2, question, mine=True, bold=True)
                    ws.row_dimensions[row].height = 32
                    answer_cell(ws, row, 3, options)
                    row += 1
                put(ws, row, 1, f"{code}.catatan", mine=True)
                put(ws, row, 2, "Catatan (boleh dikosongkan)", mine=True)
                answer_cell(ws, row, 3, None)
                row += 1
                continue
            for j, head in enumerate(("Kode", "Rumusan kompetensi", *(q[1] for q in PART2),
                                      "Catatan (boleh dikosongkan)"), 1):
                put(ws, row, j, head, mine=True, bold=True, fill=_HEAD)
            ws.row_dimensions[row].height = 125
            row += 1
            for letter, s in zip("ABC", b["statements"]):
                unit = s["unit"]
                put(ws, row, 1, f"{code}.{letter}", mine=True)
                put(ws, row, 2, s["text"] + (f"\n[Unit SKKNI {unit['kode']}: {unit['judul']}]"
                                             if unit else ""))
                ws.row_dimensions[row].height = 48
                for j, (q, _, options) in enumerate(PART2, 3):
                    if q != "unit_sama" or unit:
                        answer_cell(ws, row, j, options)
                answer_cell(ws, row, _NOTE_COL, None)
                row += 1
    return wb, own


def registered_values(path: Path = REGISTRATION) -> dict | None:
    """Seed, n and n_content from the registration, or None when nothing is registered. The
    registration states them in one line of its own:
    `seed = 1234; n = 120; n_content = 80` (n_content = none for option A)."""
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    m = re.search(r"`seed = (\d+); n = (\d+); n_content = (\d+|none)`", text)
    if not re.search(r"^\*\*Status: REGISTERED", text, re.M) or not m:
        return None
    return {"seed": int(m[1]), "n": int(m[2]),
            "n_content": None if m[3] == "none" else int(m[3])}


def build(name: str, seed: int, cfg: RatingConfig | None = None, *, draft: bool,
          pop: Mapping | None = None, translations: Mapping[str, str] | None = None,
          employers: Mapping[str, str] | None = None, forms_dir: Path = FORMS_DIR,
          keys_dir: Path = KEYS_DIR, registration: Path = REGISTRATION) -> dict:
    """Draw, and write the forms and the key. Nothing existing is overwritten."""
    from governance import leak_check as LC
    cfg = cfg or RatingConfig()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise RatingError("the name may hold letters, digits, - and _ only")
    if not draft:
        reg = registered_values(registration)
        mine = {"seed": seed, "n": cfg.n, "n_content": cfg.n_content}
        if reg != mine:
            raise RatingError(f"the registration says {reg}, this build {mine}: only a "
                              f"rehearsal (--draft) can be built")
    out_dir, key_path = forms_dir / name, keys_dir / f"{name}.json"
    if out_dir.exists() or key_path.exists():
        raise RatingError(f"a package called {name} exists already; choose another name")
    pop = pop or population(cfg)
    drawn = draw(pop, cfg, seed)
    ids = [*drawn["sample"], *drawn["training"]]
    told = {c: t.strip() for c, t in (translations or {}).items() if t and t.strip()}
    foreign = [c for c in ids if pop["items"][c]["rule_language"] != "id" and c not in told]
    if foreign and not draft:
        raise RatingError(f"{len(foreign)} rule statements have no Indonesian text yet: fill "
                          f"the sheet that `rules` writes and pass it with --translations")
    if employers is None:
        shown = {r["posting_id"] for c in ids for r in pop["rows"][c]}
        employers = LC.employer_names(shown)
        LC.require_employer_coverage(shown, employers)
    exempt = {t["text"] for c in pop["comps"].values()
              for t in c["evidence"].get("technologies") or []}

    codes, order = {}, random.Random(f"{RATING_VERSION}:{seed}:codes")
    for prefix, group in (("K", sorted(drawn["sample"])), ("L", sorted(drawn["training"]))):
        order.shuffle(group)
        codes.update({cid: f"{prefix}{i:03d}" for i, cid in enumerate(group, 1)})
    cards, key_items = {}, {}
    for cid in ids:
        x = pop["items"][cid]
        lines = {k: dict(v) for k, v in x["lines"].items()}
        if cid in told:
            lines["R"]["text"] = told[cid]
            if not x["accepted"]:                    # F fell back to the rule statement
                lines["F"]["text"] = told[cid]
        cards[cid] = (card(cid, pop, cfg, seed), lines)
        key_items[codes[cid]] = {
            **{k: x[k] for k in ("competency_id", "level", "high_demand", "refused_kinds",
                                 "content_refused", "accepted", "writer_rules", "marks",
                                 "first_answer")},
            "training": cid in drawn["training"], "lines": lines,
            **drawn["sample"].get(cid, {"stratum": None, "weight": None})}

    stamp = [BANNER if draft else "Penilaian rumusan kompetensi", f"Paket: {name}"]
    books, orders, masked = [], {}, Counter()
    for rater in cfg.raters:
        rng = random.Random(f"{RATING_VERSION}:{seed}:{rater}")
        blocks = []
        for training in (True, False):
            group = sorted((c for c in ids if (c in drawn["training"]) == training),
                           key=codes.get)
            rng.shuffle(group)
            blocks += [{"code": codes[c], "training": training, "card": cards[c][0],
                        "statements": shown_statements(cards[c][1], rng, cfg.merge_identical)}
                       for c in group]
        orders[rater] = {b["code"]: {a: s["conditions"] for a, s in zip("ABC", b["statements"])}
                         for b in blocks}
        for part in (1, 2):
            scrub = LC.Scrubber(employers, exempt=exempt)
            wb, own = _workbook(part, rater, blocks, scrub, stamp)
            LC.assert_clean([(w, v) for w, v in LC.workbook_strings(wb) if w not in own],
                            scrub._package or ())
            if part == 2:                            # part 1 shows the same cards
                masked.update(scrub.counts)
            books.append((f"{name}_{rater}_bagian{part}.xlsx", wb))
    out_dir.mkdir(parents=True)
    keys_dir.mkdir(parents=True, exist_ok=True)
    for file, wb in books:
        wb.save(out_dir / file)
    key = {"version": RATING_VERSION, "name": name, "draft": draft, "seed": seed,
           "config": asdict(cfg), "population": summary(pop), "orders": orders,
           "items": key_items, "masked": dict(masked),
           "rule_statements_without_indonesian": len(foreign)}
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"forms": [str(out_dir / f) for f, _ in books], "key": str(key_path),
            "n_items": len(drawn["sample"]), "n_training": len(drawn["training"]),
            "n_statements_per_rater": sum(len(b) for c, b in orders[cfg.raters[0]].items()
                                          if c.startswith("K")),
            "masked": dict(masked), "rule_statements_without_indonesian": len(foreign)}


def rule_sheet(seed: int, cfg: RatingConfig, path: Path, pop: Mapping | None = None) -> int:
    """A CSV with the drawn rule statements that are not in Indonesian, for a person to put
    into Indonesian word for word (column `indonesia`) before any form is built."""
    if path.exists():
        raise RatingError(f"{path} exists already")
    pop = pop or population(cfg)
    drawn = draw(pop, cfg, seed)
    todo = [c for c in sorted([*drawn["sample"], *drawn["training"]])
            if pop["items"][c]["rule_language"] != "id"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["competency_id", "aturan", "indonesia"])
        w.writerows([c, pop["items"][c]["lines"]["R"]["text"], ""] for c in todo)
    return len(todo)


def read_translations(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return {r["competency_id"]: r["indonesia"] for r in csv.DictReader(fh)}


# -------------------------------------------------------------------------- read back
def read_forms(name: str, forms_dir: Path = FORMS_DIR, keys_dir: Path = KEYS_DIR) -> dict:
    """The answers of the returned workbooks, one row per rater, statement and condition.

    Refuses an answer that is not one of the options, and lists what is missing; a blank
    is never filled in."""
    from openpyxl import load_workbook
    key = json.loads((keys_dir / f"{name}.json").read_text(encoding="utf-8"))
    work, ratings, missing, wrong = [], [], [], []

    def value(ws, row, col, where, options, needed=True):
        v = ws.cell(row, col).value
        v = "" if v is None else str(v).strip().lower()
        v = v[:-2] if v.endswith(".0") else v
        if not v:
            if needed:
                missing.append(where)
            return None
        if options and v not in options:
            wrong.append(f"{where}: '{v}'")
        return v

    for rater, order in key["orders"].items():
        for part in (1, 2):
            path = forms_dir / name / f"{name}_{rater}_bagian{part}.xlsx"
            if not path.exists():
                missing.append(f"{rater}: bagian {part} (berkas)")
                continue
            ws = load_workbook(path)["Penilaian"]
            at = {str(ws.cell(r, 1).value): r for r in range(1, ws.max_row + 1)
                  if ws.cell(r, 1).value}
            for code, shown in order.items():
                if key["items"][code]["training"]:
                    continue
                if part == 1:
                    work.append({"rater": rater, "code": code, **{
                        q: value(ws, at[f"{code}.{q}"], 3, f"{rater} {code}.{q}", options)
                        for q, _, options in PART1}})
                    continue
                for letter, conditions in shown.items():
                    where, got = f"{rater} {code}.{letter}", {}
                    row = at[f"{code}.{letter}"]
                    has_unit = bool(key["items"][code]["lines"][conditions[0]]["unit"])
                    for j, (q, _, options) in enumerate(PART2, 3):
                        needed = {"jenis_tambahan": got.get("tambahan") == "ya",
                                  "unit_sama": has_unit}.get(q, True)
                        got[q] = value(ws, row, j, f"{where}.{q}", options, needed)
                    unknown = {k.strip() for k in (got["jenis_tambahan"] or "").split(",")
                               if k.strip()} - set(KINDS)
                    if unknown:
                        wrong.append(f"{where}.jenis_tambahan: {sorted(unknown)}")
                    ratings += [{"rater": rater, "code": code, "condition": c, **got}
                                for c in conditions]
    if wrong:
        raise RatingError(f"{len(wrong)} answers are not one of the options: {wrong[:10]}")
    return {"name": name, "draft": key["draft"], "work": work, "ratings": ratings,
            "missing": missing}


def main(argv=None) -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=("check", "rules", "build", "read"))
    ap.add_argument("--run", default=RatingConfig.run)
    ap.add_argument("--name")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--n", type=int, default=RatingConfig.n)
    ap.add_argument("--n-content", type=int, default=RatingConfig.n_content,
                    help="option B: items whose first answer was refused for its content; "
                         "-1 = option A")
    ap.add_argument("--translations", type=Path, help="the filled sheet of `rules`")
    ap.add_argument("--draft", action="store_true", help="a rehearsal, marked on every sheet")
    args = ap.parse_args(argv)
    cfg = RatingConfig(run=args.run, n=args.n,
                       n_content=None if args.n_content < 0 else args.n_content)
    try:
        if args.action == "check":
            out = summary(population(cfg))
        elif not args.name:
            raise RatingError("give --name")
        elif args.action == "read":
            got = read_forms(args.name)
            path = KEYS_DIR / f"{args.name}_ratings.json"
            path.write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")
            out = {"ratings": len(got["ratings"]), "missing": len(got["missing"]),
                   "first_missing": got["missing"][:10], "file": str(path)}
        elif args.seed is None:
            raise RatingError("give --seed")
        elif args.action == "rules":
            path = KEYS_DIR / f"{args.name}_aturan_indonesia.csv"
            out = {"to_translate": rule_sheet(args.seed, cfg, path), "file": str(path)}
        else:
            out = build(args.name, args.seed, cfg, draft=args.draft, translations=(
                read_translations(args.translations) if args.translations else None))
    except RatingError as exc:
        raise SystemExit(f"RATING: {exc}")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
