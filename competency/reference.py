"""The second official reference: Spektrum Keahlian with the national Capaian Pembelajaran.

Reference `spektrum-cp-v1`. The proposal names Spektrum Keahlian, "khususnya Rekayasa
Perangkat Lunak dan Pengembangan Gim", as the mapping reference when results are applied to
SMK (§1.4) and asks for a coverage status against the official references (§3.3.5). The
decree on the Spektrum (Kepmen 244/M/2024) is a table of NAMES: bidang, program and
konsentrasi keahlian, with the length of the programme. It carries no text a competency
could be compared with. The comparable text is in the national Capaian Pembelajaran (CP),
which the validated expert sheet C-2 already accepts as the mapped unit ("elemen Spektrum
Keahlian, atau capaian pembelajaran"). So the reference has two layers:

  index   `spektrum_ti.json`: bidang Teknologi Informasi of the Spektrum, every programme
          and konsentrasi with its code, its name as printed and its page. It PLACES a
          competency; it never gives a status.
  units   `cp_units.json`: one unit per CP element (Fase E: the programme's "Dasar-dasar"
          subject; Fase F: the konsentrasi's subject), the outcome text verbatim with its
          page. A coverage status is proposed against these.

Both files sit in `DATA/spektrum_keahlian/reference_v1/` with `SOURCES.md`. The older files
one level up (`spektrum_keahlian.json`, `spektrum_mapping.csv`) are a pre-approval stub that
the earlier dashboard still reads; they are NOT this reference and are never changed here
(`stub_faults` reports what is wrong with them).

The loader FAILS CLOSED. A missing file, a unit that points to a code the index does not
have, a repeated id, an empty text, a page outside the document, a row nobody has checked:
each stops it. `allow_unverified=True` lets an ENGINEERING run use a reference whose rows a
person has not yet compared with the PDF; everything computed from it is then labelled
"rujukan belum diperiksa peneliti", and a profile for release refuses it. A row becomes
verified only by a person: the researcher compares it with the PDF, sets `verified: true`,
and her name and the date go into the file's `checked` block and into SOURCES.md.

    python -m competency.reference                      # validate the tracked reference
    python -m competency.reference --allow-unverified   # ... and show it although unchecked
    python -m competency.reference --stub               # the faults of the old stub
    python -m competency.reference --check-source DATA/reference_sources
                                    # every keyed text is on the page it names (local files)

No model, no network. A competency statement is never written from this module, and KKNI
plays no part in it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

REFERENCE_VERSION = "spektrum-cp-v1"
SCHEMA = "spektrum-cp-reference/1"
REFERENCE_NAME = "SPEKTRUM_CP"                  # the key of this reference in a coverage block
REPO_ROOT = Path(__file__).resolve().parents[1]
STUB_DIR = REPO_ROOT / "DATA" / "spektrum_keahlian"
REF_DIR = STUB_DIR / "reference_v1"
INDEX_FILE, UNITS_FILE, SOURCES_FILE = "spektrum_ti.json", "cp_units.json", "SOURCES.md"
# the page texts extracted from the researcher's PDFs (local, ignored by git)
SOURCE_TEXT_DIR = REPO_ROOT / "DATA" / "reference_sources"
SOURCE_TEXTS = {INDEX_FILE: "kepmen_244_m_2024_spektrum.txt",
                UNITS_FILE: "capaian_pembelajaran_all.txt"}
FASES = ("E", "F")
DURATIONS = ("3 tahun", "4 tahun")
UNVERIFIED_LABEL = "rujukan belum diperiksa peneliti"
NOT_PLACED = "tidak ditempatkan"
_CODE = re.compile(r"^\d{1,2}(\.\d{1,2}){0,2}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")
_ZERO_WIDTH = "​‌‍﻿"


class ReferenceFileError(ValueError):
    """The reference folder cannot be used as it is. The message lists every problem."""


@dataclass(frozen=True)
class Programme:
    code: str
    name: str
    bidang: str
    page: int
    verified: bool


@dataclass(frozen=True)
class Konsentrasi:
    code: str
    name: str
    programme: str
    duration: str
    page: int
    verified: bool


@dataclass(frozen=True)
class Subject:
    subject_id: str
    name: str
    fase: str
    spektrum_code: str
    pages: tuple[int, ...]
    heading_as_printed: str
    verified: bool


@dataclass(frozen=True)
class CPUnit:
    ref_id: str
    subject_id: str
    subject: str
    fase: str
    spektrum_code: str            # a programme code (Fase E) or a konsentrasi code (Fase F)
    element_no: int
    element: str
    text: str                     # the outcome, verbatim
    pages: tuple[int, ...]
    description: str              # the element's description in the subject's table, verbatim
    description_pages: tuple[int, ...]
    verified: bool


@dataclass(frozen=True)
class Reference:
    version: str
    folder: str
    bidang: Mapping[str, dict]
    programmes: Mapping[str, Programme]
    konsentrasi: Mapping[str, Konsentrasi]
    subjects: Mapping[str, Subject]
    units: tuple[CPUnit, ...]
    sources: Mapping[str, dict]            # {"spektrum": {...}, "cp": {...}} as the files state
    checked: Mapping[str, dict]            # per file: who compared it with the PDF, and when
    files: Mapping[str, str]               # file name -> SHA-256
    unverified_rows: tuple[str, ...]       # what no person has checked yet

    @property
    def verified(self) -> bool:
        return not self.unverified_rows

    def name_of(self, code: str | None) -> str:
        """The printed name of a bidang, programme or konsentrasi code."""
        if code in self.konsentrasi:
            return self.konsentrasi[code].name
        if code in self.programmes:
            return self.programmes[code].name
        if code in self.bidang:
            return self.bidang[code]["name"]
        return NOT_PLACED

    def programme_of(self, code: str) -> str | None:
        if code in self.konsentrasi:
            return self.konsentrasi[code].programme
        return code if code in self.programmes else None

    def in_scope(self, unit: CPUnit, konsentrasi_scope: Sequence[str],
                 include_programme_basics: bool = True) -> bool:
        """A Fase F unit is in scope when its konsentrasi is; a Fase E unit (the
        programme's basics) when a konsentrasi of its programme is and the basics are
        asked for."""
        if unit.spektrum_code in konsentrasi_scope:
            return True
        return (include_programme_basics and unit.spektrum_code in self.programmes
                and any(self.programme_of(k) == unit.spektrum_code for k in konsentrasi_scope))

    def identity(self) -> dict:
        """What a result must carry to say which reference it rests on."""
        return {"name": REFERENCE_NAME, "version": self.version, "official": True,
                "verified": self.verified,
                "label": "" if self.verified else UNVERIFIED_LABEL,
                "n_unverified_rows": len(self.unverified_rows),
                "checked": dict(self.checked), "files": dict(self.files),
                "sources": {k: {x: v[x] for x in ("document", "number", "date", "pdf_sha256")
                                if x in v} for k, v in self.sources.items()},
                "edition": "; ".join(f"{v.get('short_name', k)} {v.get('number', '')} "
                                     f"({v.get('date', '')})" for k, v in self.sources.items())}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_sha256(ref_dir: Path = REF_DIR) -> dict[str, str]:
    """File name -> SHA-256 of the two reference files (for the configuration registry)."""
    return {name: file_sha256(Path(ref_dir) / name) for name in (INDEX_FILE, UNITS_FILE)}


def _pages(value, n_pages: int | None) -> tuple[int, ...] | None:
    if isinstance(value, int) and not isinstance(value, bool):
        value = [value]
    if (not isinstance(value, list) or not value
            or any(isinstance(p, bool) or not isinstance(p, int) for p in value)):
        return None
    if any(p < 1 or (n_pages is not None and p > n_pages) for p in value):
        return None
    return tuple(value)


def _source_problems(src, what: str) -> list[str]:
    out = []
    if not isinstance(src, dict):
        return [f"{what}: no source block"]
    for key in ("document", "number", "date", "pdf_sha256", "pdf_pages"):
        if not src.get(key):
            out.append(f"{what}: the source block has no {key}")
    if src.get("pdf_sha256") and not _SHA.match(str(src["pdf_sha256"])):
        out.append(f"{what}: pdf_sha256 is not a SHA-256")
    if src.get("date") and not re.match(r"^\d{4}-\d{2}-\d{2}$", str(src["date"])):
        out.append(f"{what}: date is not YYYY-MM-DD")
    return out


def read(ref_dir: Path = REF_DIR) -> tuple[Reference | None, list[str]]:
    """(reference, structural problems). The reference is None when a problem makes it
    unusable. Unverified rows are NOT a structural problem: they are listed on the
    reference (`unverified_rows`) and `load` decides."""
    ref_dir = Path(ref_dir)
    problems: list[str] = []
    docs = {}
    for name in (INDEX_FILE, UNITS_FILE):
        f = ref_dir / name
        if not f.is_file():
            problems.append(f"{name}: file not found in {ref_dir}")
            continue
        try:
            docs[name] = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            problems.append(f"{name}: not valid JSON ({exc})")
    if problems:
        return None, problems
    index, cp = docs[INDEX_FILE], docs[UNITS_FILE]
    for name, doc, kind in ((INDEX_FILE, index, "spektrum_index"), (UNITS_FILE, cp, "cp_units")):
        if doc.get("schema") != SCHEMA:
            problems.append(f"{name}: schema is {doc.get('schema')!r}, expected {SCHEMA!r}")
        if doc.get("kind") != kind:
            problems.append(f"{name}: kind is {doc.get('kind')!r}, expected {kind!r}")
        if doc.get("reference_version") != index.get("reference_version"):
            problems.append(f"{name}: reference_version differs from {INDEX_FILE}")
        problems += _source_problems(doc.get("source"), name)
    unverified: list[str] = []
    n_idx = (index.get("source") or {}).get("pdf_pages")
    n_cp = (cp.get("source") or {}).get("pdf_pages")

    def flag(row, what):
        if not isinstance(row.get("verified"), bool):
            problems.append(f"{what}: 'verified' must be true or false")
        elif not row["verified"]:
            unverified.append(what)

    # ---- the index
    bidang: dict[str, dict] = {}
    for b in index.get("bidang") or []:
        code = str(b.get("code", ""))
        what = f"{INDEX_FILE} bidang {code or '?'}"
        if not _CODE.match(code) or "." in code:
            problems.append(f"{what}: not a bidang code")
        if not str(b.get("name", "")).strip():
            problems.append(f"{what}: empty name")
        if _pages(b.get("page"), n_idx) is None:
            problems.append(f"{what}: no page inside the document")
        if code in bidang:
            problems.append(f"{what}: the code is given twice")
        flag(b, what)
        bidang[code] = {"code": code, "name": str(b.get("name", "")).strip(),
                        "page": b.get("page")}
    if not bidang:
        problems.append(f"{INDEX_FILE}: no bidang")
    programmes: dict[str, Programme] = {}
    for p in index.get("programmes") or []:
        code = str(p.get("code", ""))
        what = f"{INDEX_FILE} programme {code or '?'}"
        if not _CODE.match(code) or code.count(".") != 1:
            problems.append(f"{what}: not a programme code")
        if code.split(".")[0] not in bidang:
            problems.append(f"{what}: its bidang is not in the index")
        if not str(p.get("name", "")).strip():
            problems.append(f"{what}: empty name")
        if _pages(p.get("page"), n_idx) is None:
            problems.append(f"{what}: no page inside the document")
        if code in programmes:
            problems.append(f"{what}: the code is given twice")
        flag(p, what)
        programmes[code] = Programme(code, str(p.get("name", "")).strip(), code.split(".")[0],
                                     p.get("page") if isinstance(p.get("page"), int) else 0,
                                     p.get("verified") is True)
    konsentrasi: dict[str, Konsentrasi] = {}
    for k in index.get("konsentrasi") or []:
        code = str(k.get("code", ""))
        what = f"{INDEX_FILE} konsentrasi {code or '?'}"
        if not _CODE.match(code) or code.count(".") != 2:
            problems.append(f"{what}: not a konsentrasi code")
        prog = str(k.get("programme", ""))
        if prog not in programmes or not code.startswith(prog + "."):
            problems.append(f"{what}: its programme {prog!r} is not in the index")
        if not str(k.get("name", "")).strip():
            problems.append(f"{what}: empty name")
        if k.get("duration") not in DURATIONS:
            problems.append(f"{what}: duration must be one of {DURATIONS}")
        if _pages(k.get("page"), n_idx) is None:
            problems.append(f"{what}: no page inside the document")
        if code in konsentrasi:
            problems.append(f"{what}: the code is given twice")
        flag(k, what)
        konsentrasi[code] = Konsentrasi(code, str(k.get("name", "")).strip(), prog,
                                        str(k.get("duration", "")),
                                        k.get("page") if isinstance(k.get("page"), int) else 0,
                                        k.get("verified") is True)
    if not konsentrasi:
        problems.append(f"{INDEX_FILE}: no konsentrasi")
    names: dict[str, str] = {}
    for k in konsentrasi.values():           # one konsentrasi under two codes (the stub's fault)
        key = re.sub(r"[^a-z]", "", k.name.lower())
        if key and key in names:
            problems.append(f"{INDEX_FILE}: konsentrasi {k.code} and {names[key]} carry the "
                            f"same name")
        names.setdefault(key, k.code)

    # ---- the CP units
    subjects: dict[str, Subject] = {}
    for s in cp.get("subjects") or []:
        sid = str(s.get("subject_id", ""))
        what = f"{UNITS_FILE} subject {sid or '?'}"
        code = str(s.get("spektrum_code", ""))
        if not sid:
            problems.append(f"{what}: no subject_id")
        if sid in subjects:
            problems.append(f"{what}: the id is given twice")
        if s.get("fase") not in FASES:
            problems.append(f"{what}: fase must be one of {FASES}")
        if s.get("fase") == "E" and code not in programmes:
            problems.append(f"{what}: a Fase E subject belongs to a programme; {code!r} is not "
                            f"a programme of the index")
        if s.get("fase") == "F" and code not in konsentrasi:
            problems.append(f"{what}: a Fase F subject belongs to a konsentrasi; {code!r} is "
                            f"not a konsentrasi of the index")
        if not str(s.get("name", "")).strip():
            problems.append(f"{what}: empty name")
        pages = _pages(s.get("pages"), n_cp)
        if pages is None:
            problems.append(f"{what}: no pages inside the document")
        flag(s, what)
        subjects[sid] = Subject(sid, str(s.get("name", "")).strip(), str(s.get("fase", "")),
                                code, pages or (), str(s.get("heading_as_printed", "")),
                                s.get("verified") is True)
    units: list[CPUnit] = []
    seen: set[str] = set()
    numbers: set[tuple[str, int]] = set()
    for u in cp.get("units") or []:
        rid = str(u.get("ref_id", ""))
        what = f"{UNITS_FILE} unit {rid or '?'}"
        if not rid:
            problems.append(f"{what}: no ref_id")
        if rid in seen:
            problems.append(f"{what}: the ref_id is given twice")
        seen.add(rid)
        sub = subjects.get(str(u.get("subject_id", "")))
        if sub is None:
            problems.append(f"{what}: its subject {u.get('subject_id')!r} is not listed")
        else:
            if u.get("fase") != sub.fase:
                problems.append(f"{what}: fase differs from its subject's")
            if str(u.get("spektrum_code", "")) != sub.spektrum_code:
                problems.append(f"{what}: spektrum_code differs from its subject's")
        code = str(u.get("spektrum_code", ""))
        if code not in programmes and code not in konsentrasi:
            problems.append(f"{what}: code {code!r} is not in the index")
        if u.get("fase") not in FASES:
            problems.append(f"{what}: fase must be one of {FASES}")
        no = u.get("element_no")
        if isinstance(no, bool) or not isinstance(no, int) or no < 1:
            problems.append(f"{what}: element_no must be a positive number")
        elif (str(u.get("subject_id", "")), no) in numbers:
            problems.append(f"{what}: element {no} of its subject is given twice")
        else:
            numbers.add((str(u.get("subject_id", "")), no))
        if not str(u.get("element", "")).strip():
            problems.append(f"{what}: empty element title")
        if not str(u.get("text", "")).strip():
            problems.append(f"{what}: empty outcome text")
        pages = _pages(u.get("pages"), n_cp)
        if pages is None:
            problems.append(f"{what}: no pages inside the document")
        d_pages = _pages(u.get("description_pages"), n_cp) if u.get("description") else ()
        if d_pages is None:
            problems.append(f"{what}: its description has no pages inside the document")
        flag(u, what)
        units.append(CPUnit(rid, str(u.get("subject_id", "")), sub.name if sub else "",
                            str(u.get("fase", "")), code, no if isinstance(no, int) else 0,
                            str(u.get("element", "")).strip(), str(u.get("text", "")).strip(),
                            pages or (), str(u.get("description", "") or "").strip(),
                            d_pages or (), u.get("verified") is True))
    if not units:
        problems.append(f"{UNITS_FILE}: no units")
    for sid in subjects:
        if not any(u.subject_id == sid for u in units):
            problems.append(f"{UNITS_FILE} subject {sid}: no unit")
    # ---- who checked it. Rows marked verified without a named person are not accepted.
    checked = {}
    for name, doc in ((INDEX_FILE, index), (UNITS_FILE, cp)):
        c = doc.get("checked") or {}
        checked[name] = {"by": c.get("by"), "on": c.get("on")}
        rows = [r for key in ("bidang", "programmes", "konsentrasi", "subjects", "units")
                for r in doc.get(key) or []]
        if any(r.get("verified") is True for r in rows) and not (c.get("by") and c.get("on")):
            problems.append(f"{name}: rows are marked verified but the file does not say who "
                            f"checked them and when ('checked': by, on)")
        if not (c.get("by") and c.get("on")):
            unverified.append(f"{name}: nobody is named as having checked this file")
    if problems:
        return None, problems
    ref = Reference(
        version=str(index.get("reference_version")), folder=str(ref_dir), bidang=bidang,
        programmes=programmes, konsentrasi=konsentrasi, subjects=subjects, units=tuple(units),
        sources={"spektrum": dict(index["source"]), "cp": dict(cp["source"])}, checked=checked,
        files={name: file_sha256(ref_dir / name) for name in (INDEX_FILE, UNITS_FILE)},
        unverified_rows=tuple(unverified))
    return ref, []


def load(ref_dir: Path = REF_DIR, *, allow_unverified: bool = False) -> Reference:
    """The reference, or ReferenceFileError. Unverified rows stop it unless the caller says
    by name that an engineering run may use them."""
    ref, problems = read(ref_dir)
    if problems:
        raise ReferenceFileError(f"the reference in {ref_dir} cannot be used:\n  - "
                                 + "\n  - ".join(problems))
    if not ref.verified and not allow_unverified:
        raise ReferenceFileError(
            f"the reference in {ref_dir} has {len(ref.unverified_rows)} entries nobody has "
            f"compared with the PDF (first: {ref.unverified_rows[0]}). The researcher checks "
            f"each row and signs the files; until then only an engineering run may use it, "
            f"asked for by name (allow_unverified / --allow-unverified), and its output is "
            f"labelled '{UNVERIFIED_LABEL}'.")
    return ref


def exists(ref_dir: Path = REF_DIR) -> bool:
    return all((Path(ref_dir) / n).is_file() for n in (INDEX_FILE, UNITS_FILE))


# ------------------------------------------------------------------ units for the audit
SEGMENTS_V1, SEGMENTS_V2 = "segments-v1", "segments-v2"
SEGMENT_RULES = (SEGMENTS_V1, SEGMENTS_V2)
TITLE, OUTCOME, DESCRIPTION = "judul elemen", "kalimat capaian", "deskripsi elemen"
_SPLIT = re.compile(r"(?<=[.;])\s+")
# Indonesian words that join two clauses; "dan" also joins two nouns, so a cut needs a verb
# after it and an object before it (segments-v2)
_CLAUSE_JOINERS = ("serta", "dan")


def _bare(word: str) -> str:
    return word.lower().strip(",.;:()\"'")


def _clauses(part: str) -> list[str]:
    """(segments-v2) Cut a part again before a clause that a verb opens: before "serta" or
    "dan" followed by a verb, or before a verb that follows a comma; but only where the text
    before the cut already states a capability (a verb with its object), so a list of verbs
    that share one object ("menyusun dan memecahkan masalah") is never cut. The verbs are the
    Indonesian verbs of the verb table; a verb after "yang", "untuk" or "dengan" opens no
    clause of its own and is not a cut."""
    from .coverage import states_capability
    from .statement import INDONESIAN_VERBS
    words = part.split(" ")
    out, cur = [], []
    for i, w in enumerate(words):
        nxt = _bare(words[i + 1]) if i + 1 < len(words) else ""
        prev_comma = bool(cur) and cur[-1].endswith(",")
        opens = ((_bare(w) in _CLAUSE_JOINERS and nxt in INDONESIAN_VERBS)
                 or (prev_comma and _bare(w) in INDONESIAN_VERBS))
        if opens and cur and states_capability(" ".join(cur)):
            out.append(" ".join(cur))
            cur = []
        cur.append(w)
    if cur:
        out.append(" ".join(cur))
    return out


def segments(text: str, rule: str = SEGMENTS_V1) -> list[str]:
    """A text cut into the parts the sentence rule compares one by one.

    segments-v1: at the end of a sentence and at a semicolon, the parts a CP element lists
    one after another ("Menerapkan ...; menganalisis ...; serta ...").
    segments-v2: v1, and then before every further clause a verb opens (`_clauses`), so
    that "... (tools and plugin implementation) serta menerapkan pengujian perangkat lunak
    meliputi debugging ..." gives the testing clause as a part of its own instead of
    diluting it in one long sentence.
    In both, a part of fewer than two words stays with the part before it."""
    if rule not in SEGMENT_RULES:
        raise ValueError(f"segment rule must be one of {SEGMENT_RULES}")
    pieces = [p.strip() for p in _SPLIT.split(" ".join(str(text).split())) if p.strip()]
    if rule == SEGMENTS_V2:
        pieces = [c for p in pieces for c in _clauses(p)]
    out: list[str] = []
    for part in pieces:
        if out and len(part.split()) < 2:
            out[-1] += " " + part
        else:
            out.append(part)
    return out


def units_for_audit(reference: Reference, konsentrasi_scope: Sequence[str],
                    include_programme_basics: bool = True,
                    with_description: bool = False, with_title: bool = False,
                    segment_rule: str = SEGMENTS_V1) -> list[dict]:
    """The CP elements in scope as reference units of `competency.coverage.audit`.

    `text` is the element's outcome as printed (with its title in front when `with_title`).
    `segments` are what the sentence rule compares one by one: the title (only when
    `with_title`), each part of the outcome and, only when `with_description`, each part of
    the element's description. Each part says whether it states a capability
    (capability-part-v1): only a part of the OUTCOME can, and only when it holds a verb with
    its object; a title names a topic, and a description lists content."""
    from .coverage import states_capability
    out = []
    for u in reference.units:
        if not reference.in_scope(u, konsentrasi_scope, include_programme_basics):
            continue
        segs = ([{"text": u.element, "kind": TITLE, "title": True, "capability": False}]
                if with_title else [])
        segs += [{"text": s, "kind": OUTCOME, "capability": states_capability(s)}
                 for s in segments(u.text, segment_rule)]
        if with_description and u.description:
            segs += [{"text": s, "kind": DESCRIPTION, "capability": False}
                     for s in segments(u.description, segment_rule)]
        out.append({"ref_id": u.ref_id, "title": u.element,
                    "text": (f"{u.element}. " if with_title else "") + u.text
                    + (f" {u.description}" if with_description and u.description else ""),
                    "group": u.subject, "segments": segs,
                    "extra": {"fase": u.fase, "spektrum_code": u.spektrum_code,
                              "pages": list(u.pages)}})
    return out


# ------------------------------------------------- the keyed text against its source page
def _squash(text: str) -> str:
    """Every whitespace and zero-width character removed: how a keyed text is compared
    with the page text, whose line breaks are those of the PDF layout."""
    for z in _ZERO_WIDTH:
        text = text.replace(z, "")
    return re.sub(r"\s+", "", text)


def _page_texts(path: Path) -> dict[int, str]:
    parts = re.split(r"===== PAGE (\d+) =====", Path(path).read_text(encoding="utf-8"))
    return {int(parts[i]): parts[i + 1] for i in range(1, len(parts), 2)}


def check_against_source(ref_dir: Path = REF_DIR, source_dir: Path = SOURCE_TEXT_DIR
                         ) -> list[str] | None:
    """Is every keyed name and text on the page it names? Compared with the page texts
    extracted from the PDFs (whitespace ignored; a word the layout breaks with a hyphen at
    a line end is joined). None when those local files are absent: the check cannot be
    made, which is not the same as passing. This check is mechanical; it does not replace
    the researcher's reading of the PDF."""
    ref_dir, source_dir = Path(ref_dir), Path(source_dir)
    files = {n: source_dir / SOURCE_TEXTS[n] for n in (INDEX_FILE, UNITS_FILE)}
    if not all(f.is_file() for f in files.values()):
        return None
    index = json.loads((ref_dir / INDEX_FILE).read_text(encoding="utf-8"))
    cp = json.loads((ref_dir / UNITS_FILE).read_text(encoding="utf-8"))
    kp, cpp = _page_texts(files[INDEX_FILE]), _page_texts(files[UNITS_FILE])
    out: list[str] = []

    def on_pages(pages_text: Mapping[int, str], pages, needle: str, what: str,
                 table: bool = False) -> None:
        pages = [pages] if isinstance(pages, int) else list(pages or [])
        hay = _squash("".join(pages_text.get(p, "") for p in pages))
        if table:        # a table that runs over a page break repeats its header row
            hay = hay.replace("ElemenDeskripsi", "")
        want = _squash(needle)
        if want and want not in hay and want.replace("-", "") not in hay.replace("-", ""):
            out.append(f"{what}: not found on page(s) {pages}")

    for name, doc, pages_text in ((INDEX_FILE, index, kp), (UNITS_FILE, cp, cpp)):
        src = doc.get("source") or {}
        if src.get("pdf_pages") != len(pages_text):
            out.append(f"{name}: pdf_pages is {src.get('pdf_pages')}, the extract has "
                       f"{len(pages_text)} pages")
        for key in ("number", "date_as_printed", "title_as_printed", "annex_as_printed"):
            if src.get(key):
                on_pages(pages_text, src.get(key.split("_")[0] + "_page"), src[key],
                         f"{name} source {key}")
    for b in index.get("bidang") or []:
        on_pages(kp, b.get("page"), f"{b.get('code')}. {b.get('name')}",
                 f"bidang {b.get('code')}")
    for key in ("programmes", "konsentrasi"):
        for r in index.get(key) or []:
            on_pages(kp, r.get("page"), f"{r.get('code')} {r.get('name')}",
                     f"{key} {r.get('code')}")
    for s in cp.get("subjects") or []:
        first = (s.get("pages") or [None])[0]
        on_pages(cpp, [first] if first else [], s.get("heading_as_printed", ""),
                 f"subject {s.get('subject_id')} heading")
    for u in cp.get("units") or []:
        on_pages(cpp, u.get("pages"), f"{u.get('element_no')}.{u.get('element')}{u.get('text')}",
                 f"unit {u.get('ref_id')} outcome")
        if u.get("description"):
            on_pages(cpp, u.get("description_pages"),
                     f"{u.get('description_element')}{u.get('description')}",
                     f"unit {u.get('ref_id')} description", table=True)
    return out


# ------------------------------------------------------------- the old stub, read only
def stub_faults(stub_dir: Path = STUB_DIR, reference: Reference | None = None) -> list[str]:
    """What is wrong with the pre-approval files `spektrum_keahlian.json` and
    `spektrum_mapping.csv`. They are READ, never changed: the earlier dashboard still reads
    them. With `reference`, the entries of bidang Teknologi Informasi are also compared
    with what the decree prints."""
    stub_dir = Path(stub_dir)
    data = json.loads((stub_dir / "spektrum_keahlian.json").read_text(encoding="utf-8"))
    out: list[str] = []
    progs, kons = {}, {}
    for b in data.get("bidang", []):
        for p in b.get("program", []):
            progs[p["code"]] = p["name"]
            for k in p.get("konsentrasi", []):
                if k["code"] in kons:
                    out.append(f"konsentrasi code {k['code']} is given twice")
                kons[k["code"]] = k["name"]
                if k["name"] == p["name"]:
                    out.append(f"konsentrasi {k['code']} only repeats the name of its "
                               f"programme ({p['name']!r})")

    def key(name: str) -> str:        # "Sistem Informasi ..." and "Sistem Informatika ..."
        return re.sub(r"[^a-z]", "", name.lower().replace("informatika", "informasi"))

    by_name: dict[str, str] = {}
    for code, name in kons.items():
        if key(name) in by_name:
            out.append(f"one konsentrasi under two codes and two spellings: "
                       f"{by_name[key(name)]} {kons[by_name[key(name)]]!r} and {code} {name!r}")
        by_name.setdefault(key(name), code)
    mapping = stub_dir / "spektrum_mapping.csv"
    if mapping.is_file():
        with mapping.open(encoding="utf-8", newline="") as fh:
            mapped = [r["spektrum_code"] for r in csv.DictReader(fh)]
        for code in mapped:
            if code != "*" and code not in kons:
                out.append(f"spektrum_mapping.csv names code {code}, which is not in "
                           f"spektrum_keahlian.json")
        missing = sorted(set(kons) - set(mapped), key=lambda c: tuple(map(int, c.split("."))))
        if missing:
            out.append("konsentrasi without a row in spektrum_mapping.csv: " + ", ".join(missing))
    out.append(f"the file holds {len(progs)} programmes and {len(kons)} konsentrasi, names and "
               f"codes only: no page, no hash of its source, nobody named as having keyed it")
    if reference is not None:
        for code in sorted(c for c in set(progs) | set(reference.programmes)
                           if c.split(".")[0] in reference.bidang):
            old, new = progs.get(code), reference.programmes.get(code)
            if old is None:
                out.append(f"programme {code} {new.name!r} (decree, p. {new.page}) is absent")
            elif new is None:
                out.append(f"programme {code} {old!r} is not in the decree")
            elif old != new.name:
                out.append(f"programme {code}: the stub says {old!r}, the decree prints "
                           f"{new.name!r} (p. {new.page})")
        for code in sorted(c for c in set(kons) | set(reference.konsentrasi)
                           if c.split(".")[0] in reference.bidang):
            old, new = kons.get(code), reference.konsentrasi.get(code)
            if old is None:
                out.append(f"konsentrasi {code} {new.name!r} (decree, p. {new.page}) is absent")
            elif new is None:
                out.append(f"konsentrasi {code} {old!r} is not in the decree")
            elif old != new.name:
                out.append(f"konsentrasi {code}: the stub says {old!r}, the decree prints "
                           f"{new.name!r} (p. {new.page})")
    return out


def describe(reference: Reference) -> dict:
    """Counts a person can compare with the documents."""
    by_subject: dict[str, int] = {}
    for u in reference.units:
        by_subject[u.subject] = by_subject.get(u.subject, 0) + 1
    return {"version": reference.version, "verified": reference.verified,
            "label": "" if reference.verified else UNVERIFIED_LABEL,
            "n_unverified_rows": len(reference.unverified_rows),
            "bidang": {c: b["name"] for c, b in reference.bidang.items()},
            "programmes": {p.code: p.name for p in reference.programmes.values()},
            "konsentrasi": {k.code: f"{k.name} ({k.duration})"
                            for k in reference.konsentrasi.values()},
            "units_per_subject": by_subject, "n_units": len(reference.units),
            "sources": reference.identity()["sources"], "files": dict(reference.files)}


def main(argv=None) -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default=str(REF_DIR), help="the reference folder")
    ap.add_argument("--allow-unverified", action="store_true",
                    help="show a reference whose rows nobody has compared with the PDF")
    ap.add_argument("--stub", action="store_true",
                    help="report the faults of the pre-approval files one level up")
    ap.add_argument("--check-source", default=None, metavar="DIR",
                    help="compare every keyed text with the page texts in DIR")
    a = ap.parse_args(argv)
    ref, problems = read(Path(a.dir))
    status = 0
    if problems:
        print("The reference cannot be used:")
        for p in problems:
            print("  -", p)
        return 1
    print(json.dumps(describe(ref), indent=1, ensure_ascii=False))
    if not ref.verified:
        print(f"\n{len(ref.unverified_rows)} entries nobody has compared with the PDF "
              f"({UNVERIFIED_LABEL}).")
        if not a.allow_unverified:
            print("Refused without --allow-unverified.")
            status = 1
    if a.check_source:
        found = check_against_source(Path(a.dir), Path(a.check_source))
        if found is None:
            print(f"\nNo page texts in {a.check_source}: the check was not made.")
            status = status or 1
        elif found:
            print("\nKeyed text that is not on the page it names:")
            for p in found:
                print("  -", p)
            status = 1
        else:
            print("\nEvery keyed name and text is on the page it names (mechanical check on "
                  "the extracted page texts; not the researcher's check).")
    if a.stub:
        print("\nFaults of the pre-approval stub (read, not changed):")
        for p in stub_faults(reference=ref):
            print("  -", p)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
