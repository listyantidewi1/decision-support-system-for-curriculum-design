"""Competency classes before priority is set (step "classes-v1"; proposal Tabel 1.2, §2.7, §3.3.1).

The proposal asks for "pemeringkatan sadar-golongan": competencies are not put in one list;
"kompetensi teknis inti, proses rekayasa, keterampilan pendukung, dan sinyal lain" are told
apart before priority is set (Tabel 1.2), and sheet C-4 of the validated instrument package C
rates a Top-K list per class (Teknis inti / Proses rekayasa / Keterampilan pendukung / Sinyal
lain), all four under one column "Kompetensi (ditampilkan sistem)". Since the researcher's
decision of 2026-11-19 only SKILL_HARD phrases form competencies, so the four classes are read
as follows. This READING IS NOT DECIDED: it is the design of 2026-12-02 (its question 1), and
question 1 of the draft pre-registration
(docs/experiments/drafts/PREREG_priority_score_DRAFT.md). The validators of C-4 did not see a
list of terms under "Keterampilan pendukung"; unless the promotors accept the reading in
writing, the sheet goes back to the validators.

  teknis_inti      a competency whose work is technical (the default class)
  proses_rekayasa  a competency of which at least `min_share` of the postings name, in one of
                   its own hard-skill phrases, a term of an ACTIVE facet of the sourced term
                   list `classes/process_terms_v1.tsv` (planning and method, review,
                   documentation, version control, coordination). From `mixed_band_low` to
                   `min_share` it stays teknis_inti with the mark `golongan_campuran`
  pendukung        NOT competencies: a list of TERMS of the tags `support_tags` with their
                   postings, share and lift ("keterampilan pendukung"). By default the tags
                   are SS and WB, so work behaviours ("sikap kerja") are listed here too,
                   although the proposal names them apart (§2.7: "keterampilan pendukung, dan
                   sikap kerja"); `support_tags=("SS",)` leaves them out. Where they belong is
                   part of question 1
  sinyal_lain      NOT competencies: the general duties held back from the working list, the
                   families the REUSED cluster audit gave the group status
                   `penampung_proses_penunjang` (excluded there, not by this rule; whether a
                   coherent process family should become a proses_rekayasa competency is the
                   design's question 9, open), and (once D1-D3 run in the chain) experience
                   and credential requirements. A held-back general duty is listed here and
                   never in a competency class

The facets testing, deployment and maintenance are in the list but OFF by default (the
researcher's decision is open; question 2); every output reports what each of them, and each
facet that is on, would move.

The class is a LABEL. It never blocks, raises or lowers a status (`competency.contract.decide`
takes no class; a test holds it), and KKNI is not read here. The rule is general: the term list
and every threshold are settings (`ClassConfig`), and the list with its quoted sources is a
versioned file, so another institution can replace it with its own.

    python -m competency.classes --run DATA/competency/runs/<tag>

writes `<run>/classes.json` (a side file: the run's own files are read, never changed).
`competency.pipeline --classes` writes the same side file at the end of a run and its counts
into report.json under "classes" (switch OFF by default; off, nothing is added and
competencies.json is unchanged); `competency.profile.build` carries the side file into the
profile.

Nothing this module prints is a finding: the phrases come from an extractor whose accuracy has
not been measured, the list is a draft nobody has reviewed, and the corpus is the postings
collected so far.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from . import WORKING_STATUSES

CLASSES_VERSION = "classes-v1"
FILE_NAME = "classes.json"
REPO_ROOT = Path(__file__).resolve().parents[1]
GS_DIR = REPO_ROOT / "DATA" / "gold_standard"
TERMS_DIR = Path(__file__).resolve().parent / "classes"
TERMS_FILE = TERMS_DIR / "process_terms_v1.tsv"

CORE, PROCESS, SUPPORT, OTHER = "teknis_inti", "proses_rekayasa", "pendukung", "sinyal_lain"
COMPETENCY_CLASSES = (CORE, PROCESS)
CLASSES = (CORE, PROCESS, SUPPORT, OTHER)
# the words of sheet C-4 of instrument package C v3.0, as printed
CLASS_LABEL = {CORE: "Teknis inti", PROCESS: "Proses rekayasa",
               SUPPORT: "Keterampilan pendukung", OTHER: "Sinyal lain"}
MIXED = "golongan_campuran"
GENERAL_DUTY = "tugas_umum"
SUPPORT_PROCESS_STATUS = "penampung_proses_penunjang"
GENERAL_DUTY_BLOCKER = "statement_too_general"
FACETS = ("planning_method", "review", "documentation", "version_control", "coordination",
          "testing", "deployment", "maintenance")
PROCESS_KIND, NOT_PROCESS_KIND = "process", "not_process"
POS_ANY, POS_VERB = "any", "verb"
COORD = {"and", "or", "dan", "atau", "serta", ","}
NOTICE = ("ENGINEERING OUTPUT on the postings collected so far: the class reads phrases from an "
          "extractor whose accuracy has not been measured, through a DRAFT term list nobody has "
          "reviewed. A class is a label; it changes no status and orders nothing by itself. "
          "Not a finding.")


class TermListError(ValueError):
    """A term list that must not be used as it is."""


@dataclass(frozen=True)
class ClassConfig:
    terms_file: str = TERMS_FILE.name
    # the narrow reading of "proses rekayasa" (design 2026-12-02, recommended); a facet in
    # neither tuple is refused by the loader
    facets_on: tuple = ("planning_method", "review", "documentation", "version_control",
                        "coordination")
    facets_off: tuple = ("testing", "deployment", "maintenance")
    # the share of a competency's postings that must name an active term (the convention of
    # grouping-v2.4: a family is one work when at least half its postings name it)
    min_share: float = 0.5
    # from this share up to min_share: teknis_inti with the mark golongan_campuran
    mixed_band_low: float = 0.25
    # a row of position "verb" matches the phrase's first word, or a word right after a
    # coordinating word or a comma among its first `verb_window` words
    verb_window: int = 6
    # single words that never decide on their own (the loader refuses them as a row)
    ambiguous_words: tuple = ("process", "proses", "standard", "standar", "quality",
                              "kualitas", "mutu", "plan", "planning", "perencanaan",
                              "project", "proyek", "team", "tim", "management", "manajemen",
                              "communication", "komunikasi", "support", "work", "kerja")
    # which held-back competencies are general duties: "only_blocker" = held back for being
    # too general and for nothing else (the rule of the dashboard's "Tugas umum" list)
    general_duty_rule: str = "only_blocker"
    # the list "keterampilan pendukung": these tags, at least this many postings, at most
    # this many terms per tag, most postings first
    support_tags: tuple = ("SS", "WB")
    support_min_postings: int = 5
    support_top_n: int = 60
    version: str = CLASSES_VERSION


# ------------------------------------------------------------------ the term list
@dataclass(frozen=True)
class Term:
    term: str
    tokens: tuple
    language: str
    facet: str
    kind: str
    position: str
    source: str
    note: str = ""


def tokens_of(text: str, keep_commas: bool = False) -> list[str]:
    """Lower case, runs of letters and digits (and commas when asked), a plural "s" removed:
    "Code Reviews" -> ["code", "review"]; "CI/CD" -> ["ci", "cd"]."""
    raw = re.findall(r"[0-9a-zà-ÿ]+|,", str(text).lower())
    return [t if t == "," else _singular(t) for t in raw if keep_commas or t != ","]


def _singular(t: str) -> str:
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("sses"):
        return t[:-2]
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_terms(path: Path | None = None, cfg: ClassConfig | None = None) -> list[Term]:
    """Refused: a missing column, an empty source, an unknown facet, kind or position, a
    facet the configuration neither switches on nor off, a duplicate term, an ambiguous single
    word as a process row, a verb row of more than one word."""
    cfg = cfg or ClassConfig()
    path = Path(path) if path else TERMS_DIR / cfg.terms_file
    lines = [ln for ln in path.read_text(encoding="utf-8-sig").splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    rows = list(csv.DictReader(lines, delimiter="\t"))
    need = ("term", "language", "facet", "kind", "position", "source", "note")
    if not rows or any(k not in rows[0] for k in need):
        raise TermListError(f"{path.name}: columns {need} expected")
    known = set(cfg.facets_on) | set(cfg.facets_off)
    ambiguous = {_singular(w) for w in cfg.ambiguous_words}
    seen: set = set()
    out = []
    for i, r in enumerate(rows, 2):
        r = {k: (v or "").strip() for k, v in r.items()}
        toks = tuple(tokens_of(r["term"]))
        where = f"{path.name} row {i} ({r['term']!r})"
        if not toks:
            raise TermListError(f"{where}: empty term")
        if not r["source"]:
            raise TermListError(f"{where}: every row needs a source (see SOURCES.md)")
        if r["language"] not in ("en", "id"):
            raise TermListError(f"{where}: language must be en or id")
        if r["kind"] not in (PROCESS_KIND, NOT_PROCESS_KIND):
            raise TermListError(f"{where}: kind must be process or not_process")
        if r["position"] not in (POS_ANY, POS_VERB):
            raise TermListError(f"{where}: position must be any or verb")
        if r["kind"] == PROCESS_KIND and r["facet"] not in known:
            raise TermListError(f"{where}: facet {r['facet']!r} is neither switched on nor off "
                                f"in the configuration")
        if r["position"] == POS_VERB and len(toks) != 1:
            raise TermListError(f"{where}: a verb row is one word")
        if r["kind"] == PROCESS_KIND and len(toks) == 1 and toks[0] in ambiguous:
            raise TermListError(f"{where}: {toks[0]!r} is ambiguous on its own and can never "
                                f"decide; write the longer term")
        key = (toks, r["position"])
        if key in seen:
            raise TermListError(f"{where}: duplicate term")
        seen.add(key)
        out.append(Term(r["term"].lower(), toks, r["language"],
                        r["facet"] if r["kind"] == PROCESS_KIND else "-", r["kind"],
                        r["position"], r["source"], r["note"]))
    return out


class Matcher:
    """Finds the terms of a phrase: every occurrence, then the longest wins where two
    overlap, so a not_process row blocks the shorter process term inside it."""

    def __init__(self, terms: Sequence[Term], cfg: ClassConfig):
        self.cfg = cfg
        self.by_first: dict[str, list[Term]] = defaultdict(list)
        for t in terms:
            self.by_first[t.tokens[0]].append(t)
        self._cache: dict[str, tuple] = {}

    def _verb_slot(self, toks_c: list[str], i: int) -> bool:
        if i == 0:
            return True
        return i <= self.cfg.verb_window and toks_c[i - 1] in COORD

    def match(self, phrase: str) -> tuple:
        """((term, facet, kind), ...) accepted for the phrase, process and not_process."""
        hit = self._cache.get(phrase)
        if hit is not None:
            return hit
        toks_c = tokens_of(phrase, keep_commas=True)
        idx = [i for i, t in enumerate(toks_c) if t != ","]
        toks = [toks_c[i] for i in idx]
        cands = []
        for s, tok in enumerate(toks):
            for t in self.by_first.get(tok, ()):
                n = len(t.tokens)
                if tuple(toks[s:s + n]) != t.tokens:
                    continue
                if t.position == POS_VERB and not self._verb_slot(toks_c, idx[s]):
                    continue
                cands.append((-n, s, t))
        taken: set[int] = set()
        accepted = []
        for neg_n, s, t in sorted(cands, key=lambda c: (c[0], c[1], c[2].term)):
            span = set(range(s, s - neg_n))
            if span & taken:
                continue
            taken |= span
            accepted.append((t.term, t.facet, t.kind))
        hit = tuple(accepted)
        self._cache[phrase] = hit
        return hit

    def ambiguous_only(self, phrase: str, matched: tuple) -> bool:
        if any(k == PROCESS_KIND for _t, _f, k in matched):
            return False
        amb = {_singular(w) for w in self.cfg.ambiguous_words}
        return bool(set(tokens_of(phrase)) & amb)


# ------------------------------------------------------------------ one competency
def _is_general_duty(c: Mapping, cfg: ClassConfig) -> bool:
    blockers = (c.get("contract") or {}).get("blockers") or []
    if cfg.general_duty_rule == "only_blocker":
        return blockers == [GENERAL_DUTY_BLOCKER]
    if cfg.general_duty_rule == "any_blocker":
        return GENERAL_DUTY_BLOCKER in blockers
    raise ValueError(f"unknown general_duty_rule {cfg.general_duty_rule!r}")


def _decide(share: float, cfg: ClassConfig) -> tuple[str, str | None]:
    if share >= cfg.min_share:
        return PROCESS, None
    if share >= cfg.mixed_band_low:
        return CORE, MIXED
    return CORE, None


def classify(c: Mapping, units: Iterable[tuple[str, str]], matcher: Matcher,
             cfg: ClassConfig) -> dict:
    """The class record of one competency. `units`: (posting id, hard-skill phrase) of its
    evidence. The share is over the postings of those units."""
    facets_by_posting: dict[str, set] = defaultdict(set)
    ambiguous_postings: set = set()
    term_postings: dict[tuple, set] = defaultdict(set)
    postings: set = set()
    for pid, text in units:
        postings.add(pid)
        m = matcher.match(text)
        for term, facet, kind in m:
            if kind == PROCESS_KIND:
                facets_by_posting[pid].add(facet)
                term_postings[(term, facet)].add(pid)
        if matcher.ambiguous_only(text, m):
            ambiguous_postings.add(pid)
    n = len(postings)
    on = set(cfg.facets_on)

    def share_with(active: set) -> float:
        if not n:
            return 0.0
        return sum(1 for fs in facets_by_posting.values() if fs & active) / n

    share = share_with(on)
    cls, mark = _decide(share, cfg)
    facet_shares = {f: round(share_with({f}), 4) for f in FACETS
                    if any(f in fs for fs in facets_by_posting.values())}
    # what each switch would do to THIS competency: an off facet switched on, an on facet off
    moves = {}
    for f in cfg.facets_off:
        s = share_with(on | {f})
        c2, m2 = _decide(s, cfg)
        if (c2, m2) != (cls, mark):
            moves[f"{f}=on"] = {"class": c2, "mark": m2, "share": round(s, 4)}
    for f in cfg.facets_on:
        s = share_with(on - {f})
        c2, m2 = _decide(s, cfg)
        if (c2, m2) != (cls, mark):
            moves[f"{f}=off"] = {"class": c2, "mark": m2, "share": round(s, 4)}
    s_all = share_with(on | set(cfg.facets_off))
    all_on = _decide(s_all, cfg)
    general = _is_general_duty(c, cfg)
    terms = sorted(term_postings.items(), key=lambda kv: (-len(kv[1]), kv[0][0]))
    return {
        "class": OTHER if general else cls,
        "content_class": cls,
        "mark": mark,
        "general_duty": general,
        "class_share": round(share, 4),
        "n_postings_read": n,
        "facet_shares": facet_shares,
        "class_terms": [{"term": t, "facet": f, "active": f in on, "n_postings": len(ps)}
                        for (t, f), ps in terms[:8]],
        "ambiguous_only_share": round(len(ambiguous_postings) / n, 4) if n else 0.0,
        "would_change_with": moves,
        "with_every_facet_on": {"class": all_on[0], "mark": all_on[1], "share": round(s_all, 4)},
    }


# ------------------------------------------------------------------ the two lists
def support_list(rows: Iterable[Sequence], n_run_postings: int, working_postings: set,
                 comps: Sequence[Mapping], cfg: ClassConfig) -> dict:
    """"Keterampilan pendukung": soft-skill and work-behaviour TERMS, never statements.
    rows: (posting id, tag, key, text). Share of the run's postings; lift = share among the
    postings of the working list over the share among all postings."""
    by_key: dict[tuple, set] = defaultdict(set)
    forms: dict[tuple, Counter] = defaultdict(Counter)
    for pid, tag, key, text in rows:
        if tag not in cfg.support_tags:
            continue
        k = (tag, str(key or text).lower())
        by_key[k].add(str(pid))
        forms[k][str(text)] += 1
    listed: dict[tuple, int] = Counter()
    field = {"SS": "soft_skills", "WB": "work_behaviours"}
    for c in comps:
        if (c.get("contract") or {}).get("status") not in WORKING_STATUSES:
            continue
        for tag, f in field.items():
            for t in (c.get("evidence") or {}).get(f) or []:
                listed[(tag, str(t.get("text", "")).lower())] += 1
    n_work = len(working_postings)
    out = {}
    for tag in cfg.support_tags:
        items = []
        for (tg, key), ps in by_key.items():
            if tg != tag or len(ps) < cfg.support_min_postings:
                continue
            share = len(ps) / n_run_postings if n_run_postings else 0.0
            share_w = len(ps & working_postings) / n_work if n_work else 0.0
            items.append({"term": forms[(tg, key)].most_common(1)[0][0], "key": key, "tag": tg,
                          "kind": "keterampilan_lunak" if tg == "SS" else "sikap_kerja",
                          "n_postings": len(ps), "share_of_postings": round(share, 4),
                          "share_in_postings_of_the_working_list": round(share_w, 4),
                          "lift": round(share_w / share, 3) if share else None,
                          "n_working_competencies_listing_it": listed.get((tg, key), 0)})
        items.sort(key=lambda x: (-x["n_postings"], x["key"]))
        out[tag] = items[:cfg.support_top_n]
    merged = sorted((x for xs in out.values() for x in xs),
                    key=lambda x: (-x["n_postings"], x["tag"], x["key"]))
    return {"rule": f"soft-skill and work-behaviour terms ({', '.join(cfg.support_tags)}) named by "
                    f"at least {cfg.support_min_postings} postings, at most {cfg.support_top_n} "
                    f"per tag, most postings first (then the tag and the term); terms, never "
                    f"competency statements",
            "n_postings_of_the_run": n_run_postings,
            "n_postings_of_the_working_list": n_work, "terms": merged}


def other_signals(comps: Sequence[Mapping], groups: Sequence[Mapping], cfg: ClassConfig,
                  n_members: int = 6, *, matcher: Matcher | None = None,
                  unit_of: Mapping[str, tuple] | None = None) -> dict:
    """The list "sinyal lain". Orders: general duties by postings, then id; support-process
    families by postings, then group id. Each family is also read by THIS rule (the term list
    on its own phrases), so the researcher sees which of them the process class would take."""
    duties = [c for c in comps if _is_general_duty(c, cfg)]
    duties.sort(key=lambda c: (-c.get("n_postings", 0), c["competency_id"]))
    fams = [g for g in groups if g.get("status") == SUPPORT_PROCESS_STATUS]
    fams.sort(key=lambda g: (-g.get("n_postings", 0), g.get("group_id", "")))

    def by_terms(g: Mapping) -> dict | None:
        if matcher is None or unit_of is None:
            return None
        units = [unit_of[e] for e in g.get("evidence_ids") or [] if e in unit_of]
        rec = classify({}, units, matcher, cfg)
        return {"class": rec["content_class"], "mark": rec["mark"],
                "class_share": rec["class_share"], "n_postings_read": rec["n_postings_read"],
                "terms": [t["term"] for t in rec["class_terms"][:4]]}
    fam_items = [{"group_id": g.get("group_id"), "label": g.get("label", ""),
                  "n_postings": g.get("n_postings"),
                  "members": [m.get("text", "") for m in (g.get("members") or [])[:n_members]],
                  "by_the_term_list": by_terms(g)} for g in fams]
    return {
        "general_duties": {
            "rule": "held back from the working list for being too general"
                    + (" and for nothing else" if cfg.general_duty_rule == "only_blocker" else ""),
            "items": [{"competency_id": c["competency_id"],
                       "duty": (c.get("statement") or {}).get("text", ""),
                       "n_postings": c.get("n_postings"),
                       "n_posting_groups": c.get("n_posting_groups"),
                       "status": (c.get("contract") or {}).get("status")} for c in duties]},
        "support_process_families": {
            "rule": f"groups with the status {SUPPORT_PROCESS_STATUS}; they never became "
                    f"competencies",
            "excluded_by": f"the REUSED cluster validity audit (pipeline_scientific_audits.py, "
                           f"group status {SUPPORT_PROCESS_STATUS}), NOT by {cfg.version}",
            "open_question": "whether a coherent process family should become a competency of "
                             "the class proses_rekayasa, the status being kept for true "
                             "catch-alls (design of 2026-12-02, question 9). That would change "
                             "group statuses and so the next run; it is not built and waits "
                             "for the researcher",
            "n_proses_rekayasa_by_the_term_list": sum(
                1 for f in fam_items if (f["by_the_term_list"] or {}).get("class") == PROCESS),
            "items": fam_items},
        "experience_and_credential": {
            "available": False,
            "reason": "D1-D3 (fivetag.typing_d), which give the classes EXPERIENCE and CREDENTIAL, "
                      "do not run in the chain that made this run; the list stays empty until "
                      "they do"}}


# ------------------------------------------------------------------ the whole run
def compute(comps: Sequence[Mapping], unit_rows: Iterable[Sequence], groups: Sequence[Mapping],
            n_run_postings: int, cfg: ClassConfig | None = None, *,
            terms: Sequence[Term] | None = None, support_rows: Iterable[Sequence] = ()) -> dict:
    """unit_rows: (evidence id, posting id, hard-skill phrase); support_rows: (posting id, tag,
    key, text) of the soft-skill and work-behaviour evidence."""
    cfg = cfg or ClassConfig()
    terms = list(terms) if terms is not None else load_terms(cfg=cfg)
    matcher = Matcher(terms, cfg)
    unit_of = {str(e): (str(p), str(t)) for e, p, t in unit_rows}
    records, working_postings = {}, set()
    for c in comps:
        units = [unit_of[e] for e in (c.get("evidence") or {}).get("evidence_ids", [])
                 if e in unit_of]
        records[c["competency_id"]] = classify(c, units, matcher, cfg)
        if (c.get("contract") or {}).get("status") in WORKING_STATUSES:
            working_postings |= {p for p, _t in units}
    return {"version": cfg.version, "notice": NOTICE, "config": asdict(cfg),
            "rule": rule_text(cfg), "labels": CLASS_LABEL,
            "terms_file": {"name": cfg.terms_file, "n_rows": len(terms),
                           "by_facet": dict(Counter(t.facet for t in terms)),
                           "by_language": dict(Counter(t.language for t in terms))},
            "competencies": records,
            "summary": summarise(comps, records, cfg),
            SUPPORT: support_list(support_rows, n_run_postings, working_postings, comps, cfg),
            OTHER: other_signals(comps, groups, cfg, matcher=matcher, unit_of=unit_of)}


def rule_text(cfg: ClassConfig) -> str:
    return (f"a competency is {PROCESS} when at least {cfg.min_share:.0%} of its postings name, "
            f"in one of its own hard-skill phrases, a term of an active facet "
            f"({', '.join(cfg.facets_on)}); from {cfg.mixed_band_low:.0%} it stays {CORE} with "
            f"the mark {MIXED}; a general duty held back from the working list is {OTHER}. "
            f"Facets off (reported only): {', '.join(cfg.facets_off) or 'none'}. The class is a "
            f"label: it changes no status")


def summarise(comps: Sequence[Mapping], records: Mapping[str, dict], cfg: ClassConfig,
              n_examples: int = 12) -> dict:
    by = {c["competency_id"]: c for c in comps}
    work = [cid for cid, c in by.items()
            if (c.get("contract") or {}).get("status") in WORKING_STATUSES]

    def counts(ids):
        out = Counter(records[i]["class"] for i in ids)
        return {k: out.get(k, 0) for k in (CORE, PROCESS, OTHER)} | {
            MIXED: sum(1 for i in ids if records[i]["mark"] == MIXED)}

    switches = {}
    keys = [f"{f}=on" for f in cfg.facets_off] + [f"{f}=off" for f in cfg.facets_on]
    for key in keys:
        moved = [i for i in work if key in records[i]["would_change_with"]
                 and records[i]["class"] != OTHER]
        to_process = [i for i in moved
                      if records[i]["would_change_with"][key]["class"] == PROCESS
                      and records[i]["content_class"] != PROCESS]
        to_core = [i for i in moved
                   if records[i]["would_change_with"][key]["class"] == CORE
                   and records[i]["content_class"] == PROCESS]
        switches[key] = {
            "n_working_list_into_proses_rekayasa": len(to_process),
            "n_working_list_out_of_proses_rekayasa": len(to_core),
            "n_working_list_whose_mark_changes": len(moved) - len(to_process) - len(to_core),
            "examples": [_example(by[i], records[i], key)
                         for i in sorted(to_process + to_core,
                                         key=lambda i: (-by[i].get("n_postings", 0), i))[:n_examples]]}
    every_on = [i for i in work if records[i]["class"] != OTHER
                and records[i]["with_every_facet_on"]["class"] == PROCESS]
    mixed = sorted((i for i in work if records[i]["mark"] == MIXED),
                   key=lambda i: (-by[i].get("n_postings", 0), i))
    ambiguous = sorted((i for i in work if records[i]["class"] == CORE
                        and records[i]["ambiguous_only_share"] >= cfg.mixed_band_low),
                       key=lambda i: (-by[i].get("n_postings", 0), i))
    return {"all": counts(list(by)), "working_list": counts(work),
            "working_list_statuses": list(WORKING_STATUSES),
            "switches": switches,
            "with_every_facet_on": {"n_working_list_proses_rekayasa": len(every_on)},
            "mixed_examples": [_example(by[i], records[i]) for i in mixed[:n_examples]],
            "ambiguous_word_only": {
                "rule": f"teknis_inti competencies of the working list of which at least "
                        f"{cfg.mixed_band_low:.0%} of the postings name an ambiguous single word "
                        f"(never a term) and no term",
                "n": len(ambiguous),
                "examples": [_example(by[i], records[i]) for i in ambiguous[:n_examples]]},
            "general_duties_moved_to_sinyal_lain": sum(1 for r in records.values()
                                                       if r["general_duty"])}


def _example(c: Mapping, rec: Mapping, key: str | None = None) -> dict:
    out = {"competency_id": c["competency_id"],
           "statement": (c.get("statement") or {}).get("text", ""),
           "n_postings": c.get("n_postings"), "class": rec["class"],
           "class_share": rec["class_share"], "terms": [t["term"] for t in rec["class_terms"][:4]]}
    if key:
        out["with_the_switch"] = rec["would_change_with"].get(key)
    return out


TERMS_KEY = "terms:"


def _raw_sha256(path: Path) -> str:
    """The checksum of a binary file (evidence.parquet), read in pieces."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _hashes(run_dir: Path, terms_file: str | None = None) -> dict:
    """The checksums of everything a class reads: the run's competencies, groups and evidence
    (the phrases), and the term list (under "terms:<file name>")."""
    out = {name: file_sha256(run_dir / name) for name in ("competencies.json", "groups.json")
           if (run_dir / name).is_file()}
    if (run_dir / "evidence.parquet").is_file():
        out["evidence.parquet"] = _raw_sha256(run_dir / "evidence.parquet")
    tf = terms_file or ClassConfig().terms_file
    out[TERMS_KEY + tf] = file_sha256(TERMS_DIR / tf) if (TERMS_DIR / tf).is_file() else None
    return out


def _as_json(obj):
    return json.loads(json.dumps(obj, ensure_ascii=False))


def config_differences(stored: Mapping | None, cfg) -> list[str]:
    """The settings in which a stored configuration (as written to JSON) differs from `cfg`."""
    now = _as_json(asdict(cfg))
    stored = _as_json(dict(stored or {}))
    return sorted(k for k in set(now) | set(stored) if stored.get(k) != now.get(k))


def write(run_dir: Path, cfg: ClassConfig | None = None, *, out_name: str = FILE_NAME) -> dict:
    """Compute the classes of a finished run and write `<run>/classes.json`."""
    import pandas as pd
    run_dir = Path(run_dir).resolve()
    if GS_DIR.resolve() == run_dir or GS_DIR.resolve() in run_dir.parents:
        raise ValueError("classes must not be written under DATA/gold_standard/")
    cfg = cfg or ClassConfig()
    comps = json.loads((run_dir / "competencies.json").read_text(encoding="utf-8"))
    groups = (json.loads((run_dir / "groups.json").read_text(encoding="utf-8"))
              if (run_dir / "groups.json").is_file() else [])
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    ev = pd.read_parquet(run_dir / "evidence.parquet",
                         columns=["evidence_id", "posting_id", "tag", "key", "text"])
    sh = ev[ev["tag"] == "SH"]
    sup = ev[ev["tag"].isin(list(cfg.support_tags))]
    out = compute(comps, zip(sh["evidence_id"], sh["posting_id"].astype(str), sh["text"]),
                  groups, int((report.get("denominators") or {}).get("n_postings") or 0), cfg,
                  support_rows=zip(sup["posting_id"].astype(str), sup["tag"], sup["key"],
                                   sup["text"]))
    out["run"] = run_dir.name
    out["terms_file"]["sha256"] = file_sha256(TERMS_DIR / cfg.terms_file)
    out["computed_from"] = _hashes(run_dir, cfg.terms_file)
    (run_dir / out_name).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    return out


def load(run_dir: Path) -> dict | None:
    f = Path(run_dir) / FILE_NAME
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def staleness(side: Mapping, run_dir: Path, cfg: ClassConfig | None = None) -> str | None:
    """Why a side file is not this run's current one (None when it is): a file it was
    computed from has changed (competencies, groups, evidence or the term list it names; a
    checksum it lacks counts as changed), or it was written with another configuration than
    `cfg` (the default), so an ablation file or one of an older default is never read as the
    run's classes."""
    stored = side.get("computed_from") or {}
    if not stored:
        return "it records no checksum of the files it was computed from"
    terms_file = (side.get("config") or {}).get("terms_file")
    now = _hashes(Path(run_dir), terms_file)
    changed = sorted(k for k in set(stored) | set(now) if stored.get(k) != now.get(k))
    reasons = [f"computed from other versions of {', '.join(changed)}"] if changed else []
    if side.get("config") is not None:
        diff = config_differences(side["config"], cfg or ClassConfig())
        if diff:
            reasons.append(f"written with another configuration than the current default "
                           f"({', '.join(diff)})")
    return "; ".join(reasons) or None


def config_from(stored: Mapping | None) -> ClassConfig:
    """The ClassConfig a side file was written with (unknown keys dropped)."""
    from dataclasses import fields
    known = {f.name for f in fields(ClassConfig)}
    vals = {k: (tuple(v) if isinstance(v, list) else v) for k, v in (stored or {}).items()
            if k in known}
    return replace(ClassConfig(), **vals)


def main(argv=None) -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d = ClassConfig()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--facet-on", action="append", default=[], choices=FACETS,
                    help="switch a facet on (repeatable); an ablation, see summary.switches")
    ap.add_argument("--facet-off", action="append", default=[], choices=FACETS)
    ap.add_argument("--min-share", type=float, default=d.min_share)
    ap.add_argument("--out-name", default=None,
                    help="another file name, so the run's side file is kept")
    a = ap.parse_args(argv)
    on = [f for f in (*d.facets_on, *a.facet_on) if f not in a.facet_off]
    on = list(dict.fromkeys(on))
    off = [f for f in FACETS if f not in on]
    cfg = replace(d, facets_on=tuple(on), facets_off=tuple(off), min_share=a.min_share)
    if (a.facet_on or a.facet_off or a.min_share != d.min_share) and not a.out_name:
        ap.error("a setting other than the default is an ablation: give --out-name")
    out = write(Path(a.run), cfg, out_name=a.out_name or FILE_NAME)
    print(json.dumps({"written": a.out_name or FILE_NAME, "version": out["version"],
                      "run": out["run"], "notice": out["notice"], "rule": out["rule"],
                      "summary": {k: out["summary"][k] for k in (
                          "all", "working_list", "with_every_facet_on",
                          "general_duties_moved_to_sinyal_lain")},
                      "switches": {k: {kk: vv for kk, vv in v.items() if kk != "examples"}
                                   for k, v in out["summary"]["switches"].items()},
                      "n_support_terms": len(out[SUPPORT]["terms"]),
                      "n_general_duties": len(out[OTHER]["general_duties"]["items"]),
                      "n_support_process_families": len(
                          out[OTHER]["support_process_families"]["items"])},
                     indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
