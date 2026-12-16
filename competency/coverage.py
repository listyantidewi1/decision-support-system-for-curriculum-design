"""Coverage audit: is a competency already in the reference documents? (proposal §3.3.5)

Two kinds of reference are compared with the same method:

  official references   the SKKNI unit titles in `DATA/master_skkni/json/skkni.json`
  a curriculum document any text or PDF a school uploads (parsed by the existing
                        `curriculum_coverage.parse_curriculum_text` / `_pdf`)

For every competency the audit PROPOSES one of the four statuses of the
proposal and shows the reference units it rests on:

  tercakup_jelas      a reference unit says nearly the same thing
  tercakup_sebagian   a reference unit is related but does not say the same
  belum_tercakup      nothing close
  masukan_pembaruan   not covered, AND the competency's evidence is strong
                      enough to be worth an expert's time ("berpotensi menjadi
                      masukan pembaruan"); which statuses count as strong enough
                      is the switch `update_input_from` (below)

The proposal is explicit that this status "tidak ditentukan oleh model secara
sepihak, melainkan melalui evidence package dan validasi ahli". So every result
is marked `proposed` and `validated_by_expert: false`, and the nearest units
are listed with their similarity for the expert to judge.

Method: cosine similarity between sentence embeddings of the competency (its
statement and most frequent phrases) and of each reference unit, with a
multilingual model because statements and references mix Indonesian and
English. The two thresholds are the ones the pre-approval coverage module
used (0.65, 0.45). They are STARTING VALUES and have not been calibrated
against expert judgements.

coverage-v2 (2026-12-03) lets a second OFFICIAL reference stand beside SKKNI: the Spektrum
Keahlian with the national Capaian Pembelajaran (`competency.reference`,
`competency.reference_coverage`). It adds two switches to the method, both OFF by default,
so that with the defaults every figure is the one coverage-v1 gave:

  text_source   "rule" (v1): the rule statement and its five most frequent phrases.
                "formulated_first": the accepted Indonesian statement of the competency
                where it has one (the references are Indonesian), else the v1 text; the
                result says which text was compared.
  match_on      "element" (v1): the whole text of a reference unit.
                "sentence": the best of the unit's parts (its title, each sentence or
                semicolon part of its text); the result names the part that matched.

Two more switches were added the same day after an independent review of the first
rehearsal on the national CP (both OFF by default, so SKKNI is still audited as in v1):

  capability_rule     (`capability-part-v1`) "tercakup jelas" must rest on a part of the
                      unit that STATES A CAPABILITY: a verb of the verb table with a word
                      after it that is its object. A title ("Pemrograman gim") names a
                      topic and a verbless part lists content: either can give at most
                      "tercakup sebagian". With the rule on, the entry also names the part
                      that states a capability and how close it is (`capability_match`).
  update_input_from   which competencies an official reference may propose as
                      "masukan pembaruan" when nothing covers them. "working_list" (v1):
                      any competency of the working list. "kandidat_tinjauan": only one
                      whose contract status is "kandidat tinjauan" or higher, i.e. whose
                      evidence the contract calls strong enough; an uncovered competency
                      below that is "belum tercakup". Whether it is input for revising a
                      national reference is the expert's judgement (sheet C-2, item M5).

Coverage is never read by `contract.decide` or by an order, and KKNI plays no part in it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

from . import STATUS_CANDIDATE, STATUS_RANK, WORKING_STATUSES
from .grouping import MULTILINGUAL_EMBEDDER

REPO_ROOT = Path(__file__).resolve().parents[1]
SKKNI_JSON = REPO_ROOT / "DATA" / "master_skkni" / "json" / "skkni.json"

COVERED, PARTIAL, MISSING, UPDATE_INPUT = ("tercakup_jelas", "tercakup_sebagian",
                                           "belum_tercakup", "masukan_pembaruan")
COVERAGE_STATUSES = (COVERED, PARTIAL, MISSING, UPDATE_INPUT)
TEXT_RULE, TEXT_FORMULATED_FIRST = "rule", "formulated_first"
TEXT_SOURCES = (TEXT_RULE, TEXT_FORMULATED_FIRST)
MATCH_ELEMENT, MATCH_SENTENCE = "element", "sentence"
MATCH_MODES = (MATCH_ELEMENT, MATCH_SENTENCE)
# which text of a competency was compared
USED_RULE, USED_FORMULATED = "pernyataan aturan dan frasa lowongan", "rumusan Indonesia"
CAPABILITY_RULE = "capability-part-v2"     # v2 (2026-12-17): Indonesian di- passives
UPDATE_FROM_WORKING_LIST, UPDATE_FROM_CANDIDATE = "working_list", STATUS_CANDIDATE
UPDATE_INPUT_RULES = (UPDATE_FROM_WORKING_LIST, UPDATE_FROM_CANDIDATE)


@dataclass(frozen=True)
class CoverageConfig:
    covered_at: float = 0.65
    partial_at: float = 0.45
    embedder_model: str = MULTILINGUAL_EMBEDDER
    top_matches: int = 3
    thresholds_status: str = "starting values, not calibrated against expert judgement"
    # the switches of coverage-v2; at these defaults the figures are those of coverage-v1
    text_source: str = TEXT_RULE
    match_on: str = MATCH_ELEMENT
    capability_rule: bool = False
    update_input_from: str = UPDATE_FROM_WORKING_LIST
    version: str = "coverage-v2"

    def __post_init__(self):
        if self.text_source not in TEXT_SOURCES:
            raise ValueError(f"text_source must be one of {TEXT_SOURCES}")
        if self.match_on not in MATCH_MODES:
            raise ValueError(f"match_on must be one of {MATCH_MODES}")
        if self.update_input_from not in UPDATE_INPUT_RULES:
            raise ValueError(f"update_input_from must be one of {UPDATE_INPUT_RULES}")


def proposes_update_input(contract_status: str | None, rule: str = UPDATE_FROM_WORKING_LIST
                          ) -> bool:
    """May an uncovered competency with this contract status be proposed as 'masukan
    pembaruan' of an official reference? (switch `update_input_from`)"""
    if rule == UPDATE_FROM_WORKING_LIST:
        return contract_status in WORKING_STATUSES
    return STATUS_RANK.get(contract_status, -1) >= STATUS_RANK[STATUS_CANDIDATE]


# words that are not an object: a verb of the table is followed by one of these only when
# no object follows ("menyusun dan memecahkan masalah" has one, "Merancang, mengembangkan," not)
_FUNCTION_WORDS = frozenset({
    "dan", "atau", "serta", "yang", "untuk", "dengan", "di", "ke", "dari", "pada", "dalam",
    "secara", "sesuai", "agar", "oleh", "bagi", "tentang", "terhadap", "itu", "ini",
    "and", "or", "the", "a", "an", "of", "to", "for", "in", "on", "with", "by", "at", "as",
    "into", "from"})
_TOKEN = re.compile(r"[a-z][a-z\-]*")


@lru_cache(maxsize=1)
def _passives() -> frozenset:
    """The di- forms of the Indonesian me- verbs of the verb table (mengembangkan ->
    dikembangkan, menyusun -> disusun, menulis -> ditulis). The prefix hides the first
    letter of some roots, so every root the rules of the prefix allow is listed; a form no
    text uses does no harm."""
    from .statement import VERB_INFO
    out = set()
    for v in VERB_INFO:
        if not v.startswith("me") or " " in v:
            continue
        roots = {v[2:]}                                        # melatih -> latih
        if v.startswith("meng"):
            roots |= {v[4:], "k" + v[4:]}                       # menguji, mengembangkan
        if v.startswith("menge"):
            roots.add(v[5:])                                    # mengecek -> cek
        if v.startswith("meny"):
            roots.add("s" + v[4:])                              # menyusun -> susun
        if v.startswith("men"):
            roots |= {v[3:], "t" + v[3:]}                       # mendesain, menulis
        if v.startswith("mem"):
            roots |= {v[3:], "p" + v[3:]}                       # membuat, memecahkan
        out |= {"di" + r for r in roots if len(r) > 2}
    return frozenset(out)


def states_capability(text: str, passives: bool = True) -> bool:
    """(capability-part-v2) Does this part of a reference text state a capability? It does
    when it holds a verb of the verb table (`competency/verbs/bloom_verbs_v2.tsv`, English or
    Indonesian) followed by at least one word that is neither a verb of the table nor a
    function word: the verb's object. "menganalisis perangkat keras komputer" does;
    "Pemrograman gim" (a topic label) and "Meliputi konsep ..." (a content list) do not.
    An Indonesian passive of such a verb counts too, with its object before or after it, as
    the passive is written ("perangkat lunak dikembangkan", "disusun rencana pengujian");
    `passives=False` gives v1 back, which read none.
    The verb table is the one the statements are read with; it is not tuned here."""
    from .statement import VERB_INFO
    words = _TOKEN.findall(str(text).lower())
    for i, w in enumerate(words):
        if w in VERB_INFO and any(x not in VERB_INFO and x not in _FUNCTION_WORDS
                                  for x in words[i + 1:]):
            return True
    if passives:
        forms = _passives()
        hits = [w for w in words if w in forms]
        return bool(hits) and any(x not in VERB_INFO and x not in _FUNCTION_WORDS
                                  and x not in forms for x in words)
    return False


def capability_flag(segment: Mapping) -> bool:
    """A part carries its own flag when its reference set it (a CP element marks only the
    parts of its outcome); otherwise a title never states a capability and any other part
    does when `states_capability` says so."""
    if "capability" in segment:
        return bool(segment["capability"])
    return not segment.get("title") and states_capability(segment.get("text", ""))


def load_skkni_units(path: Path = SKKNI_JSON) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    units = []
    for domain, rows in data.items():
        for r in rows if isinstance(rows, list) else []:
            # 8 of the 15 domains store the title only as 'unit_title_en': until 2026-11-22 they
            # were skipped, so the audit read 156 of the 446 units (found while documenting the
            # method; EXP-039)
            title = (r.get("unit_title") or r.get("unit_title_en") or "").strip()
            if title:
                units.append({"ref_id": r.get("unit_code") or f"{domain}:{len(units)}",
                              "title": title, "text": title, "group": domain})
    return units


def units_from_curriculum_text(text: str) -> list[dict]:
    """Sections of an uploaded curriculum, as reference units."""
    from curriculum_coverage import parse_curriculum_text
    return [{"ref_id": s.section_id, "title": s.title, "text": s.text, "group": "curriculum"}
            for s in parse_curriculum_text(text)]


def units_from_curriculum_pdf(pdf_bytes: bytes) -> list[dict]:
    from curriculum_coverage import parse_curriculum_pdf
    return [{"ref_id": s.section_id, "title": s.title, "text": s.text, "group": "curriculum"}
            for s in parse_curriculum_pdf(pdf_bytes)]


def _embedder(model_name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def competency_text(c: dict) -> str:
    return c["statement"]["text"] + ". " + "; ".join(
        m["text"] for m in c["evidence"]["members"][:5])


def text_to_compare(c: dict, text_source: str = TEXT_RULE,
                    formulated: Mapping[str, str] | None = None) -> tuple[str, str]:
    """(the text of a competency that is compared, which text that is).
    `formulated`: competency id -> its accepted Indonesian statement."""
    if text_source == TEXT_FORMULATED_FIRST:
        own = ((formulated or {}).get(c.get("competency_id")) or "").strip()
        if own:
            return own, USED_FORMULATED
    return competency_text(c), USED_RULE


def unit_segments(unit: Mapping) -> list[dict]:
    """The parts of a reference unit the sentence rule compares one by one: those the unit
    brings (`segments`, each {"text", "kind"}), else its title and the sentences of its
    text. A unit whose text is its title (an SKKNI unit) has one part."""
    if unit.get("segments"):
        return [dict(s) for s in unit["segments"] if str(s.get("text", "")).strip()]
    from .reference import segments
    parts = segments(unit.get("text", ""))
    title = str(unit.get("title", "")).strip()
    out = [{"text": title, "kind": "judul", "title": True}] if title and title not in parts else []
    return out + [{"text": p, "kind": "kalimat"} for p in parts]


def audit(competencies: Sequence[dict], units: Sequence[dict], reference_name: str,
          cfg: CoverageConfig | None = None, embedder=None, official: bool = True, *,
          formulated: Mapping[str, str] | None = None, details: dict | None = None) -> dict:
    """Adds `c["coverage"][reference_name]` to every competency and returns a
    summary. `official=True` enables the fourth status (input for updating the
    reference); for a school's own curriculum the uncovered ones stay
    `belum_tercakup` and the delta step decides what to propose.

    `formulated`: competency id -> accepted Indonesian statement, read only when
    `cfg.text_source` is "formulated_first". `details`: a dict the caller passes to
    receive the whole table ("similarity": competencies x units, best part of each unit;
    "segment": which part that was; "capability_similarity" and "capability_part": the
    same over the parts that state a capability, -1 where a unit has none, computed in
    sentence mode or when the capability rule is on; "text_used": per competency)."""
    cfg = cfg or CoverageConfig()
    summary = {"reference": reference_name, "n_reference_units": len(units),
               "coverage_version": cfg.version, "thresholds": [cfg.partial_at, cfg.covered_at],
               "thresholds_status": cfg.thresholds_status,
               "text_source": cfg.text_source, "match_on": cfg.match_on,
               "capability_rule": CAPABILITY_RULE if cfg.capability_rule else None,
               "update_input_from": cfg.update_input_from,
               "validated_by_expert": False, "counts": {s: 0 for s in COVERAGE_STATUSES}}
    if not competencies:
        return summary
    if not units:
        for c in competencies:
            c.setdefault("coverage", {})[reference_name] = {
                "proposed": MISSING, "best_similarity": None, "matches": [],
                "validated_by_expert": False, "note": "the reference has no units"}
            summary["counts"][MISSING] += 1
        return summary
    embedder = embedder or _embedder(cfg.embedder_model)
    kw = dict(normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    used = [text_to_compare(c, cfg.text_source, formulated) for c in competencies]
    vec = embedder.encode([t for t, _ in used], **kw)
    by_sentence = cfg.match_on == MATCH_SENTENCE
    import numpy as np
    best_part = None
    # the parts compared: in sentence mode those of each unit, else the unit's whole text
    parts = ([unit_segments(u) or [{"text": u["text"], "kind": "teks"}] for u in units]
             if by_sentence else [[{"text": u["text"], "kind": "teks"}] for u in units])
    flags = ([[capability_flag(s) for s in ps] for ps in parts]
             if by_sentence or cfg.capability_rule else None)
    n_c, n_u = len(competencies), len(units)
    cap = np.full((n_c, n_u), -1.0)
    cap_part = np.full((n_c, n_u), -1, dtype=int)
    if by_sentence:
        flat = [s["text"] for ps in parts for s in ps]
        table = vec @ embedder.encode(flat, **kw).T
        sims = np.empty((n_c, n_u))
        best_part = np.zeros((n_c, n_u), dtype=int)
    else:
        table = vec @ embedder.encode([u["text"] for u in units], **kw).T
        sims = table
    start = 0
    for j, ps in enumerate(parts):
        block = table[:, start:start + len(ps)]
        if by_sentence:
            best_part[:, j] = block.argmax(axis=1)
            sims[:, j] = block.max(axis=1)
        if flags is not None:
            idx = [k for k, f in enumerate(flags[j]) if f]
            if idx:
                sub = block[:, idx]
                cap[:, j] = sub.max(axis=1)
                cap_part[:, j] = np.array(idx)[sub.argmax(axis=1)]
        start += len(ps)
    if details is not None:
        details.update(similarity=sims, segment=best_part,
                       parts=parts if by_sentence else None, text_used=[k for _, k in used],
                       capability_similarity=cap if flags is not None else None,
                       capability_part=cap_part if flags is not None else None,
                       capability_flags=flags)
    for n, (c, row) in enumerate(zip(competencies, sims)):
        order = sorted(range(len(units)), key=lambda i: (-float(row[i]), i))[:cfg.top_matches]
        best = float(row[order[0]])
        # capability-part-v1: "tercakup jelas" only on a part that states a capability
        jc = int(np.argmax(cap[n])) if cfg.capability_rule else None
        clear = float(cap[n, jc]) if cfg.capability_rule else best
        if clear >= cfg.covered_at:
            status = COVERED
        elif best >= cfg.partial_at:
            status = PARTIAL
        elif official and proposes_update_input(c.get("contract", {}).get("status"),
                                                cfg.update_input_from):
            status = UPDATE_INPUT
        else:
            status = MISSING
        matches = []
        for i in order:
            m = {"ref_id": units[i]["ref_id"], "title": units[i]["title"],
                 "group": units[i].get("group", ""), "similarity": round(float(row[i]), 4)}
            if by_sentence:
                k = int(best_part[n, i])
                m.update(matched_text=parts[i][k]["text"], matched_on=parts[i][k].get("kind", ""))
                if cfg.capability_rule:
                    m.update(states_capability=bool(flags[i][k]),
                             capability_similarity=(round(float(cap[n, i]), 4)
                                                    if cap[n, i] > -1 else None))
            m.update(units[i].get("extra") or {})
            matches.append(m)
        entry = {"proposed": status, "best_similarity": round(best, 4), "matches": matches,
                 "validated_by_expert": False}
        if cfg.capability_rule:
            entry["capability_rule"] = CAPABILITY_RULE
            entry["best_capability_similarity"] = round(clear, 4) if clear > -1 else None
            entry["capability_match"] = None
            if clear > -1:
                k = int(cap_part[n, jc])
                cm = {"ref_id": units[jc]["ref_id"], "title": units[jc]["title"],
                      "group": units[jc].get("group", ""), "similarity": round(clear, 4)}
                if by_sentence:
                    cm.update(matched_text=parts[jc][k]["text"],
                              matched_on=parts[jc][k].get("kind", ""))
                cm.update(units[jc].get("extra") or {})
                entry["capability_match"] = cm
        if cfg.text_source != TEXT_RULE:
            entry["text_compared"] = used[n][1]
        c.setdefault("coverage", {})[reference_name] = entry
        summary["counts"][status] += 1
    return summary
