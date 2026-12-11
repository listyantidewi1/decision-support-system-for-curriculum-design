"""Relevance, has_5tag and spans of a sentence: the contradictions an annotator should resolve.

The annotation page never rewrites has_5tag: it is the annotator's own answer (see
`persist_sid` in gold_standard/app.py), so a contradiction stays until the annotator
resolves it. The practice round showed both directions: has_5tag YA with no span
(annotator AI, EXP-063) and spans with has_5tag left blank (annotator AV, EXP-067). The
warning on the sentence itself stopped neither, because it is seen only while the
sentence is open. This module lists every such sentence for the page's sidebar
(`has5-consistency-v1`, the researcher's approval of 2026-12-11). It reports; it never
changes an answer.

Rules, from guideline B v3.0 (AG-RPL-LIMA-v3.0):
- §3.2: every judged sentence answers has_5tag; a NON_RELEVANT sentence is TIDAK.
- §3.3: on a sentence with has_5tag YA, every entity is recorded as a span.
- spans are marked only on RELEVANT sentences (the page's own rule).
A sentence with no relevance answer is not judged yet: that is progress, not a
contradiction, and the progress bar shows it.
"""
from __future__ import annotations

VERSION = "has5-consistency-v1"

MESSAGES = {
    "has5_blank_with_spans": "has_5tag belum dijawab, padahal sudah ada span",
    "has5_blank_nonrel": "has_5tag belum dijawab (kalimat NON_RELEVANT dijawab TIDAK)",
    "has5_blank": "has_5tag belum dijawab",
    "nonrel_with_spans": "NON_RELEVANT, tetapi sudah ada span",
    "nonrel_ya": "NON_RELEVANT, tetapi has_5tag YA",
    "tidak_with_spans": "has_5tag TIDAK, tetapi sudah ada span",
    "ya_without_spans": "has_5tag YA, tetapi belum ada span",
}


def problems(rec: dict | None) -> list[str]:
    """The contradiction codes of one sentence's record (empty when there is none)."""
    rec = rec or {}
    rel = rec.get("relevance") or ""
    if not rel:
        return []
    has5 = rec.get("has_5tag") or ""
    spans = bool(rec.get("spans"))
    out: list[str] = []
    if not has5:
        out.append("has5_blank_with_spans" if spans
                   else "has5_blank_nonrel" if rel == "NON_RELEVANT" else "has5_blank")
    if rel == "NON_RELEVANT":
        if spans:
            out.append("nonrel_with_spans")
        if has5 == "YA":
            out.append("nonrel_ya")
    else:
        if has5 == "TIDAK" and spans:
            out.append("tidak_with_spans")
        if has5 == "YA" and not spans and rel == "RELEVANT":
            out.append("ya_without_spans")
    return out


def issues(sentence_ids, ann: dict, live: dict | None = None) -> list[tuple[int, str, list[str]]]:
    """(number from 1, sentence_id, codes) for each sentence with a contradiction, in the
    sample's order. `live` maps a sentence_id to the answers on screen that are not saved
    yet ({"relevance": ..., "has_5tag": ...}); they take the place of the saved ones."""
    live = live or {}
    out = []
    for no, sid in enumerate(sentence_ids, 1):
        rec = dict(ann.get(sid) or {})
        rec.update(live.get(sid) or {})
        codes = problems(rec)
        if codes:
            out.append((no, sid, codes))
    return out


def describe(codes) -> str:
    return "; ".join(MESSAGES[c] for c in codes)
