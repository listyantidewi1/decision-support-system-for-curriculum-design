"""Form reminders for a span, shown while the annotator marks it (`span-form-checks-v1`).

The researcher asked on 2026-12-11, while the three annotators were still on the practice
split, for a way to tell an annotator live when a rule is broken ("whatever it needs to help
them annotate correctly is worth it now"; "keep the UI clean and user-friendly"). The
practice round (EXP-063, EXP-067) showed form slips of four kinds: a list kept as one span,
a technology kept inside the action, an opening word inside the span, and spans that overlap
without the overlap flag.

Only the FORM of a span is checked, against the wording of guideline B v3.0 rules 6.3, 6.5,
6.8 and 6.9 and Adendum 1. Nothing here judges a label, a missed entity or the relevance of
a sentence: that would put a machine's answer in front of the expert, against §10.1 (no
model output before the annotation is finished), and the agreement figures would then
measure the page. Every finding is a reminder: the span can still be added, because each
rule has legitimate exceptions (verbs that share one object form one span, rule 6.11; a
technology word that is not a product, rule 7.9).

The word lists are the guideline's own: the opening words of rule 6.3; "Experience" and
"Mampu", which Adendum 1 names as opening words; "using" and "menggunakan" from the examples
of rule 6.8, §12 and Adendum 1. The list check is limited to TT, KN and WB, the labels whose
lists the guideline splits (§12 examples 2, 4 and 5); SH and SS spans may hold "and" or a
comma by the guideline's own examples (Adendum 1; §12 example 3). Text inside «...» is
quoted word for word, and tests/test_span_checks.py holds each quotation to the guideline.
"""
from __future__ import annotations

import re

VERSION = "span-form-checks-v1"

# rule 6.3, in the guideline's order
OPENING_WORDS = ("must", "should", "required to", "able to", "experience in", "proficiency in",
                 "familiar with", "strong knowledge of", "memiliki kemampuan",
                 "berpengalaman dalam", "menguasai")
# Adendum 1, examples 2 and 3, quoted as the Adendum writes them
ADDENDUM_OPENING = {"experience": '"Experience" adalah kata pembuka (aturan 6.3).',
                    "mampu": '"Mampu" adalah kata pembuka (aturan 6.3).'}
LIST_LABELS = ("TT", "KN", "WB")
_LIST_SEP = re.compile(r",|\b(?:and|or|dan|atau)\b", re.I)
_TOOL_JOIN = re.compile(r"\b(?:using|menggunakan)\b", re.I)


def _finding(code: str, rule: str, text: str, short: str) -> dict:
    return {"code": code, "rule": rule, "text": text, "short": short}


def _opening(span_text: str) -> dict | None:
    low = span_text.lower().strip()
    for w in OPENING_WORDS:
        if re.match(re.escape(w) + r"\b", low):
            return _finding(
                "opening", "6.3",
                f"**Aturan 6.3.** Span ini diawali kata pembuka \"{span_text.strip()[:len(w)]}\": "
                "«Jangan memasukkan kata pembuka yang umum ke dalam span.» Kata itu dimasukkan "
                "hanya bila «memang penting bagi makna frasa».",
                "aturan 6.3, diawali kata pembuka")
    for w, quote in ADDENDUM_OPENING.items():
        if re.match(re.escape(w) + r"\b", low):
            return _finding(
                "opening", "6.3",
                f"**Aturan 6.3 (Adendum 1).** Span ini diawali kata \"{span_text.strip()[:len(w)]}\": "
                f"«{quote}»",
                "aturan 6.3, diawali kata pembuka")
    return None


def check(span: dict, others: list[dict] | None = None) -> list[dict]:
    """Reminders for one span. `span` has span_text, start_char, end_char, label, flag and
    parent_span_id; `others` are the spans already on the sentence, numbered on the page
    from 1 in this order. Each reminder is a dict with code, rule, text (one line for the
    span being marked) and short (for the list of saved spans)."""
    out: list[dict] = []
    text = (span.get("span_text") or "").strip()
    if not text:
        return out
    label, flag = span.get("label") or "", span.get("flag") or ""
    op = _opening(text)
    if op:
        out.append(op)
    if label in LIST_LABELS and _LIST_SEP.search(text):
        out.append(_finding(
            "list", "6.5",
            "**Aturan 6.5.** Span ini memuat koma atau kata \"dan\", \"atau\", \"and\", \"or\": "
            "«Butir-butir daftar yang dipisahkan oleh kata \"dan\", \"atau\", atau tanda koma "
            "dianotasi secara terpisah.»",
            "aturan 6.5, mungkin berisi beberapa butir daftar"))
    if label == "SH":
        m = _TOOL_JOIN.search(text)
        if m and text[m.end():].strip():
            out.append(_finding(
                "tool_in_action", "6.8",
                f"**Aturan 6.8.** Span SKILL_HARD ini memuat \"{m.group(0)}\" beserta kata "
                "sesudahnya. Bila kata itu nama teknologi: «Pisahkan tindakan dari teknologi "
                "yang dipakai.»",
                f"aturan 6.8, memuat \"{m.group(0)}\""))
    s0, s1 = int(span.get("start_char", 0)), int(span.get("end_char", 0))
    for n, o in enumerate(others or [], 1):
        o0, o1 = int(o.get("start_char", 0)), int(o.get("end_char", 0))
        if (s0, s1) == (o0, o1) and (o.get("label") or "") == label:
            out.append(_finding("duplicate", "", f"Span yang sama sudah ada sebagai span nomor {n}.",
                                f"sama dengan span nomor {n}"))
        elif s0 < o1 and o0 < s1 and flag != "OP" and (o.get("flag") or "") != "OP":
            out.append(_finding(
                "overlap", "6.9",
                f"**Aturan 6.9.** Span ini bertumpang tindih dengan span nomor {n}: «Beri "
                "penanda OVERLAP_POTENTIAL dan isi parent_span_id.» Bila tidak disengaja, "
                "perpendek salah satunya.",
                f"aturan 6.9, bertumpang tindih dengan span nomor {n}"))
    if flag == "OP" and not str(span.get("parent_span_id") or "").strip():
        out.append(_finding(
            "op_no_parent", "6.9",
            "**Aturan 6.9.** Penanda OVERLAP_POTENTIAL sudah dipilih, tetapi span induknya "
            "belum: «Beri penanda OVERLAP_POTENTIAL dan isi parent_span_id.» Bila span "
            "induknya belum ada, tambahkan span induk itu lebih dahulu.",
            "aturan 6.9, span induk belum diisi"))
    return out


def check_saved(spans: list[dict]) -> dict[int, list[dict]]:
    """Reminders for the spans already saved, by position. An overlap or duplicate is
    reported once, on the later span of the pair, against the earlier ones only."""
    out: dict[int, list[dict]] = {}
    for i, sp in enumerate(spans):
        found = check(sp, spans[:i])
        if found:
            out[i] = found
    return out
