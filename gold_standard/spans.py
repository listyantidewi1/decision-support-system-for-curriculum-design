"""Where a span starts and ends: guideline rule 6.7, "do not include punctuation outside
the entity name". One definition for the annotation page (`gold_standard/app.py`), the
agreement measure (`gold_standard/iaa.py`) and the model-span verifier
(`labeling/verify.py`); a mismatch would make the same judgement score differently by
route.

The page selects whole words (anything between spaces), so a selected word can carry
punctuation with it: "programs,", "(Java", "Python)", '"clean code"'. `trim_span` cuts it
off the two ends of the span.

span-trim-v1: separators only (space, comma, semicolon, colon, asterisk, bullet; a full
stop at the end but not at the start, so ".NET" keeps its dot).
span-trim-v2 (2026-12-03, the researcher's practice session: "there will surely be
special characters like brackets and commas that attached to the words") adds, at the
two ends only:
  - a bracket whose partner is not inside the span: "(Java" -> "Java", "Python)" -> "Python";
  - a pair of brackets that encloses the whole span: "(Java)" -> "Java";
  - the same for quotation marks: '"clean code"' -> "clean code", "developers'" -> "developers";
  - a dash standing alone as a word (a list bullet): "- Develop APIs" -> "Develop APIs".
A bracket or mark that belongs to the name stays: "Azure Kubernetes Service (AKS)",
"C++", "C#", ".NET", "Node.js", "CI/CD", "(a) and (b)".
`brackets=False` gives span-trim-v1 exactly.
"""
from __future__ import annotations

import re

TRIM_VERSION = "span-trim-v2"
TRIM_LEADING = " \t\r\n,;:*•·"
TRIM_TRAILING = " \t\r\n,;:.*•·"
_OPEN = {"(": ")", "[": "]", "{": "}"}
_CLOSE = {v: k for k, v in _OPEN.items()}
_QUOTES = "\"'“”‘’«»„"
_QUOTE_CLOSER = {"“": "”", "‘": "’", "«": "»", "„": "“"}        # other marks close themselves
_QUOTE_OPENER = {"”": "“", "’": "‘", "»": "«"}
_LEAD_DASH = re.compile(r"[-–—]+(?:\s+|$)")
_TRAIL_DASH = re.compile(r"(?:^|\s+)[-–—]+$")


def _wrapped(seg: str) -> bool:
    """Does one pair of brackets or quotation marks enclose the whole segment?"""
    if len(seg) < 2:
        return False
    first, last, inner = seg[0], seg[-1], seg[1:-1]
    if first in _QUOTES and last in _QUOTES:
        return first not in inner and last not in inner      # "'a' and 'b'" is two quotes
    if first not in _OPEN or last != _OPEN[first]:
        return False
    depth = 0
    for i, ch in enumerate(seg):
        if ch == first:
            depth += 1
        elif ch == last:
            depth -= 1
            if depth == 0 and i < len(seg) - 1:
                return False                       # "(a) and (b)": the first pair closes early
    return depth == 0


def _strip_once(seg: str) -> tuple[int, int]:
    """How many characters to cut from each end of `seg` for brackets, quotes and bullet
    dashes, one step at a time (the caller repeats until nothing changes)."""
    first, last = seg[0], seg[-1]
    if _wrapped(seg):
        return 1, 1
    if first in _OPEN and _OPEN[first] not in seg[1:]:
        return 1, 0
    if first in _QUOTES and first not in seg[1:] and _QUOTE_CLOSER.get(first, first) not in seg[1:]:
        return 1, 0
    if last in _CLOSE and _CLOSE[last] not in seg[:-1]:
        return 0, 1
    if last in _QUOTES and last not in seg[:-1] and _QUOTE_OPENER.get(last, last) not in seg[:-1]:
        return 0, 1
    m = _LEAD_DASH.match(seg)
    if m:
        return m.end(), 0
    m = _TRAIL_DASH.search(seg)
    if m:
        return 0, len(seg) - m.start()
    return 0, 0


def trim_span(text: str, start: int, end: int, brackets: bool = True) -> tuple[int, int]:
    """The offsets of `text[start:end]` without punctuation outside the entity name.
    An all-punctuation span comes back empty (start == end)."""
    while True:
        before = (start, end)
        while start < end and text[start] in TRIM_LEADING:
            start += 1
        while end > start and text[end - 1] in TRIM_TRAILING:
            end -= 1
        if brackets and start < end:
            cut_start, cut_end = _strip_once(text[start:end])
            start, end = start + cut_start, max(start + cut_start, end - cut_end)
        if (start, end) == before:
            return start, end
