"""What a competency's own postings say about HOW WELL the work is done, WHICH
STANDARDS apply and WHAT OUTCOME it serves.

The promotors (2026-11-20): a task title such as "develop web application" is a
duty; a competency says how well it is done, which skills or standards apply
and what outcome it achieves. Postings often say exactly that next to the work
they ask for ("develop scalable, secure web applications following best
practices to improve performance"). This module reads it, for each competency,
from each of its phrases and the words after the phrase in the same sentence:

  qualities  quality words ("scalable", "secure", "maintainable", "aman"), each
             with the product-quality characteristic of ISO/IEC 25010 it belongs
             to (the developer's mapping; check the standard before citing it);
  standards  practices and standards named ("best practices", "coding
             standards", "SOLID", "OWASP", "REST", "sesuai SOP") and any
             "following / according to / sesuai ..." phrase; a standard that
             only restates the competency ("code review" for "Review code") is
             left out;
  outcomes   purpose clauses ("to improve performance", "untuk memastikan ...");

next to what the competency already carries (verbs, the knowledge acted on,
tools, knowledge asked for alongside, work behaviours, soft skills). Every item
has an id (Q1, S1, R1, V1, O1, T1, K1, B1) and the number of the competency's
postings behind it. Free; no model is called. `competency.formulate` turns the
items into the "how well / which standards / outcome" parts of a statement.

Since version 2 (EXP-038; `QualifierConfig.governed_standards_only`, off = v1):
  - a named standard counts for a phrase only when it GOVERNS it: inside the
    phrase itself ("RESTful APIs"), or after it behind a governing word
    ("following best practices", "sesuai SOP", "using OOP principles", "in
    CI/CD pipelines", "for continuous integration") that is not cut off from
    the phrase by a list separator. A later item of the same list is another
    duty, not a standard of this one: a list such as "write unit tests, review
    code and run CI/CD" had given CI/CD and code review as standards of unit
    testing (EXP-038 case 44); so is a
    coordinated finite verb ("... and follow coding standards"), while a
    participle or preposition after the separator still attaches (", following
    best practices"). The standards a phrase's neighbours named are counted
    apart (`standards_not_governed`) so the report can say what this dropped;
  - qualities are also pooled by ISO/IEC 25010 characteristic
    (`quality_characteristics`): "reliable" 17, "high availability" 14 and
    "robust" 6 postings ask for one thing, reliability, in up to 37 postings;
  - `statement_object`: the object the competency's rule statement is built
    from and the postings behind it, the noun label included ("pemrograman"
    named by 380 of 465 postings, where the most shared verb-led object covered
    14%);
  - the governed reading's edges (the review of EXP-038): a separator followed by
    a finite verb ends what an earlier governing word governs ("in Python and
    follow ..."); an Oxford comma before a participle does not cut it off (",
    and following ..."); a list item may name a standard behind up to two
    modifiers ("industry best practices"); a standard in the next item of a
    flattened list ("... endpoints Experience with REST") does not govern, while a
    capitalised standard is no new item ("following Test-Driven Development"); "in
    depth" governs nothing;
  - a quality word that describes people, not the product ("high-performing
    team", "tim yang andal"), is not read (`QualifierConfig.quality_not_of_people`).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


QUALIFIERS_VERSION = "qualifiers-v4.1"
WINDOW_AFTER_SPAN = 160              # characters after a phrase still read as about it

# quality word -> ISO/IEC 25010 product-quality characteristic (2011 names).
# The developer's mapping; "general" = quality without a characteristic.
QUALITY_TERMS: dict[str, str] = {
    **{w: "performance efficiency" for w in (
        "scalable", "scalability", "high-performance", "high performance", "high-performing",
        "performant", "efficient", "efficiently", "fast", "low-latency", "low latency",
        "optimized", "optimised", "high-traffic", "high traffic", "high-throughput",
        "large-scale", "large scale", "efisien", "skalabel", "cepat")},
    **{w: "reliability" for w in (
        "reliable", "reliability", "robust", "stable", "resilient", "fault-tolerant",
        "highly available", "high-availability", "high availability", "dependable",
        "bug-free", "error-free", "andal", "stabil")},
    **{w: "security" for w in ("secure", "securely", "aman")},
    **{w: "maintainability" for w in (
        "maintainable", "maintainability", "clean", "readable", "modular", "reusable",
        "testable", "well-tested", "well tested", "well-documented", "well documented",
        "well-structured", "well structured", "extensible", "mudah dipelihara", "rapi")},
    **{w: "usability" for w in (
        "user-friendly", "user friendly", "intuitive", "accessible", "usable",
        "user-centric", "user-centered", "user-centred", "mudah digunakan")},
    **{w: "portability" for w in (
        "responsive", "cross-platform", "cross platform", "portable", "mobile-friendly",
        "responsif")},
    **{w: "compatibility" for w in ("interoperable", "compatible")},
    **{w: "functional suitability" for w in ("accurate", "accurately", "correct", "akurat")},
    **{w: "general" for w in (
        "high-quality", "high quality", "quality", "production-ready", "production ready",
        "production-grade", "enterprise-grade", "world-class", "berkualitas")},
}
_QUALITY = re.compile(r"(?<![\w-])(" + "|".join(sorted(map(re.escape, QUALITY_TERMS), key=len,
                                                       reverse=True)) + r")(?![\w-])", re.I)

NAMED_STANDARDS: list[tuple[str, str]] = [
    ("best practices", r"best[- ]practices?"),
    ("coding standards", r"coding (?:standards?|guidelines?|conventions?)"),
    ("design patterns", r"design patterns?"),
    ("SOLID principles", r"\bSOLID\b"),
    ("clean code", r"clean[- ]code"),
    ("test-driven development (TDD)", r"\bTDD\b|test[- ]driven"),
    ("behaviour-driven development (BDD)", r"\bBDD\b|behaviou?r[- ]driven"),
    ("OWASP", r"\bOWASP\b"),
    ("accessibility standards (WCAG)", r"\bWCAG\b|accessibility (?:standards?|guidelines?)"),
    ("REST principles", r"\bREST(?:ful)?\b"),
    ("object-oriented principles", r"object[- ]oriented|\bOOP\b"),
    ("MVC", r"\bMVC\b"),
    ("CI/CD", r"\bCI\s*/\s*CD\b|continuous (?:integration|delivery|deployment)"),
    ("Agile / Scrum", r"\bAgile\b|\bScrum\b"),
    ("code review", r"code reviews?"),
    ("unit tests", r"unit[- ]tests?|unit[- ]testing"),
    ("security standards", r"security (?:standards?|best[- ]practices?|guidelines?|policies)"),
    ("industry standards", r"industry[- ]standards?"),
    ("ISO/IEC 27001", r"ISO(?:/IEC)?[ -]?27001"),
    ("PCI DSS", r"PCI[- ]?DSS"),
    ("GDPR", r"\bGDPR\b"),
    ("SDLC", r"\bSDLC\b|software development life ?cycle"),
    ("documentation standards", r"documentation standards?"),
    ("company standards", r"(?:company|organi[sz]ational|internal|team) (?:standards?|guidelines?)"),
    ("SOP / sesuai standar", r"\bSOP\b|sesuai (?:dengan )?(?:standar|prosedur)"),
]
_NAMED = [(name, re.compile(rx, re.I if not name.startswith(("SOLID", "OWASP", "MVC", "REST"))
                            else 0)) for name, rx in NAMED_STANDARDS]
_NAMED_BY_NAME = dict(_NAMED)
_FOLLOWING = re.compile(
    r"\b(?:following|according to|in accordance with|adhering to|in line with|compliant with|"
    r"conforming to|sesuai(?: dengan)?|mengikuti|berdasarkan)\s+((?:[A-Za-z0-9/&+.-]+\s?){1,5})",
    re.I)
_OUTCOME = re.compile(
    r"\b(?:to|in order to|so that|untuk|agar|guna|sehingga)\s+"
    r"(ensure|improve|increase|reduce|enhance|optimi[sz]e|meet|achieve|maintain|minimi[sz]e|"
    r"maximi[sz]e|guarantee|boost|accelerate|streamline|memastikan|meningkatkan|mengurangi|"
    r"memenuhi|mencapai|menjaga|mengoptimalkan|mempercepat)\s+((?:[A-Za-z0-9/&+-]+\s?){1,4})",
    re.I)
_STOP_TAIL = {"and", "or", "the", "a", "an", "of", "to", "for", "with", "in", "on", "our", "your",
              "dan", "atau", "yang", "untuk", "dengan", "di"}
# Words that attach a standard or method to the work before them (EXP-038): "following
# best practices", "according to OWASP", "sesuai SOP", "using OOP principles", "with
# TDD", "in CI/CD pipelines", "for continuous integration", "dalam tim Agile". Bilingual;
# a closed list of function words, not of any corpus's content.
GOVERNING = re.compile(
    r"\b(?:following|follows?|according\s+to|in\s+accordance\s+with|adher(?:e|es|ing)\s+to|"
    r"adherence\s+to|in\s+line\s+with|(?:in\s+)?complian(?:t|ce)\s+with|complying\s+with|"
    r"conform(?:s|ing|ance)?\s+(?:to|with)|consistent\s+with|aligned\s+(?:with|to)|based\s+on|"
    r"(?:to\s+)?ensur(?:e|es|ing)|as\s+per|using|with|through|via|by\s+applying|applying|"
    # "in depth" / "in-depth understanding" is not a preposition governing a standard
    r"leveraging|within|in(?![\s-]+depth\b)|into|under|across|throughout|for|"
    r"sesuai(?:\s+dengan)?|mengikuti|berdasarkan|menggunakan|dengan|menerapkan|melalui|dalam|"
    r"pada|di|(?:untuk\s+)?memastikan|untuk|mematuhi|kepatuhan\s+(?:terhadap|pada))\b", re.I)
# What starts the next item of a list: after one of these, a standard belongs to that
# item, unless a governing word follows the separator at once (", following best
# practices" still governs the phrase before the comma).
LIST_SEPARATOR = re.compile(r",|;|\b(?:and|or|as\s+well\s+as|dan|atau|serta|maupun)\b", re.I)
# ... but not a governing word that is a finite verb: "..., and follow coding standards",
# "dan mengikuti standar" coordinate another duty (EXP-038 case 44); a participle or a
# preposition (", following ...", ", according to ...", "and in line with ...") attaches.
FINITE_GOVERNING = re.compile(
    r"(?:follows?|adher(?:e|es)\s+to|ensur(?:e|es)|conforms?\s+(?:to|with)|mengikuti|menggunakan|"
    r"menerapkan|memastikan|mematuhi)", re.I)
_FINITE_START = re.compile(r"(?:" + FINITE_GOVERNING.pattern + r")\b", re.I)
# Words that open a requirement item of a list whose bullets were flattened into one
# sentence ("... design REST endpoints Experience with web services"): a capitalised one
# after a lower-case word starts the next item (a verb of the verb table counts too).
# Bilingual, a closed list of the words requirement items open with; not any corpus's.
ITEM_OPENERS = {
    "experience", "knowledge", "familiarity", "proficiency", "understanding", "ability",
    "strong", "excellent", "solid", "proven", "bachelor", "degree", "minimum", "must", "nice",
    "pengalaman", "pengetahuan", "kemampuan", "memahami", "menguasai", "mampu", "minimal",
    "pendidikan", "berpengalaman", "diutamakan"}
# A quality word next to one of these describes people, not the product: "high-performing
# team", "reliable team player", "tim yang andal" (the review of EXP-038: 51 of 154
# 'high-performing' hits in run v9). Bilingual, a closed list of words for people.
PEOPLE_WORDS = {
    "team", "teams", "people", "culture", "cultures", "engineer", "engineers", "individual",
    "individuals", "learner", "learners", "player", "players", "colleague", "colleagues",
    "staff", "member", "members", "professional", "professionals", "person", "persons",
    "personnel", "workforce", "tim", "orang", "budaya", "karyawan", "anggota", "insinyur",
    "individu", "rekan", "staf", "pembelajar", "pegawai", "personel"}


def _phrase(words: str) -> str:
    out = [w for w in words.strip().split()]
    while out and out[-1].lower().strip(".,;:") in _STOP_TAIL:
        out.pop()
    return " ".join(out).strip(" .,;:").lower()


@dataclass(frozen=True)
class QualifierConfig:
    min_postings: int = 2             # an item of the profile needs at least this many postings
    max_items: int = 8
    # a named standard counts only when it governs the phrase (EXP-038); False = v1:
    # any standard named in the window after the phrase counts
    governed_standards_only: bool = True
    # words allowed between a governing word and the standard it governs
    # ("following industry-standard coding best practices")
    max_governing_gap: int = 5
    # a quality word that describes people ("high-performing team") is not read; False = v1
    quality_not_of_people: bool = True
    # a quality counts only when it is said OF the phrase: inside it ("build scalable
    # APIs") or in the rest of its own list item ("APIs that are secure"), not in a later
    # item of the sentence ("analyse business processes and design scalable solutions"
    # says nothing of the business processes). False = v2. The check of version 6 on 40
    # competencies of run v10 (EXP-043) wrote "scalable" into 15 of 36 statements, most
    # of them from a neighbouring item, once pooled qualities had to be written.
    attached_qualities_only: bool = True
    # ... and only when it is said of the competency's OWN object: the quality word stands
    # in the noun phrase of the head of the statement's object ("reliable data pipelines",
    # "APIs that are secure", "aplikasi web yang aman", "code reliability"), not in the
    # noun phrase of another object of the same phrase ("analyse business requirements and
    # convert them into scalable system designs" says nothing of the requirements;
    # "write unit tests to ensure code reliability" says nothing of the tests). The second
    # check of version 6 (EXP-043) still wrote such qualities. False = v3.
    quality_of_own_object: bool = True
    own_object_words_after: int = 6    # words read after a quality word for the object
    own_object_words_before: int = 4   # ... and before it, behind "that is" / "yang"
    version: str = QUALIFIERS_VERSION


def _attached(after: str, pos: int, word: str = "") -> bool:
    """Does what starts at `pos` of the text after a phrase still attach to the phrase?
    Not when a list separator stands before it with another word after the separator
    (a new item of the list); a separator the governing word follows at once
    (", following ...", "and according to ...") does not cut it off, unless that
    governing `word` is a finite verb ("and follow ...": another duty)."""
    before = after[:pos]
    seps = list(LIST_SEPARATOR.finditer(before))
    # only separator words between a separator and the governing word (an Oxford comma:
    # ", and following ...", ", serta sesuai ...") do not make a new item
    if any(LIST_SEPARATOR.sub(" ", before[s.end():]).strip() for s in seps):
        return False
    return not (seps and FINITE_GOVERNING.fullmatch(word.strip()))


def _verbs():
    from .statement import VERBS     # lazy: competency.statement imports this module lazily
    return VERBS


# ------------------------------------------------- a quality of the competency's own object
_TOKEN_STRIP = " .,;:()[]{}\"'!?*`\u2018\u2019\u201c\u201d\u2022/"
_ARTICLES = frozenset({"the", "a", "an", "our", "their", "its", "your", "para", "sebuah"})
_NP_GLUE = frozenset({"and", "or", "&", "dan", "atau", "serta", "maupun"})
# between a noun and a quality said of it: "APIs that are secure", "aplikasi yang aman"
_PREDICATIVE = frozenset({"that", "which", "yang", "is", "are", "be", "being", "was", "were",
                          "remain", "remains", "stay", "stays", "tetap"})
_DEGREE = frozenset({"highly", "very", "more", "most", "fully", "truly", "both", "sangat",
                     "lebih", "paling"})
_OF = frozenset({"of", "dari"})          # "reliability of the system", "keandalan dari sistem"


def _canon(word: str) -> str:
    """One form for a noun in either language: singular, no hyphen, Indonesian heads in
    English ("aplikasi" and "applications" agree), as the grouping reads them."""
    from .grouping import ID_NOUN_EN, _norm_word      # lazy: grouping is a heavier module
    w = _norm_word(word.strip(_TOKEN_STRIP))
    return ID_NOUN_EN.get(w, w)


def object_head(competency: dict) -> str:
    """The head of the object the competency's rule statement names, in the form of
    `_canon`: the last word of an English noun phrase before any preposition ("web
    applications", "infrastructure as code"), the first word of an Indonesian one
    ("aplikasi web"). '' when the statement has no object."""
    from .grouping import _BREAK
    st = competency.get("statement") or {}
    words = [w for w in (t.strip(_TOKEN_STRIP) for t in (st.get("object") or "").split()) if w]
    if not words:
        return ""
    if st.get("language") == "id":
        return _canon(words[0])
    for i, w in enumerate(words):
        if w.lower() in _BREAK and i:
            words = words[:i]
            break
    return _canon(words[-1])


def said_of_object(window: str, start: int, end: int, head: str,
                   cfg: "QualifierConfig | None" = None) -> bool:
    """Is the quality word at window[start:end] said of the object whose head is `head`?
    Yes when the head stands in the noun phrase the word opens ("scalable, reliable data
    pipelines"; "reliability of the pipelines"), right before it as a compound ("pipeline
    reliability"), or before it behind a predicative word ("pipelines that are reliable",
    "aplikasi web yang aman"). A preposition, or a verb after a list separator, ends the
    noun phrase: what follows is another object or another work."""
    from .grouping import _BREAK
    cfg = cfg or QualifierConfig()
    verbs = _verbs()
    n, after_glue, first = 0, False, True
    for raw in window[end:].split():
        w = raw.strip(_TOKEN_STRIP).lower()
        if not w:
            after_glue = True                        # a bare separator: ",", "/"
            continue
        if _canon(w) == head:
            return True
        opens, first = first, False
        if w in _ARTICLES or w in QUALITY_TERMS or w in _DEGREE or (opens and w in _OF):
            pass
        elif w in _NP_GLUE:
            after_glue = True
            continue
        elif w in _BREAK or (after_glue and w in verbs):
            break
        else:
            n += 1
            if n >= cfg.own_object_words_after:
                break
        if raw.rstrip(")\"'\u201d\u2019")[-1:] in ".;:!?":
            break
        after_glue = raw.endswith(",")
    n, marker = 0, False
    for k, raw in enumerate(reversed(window[:start].split())):
        w = raw.strip(_TOKEN_STRIP).lower()
        if not w:
            continue
        if w in _PREDICATIVE:
            marker = True
            continue
        if _canon(w) == head:
            # a compound stands right before the word, with nothing between
            return marker or (k == 0 and raw[-1:] not in ",;:.")
        if w in QUALITY_TERMS or w in _NP_GLUE or w in _DEGREE or w in _ARTICLES:
            continue
        if not marker or w in _BREAK or w in verbs:
            break
        n += 1
        if n >= cfg.own_object_words_before:
            break
    return False


def item_start(after: str) -> int:
    """Where the next item of a flattened list starts in the text after a phrase: a
    capitalised requirement opener or verb right after a lower-case word ("... REST
    endpoints Experience with ...", "... dashboards Maintain ..."). len(after) if none.
    Not a capitalised word that opens a standard's own name ("following Test-Driven
    Development", "using Design Patterns"), nor a verb inside a capitalised name ("Clean
    Code"): the item is that standard."""
    verbs = _verbs()
    for m in re.finditer(r"(?<=[a-z0-9)\]])\s+([A-Z][a-z]+)\b", after):
        w = m.group(1).lower()
        if w not in ITEM_OPENERS and w not in verbs:
            continue
        if any(rx.match(after, m.start(1)) for _, rx in _NAMED):
            continue
        prev = after[:m.start()].split()[-1:]
        if w not in ITEM_OPENERS and prev and prev[0][:1].isupper():
            continue
        return m.start()
    return len(after)


def _governing_spans(after: str) -> list[tuple[int, int]]:
    """(start, end) of what each governing word that attaches to the phrase may govern,
    in the text after the phrase. A parenthesis that opens right after the phrase
    specifies it too, up to its closing bracket: "APIs (RESTful)", "API (REST, SOAP)"."""
    spans = [(g.end(), len(after)) for g in GOVERNING.finditer(after)
             if _attached(after, g.start(), g.group(0))]
    if after.lstrip().startswith("("):
        open_ = after.index("(") + 1
        close = after.find(")", open_)
        spans.insert(0, (open_, close if close >= 0 else len(after)))
    return spans


def _starts_with_standard(text: str) -> bool:
    """A list item that names a standard: "coding standards", behind a governing word,
    "adherence to best practices", or behind at most two modifiers that are not verbs,
    "industry best practices"."""
    text = text.lstrip()
    g = GOVERNING.match(text)
    rest = text[g.end():].lstrip() if g else text
    if any(rx.match(text) or rx.match(rest) for _, rx in _NAMED):
        return True
    words = rest.split()
    verbs = _verbs()
    for k in (1, 2):
        if len(words) > k and not any(w.lower().strip(",.;:") in verbs for w in words[:k]):
            tail = " ".join(words[k:])
            if any(rx.match(tail) for _, rx in _NAMED):
                return True
    return False


def _list_breaks(gap: str) -> bool:
    """Between a governing word and a standard: a list separator followed by another
    item that is not itself a named standard ("using Python, write unit tests") ends
    what the governing word governs; a list of standards does not ("following best
    practices, coding standards and design patterns"), nor an item that only
    introduces the standard ("ensuring code quality, adherence to best practices").
    A separator followed by a finite verb coordinates another duty ("in Python and
    follow coding standards"); a separator followed by another separator (an Oxford
    comma, ", and following") is judged by the second one."""
    for s in LIST_SEPARATOR.finditer(gap):
        rest = gap[s.end():].strip()
        if not rest or LIST_SEPARATOR.match(rest):
            continue
        if _FINITE_START.match(rest):
            return True
        if not GOVERNING.fullmatch(rest) and not _starts_with_standard(rest):
            return True
    return False


def governs(rx: re.Pattern, phrase: str, after: str, max_gap: int = 5) -> bool:
    """Does the standard `rx` govern the phrase: named inside it, or after it behind a
    governing word that attaches to it, at most `max_gap` words further on? A
    coordinated standard counts too ("following best practices and coding standards").
    Nothing in the next item of a flattened list governs it (`item_start`)."""
    if rx.search(phrase):
        return True
    after = after[:item_start(after)]
    for g_end, limit in _governing_spans(after):
        for m in rx.finditer(after, g_end, limit):
            gap = after[g_end:m.start()]
            # the list is read up to the end of the standard, so that its own item may
            # open with a modifier ("..., industry best practices")
            if _gap_words(gap) > max_gap or _list_breaks(after[g_end:m.end()]):
                break
            return True
    return False


def _gap_words(gap: str) -> int:
    """Words between a governing word and a standard, not counting the standards listed
    before it nor the list separators ("following coding standards, industry best
    practices and design patterns": one word, 'industry')."""
    for _, rx in _NAMED:
        gap = rx.sub(" ", gap)
    return len(LIST_SEPARATOR.sub(" ", gap).split())


def _of_people(text: str, m: re.Match) -> bool:
    """Does the quality word matched by `m` describe people rather than the product:
    a word for people among the next two words ("high-performing team", "reliable team
    player"), or before it behind 'yang' ("tim yang andal")?"""
    nxt = [w.lower().strip(",.;:()") for w in text[m.end():].split()[:2]]
    if any(w in PEOPLE_WORDS for w in nxt):
        return True
    prev = [w.lower().strip(",.;:()") for w in text[:m.start()].split()[-2:]]
    return len(prev) == 2 and prev[1] == "yang" and prev[0] in PEOPLE_WORDS


def restates(name: str, statement: str) -> bool:
    """A "standard" that only restates the competency is not a standard of it:
    "code review" for the competency "Review code". The formulation checker uses
    the same test, so a statement may name its own work with that term."""
    # the statement itself names the standard: "Build CI/CD pipelines" is not built
    # "following CI/CD", nor "Integrate RESTful APIs" "following REST principles" (the
    # third check of version 6, EXP-043: both were written, in 100% and 99% of "their"
    # postings, because the object's own name matched the standard's pattern)
    rx = _NAMED_BY_NAME.get(name)
    if rx is not None and rx.search(statement):
        return True
    own = {w.lower()[:4] for w in re.findall(r"[A-Za-z]{3,}", statement)}
    words = [w.lower()[:4] for w in re.findall(r"[A-Za-z]{3,}", name.replace("following: ", ""))]
    return bool(words) and all(w in own for w in words)


def profile(competency: dict, evidence_rows: Sequence[dict], cfg: QualifierConfig | None = None) -> dict:
    """What a competency's own postings say about it, item by item, each with
    an id and its postings. `evidence_rows` are the competency's evidence
    units: dicts with text, posting_id, sentence_text, start, end."""
    cfg = cfg or QualifierConfig()
    q_post, s_post, r_post = defaultdict(set), defaultdict(set), defaultdict(set)
    loose_post = defaultdict(set)        # standards only a neighbouring list item named
    q_char = {}
    q_other = defaultdict(set)           # quality words said of another object of the phrase
    head = object_head(competency) if cfg.quality_of_own_object else ""
    for e in evidence_rows:
        sent = e.get("sentence_text") or ""
        start, end = int(e.get("start", 0) or 0), int(e.get("end", 0) or 0)
        window = sent[start:min(len(sent), end + WINDOW_AFTER_SPAN)] if sent else e["text"]
        cut = re.search(r"[.;!?]\s", window[end - start:]) if end > start else None
        if cut:
            window = window[:end - start + cut.start()]
        span = max(0, min(len(window), end - start)) if sent else len(window)
        phrase, after = window[:span], window[span:]
        pid = e["posting_id"]
        for m in _QUALITY.finditer(window):
            word = m.group(1).lower()
            if cfg.quality_not_of_people and _of_people(window, m):
                continue
            if cfg.attached_qualities_only and m.start() >= span and (
                    m.start() - span >= item_start(after)
                    or not _attached(after, m.start() - span)):
                continue                 # said of a later item of the sentence
            if head and not said_of_object(window, m.start(), m.end(), head, cfg):
                q_other[word].add(pid)
                continue
            q_post[word].add(pid)
            q_char[word] = QUALITY_TERMS.get(word, "general")
        for name, rx in _NAMED:
            if not rx.search(window):
                continue
            if not cfg.governed_standards_only or governs(rx, phrase, after, cfg.max_governing_gap):
                s_post[name].add(pid)
            else:
                loose_post[name].add(pid)
        for m in _FOLLOWING.finditer(window):
            p = _phrase(m.group(1))
            if not p or any(rx.search(p) for _, rx in _NAMED):
                continue
            if (not cfg.governed_standards_only or m.start() < span
                    or (m.start() - span < item_start(after)
                        and _attached(after, m.start() - span, m.group(0).split()[0]))):
                s_post["following: " + p].add(pid)
            else:
                loose_post["following: " + p].add(pid)
        for m in _OUTCOME.finditer(window):
            p = _phrase(m.group(1) + " " + m.group(2))
            if len(p.split()) >= 2:
                r_post[p].add(pid)
    n = max(1, competency["n_postings"])
    for table in (s_post, loose_post):
        for name in list(table):
            if restates(name, competency["statement"]["text"]):
                del table[name]
    for name in list(loose_post):
        loose_post[name] -= s_post.get(name, set())   # postings where it also governed
        if not loose_post[name]:
            del loose_post[name]
    # one quality characteristic, however many of its words the postings use
    c_post: dict[str, set] = defaultdict(set)
    c_words: dict[str, dict[str, int]] = defaultdict(dict)
    for word, ps in q_post.items():
        c_post[q_char[word]] |= ps
        c_words[q_char[word]][word] = len(ps)

    def rows(prefix, table, extra=None):
        items = sorted(((k, len(v)) for k, v in table.items() if len(v) >= cfg.min_postings),
                       key=lambda kv: (-kv[1], kv[0]))[:cfg.max_items]
        return [{"id": f"{prefix}{i}", "text": k, "n_postings": c, "share": round(c / n, 4),
                 **(extra(k) if extra else {})} for i, (k, c) in enumerate(items, 1)]
    ev = competency["evidence"]

    def listed(prefix, key, fields=("text", "n_postings")):
        return [{"id": f"{prefix}{i}", **{f: r.get(f) for f in fields if f in r}}
                for i, r in enumerate(ev.get(key) or [], 1)][:cfg.max_items]
    qualities = rows("Q", q_post, lambda k: {"iso25010": q_char[k]})
    q_ids = {q["text"]: q["id"] for q in qualities}
    characteristics = []
    for i, (char, ps) in enumerate(sorted(c_post.items(), key=lambda kv: (-len(kv[1]), kv[0])), 1):
        words = sorted(c_words[char].items(), key=lambda kv: (-kv[1], kv[0]))
        top = words[0][0]
        characteristics.append({
            "id": q_ids.get(top, f"QK{i}"), "text": top, "iso25010": char, "n_postings": len(ps),
            "share": round(len(ps) / n, 4),
            "words": [{"text": w, "n_postings": k} for w, k in words[:cfg.max_items]]})
    out = {
        "competency_id": competency["competency_id"],
        "statement": competency["statement"]["text"],
        # the participation verb that gave way to the work the rule statement names
        # (statement.Statement.gave_way_from; "" for runs before deterministic-v2.3)
        "gave_way_from": competency["statement"].get("gave_way_from", ""),
        "level": competency["cognitive"].get("level"), "code": competency["cognitive"].get("code"),
        "n_postings": competency["n_postings"],
        "verbs": [{"id": f"V{i}", "text": v["verb"], "n_postings": v["n_postings"]}
                  for i, v in enumerate(ev.get("verbs") or [], 1)][:cfg.max_items],
        "objects": listed("O", "knowledge_objects"),
        "statement_object": statement_object(competency),
        "qualities": qualities,
        "quality_characteristics": characteristics,
        "standards": rows("S", s_post),
        "standards_not_governed": {k: len(v) for k, v in sorted(loose_post.items())},
        # postings where a quality word was said only of another object (left out)
        "qualities_of_another_object": {
            k: len(v - q_post.get(k, set())) for k, v in sorted(q_other.items())
            if v - q_post.get(k, set())},
        "outcomes": rows("R", r_post),
        "tools": listed("T", "technologies"),
        "knowledge": listed("K", "knowledge", ("text", "n_postings", "share", "lift")),
        "work_behaviours": listed("B", "work_behaviours", ("text", "n_postings", "share", "lift")),
        "soft_skills": listed("SS", "soft_skills", ("text", "n_postings", "share", "lift")),
        "example_phrases": [m["text"] for m in ev.get("members", [])[:12]],
        "example_sentences": [s["sentence_text"] for s in ev.get("samples", [])[:5]],
    }
    return out


def statement_object(competency: dict) -> dict:
    """The object the competency's rule statement is built from, with the postings
    behind it (EXP-038, case 24): the noun label when the statement keeps a noun
    phrase ("Melakukan pemrograman": 'pemrograman' in 380 of 465 postings), else the
    knowledge object of that text, else a member phrase of that text. `n_postings` is
    None when the object is found nowhere. `language` is the rule statement's; with a noun
    label, `share_of_units_named_by_a_noun` says how many of the competency's units name
    the work with the noun rather than with a verb and its object (competency.structure)."""
    st = competency.get("statement") or {}
    text = (st.get("object") or "").strip()
    n = max(1, competency.get("n_postings") or 0)
    cog = competency.get("cognitive") or {}
    label = cog.get("nominal_label")
    ev = competency.get("evidence") or {}
    found, source = None, None
    if text and st.get("object_source") == "noun phrase" and (label or {}).get("n_postings") is not None:
        found, source = label["n_postings"], "noun label"
    elif text:
        low = text.lower()
        hit = next((o for o in ev.get("knowledge_objects") or [] if o["text"].lower() == low), None)
        if hit:
            found, source = hit["n_postings"], "knowledge object"
        else:
            hit = next((m for m in ev.get("members") or [] if m["text"].lower() == low), None)
            if hit:
                found, source = hit.get("n_postings"), "phrase"
    out = {"text": text, "source": source, "object_source": st.get("object_source"),
           "n_postings": found, "share": round(found / n, 4) if found is not None else None,
           "language": st.get("language")}
    if source == "noun label":
        share_noun = (label or {}).get("share_of_units_named_by_a_noun")
        kinds = cog.get("read_from") or {}
        n_noun, n_verb = kinds.get("noun made from a verb"), kinds.get("verb")
        if share_noun is None and n_noun is not None and n_verb is not None and n_noun + n_verb:
            share_noun = round(n_noun / (n_noun + n_verb), 4)
        out["share_of_units_named_by_a_noun"] = share_noun
    return out



def load_run(run_dir: Path) -> tuple[list[dict], dict[str, list[dict]]]:
    """The competencies of a finished run and, for each, its evidence rows."""
    import pandas as pd
    run_dir = Path(run_dir)
    comps = json.loads((run_dir / "competencies.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(run_dir / "evidence.parquet",
                         columns=["evidence_id", "text", "posting_id", "sentence_text", "start", "end"])
    rows = {r["evidence_id"]: r for r in df.to_dict("records")}
    return comps, {c["competency_id"]: [rows[i] for i in c["evidence"]["evidence_ids"] if i in rows]
                   for c in comps}
