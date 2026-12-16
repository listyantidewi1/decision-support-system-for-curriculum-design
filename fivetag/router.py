"""E6 — the proposed framework: NLP extraction, a conditional LLM router, a verifier.

Proposal §3.3.1, "escalation-based processing": the NLP path is the default; a
sentence goes to the LLM only when at least one named trigger fires.

  (a) a model confidence lies in the uncertain band
  (b) two extraction approaches give different labels
  (c) the sentence contains coordination or a complex mention
  (d) a long-tail or new term is not found in the dictionary / taxonomy
  (e) the relation between action, object and technology cannot be read from
      the spans alone
  (f) a competency statement must be formulated from several evidence spans —
      this one belongs to the competency stage, after extraction, and is NOT
      evaluated here.

Every decision is recorded with the triggers that caused it, so the escalation
rate, the share of each trigger and the cost of the LLM path can be reported,
and the router can be ablated one trigger at a time.

The thresholds in `RouterConfig` are STARTING VALUES. They have not been tuned,
because there is no development set yet. They must be fixed on the development
split and written into the configuration registry before the test split is
opened; changing them afterwards is a new router version.

router-v2 (2026-12-17, after the independent audit) keeps the five triggers and
repairs what made nearly every sentence fire. Each repair is a field of
`RouterConfig`; all four off gives router-v1 back:

  fixed_scores_are_no_confidence   (a) is asked only of an extractor whose scores
        are confidences. The rules of E0 give a fixed number per rule (0.6, 0.7),
        which says nothing about the sentence.
  compounds_are_one_mention        (c) a slash or "&" inside one short name
        ("CI/CD", "UI/UX", "R&D") joins nothing.
  names_need_context               (d) a word that is only capitalised (a place, an
        employer, a title) counts as a possible new term only where the sentence
        speaks of using or knowing something, or beside a known technology. A word
        with a digit, a dot, "+", "#" or a capital inside counts anywhere, except
        degrees ("S1", "D3"), abbreviations with dots and web addresses.
  verify_llm_answer                the LLM's spans pass `labeling.verify` (whole
        words, one tag for one stretch, no two overlapping spans of one tag), not
        only a check that their text is at their offsets.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Sequence

from .base import Extractor, Pred, dedupe
from .lexicon import DEFAULT_VERSION, Lexicon, load
from .typing_d import CONFLICT, D3Consensus

ROUTER_VERSION = "router-v2"
TRIGGERS = ("a_uncertain_confidence", "b_label_disagreement", "c_coordination_or_complex",
            "d_long_tail_term", "e_relation_unclear")
_CONJ = re.compile(r"(?<![A-Za-z])(?:and|or|dan|atau|serta)(?![A-Za-z])|[/&]", re.I)
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9+#.\-]*")
# one short name with a slash or "&" in it: CI/CD, UI/UX, TCP/IP, R&D, Q&A
_COMPOUND = re.compile(r"(?<![A-Za-z0-9])[A-Z][A-Za-z]{0,3}(?:[/&][A-Z][A-Za-z]{0,3})+(?![A-Za-z0-9])")
# what says that a name after it is something to use or to know
_NAME_CUE = re.compile(
    r"(?<![A-Za-z])(?:using|use|with|via|like|such as|including|include|e\.g\.?|know|knowledge of|"
    r"understanding of|proficien(?:t|cy) in|experience in|expertise in|skilled in|familiar(?:ity)? with|"
    r"tools?|framework|librar(?:y|ies)|platforms?|"
    r"menggunakan|dengan|seperti|misalnya|termasuk|menguasai|memahami|pengalaman(?: di| dalam)?|"
    r"berbasis|perangkat)\s*:?\s*\(?$", re.I)
_NOT_A_TERM = re.compile(
    r"(?:[SDM][1-4]|(?:[A-Za-z]\.)+[A-Za-z]?|(?:www\..*|.*\.(?:com|org|id|gov|edu)))", re.I)


@dataclass(frozen=True)
class RouterConfig:
    uncertain_low: float = 0.40           # (a): low <= score < high is "uncertain"
    uncertain_high: float = 0.75
    disagreement_iou: float = 0.5         # (b): spans this similar are "the same span"
    complex_min_conjunctions: int = 2     # (c)
    triggers: tuple[str, ...] = TRIGGERS  # switch one off to ablate it
    merge: str = "llm_replaces"           # or "union_dictionary": keep dictionary hits too
    fixed_scores_are_no_confidence: bool = True      # router-v2, see the module text
    compounds_are_one_mention: bool = True
    names_need_context: bool = True
    verify_llm_answer: bool = True
    version: str = ROUTER_VERSION


@dataclass
class Route:
    sentence: str
    preds: list[Pred]
    path: str                             # nlp | llm | nlp-fallback
    triggers: tuple[str, ...] = ()
    details: dict = field(default_factory=dict)
    nlp_preds: list[Pred] = field(default_factory=list)
    llm_preds: list[Pred] | None = None

    @property
    def escalated(self) -> bool:
        return bool(self.triggers)


def _iou(a: Pred, b: Pred) -> float:
    inter = max(0, min(a.end, b.end) - max(a.start, b.start))
    union = (a.end - a.start) + (b.end - b.start) - inter
    return inter / union if union else 0.0


class Router:
    """E6. `primary` is the NLP extractor (E0 today; E1/E2/E3 once trained).
    `secondary` is an optional second NLP extractor for trigger (b).
    `llm` is the LLM path (E5): anything with `.extract(sentence)`."""
    name = "E6"

    def __init__(self, primary: Extractor, llm: Extractor | None = None, *,
                 secondary: Extractor | None = None, typing: D3Consensus | None = None,
                 config: RouterConfig | None = None, lexicon: Lexicon | None = None):
        self.primary, self.llm, self.secondary = primary, llm, secondary
        self.config = config or RouterConfig()
        self.lexicon = lexicon or load(DEFAULT_VERSION)
        self.typing = typing if typing is not None else D3Consensus()
        lx = self.lexicon
        self._verbs = ({f for line in lx.lines("actions", "verbs") for f in line}
                       | {f for line in lx.lines("actions", "soft-verbs") for f in line})
        self._vocab: set[str] = set()
        for (_file, _section), entries in lx.sections.items():
            for e in entries:
                self._vocab.update(w.lower() for w in _TOKEN.findall(e.text))

    @staticmethod
    def _confidences(extractor) -> bool:
        """False for an extractor that says its scores are fixed numbers."""
        return bool(getattr(extractor, "scores_are_confidences", True))

    # ------------------------------------------------------------- triggers
    def _a(self, preds: Sequence[Pred]) -> list:
        c = self.config
        if c.fixed_scores_are_no_confidence and not self._confidences(self.primary):
            return []
        return [(p.text, p.label, round(p.score, 3)) for p in preds
                if c.uncertain_low <= p.score < c.uncertain_high]

    def _b(self, sentence: str, preds: Sequence[Pred], other: Sequence[Pred] | None) -> list:
        out = []
        if other is not None:
            for p in preds:
                for q in other:
                    if p.label != q.label and _iou(p, q) >= self.config.disagreement_iou:
                        out.append((p.text, p.label, q.text, q.label))
        for p in preds:
            d = self.typing.classify(p.text, sentence, p.start, p.end)
            if d.label == CONFLICT and d.conflict_kind == "disagree":
                out.append((p.text, p.label, "D1/D2 conflict", d.rule))
            elif d.decided and d.label != p.label:
                out.append((p.text, p.label, "typing", d.label))
        return out

    def _c(self, sentence: str, preds: Sequence[Pred]) -> list:
        out = []
        if self.config.compounds_are_one_mention:
            # blanked, not removed: offsets and neighbours stay
            def joins(t: str) -> list:
                return _CONJ.findall(_COMPOUND.sub(lambda m: "x" * len(m.group()), t))
        else:
            joins = _CONJ.findall
        n = len(joins(sentence))
        if n >= self.config.complex_min_conjunctions:
            out.append(("conjunctions", n))
        out += [("coordinated mention", p.text) for p in preds
                if p.label != "TT" and joins(p.text)]
        return out

    def _d(self, sentence: str, preds: Sequence[Pred]) -> list:
        out, first = [], True
        for m in _TOKEN.finditer(sentence):
            tok = m.group().rstrip(".")
            is_first, first = first, False
            name_like = (any(c.isdigit() for c in tok) or any(c in ".+#" for c in tok[1:])
                         or any(c.isupper() for c in tok[1:])
                         or (tok[:1].isupper() and not is_first))
            if not name_like or len(tok) < 2 or tok.lower() in self._vocab:
                continue
            if any(p.start <= m.start() and m.start() + len(tok) <= p.end for p in preds):
                continue
            if self.config.names_need_context:
                if _NOT_A_TERM.fullmatch(tok):
                    continue
                marked = (any(c.isdigit() for c in tok) or any(c in ".+#" for c in tok[1:])
                          or (any(c.isupper() for c in tok[1:]) and not tok.isupper()))
                if not marked and not self._in_context(sentence, m.start(), m.start() + len(tok),
                                                       preds):
                    continue
            out.append(tok)
        return out

    @staticmethod
    def _in_context(sentence: str, start: int, end: int, preds: Sequence[Pred]) -> bool:
        """The name follows a cue, or stands in a list with a known technology: only
        commas, slashes and "and"/"or" (and other names) lie between them."""
        if _NAME_CUE.search(sentence[:start]):
            return True
        listed = re.compile(r"(?:\s|,|;|/|&|\(|\)|(?<![a-z])(?:and|or|dan|atau|serta)(?![a-z])"
                            r"|[A-Z][A-Za-z0-9+#.\-]*)*")
        for p in preds:
            if p.label == "TT":
                between = sentence[p.end:start] if p.end <= start else sentence[end:p.start]
                if re.search(r"[,/&]|(?<![a-z])(?:and|or|dan|atau|serta)(?![a-z])", between) \
                        and listed.fullmatch(between):
                    return True
        return False

    def _e(self, sentence: str, preds: Sequence[Pred]) -> list:
        if not any(p.label == "TT" for p in preds):
            return []
        phrases = [p for p in preds if p.label in ("SH", "SS")]
        return [m.group().rstrip(".") for m in _TOKEN.finditer(sentence)
                if m.group().rstrip(".").lower() in self._verbs
                and not any(p.start <= m.start() < p.end for p in phrases)]

    def triggers_for(self, sentence: str, preds: Sequence[Pred],
                     other: Sequence[Pred] | None = None) -> dict[str, list]:
        found = {"a_uncertain_confidence": self._a(preds),
                 "b_label_disagreement": self._b(sentence, preds, other),
                 "c_coordination_or_complex": self._c(sentence, preds),
                 "d_long_tail_term": self._d(sentence, preds),
                 "e_relation_unclear": self._e(sentence, preds)}
        return {k: v for k, v in found.items() if v and k in self.config.triggers}

    # ---------------------------------------------------------------- route
    def route(self, sentence: str) -> Route:
        if not sentence or not sentence.strip():
            return Route(sentence, [], "nlp")
        nlp = self.primary.extract(sentence)
        other = self.secondary.extract(sentence) if self.secondary is not None else None
        fired = self.triggers_for(sentence, nlp, other)
        if not fired:
            return Route(sentence, nlp, "nlp", nlp_preds=nlp)
        names = tuple(fired)
        llm_preds = None
        if self.llm is not None:
            try:
                llm_preds = self.llm.extract(sentence)
            except KeyError:
                llm_preds = None
        if llm_preds is None:
            return Route(sentence, nlp, "nlp-fallback", names, fired, nlp)
        if self.config.verify_llm_answer:
            llm_preds = self._verified(sentence, llm_preds)
        else:            # router-v1: only that every span is in the sentence
            llm_preds = [p for p in llm_preds if sentence[p.start:p.end] == p.text]
        final = list(llm_preds)
        if self.config.merge == "union_dictionary":
            final += [p for p in nlp if p.rule.startswith("dict:")
                      and not any(q.label == p.label and _iou(p, q) > 0 for q in llm_preds)]
        return Route(sentence, dedupe(final), "llm", names, fired, nlp, llm_preds)

    @staticmethod
    def _verified(sentence: str, preds: Sequence[Pred]) -> list[Pred]:
        from labeling.verify import verify_output
        vo = verify_output("router", "", sentence, {"spans": [
            {"text": p.text, "start": p.start, "end": p.end, "label": p.label} for p in preds]})
        by = {(p.start, p.end, p.label): p for p in preds}
        # a trimmed span has no twin among the answers: it takes the answer it lies in
        return [by.get((s.start, s.end, s.label)) or replace(
                    next(p for p in preds if p.label == s.label and p.start <= s.start
                         and s.end <= p.end), start=s.start, end=s.end, text=s.text)
                for s in vo.spans]

    def extract(self, sentence: str) -> list[Pred]:
        return self.route(sentence).preds

    def manifest(self) -> dict:
        c = self.config
        return {"extractor": self.name, "router_version": c.version,
                "thresholds": {"uncertain_low": c.uncertain_low,
                               "uncertain_high": c.uncertain_high,
                               "disagreement_iou": c.disagreement_iou,
                               "complex_min_conjunctions": c.complex_min_conjunctions},
                "thresholds_status": "starting values, not yet tuned on a development set",
                "triggers": list(c.triggers), "merge": c.merge,
                "switches": {k: getattr(c, k) for k in (
                    "fixed_scores_are_no_confidence", "compounds_are_one_mention",
                    "names_need_context", "verify_llm_answer")},
                "trigger_a_is_asked": (not c.fixed_scores_are_no_confidence
                                       or self._confidences(self.primary)),
                "primary": self.primary.manifest(),
                "secondary": self.secondary.manifest() if self.secondary else None,
                "llm": self.llm.manifest() if self.llm else None,
                "typing": self.typing.manifest()}


def summarise(routes: Sequence[Route]) -> dict:
    """Escalation rate and what caused it — the router's own Tabel 3.7 rows."""
    n = len(routes)
    trig = Counter(t for r in routes for t in r.triggers)
    paths = Counter(r.path for r in routes)
    esc = sum(r.escalated for r in routes)
    return {"n_sentences": n, "n_escalated": esc,
            "escalation_rate": esc / n if n else float("nan"),
            "paths": dict(paths),
            "llm_unavailable": paths.get("nlp-fallback", 0),
            "by_trigger": {t: trig.get(t, 0) for t in TRIGGERS},
            "single_trigger_only": dict(Counter(r.triggers[0] for r in routes
                                                if len(r.triggers) == 1))}
