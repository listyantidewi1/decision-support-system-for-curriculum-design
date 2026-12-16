"""Future relevance of a competency from an external report (proposal §3.3.4), step "future-v2".

The proposal: a skill or knowledge that the WEF Future of Jobs Report 2025 (since 2026-12-17
the 2027 edition, a recorded change from the proposal) lists as rising
gets a higher future weight, "sehingga kompetensi yang memuatnya naik prioritasnya pada
pemeringkatan"; the weight is matched at SKILL level and aggregated to the competency
("nilai maksimum atau rerata berbobot prevalensi"); it must be traceable to its source; it
only orders inside a status and never raises one; and it is a GLOBAL external prior, not
evidence of Indonesian need (§2.15).

What this module does, for a finished run and without changing any of its files:

  members      the member skills of a competency are rebuilt from the run's
               `evidence.parquet`: its own phrases and knowledge objects, and the tools and
               knowledge terms named in the SAME SENTENCE as one of its phrases (the
               researcher's sentence rule of 2026-11-22; never the whole posting)
  matching     a member reaches a row of the reference file by its exact canonical key, by a
               term found inside it as whole words, or through its category (the O*NET
               commodity title or ESCO parent group of the chain's lexicon). A term is looked for
               INSIDE a key only when it has two or more runs of letters or digits: two
               words ("machine learning") or one compound joined by a mark ("ci/cd",
               "e-commerce"; switch `match_compound_terms_inside`). A term of one run
               ("testing", "c++") matches only as an exact key. No embedding by default: a
               value built from a similarity cannot be traced to the report
  the floor    a competency HOLDS a listed skill ("kompetensi yang memuatnya") only when at
               least `min_member_share` of its postings name that member AND at least
               `min_member_postings` of them do. The share alone is one or two postings in
               a small competency, where one tool list then decided the lift
  aggregation  reported for every competency: the maximum over the members that pass the
               floor; the prevalence-weighted mean over ALL its member skills, where a
               member no report lists adds nothing to the numerator (and, with
               `mean_honours_floor`, neither does a member under the floor); the mean over
               the listed members only, under that name; and the coverage (share of its
               postings with a listed member). Whichever rule gives the lift, the lift
               names the member that decided it
  raise-only   a row marked "declining" is a label and never lowers. Not listed means
               "tidak tercantum": NO value, never a neutral 0.5
  sources      only the sources in `sources_in_order` (the WEF report) give a lift; other
               reports are shown with their own name; a row without a published source is
               "saran, bukan bukti" and can never order, whatever the configuration says
  editions     the 2025 edition is no source of the order any more. Its counterpart of each
               2027 skill (`edition_match_v1.tsv`) stands in the note of the row, and the
               sensitivity check `editions_must_agree` (off) gives a lift only to a skill
               both editions call rising
  checked      a row that no person has compared with its report gives NO lift
               (`checked_rows_only`, on): it is shown as a label with its note. A draft
               reference therefore lifts nothing unless a run switches that off by name
               (`--include-unchecked-rows`), and such a run says so in its first line
  persistence  the three-part persistence weight of §3.3.4 (current prevalence, corpus
               trend, external prior) is computed here for every competency with a time
               row, with the lift as its prior part, and stored as a REPORTED quantity
               beside the weight of the run. It orders nothing

    python -m competency.future --run DATA/competency/runs/<tag>

writes `<run>/future_relevance.json` (a side file, like `by_stratum.json`). `competency.pipeline`
writes it after a run on the pool; `competency.profile.build` carries it into the profile.

Reference files (tracked, versioned): `competency/future/external_prior_v2.tsv`,
`concordance_v2.tsv` and `edition_match_v1.tsv`, made by `competency.build_future_v2`, with
`SOURCES.md`. The figures are those printed in the 2027 report; no row is checked by a person
yet. Version 1 (the rows of the pre-approval `future_domains.csv`, hand-set scores) stays on
disk unchanged; `future_domains.csv` itself is not edited (the old chain reads it).

Known and not repaired here: a member is what the extractor tagged. Where the extractor cuts
a product name short (the first word of a two-word product tagged as the platform of that
name), the member is wrong and so is the trace; the repair belongs in a lexicon version.

The lift never reaches `competency.contract`: it orders, through
`competency.delta.priority_order_v2`, and it is shown. Every switch of `FutureConfig` is a
STARTING VALUE. Until the reference rows are checked against the report and the extractor is
measured, nothing this module prints is a finding.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from . import CHAIN_LEXICON, STATUS_RANK, WORKING_STATUSES

# v1.1 (2026-12-03, after two reviews of v1 on the same day): a minimum number of postings
# beside the share; compound terms found inside a key; the mean over all members; an
# unchecked row gives no lift by default; every lift names its member under both rules
# v2 (2026-12-17, the researcher's decision): the Future of Jobs Report 2027 in place of the
# 2025 edition (reference files version 2), and the sensitivity check `editions_must_agree`.
# The rules are those of v1.1
FUTURE_VERSION = "future-v2"
FILE_NAME = "future_relevance.json"
# an exercise that lets unchecked rows give a lift: beside the run, under a name no
# profile reads
EXERCISE_FILE_NAME = "future_relevance_unchecked_rows.json"
REPO_ROOT = Path(__file__).resolve().parents[1]
GS_DIR = REPO_ROOT / "DATA" / "gold_standard"
REF_DIR = Path(__file__).resolve().parent / "future"
PRIOR_FILE = REF_DIR / "external_prior_v2.tsv"
CONCORDANCE_FILE = REF_DIR / "concordance_v2.tsv"
EDITION_FILE = REF_DIR / "edition_match_v1.tsv"
# version 1, kept as it was: `load_reference(PRIOR_FILE_V1, CONCORDANCE_FILE_V1)`
PRIOR_FILE_V1 = REF_DIR / "external_prior_v1.tsv"
CONCORDANCE_FILE_V1 = REF_DIR / "concordance_v1.tsv"
LEGACY_DOMAINS = REPO_ROOT / "future_domains.csv"

EVIDENCE_STATUS = "prior eksternal global, bukan bukti kebutuhan Indonesia"
SUGGESTION = "saran, bukan bukti"
NOT_LISTED = "tidak tercantum"
LISTED = "tercantum"
NOTICE = ("ENGINEERING OUTPUT, DRAFT REFERENCE: rows of the reference file have not been "
          "checked against the report by a person, so they give NO lift "
          "here and are shown as labels only; the member skills come from an extractor whose "
          "accuracy has not been measured. Not a finding.")
NOTICE_UNCHECKED = ("ENGINEERING EXERCISE ON UNCHECKED ROWS: this run was told by name to let "
                    "rows order that no person has compared with the report, through links "
                    "from terms to skills that no person has reviewed. It shows what the method "
                    "reaches; it must not be shown as what the report says. The member skills "
                    "come from an extractor whose accuracy has not been measured. Not a finding.")
NOTICE_CHECKED = ("ENGINEERING OUTPUT: the member skills come from an extractor whose accuracy "
                  "has not been measured. Not a finding.")

RISING, DECLINING = "rising", "declining"
EDITIONS_BOTH, EDITIONS_NEW = "rising_in_both_editions", "new_in_the_later_edition"
EDITIONS_DIFFER, EDITIONS_UNCLEAR = "not_rising_in_the_earlier_edition", "no_clear_counterpart"
EDITION_RELATIONS = ("same", "wider", "narrower", "split", "merged", "new", "unclear")
# a row with one of these sources, or with none, is a suggestion: it is loaded and shown,
# and it can never order (proposal §3.6.5: "dicatat sebagai saran model dan bukan sebuah bukti")
SUGGESTION_SOURCES = ("", "expert_consensus", "model_suggestion")
LEGACY_RULE = "legacy-hand-set"
FIGURE_RULE = "figure-percent-v1"
SCORE_RULES = {
    # the one written rule for a checked row: the report's published figure for the skill,
    # in percent (for example the net share of employers who expect its use to rise),
    # divided by 100 and kept inside 0..1. A starting value: the researcher chooses the rule.
    FIGURE_RULE: lambda figure: max(0.0, min(1.0, float(figure) / 100.0)),
}

SCOPE_PHRASE, SCOPE_OBJECT = "phrase", "object"
SCOPE_TOOL, SCOPE_KNOWLEDGE = "sentence_tool", "sentence_knowledge"
SCOPES = (SCOPE_PHRASE, SCOPE_OBJECT, SCOPE_TOOL, SCOPE_KNOWLEDGE)
KIND_EXACT, KIND_PHRASE, KIND_CATEGORY = "exact", "phrase", "category"
_KIND_RANK = {KIND_EXACT: 0, KIND_PHRASE: 1, KIND_CATEGORY: 2}
LINK_TERM, LINK_ONET, LINK_ESCO = "term", "onet_commodity_title", "esco_parent_code"
LINK_KINDS = (LINK_TERM, LINK_ONET, LINK_ESCO)
MAX_BASIS_ROWS = 12
MAX_DECIDING_MEMBERS = 5
AGGREGATIONS = ("max", "prevalence_weighted_mean")
_EDGE = " \t\r\n.,;:!?\"'`()[]{}*-–•"


class ReferenceFileError(ValueError):
    """A reference file that must not be used as it is."""


@dataclass(frozen=True)
class FutureConfig:
    # which parts of a competency count as its member skills (the researcher's sentence
    # rule; soft skills and terms that merely share a posting are not members)
    member_scopes: tuple = SCOPES
    # the floor, in two parts. A competency holds a listed skill only when at least this
    # share of its postings name that member (the starting value used for a quality in a
    # statement) ...
    min_member_share: float = 0.10
    # ... AND at least this many of its postings do. In a small competency the share alone
    # is one or two postings: one tool list then decided the lift (34 of 76 lifts of the
    # first exercise on run v16). 1 = the share alone.
    min_member_postings: int = 3
    aggregation: str = "max"                   # "max" | "prevalence_weighted_mean"
    # under the mean rule: True = a member under the floor adds nothing to the numerator,
    # so that "tercantum" means the same under both rules. False = every listed member adds
    # its part, however rarely it is named (the mean is diluted by all members either way)
    mean_honours_floor: bool = True
    # "member": the floor is asked of one member skill. "report_skill": of all the members
    # that reach one row of the report together (several cloud tools, each under the floor)
    floor_level: str = "member"
    sources_in_order: tuple = ("WEF_FutureOfJobs_2027",)
    # the sensitivity check of 2026-12-17: True = a row of the order gives a lift only when
    # its skill is rising in the 2025 edition too (`edition_match_v1.tsv`)
    editions_must_agree: bool = False
    allow_lowering: bool = False               # True: a "declining" row may give a negative lift
    use_category_links: bool = True            # O*NET commodity title / ESCO parent group
    use_embedding: bool = False                # an ablation that is not built; see _matcher
    # True: a term of two or more runs of letters or digits joined by a mark ("ci/cd",
    # "e-commerce") is found inside a member key as whole words, like a phrase of two words.
    # False: such a term matches only as an exact key (the reading of v1, under which the
    # object "ci/cd pipelines" did not reach the row that the object "ci/cd" reached)
    match_compound_terms_inside: bool = True
    # True: a row that no person has compared with its report gives no lift; it is shown as
    # a label. While the reference is a draft, nothing is lifted. False is an engineering
    # exercise that must be asked for by name; its output says so in its first line.
    checked_rows_only: bool = True
    lexicon_version: str = CHAIN_LEXICON
    version: str = FUTURE_VERSION


# ------------------------------------------------------------------ reference files
@dataclass(frozen=True)
class PriorRow:
    row_id: str
    source: str
    report_skill: str
    direction: str
    published_figure: float | None
    locator: str
    score: float
    score_rule: str
    checked: bool
    horizon_year: str = ""
    note: str = ""
    editions: str = ""          # EDITIONS_*; "" = no edition match is known for the row
    editions_checked: bool = False

    @property
    def is_suggestion(self) -> bool:
        return self.source.strip().lower() in SUGGESTION_SOURCES


@dataclass(frozen=True)
class Link:
    term: str            # lower case: a term, an O*NET commodity title or an ESCO parent code
    kind: str            # LINK_TERM | LINK_ONET | LINK_ESCO
    row_id: str
    author: str
    reviewed: bool
    note: str = ""


@dataclass(frozen=True)
class Reference:
    rows: dict
    links: tuple
    files: dict

    @property
    def is_draft(self) -> bool:
        return any(not r.checked for r in self.rows.values())


def norm(text: str) -> str:
    """The form a term is compared in: one space between words, lower case, no edge marks
    (the form of `competency.evidence.canonical_key` for a phrase)."""
    return " ".join(str(text).split()).strip(_EDGE).lower()


def _read_tsv(path: Path) -> list[dict]:
    lines = [ln for ln in Path(path).read_text(encoding="utf-8-sig").splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    return [{k: (v or "").strip() for k, v in r.items()}
            for r in csv.DictReader(lines, delimiter="\t")]


def file_sha256(path: Path) -> str:
    """Independent of the platform's line endings."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _yes(value: str, what: str) -> bool:
    if value not in ("yes", "no"):
        raise ReferenceFileError(f"{what}: 'yes' or 'no' expected, got {value!r}")
    return value == "yes"


def load_prior_rows(path: Path = PRIOR_FILE) -> dict[str, PriorRow]:
    """row id -> row. Refused: a duplicate id; a score outside 0..1; a row marked as checked
    that has no source, no published figure or no locator, or whose score is not the written
    rule applied to its figure. A row that is NOT yet checked may lack the figure and the
    locator (the draft); a row without a published source is loaded as a suggestion."""
    out: dict[str, PriorRow] = {}
    for r in _read_tsv(path):
        rid = r.get("row_id", "")
        if not rid or rid in out:
            raise ReferenceFileError(f"{path.name}: missing or duplicate row_id {rid!r}")
        if r.get("direction") not in (RISING, DECLINING):
            raise ReferenceFileError(f"{rid}: direction must be {RISING} or {DECLINING}")
        try:
            score = float(r.get("score", ""))
            figure = float(r["published_figure"]) if r.get("published_figure") else None
        except ValueError as exc:
            raise ReferenceFileError(f"{rid}: score and published_figure must be numbers") from exc
        if not 0.0 <= score <= 1.0:
            raise ReferenceFileError(f"{rid}: score {score} is outside 0..1")
        checked = _yes(r.get("checked", ""), f"{rid}.checked")
        rule, locator = r.get("score_rule", ""), r.get("locator", "")
        row = PriorRow(rid, r.get("source", ""), r.get("report_skill", ""), r["direction"],
                       figure, locator, score, rule, checked, r.get("horizon_year", ""),
                       r.get("note", ""))
        if checked:
            if row.is_suggestion or figure is None or not locator:
                raise ReferenceFileError(f"{rid}: a checked row needs a published source, the "
                                      f"report's figure and a page or figure number")
            if rule not in SCORE_RULES:
                raise ReferenceFileError(f"{rid}: a checked row needs a written score rule "
                                      f"({sorted(SCORE_RULES)}), not {rule!r}")
        if figure is not None:
            if rule not in SCORE_RULES:
                raise ReferenceFileError(f"{rid}: a row with a figure needs a written score rule")
            if abs(SCORE_RULES[rule](figure) - score) > 1e-9:
                raise ReferenceFileError(f"{rid}: score {score} is not {rule} applied to {figure}")
        elif rule in SCORE_RULES:
            raise ReferenceFileError(f"{rid}: rule {rule} needs a published figure")
        out[rid] = row
    return out


def load_concordance(path: Path = CONCORDANCE_FILE, rows: Mapping[str, PriorRow] | None = None
                     ) -> tuple[Link, ...]:
    """The links from terms and categories to rows of the prior file. Refused: an unknown
    row; an unknown kind; a term that points to two rows of the SAME source."""
    out, seen = [], {}
    for r in _read_tsv(path):
        term, kind, rid = norm(r.get("term", "")), r.get("kind", ""), r.get("row_id", "")
        if not term or kind not in LINK_KINDS:
            raise ReferenceFileError(f"{path.name}: bad row {r}")
        if rows is not None and rid not in rows:
            raise ReferenceFileError(f"{path.name}: {term!r} points to an unknown row {rid!r}")
        source = rows[rid].source if rows is not None else rid
        if seen.setdefault((kind, term, source), rid) != rid:
            raise ReferenceFileError(f"{path.name}: {term!r} points to two rows of {source}")
        out.append(Link(term, kind, rid, r.get("author", ""),
                        _yes(r.get("reviewed", ""), f"{term}.reviewed"), r.get("note", "")))
    return tuple(out)


def load_editions(path: Path, rows: Mapping[str, PriorRow]) -> dict[str, tuple[str, bool]]:
    """row id -> (how the two editions stand to each other, has a person checked the match).
    A merged skill is rising in both editions only when every one of its older parts was."""
    by_row: dict[str, list[dict]] = {}
    for r in _read_tsv(path):
        if r.get("relation") not in EDITION_RELATIONS:
            raise ReferenceFileError(f"{path.name}: bad row {r}")
        by_row.setdefault(r["row_id"], []).append(r)
    out = {}
    for rid, items in by_row.items():
        relation = items[0]["relation"]
        if rid not in rows:
            continue                         # a skill with a net increase of 0 has no row
        if relation == "new":
            kind = EDITIONS_NEW
        elif relation == "unclear":
            kind = EDITIONS_UNCLEAR
        else:
            kind = (EDITIONS_BOTH if rows[rid].direction == RISING
                    and all(float(r["figure_2025"]) > 0 for r in items) else EDITIONS_DIFFER)
        out[rid] = (kind, all(_yes(r.get("checked", ""), f"{rid}.checked") for r in items))
    return out


def load_reference(prior_path: Path = PRIOR_FILE, concordance_path: Path = CONCORDANCE_FILE,
                   edition_path: Path | None = None) -> Reference:
    """`edition_path`: the match to the earlier edition; None = the tracked one, for the
    tracked prior file only."""
    rows = load_prior_rows(prior_path)
    links = load_concordance(concordance_path, rows)
    if edition_path is None and Path(prior_path) == PRIOR_FILE:
        edition_path = EDITION_FILE
    if edition_path is not None:
        for rid, (kind, seen) in load_editions(Path(edition_path), rows).items():
            rows[rid] = replace(rows[rid], editions=kind, editions_checked=seen)
    return Reference(rows, links, {
        **({"edition_match": {"file": Path(edition_path).name,
                              "sha256": file_sha256(edition_path)}} if edition_path else {}),
        "external_prior": {"file": Path(prior_path).name, "sha256": file_sha256(prior_path),
                           "n_rows": len(rows),
                           "n_rows_checked_against_the_report": sum(
                               r.checked for r in rows.values())},
        "concordance": {"file": Path(concordance_path).name,
                        "sha256": file_sha256(concordance_path), "n_links": len(links),
                        "n_links_reviewed": sum(k.reviewed for k in links)}})


def reference_sha256() -> dict[str, str]:
    """The hashes the configuration registry records."""
    return {PRIOR_FILE.name: file_sha256(PRIOR_FILE),
            CONCORDANCE_FILE.name: file_sha256(CONCORDANCE_FILE),
            EDITION_FILE.name: file_sha256(EDITION_FILE)}


# What is known about single rows of `future_domains.csv` (read from that file and from the
# docstring of its generator). Notes, not corrections: the rows are carried as they are.
_DRAFT_NOTES = {
    "WEF04": "not among the ten report skills the generator's docstring names; check that the "
             "report lists it as a skill before it orders",
    "WEF05": "not among the ten report skills the generator's docstring names; check",
    "WEF07": "not among the ten report skills the generator's docstring names; check",
    "MCK02": "trend_label Moderate_Growth, trend_tier Stable in future_domains.csv",
    "MCK03": "the generator's docstring maps two report skills of WEF to this row, but its "
             "source is McKinsey: not in the order",
    "MCK04": "the id says MCK, the row cites WEF (kept as in future_domains.csv)",
    "MCK05": "the id says MCK, the row cites WEF (kept as in future_domains.csv)",
    "DEC01": "the generator's docstring derives it from declining ROLES, not from a skill",
    "DEC03": "the generator's docstring derives it from a declining role; check",
}
DRAFT_AUTHOR = "future_domains.csv"


def draft_rows(csv_path: Path = LEGACY_DOMAINS) -> tuple[list[dict], list[dict]]:
    """How VERSION 1 of the two reference files was made: one prior row per row of the
    pre-approval `future_domains.csv` (its id, name, source and hand-set score kept; no
    figure, no page; nothing checked), and one concordance row per example term. Nothing is
    added to what that file says. Returns (prior rows, concordance rows); writes nothing."""
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as fh:
        legacy = list(csv.DictReader(fh))
    prior, links, seen = [], [], set()
    for r in legacy:
        score = float(r["trend_score"])
        prior.append({
            "row_id": r["domain_id"], "source": r["source"], "report_skill": r["future_domain"],
            "direction": DECLINING if score < 0 else RISING, "published_figure": "",
            "locator": "", "score": f"{abs(score):g}", "score_rule": LEGACY_RULE,
            "checked": "no", "horizon_year": r.get("horizon_year", ""),
            "note": _DRAFT_NOTES.get(r["domain_id"], "")})
        for term in r["example_terms"].split(","):
            t = norm(term)
            if t and (t, r["domain_id"]) not in seen:
                seen.add((t, r["domain_id"]))
                links.append({"term": t, "kind": LINK_TERM, "row_id": r["domain_id"],
                              "author": DRAFT_AUTHOR, "reviewed": "no", "note": ""})
    return prior, links


# ------------------------------------------------------------------ matching
def category_index(lexicon_version: str = CHAIN_LEXICON) -> dict[str, list[tuple[str, str, str]]]:
    """technology or knowledge name (lower case) -> [(link kind, category value in lower
    case, category as printed)], from the derivation files of the lexicon."""
    from fivetag.lexicon import CS_MARK, LEXICON_ROOT
    folder = LEXICON_ROOT / lexicon_version
    out: dict[str, list[tuple[str, str, str]]] = {}

    def put(name: str, kind: str, value: str, shown: str) -> None:
        item = (kind, value, shown)
        if name and item not in out.setdefault(name, []):
            out[name].append(item)

    onet = folder / "ONET_DERIVATION.tsv"
    if onet.is_file():
        with onet.open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                title = r["onet_commodity_title"].strip()
                entry = r["entry"].rstrip()
                entry = entry[: -len(CS_MARK)] if entry.endswith(CS_MARK) else entry
                for name in (entry, r["onet_example"]):
                    put(norm(name), LINK_ONET, norm(title), title)
    esco = folder / "ESCO_ICT.tsv"
    if esco.is_file():
        with esco.open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                put(norm(r["name"]), LINK_ESCO, norm(r["parent_code"]),
                    f"{r['parent_code']} {r['parent_title']}")
    return out


_RUN = re.compile(r"[a-z0-9]+")


def _phrase_pattern(term: str) -> re.Pattern:
    """The term as whole words: not glued to a letter or digit on either side."""
    return re.compile(r"(?<![a-z0-9])" + r"\s+".join(re.escape(w) for w in term.split())
                      + r"(?![a-z0-9])")


def found_inside(term: str, compound: bool = True) -> bool:
    """May this term be looked for INSIDE a longer member key? Yes for two or more words
    ("machine learning"); yes, when `compound`, for one token of two or more runs of letters
    or digits joined by a mark ("ci/cd", "e-commerce", "tcp/ip"); no for a term of one run
    ("testing", "monitoring", "c++"): a single generic word matches only as an exact key."""
    return len(term.split()) >= 2 or (compound and len(_RUN.findall(term)) >= 2)


class _Matcher:
    """member key -> the rows it reaches: [(member skill, match kind, via, link)]. For one
    member and one source the strongest match is kept: exact, then phrase, then category."""

    def __init__(self, reference: Reference, cfg: FutureConfig,
                 categories: Mapping[str, Sequence[tuple[str, str, str]]] | None):
        if cfg.use_embedding:
            # the switch exists so that the ablation has a name; embedding matching may only
            # SELECT a row, never scale a value, and is not built
            raise NotImplementedError("embedding matching is an ablation that is not built")
        self.rows = reference.rows
        self.exact: dict[str, list[Link]] = {}
        self.by_category: dict[tuple[str, str], list[Link]] = {}
        phrases: dict[str, list[Link]] = {}
        for link in reference.links:
            if link.kind == LINK_TERM:
                self.exact.setdefault(link.term, []).append(link)
                if found_inside(link.term, cfg.match_compound_terms_inside):
                    phrases.setdefault(link.term, []).append(link)
            else:
                self.by_category.setdefault((link.kind, link.term), []).append(link)
        self.phrases = [(t, _phrase_pattern(t), links) for t, links in sorted(phrases.items())]
        # a quick test before the patterns: a phrase can only be found in a key that holds
        # the first run of letters and digits of that phrase as a run of its own
        self.first_runs = {(_RUN.findall(t) or [""])[0] for t in phrases}
        self.categories = categories if cfg.use_category_links and categories else {}
        self._cache: dict[tuple[str, bool], list] = {}

    def hits(self, key: str, with_category: bool) -> list[tuple[str, str, str, Link]]:
        cached = self._cache.get((key, with_category))
        if cached is not None:
            return cached
        best: dict[tuple[str, str], tuple[int, str, str, str, Link]] = {}

        def put(member: str, kind: str, via: str, link: Link) -> None:
            k = (member, self.rows[link.row_id].source)
            if k not in best or _KIND_RANK[kind] < best[k][0]:
                best[k] = (_KIND_RANK[kind], member, kind, via, link)

        for link in self.exact.get(key, ()):
            put(key, KIND_EXACT, "", link)
        runs = _RUN.findall(key)
        if len(runs) >= 2 and not self.first_runs.isdisjoint(runs):
            for term, pattern, links in self.phrases:
                if term != key and pattern.search(key):
                    for link in links:
                        put(term, KIND_PHRASE, "", link)
        if with_category:
            for ckind, value, shown in self.categories.get(key, ()):
                for link in self.by_category.get((ckind, value), ()):
                    put(key, KIND_CATEGORY, f"{ckind}: {shown}", link)
        out = [(m, kind, via, link) for _r, m, kind, via, link in best.values()]
        self._cache[(key, with_category)] = out
        return out


def why_not_ordering(row: PriorRow, cfg: FutureConfig) -> str:
    """'' when a member matched to this row may give a lift, else the reason it is a label."""
    if row.is_suggestion:
        return SUGGESTION
    if row.source not in cfg.sources_in_order:
        return "sumber lain, tidak mengurutkan"
    if cfg.checked_rows_only and not row.checked:
        return "baris belum diperiksa terhadap laporan"
    if row.direction != RISING:
        return "" if cfg.allow_lowering else "tercantum menurun: label saja, tidak menurunkan"
    if cfg.editions_must_agree and (row.editions != EDITIONS_BOTH or (
            cfg.checked_rows_only and not row.editions_checked)):
        return "uji sensitivitas: tidak dipastikan meningkat pada kedua edisi"
    return ""


# ------------------------------------------------------------------ one competency
def _one(members: Mapping[str, dict], n_postings: int, reference: Reference,
         cfg: FutureConfig, *, total_share: float, n_all_members: int) -> dict:
    """The record of one competency from its matched members.
    `members[name]` = {"postings": set, "object_n": int, "scopes": set,
                       "hits": {source: (kind, via, link)}}.
    `total_share`: the shares of ALL its member skills added up, listed by a report or not
    (the denominator of the prevalence-weighted mean); `n_all_members`: how many they are."""
    from .temporal import aggregate
    if cfg.aggregation not in AGGREGATIONS:
        raise ValueError(f"aggregation {cfg.aggregation!r}")
    n = max(1, n_postings)
    entries = []
    raw: dict[str, float] = {}               # the share of a member, not rounded
    for name, m in members.items():
        k = max(len(m["postings"]), m["object_n"])
        share = raw[name] = min(1.0, k / n)
        for _source, (kind, via, link) in sorted(m["hits"].items()):
            row = reference.rows[link.row_id]
            reason = why_not_ordering(row, cfg)
            entries.append({
                "member": name, "scopes": sorted(m["scopes"]), "n_postings": k,
                "share": round(share, 4),
                # the floor of one member: the share AND the number of postings
                "above_floor": (share >= cfg.min_member_share
                                and k >= cfg.min_member_postings),
                "match": kind, "via": via, "row_id": row.row_id,
                "report_skill": row.report_skill, "source": row.source,
                "direction": row.direction, "score": row.score, "score_rule": row.score_rule,
                "row_checked": row.checked, "link_reviewed": link.reviewed,
                "orders": not reason, "label_only_because": reason})
    ordering = [e for e in entries if e["orders"]]
    rising = [e for e in ordering if e["direction"] == RISING]
    # the floor: of one member skill, or of everything that reaches one row of the report
    if cfg.floor_level == "report_skill":
        by_row: dict[str, dict] = {}
        for e in ordering:
            g = by_row.setdefault(e["row_id"], {"postings": set(), "object_n": 0})
            g["postings"] |= members[e["member"]]["postings"]
            g["object_n"] = max(g["object_n"], members[e["member"]]["object_n"])
        row_n = {rid: max(len(g["postings"]), g["object_n"]) for rid, g in by_row.items()}

        def passes(e) -> bool:
            k = row_n[e["row_id"]]
            return min(1.0, k / n) >= cfg.min_member_share and k >= cfg.min_member_postings
    elif cfg.floor_level == "member":
        def passes(e) -> bool:
            return e["above_floor"]
    else:
        raise ValueError(f"floor_level {cfg.floor_level!r}")
    # ---- the maximum: over the rising members that pass the floor
    eligible = [e for e in rising if passes(e)]
    deciding = sorted(eligible, key=lambda e: (-e["score"], -e["share"], e["member"], e["row_id"]))
    value_max = deciding[0]["score"] if deciding else None

    def best_row_per_member(pool) -> list[dict]:
        best: dict[str, dict] = {}
        for e in pool:                       # one weight per member: its best ordering row
            if e["member"] not in best or e["score"] > best[e["member"]]["score"]:
                best[e["member"]] = e
        return list(best.values())

    # ---- the mean over the LISTED members only (what v1 stored as the weighted mean): it
    # cannot fall below the smallest listed score, however rarely the member is named
    listed = best_row_per_member(rising)
    listed_mean = aggregate([(e["score"], raw[e["member"]])
                             for e in listed])["prevalence_weighted_mean"]
    # ---- the prevalence-weighted mean of proposal §3.3.4: over ALL member skills of the
    # competency. A member no report lists has no weight to add; with mean_honours_floor
    # neither has a member the competency does not hold
    contributing = sorted(best_row_per_member(eligible if cfg.mean_honours_floor else rising),
                          key=lambda e: (-e["score"] * raw[e["member"]], -e["score"],
                                         e["member"], e["row_id"]))
    mean = (sum(e["score"] * raw[e["member"]] for e in contributing) / total_share
            if contributing and total_share > 0 else None)
    covered: set = set()
    for e in listed:
        covered |= members[e["member"]]["postings"]
    coverage = min(1.0, max([len(covered)] + [members[e["member"]]["object_n"] for e in listed])
                   / n) if listed else 0.0
    # ---- the lift, and the member skills it rests on (never a value without a member)
    if cfg.aggregation == "max":
        lift, counting = value_max, eligible
        decided = deciding[:1]
    else:
        lift = mean
        counting = eligible if cfg.mean_honours_floor else rising
        decided = contributing[:MAX_DECIDING_MEMBERS]
    decided_by = decided[0] if decided else None
    if cfg.allow_lowering and lift is None:
        falling = sorted((e for e in ordering if e["direction"] == DECLINING and passes(e)),
                         key=lambda e: (-e["score"], -e["share"], e["member"]))
        if falling:
            lift, decided_by, decided, counting = -falling[0]["score"], falling[0], falling[:1], falling
    counts = {id(e) for e in counting}
    for e in entries:
        e["counts"] = id(e) in counts        # does this row take part in the value?
    entries.sort(key=lambda e: (not e["orders"], not e["above_floor"], -e["share"],
                                -e["score"], e["member"], e["row_id"]))
    basis = entries[:MAX_BASIS_ROWS]
    if decided_by is not None and decided_by not in basis:
        basis = [decided_by] + basis[:MAX_BASIS_ROWS - 1]
    labels = sorted({(e["source"], e["report_skill"], e["label_only_because"])
                     for e in entries if not e["orders"] and e["above_floor"]})
    floor = [e for e in entries if e["above_floor"]]
    matched = {"sources_any": sorted({e["source"] for e in entries}),
               "sources_above_floor": sorted({e["source"] for e in floor}),
               "kinds_any": sorted({e["match"] for e in entries}),
               "kinds_above_floor": sorted({e["match"] for e in floor}),
               "kinds_ordering_above_floor": sorted({e["match"] for e in floor if e["orders"]})}
    return {
        "matched": matched,
        "lift": None if lift is None else round(lift, 6),
        "label": LISTED if lift is not None else NOT_LISTED,
        "aggregation": cfg.aggregation, "max": value_max,
        "prevalence_weighted_mean": None if mean is None else round(mean, 6),
        "mean_over_listed_members": None if listed_mean is None else round(listed_mean, 6),
        "coverage": round(coverage, 4), "n_postings": n_postings,
        "n_member_skills": n_all_members, "sum_of_member_shares": round(total_share, 4),
        "decided_by": decided_by,
        "decided_by_members": [
            {"member": e["member"], "row_id": e["row_id"], "report_skill": e["report_skill"],
             "source": e["source"], "n_postings": e["n_postings"], "share": e["share"],
             "score": e["score"],
             **({"part_of_the_mean": round(e["score"] * raw[e["member"]] / total_share, 6)}
                if cfg.aggregation != "max" and lift is not None and lift >= 0
                and total_share > 0 else {})}
            for e in decided],
        "basis": basis, "n_matched_members": len(members), "n_basis_rows": len(entries),
        "other_listings": [{"source": s, "report_skill": k, "label_only_because": why}
                           for s, k, why in labels],
        "evidence_status": EVIDENCE_STATUS, "version": cfg.version}


# ------------------------------------------------------------------ a whole run
def compute(competencies: Sequence[Mapping], evidence_rows: Iterable[Sequence] | None,
            reference: Reference | None = None, cfg: FutureConfig | None = None, *,
            categories: Mapping[str, Sequence[tuple[str, str, str]]] | None = None,
            collected: Sequence[Mapping] | None = None, temporal_cfg=None) -> dict:
    """{"version", "config", "files", "rows", "competencies": {id: record},
    "persistence_with_the_prior", "summary"}.

    `competencies`: records shaped like those of `competencies.json` (competency_id,
    evidence.evidence_ids, evidence.knowledge_objects, contract.status, n_postings, and
    `temporal` when the run analysed time).
    `evidence_rows`: (evidence_id, sentence_id, posting_id, tag, key) for every unit of the
    run. `categories`: see `category_index`; None reads the lexicon named in the config.
    `collected`: the result of `collect` for the same competencies and matching switches,
    when it is already at hand (the evidence rows are then not read).
    `temporal_cfg`: the settings of the run's time analysis, for the reported persistence
    weight; None = the defaults."""
    cfg = cfg or FutureConfig()
    reference = reference or load_reference()
    if collected is None:
        collected = collect(competencies, evidence_rows, reference, cfg, categories=categories)
    out = {x["competency_id"]: _record(x, reference, cfg) for x in collected}
    unchecked_order = reference.is_draft and not cfg.checked_rows_only
    result = {"version": cfg.version,
              "notice": (NOTICE_UNCHECKED if unchecked_order else NOTICE if reference.is_draft
                         else NOTICE_CHECKED),
              "evidence_status": EVIDENCE_STATUS,
              "reference_is_a_draft": reference.is_draft,
              "unchecked_rows_give_a_lift": unchecked_order,
              "rule": rule_text(cfg),
              "config": asdict(cfg), "files": reference.files,
              "sources": _sources(reference, cfg),
              "rows": {r.row_id: {"source": r.source, "report_skill": r.report_skill,
                                  "direction": r.direction, "score": r.score,
                                  "score_rule": r.score_rule, "checked": r.checked,
                                  "note": r.note, "may_order": not why_not_ordering(r, cfg),
                                  "label_only_because": why_not_ordering(r, cfg)}
                       for r in reference.rows.values()},
              "competencies": out}
    result["persistence_with_the_prior"] = persistence_with_prior(competencies, out, temporal_cfg)
    result["summary"] = summarise(competencies, out, cfg)
    return result


def rule_text(cfg: FutureConfig) -> str:
    floor = (f"named in at least {cfg.min_member_share:.0%} of the competency's postings and in "
             f"at least {cfg.min_member_postings} of them")
    if cfg.aggregation == "max":
        value = f"the lift is the maximum over the members {floor}"
    else:
        value = ("the lift is the prevalence-weighted mean over ALL member skills, a member no "
                 "report lists adding nothing"
                 + (f", and neither a member that is not {floor}" if cfg.mean_honours_floor
                    else "; the floor is not asked under this rule"))
    return ("member skills from the run's evidence (own phrases and knowledge objects; tools "
            "and knowledge terms of the same sentence); exact key, a term of two or more words "
            + ("or one compound token " if cfg.match_compound_terms_inside else "")
            + "found inside as whole words, or category; " + value + "; raise-only; not listed "
            "= no value; only the sources in the order give a lift"
            + ("; a row not yet checked against its report gives none" if cfg.checked_rows_only
               else "; ROWS NOT YET CHECKED AGAINST THE REPORT GIVE A LIFT HERE (exercise)"))


def collect(competencies: Sequence[Mapping], evidence_rows: Iterable[Sequence],
            reference: Reference, cfg: FutureConfig, *,
            categories: Mapping[str, Sequence[tuple[str, str, str]]] | None = None) -> list[dict]:
    """The member skills of every competency, the slow part of the step. It depends on the
    member scopes and on the matching switches, not on the floor, the rule or the draft
    switch, so those can be varied on one collection. Per competency:
    {"competency_id", "members" (the listed ones, see `_one`), "n_postings",
     "total_share" and "n_member_skills" (over ALL its member skills)}.

    Every unit of the member scopes counts as a member skill under one name: the report
    term found in it, or, when no row is reached, its own key."""
    unknown = set(cfg.member_scopes) - set(SCOPES)
    if unknown:
        raise ValueError(f"unknown member scopes {sorted(unknown)}")
    if categories is None and cfg.use_category_links:
        categories = category_index(cfg.lexicon_version)
    matcher = _Matcher(reference, cfg, categories)
    by_id: dict[str, tuple[str, str, str]] = {}
    by_sentence: dict[str, list[tuple[str, str]]] = {}
    for eid, sid, pid, tag, key in evidence_rows:
        by_id[str(eid)] = (str(sid), str(pid), str(key))
        if tag in ("TT", "KN"):
            by_sentence.setdefault(str(sid), []).append((str(tag), str(key)))
    scopes = set(cfg.member_scopes)
    out: list[dict] = []
    for c in competencies:
        members: dict[str, dict] = {}
        everyone: dict[str, list] = {}       # member name -> [postings, count stored by the run]

        def add(key: str, scope: str, posting: str | None, object_n: int = 0) -> None:
            if not key:
                return
            hits = matcher.hits(key, scope in (SCOPE_TOOL, SCOPE_KNOWLEDGE))
            for name in {h[0] for h in hits} or {key}:
                e = everyone.setdefault(name, [set(), 0])
                if posting is not None:
                    e[0].add(posting)
                e[1] = max(e[1], object_n)
            for name, kind, via, link in hits:
                m = members.setdefault(name, {"postings": set(), "object_n": 0,
                                              "scopes": set(), "hits": {}})
                if posting is not None:
                    m["postings"].add(posting)
                m["object_n"] = max(m["object_n"], object_n)
                m["scopes"].add(scope)
                source = reference.rows[link.row_id].source
                if source not in m["hits"] or _KIND_RANK[kind] < _KIND_RANK[m["hits"][source][0]]:
                    m["hits"][source] = (kind, via, link)

        ev = c.get("evidence") or {}
        own = [by_id[i] for i in ev.get("evidence_ids", []) if i in by_id]
        postings = {p for _s, p, _k in own}
        seen_sentences: set[str] = set()
        for sid, pid, key in own:
            if SCOPE_PHRASE in scopes:
                add(key, SCOPE_PHRASE, pid)
            if sid in seen_sentences:
                continue
            seen_sentences.add(sid)
            for tag, key2 in by_sentence.get(sid, ()):
                scope = SCOPE_TOOL if tag == "TT" else SCOPE_KNOWLEDGE
                if scope in scopes:
                    add(key2, scope, pid)
        if SCOPE_OBJECT in scopes:
            # the knowledge the competency acts on, with the count the run stored for it
            # (the run keeps no posting list per object)
            for o in ev.get("knowledge_objects") or []:
                add(norm(o.get("text", "")), SCOPE_OBJECT, None, int(o.get("n_postings") or 0))
        n = len(postings) or int(c.get("n_postings") or 0)
        out.append({"competency_id": c["competency_id"], "members": members, "n_postings": n,
                    "total_share": sum(min(1.0, max(len(p), k) / max(1, n))
                                       for p, k in everyone.values()),
                    "n_member_skills": len(everyone)})
    return out


def _record(x: Mapping, reference: Reference, cfg: FutureConfig) -> dict:
    return _one(x["members"], x["n_postings"], reference, cfg, total_share=x["total_share"],
                n_all_members=x["n_member_skills"])


def persistence_with_prior(competencies: Sequence[Mapping], records: dict[str, dict],
                           temporal_cfg=None) -> dict:
    """The persistence weight of proposal §3.3.4 and Tabel 1.2 with all three of its parts
    for a competency: current prevalence, corpus trend, and the external prior, which is the
    lift (temporal-v2: no prior part for a competency no report lists). Computed for every
    competency that has a time row, from the figures the run stored, and written into each
    record under "persistence" BESIDE the weight of the run.

    It is a REPORTED quantity. No order reads it: the first order reads the weight of the
    run, the second the lift itself, so that the external prior enters one order once."""
    from .temporal import TemporalConfig, persistence_parts
    tc = temporal_cfg or TemporalConfig()
    timed = [c for c in competencies
             if (c.get("temporal") or {}).get("current_share") is not None
             and (c.get("temporal") or {}).get("relative_slope") is not None]
    for r in records.values():
        r["persistence"] = None
    block = {"version": tc.version,
             "formula": (f"{tc.weight_prevalence:g} x percentile of the current share + "
                         f"{tc.weight_trend:g} x percentile of the relative slope + "
                         f"{tc.weight_prior:g} x prior; the prior is the lift, 0..1, and a "
                         f"competency no report lists has no prior part"),
             "role": ("reported quantity (proposal 3.3.4, Tabel 1.2); it orders nothing: the "
                      "first order reads the weight of the run, the second order reads the "
                      "lift, so the external prior enters one order once"),
             "n_with_a_time_row": len(timed), "n_with_a_prior": 0,
             "n_whose_run_weight_is_reproduced": 0}
    if not timed:
        return block
    lifts = [(records.get(c["competency_id"]) or {}).get("lift") for c in timed]
    shares = [c["temporal"]["current_share"] for c in timed]
    slopes = [c["temporal"]["relative_slope"] for c in timed]
    for c, lift, p in zip(timed, lifts, persistence_parts(shares, slopes, lifts, tc)):
        rec = records.get(c["competency_id"])
        if rec is None:
            continue
        stored = c["temporal"].get("persistence_weight")
        # what the run computed: the same two parts and a constant in place of the prior
        as_run = p["parts"]["prevalence"] + p["parts"]["trend"] + tc.weight_prior * 0.5
        same = stored is not None and abs(as_run - stored) < 1e-9
        block["n_whose_run_weight_is_reproduced"] += same
        block["n_with_a_prior"] += p["prior"] is not None
        d = rec.get("decided_by") or {}
        rec["persistence"] = {
            "weight_with_the_prior": round(p["weight"], 6),
            "parts": {k: round(v, 6) for k, v in p["parts"].items()},
            "prior": p["prior"], "prior_source": d.get("source", "") if lift is not None else "",
            "weight_of_the_run": stored, "run_weight_reproduced": bool(same)}
    return block


def _sources(reference: Reference, cfg: FutureConfig) -> dict:
    out: dict[str, dict] = {}
    for r in reference.rows.values():
        name = r.source or "(tanpa sumber)"
        s = out.setdefault(name, {"n_rows": 0, "n_rows_checked": 0, "n_rows_declining": 0,
                                  "role": ""})
        s["n_rows"] += 1
        s["n_rows_checked"] += r.checked
        s["n_rows_declining"] += r.direction == DECLINING
        s["role"] = (SUGGESTION if r.is_suggestion else
                     "mengurutkan" if r.source in cfg.sources_in_order else
                     "ditampilkan, tidak mengurutkan")
    return out


def _count(values: Iterable) -> dict:
    out: dict = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], str(kv[0]))))


def _block(ids: Sequence[str], records: Mapping[str, dict]) -> dict:
    """Counts over one list of competencies."""
    recs = [records[i] for i in ids]
    lifted = [r for r in recs if r["lift"] is not None]
    both = [(r["max"], r["prevalence_weighted_mean"]) for r in recs
            if r["max"] is not None and r["prevalence_weighted_mean"] is not None]
    listed_only = [r["mean_over_listed_members"] for r in recs
                   if r.get("mean_over_listed_members") is not None]
    no_max_cov = [r["coverage"] for r in recs
                  if r["max"] is None and r.get("mean_over_listed_members") is not None]
    by_source_any: dict[str, int] = {}
    by_source_floor: dict[str, int] = {}
    kind_any: dict[str, int] = {}
    kind_floor: dict[str, int] = {}
    kind_ordering_floor: dict[str, int] = {}
    for r in recs:
        m = r["matched"]
        for group, target in ((m["sources_any"], by_source_any),
                              (m["sources_above_floor"], by_source_floor),
                              (m["kinds_any"], kind_any), (m["kinds_above_floor"], kind_floor),
                              (m["kinds_ordering_above_floor"], kind_ordering_floor)):
            for x in group:
                target[x] = target.get(x, 0) + 1
    out = {
        "n": len(recs),
        "n_with_a_matched_member_of_any_source": sum(1 for r in recs if r["n_matched_members"]),
        "n_with_a_lift": len(lifted),
        "n_not_listed": len(recs) - len(lifted),
        "competencies_per_source": {
            "any matched member": dict(sorted(by_source_any.items())),
            "a member at or above the floor": dict(sorted(by_source_floor.items()))},
        "competencies_per_match_kind": {
            "any matched member": dict(sorted(kind_any.items())),
            "a member at or above the floor": dict(sorted(kind_floor.items())),
            "an ordering member at or above the floor": dict(sorted(kind_ordering_floor.items())),
            "the deciding member": _count(r["decided_by"]["match"] for r in lifted
                                          if r["decided_by"])},
        "lifted_per_report_skill": _count(
            f"{r['decided_by']['row_id']} {r['decided_by']['report_skill']}"
            for r in lifted if r["decided_by"]),
        "lifted_per_deciding_member": dict(list(_count(
            r["decided_by"]["member"] for r in lifted if r["decided_by"]).items())[:15]),
        "lift_values": dict(list(_count(r["lift"] for r in lifted).items())[:15]),
        # does the competency itself name the listed skill (its own phrase or the knowledge
        # it acts on), or does a tool or term of the same sentence carry the lift alone?
        "lifted_per_deciding_scope": _count(
            ("the competency's own phrase or object"
             if set(r["decided_by"]["scopes"]) & {SCOPE_PHRASE, SCOPE_OBJECT}
             else "a tool or term of the same sentence only")
            for r in lifted if r["decided_by"]),
        "n_lifted_without_a_named_member": sum(1 for r in lifted if not r["decided_by"]),
        "n_lifted_whose_deciding_member_is_named_in_fewer_than_3_postings": sum(
            1 for r in lifted if r["decided_by"] and r["decided_by"]["n_postings"] < 3),
        "n_lifted_whose_deciding_member_is_named_in_fewer_than_5_postings": sum(
            1 for r in lifted if r["decided_by"] and r["decided_by"]["n_postings"] < 5),
        "max_against_weighted_mean": {
            "what": "the mean is the prevalence-weighted mean over ALL member skills of the "
                    "competency (a member no report lists adds nothing); it is never above "
                    "the maximum",
            "n_with_both": len(both),
            "n_with_a_mean_but_no_max": sum(1 for r in recs if r["max"] is None
                                           and r["prevalence_weighted_mean"] is not None),
            "n_equal": sum(1 for a, b in both if abs(a - b) < 1e-9),
            "n_mean_below_max": sum(1 for a, b in both if b < a - 1e-9),
            "mean_of_max": round(sum(a for a, _ in both) / len(both), 4) if both else None,
            "mean_of_weighted_mean": round(sum(b for _, b in both) / len(both), 4)
            if both else None,
            "median_of_weighted_mean": (round(sorted(b for _, b in both)[len(both) // 2], 4)
                                        if both else None),
            "largest_weighted_mean": round(max(b for _, b in both), 4) if both else None,
            "n_distinct_values_max": len({a for a, _ in both}),
            "n_distinct_values_weighted_mean": len({round(b, 6) for _, b in both}),
            "median_coverage_of_the_lifted": (sorted(r["coverage"] for r in lifted)[
                len(lifted) // 2] if lifted else None)},
        # the figure v1 stored under the name of the weighted mean: over the listed members
        # only, so it cannot fall below the smallest listed score. Kept under its own name.
        "mean_over_listed_members_only": {
            "n_with_it": len(listed_only),
            "n_with_it_but_no_max": sum(1 for r in recs if r["max"] is None
                                        and r.get("mean_over_listed_members") is not None),
            "lowest": round(min(listed_only), 4) if listed_only else None,
            "median_coverage_of_those_without_a_max": (
                sorted(no_max_cov)[len(no_max_cov) // 2] if no_max_cov else None)}}
    if len(both) >= 3 and len({a for a, _ in both}) > 1 and len({b for _, b in both}) > 1:
        from scipy import stats
        rho = stats.spearmanr([a for a, _ in both], [b for _, b in both]).statistic
        out["max_against_weighted_mean"]["spearman"] = None if rho != rho else round(float(rho), 4)
    return out


def order_comparison(competencies: Sequence[Mapping], records: Mapping[str, dict],
                     priority_cfg=None, top_ks: Sequence[int] = (20, 50),
                     indonesian_postings: Mapping[str, int] | None = None,
                     n_moves: int = 15) -> dict:
    """The working list ordered by priority-v2 WITH the lift and WITHOUT it (the ablation
    "tanpa future weight": the demand order): overlap of the top lists, Spearman of the
    ranks, and the largest moves."""
    from .delta import PriorityConfig, priority_order, priority_order_v2
    cfg = priority_cfg or PriorityConfig()
    work = [c for c in competencies if c["contract"]["status"] in WORKING_STATUSES]
    lifts = {cid: r["lift"] for cid, r in records.items()}
    with_lift = [c["competency_id"] for c in priority_order_v2(work, cfg, future=lifts)]
    off = PriorityConfig(**{**asdict(cfg), "use_future": False})
    without = [c["competency_id"] for c in priority_order_v2(work, off, future=lifts)]
    old = [c["competency_id"] for c in priority_order(work)]
    rank_with = {cid: i for i, cid in enumerate(with_lift, 1)}
    rank_without = {cid: i for i, cid in enumerate(without, 1)}
    by_id = {c["competency_id"]: c for c in work}

    def overlap(a: Sequence[str], b: Sequence[str]) -> dict:
        out = {}
        for k in top_ks:
            if k <= len(a):
                sa, sb = set(a[:k]), set(b[:k])
                out[str(k)] = {"shared": len(sa & sb), "jaccard": round(len(sa & sb) / len(sa | sb), 4)}
        return out

    def spearman(a: Mapping[str, int], b: Mapping[str, int]) -> float | None:
        if len(a) < 3:
            return None
        from scipy import stats
        ids = sorted(a)
        rho = stats.spearmanr([a[i] for i in ids], [b[i] for i in ids]).statistic
        return None if rho != rho else round(float(rho), 4)

    def move(cid: str) -> dict:
        c = by_id[cid]
        row = {"competency_id": cid, "statement": (c.get("statement") or {}).get("text", ""),
               "n_postings": c.get("n_postings"), "lift": lifts.get(cid),
               "rank_without_the_lift": rank_without[cid], "rank_with_the_lift": rank_with[cid],
               "places_moved_up": rank_without[cid] - rank_with[cid]}
        d = (records.get(cid) or {}).get("decided_by")
        if d:
            row["through"] = f"{d['member']} -> {d['row_id']} {d['report_skill']} ({d['share']:.0%})"
        if indonesian_postings is not None:
            row["indonesian_postings"] = indonesian_postings.get(cid)
        return row

    moved = sorted(work, key=lambda c: (-(rank_without[c["competency_id"]]
                                          - rank_with[c["competency_id"]]), c["competency_id"]))
    lifted = [cid for cid in rank_with if lifts.get(cid) is not None]
    out = {"priority": asdict(cfg), "n_working_list": len(work), "n_lifted": len(lifted),
           "with_against_without_the_lift": {
               "top_k_overlap": overlap(with_lift, without),
               "spearman_of_ranks": spearman(rank_with, rank_without),
               "n_that_change_rank": sum(1 for i in rank_with if rank_with[i] != rank_without[i]),
               "largest_moves_up": [move(c["competency_id"]) for c in moved[:n_moves]
                                    if rank_without[c["competency_id"]]
                                    > rank_with[c["competency_id"]]],
               "largest_moves_down": [move(c["competency_id"]) for c in moved[::-1][:n_moves]
                                      if rank_without[c["competency_id"]]
                                      < rank_with[c["competency_id"]]],
               "n_entering_the_top": {str(k): len(set(with_lift[:k]) - set(without[:k]))
                                      for k in top_ks if k <= len(work)}},
           "with_the_lift_against_the_persistence_order": {
               "top_k_overlap": overlap(with_lift, old),
               "spearman_of_ranks": spearman(rank_with, {cid: i for i, cid in enumerate(old, 1)})},
           "the_demand_order_against_the_persistence_order": {
               "top_k_overlap": overlap(without, old),
               "spearman_of_ranks": spearman(rank_without,
                                             {cid: i for i, cid in enumerate(old, 1)})}}
    if indonesian_postings is not None:
        idn = [indonesian_postings.get(cid) for cid in lifted]
        known = [k for k in idn if k is not None]
        out["lifted_and_indonesian_postings"] = {
            "n_lifted": len(lifted), "n_with_a_known_count": len(known),
            "n_with_no_indonesian_posting": sum(1 for k in known if k == 0),
            "n_with_fewer_than_5_indonesian_postings": sum(1 for k in known if k < 5),
            "in_the_top_50_with_fewer_than_5": sum(
                1 for cid in with_lift[:50] if lifts.get(cid) is not None
                and (indonesian_postings.get(cid) or 0) < 5)}
    return out


def summarise(competencies: Sequence[Mapping], records: Mapping[str, dict],
              cfg: FutureConfig) -> dict:
    ids = [c["competency_id"] for c in competencies]
    work = [c["competency_id"] for c in competencies
            if (c.get("contract") or {}).get("status") in WORKING_STATUSES]
    return {"working_list_statuses": [s for s in sorted(WORKING_STATUSES, key=STATUS_RANK.get)],
            "working_list": _block(work, records), "all_competencies": _block(ids, records)}


def variants(collected: Sequence[Mapping], competencies: Sequence[Mapping],
             reference: Reference, cfg: FutureConfig, priority_cfg=None) -> dict:
    """The same member skills under other settings of the floor, the rule and the draft
    switch, one setting changed at a time: how many competencies of the working list get a
    lift, and how far the second order then stands from the demand order. Computed in
    memory; no variant writes a lift into a record."""
    other = next(a for a in AGGREGATIONS if a != cfg.aggregation)
    named = {"as configured": cfg}
    for k in (1, 3, 5):
        named[f"min_member_postings={k}" + (" (the share alone)" if k == 1 else "")] = replace(
            cfg, min_member_postings=k)
    named[f"aggregation={other}"] = replace(cfg, aggregation=other)
    if other == "prevalence_weighted_mean" or cfg.aggregation == "prevalence_weighted_mean":
        named["aggregation=prevalence_weighted_mean, mean_honours_floor="
              f"{not cfg.mean_honours_floor}"] = replace(
            cfg, aggregation="prevalence_weighted_mean",
            mean_honours_floor=not cfg.mean_honours_floor)
    named[f"editions_must_agree={not cfg.editions_must_agree}"] = replace(
        cfg, editions_must_agree=not cfg.editions_must_agree)
    named[f"checked_rows_only={not cfg.checked_rows_only}"] = replace(
        cfg, checked_rows_only=not cfg.checked_rows_only)
    out = {}
    for name, v in named.items():
        records = {x["competency_id"]: _record(x, reference, v) for x in collected}
        o = order_comparison(competencies, records, priority_cfg, n_moves=0)
        w = o["with_against_without_the_lift"]
        out[name] = {"n_lifted_in_the_working_list": o["n_lifted"],
                     "top_k_shared_with_the_demand_order": {
                         k: x["shared"] for k, x in w["top_k_overlap"].items()},
                     "spearman_with_the_demand_order": w["spearman_of_ranks"]}
    return out


def write(run_dir: Path, cfg: FutureConfig | None = None, *, out_name: str = FILE_NAME,
          reference: Reference | None = None) -> dict:
    """Compute the future relevance of a finished run and write `<run>/future_relevance.json`.
    The run's own files are read, never changed.

    An exercise that lets unchecked rows of a draft reference give a lift is refused under
    that file name: it is the file a profile carries, and a reader must never be shown an
    order made from rows nobody compared with the report. Give such a run another name
    (`EXERCISE_FILE_NAME`)."""
    import pandas as pd
    run_dir = Path(run_dir).resolve()
    if GS_DIR.resolve() == run_dir or GS_DIR.resolve() in run_dir.parents:
        raise ValueError("future relevance must not be written under DATA/gold_standard/")
    cfg = cfg or FutureConfig()
    reference = reference or load_reference()
    if reference.is_draft and not cfg.checked_rows_only and out_name == FILE_NAME:
        raise ValueError(f"an exercise on unchecked rows must not be written as {FILE_NAME} "
                         f"(the file a profile carries); use out_name={EXERCISE_FILE_NAME!r}")
    comps = json.loads((run_dir / "competencies.json").read_text(encoding="utf-8"))
    ev = pd.read_parquet(run_dir / "evidence.parquet",
                         columns=["evidence_id", "sentence_id", "posting_id", "tag", "key"])
    collected = collect(comps, zip(ev["evidence_id"], ev["sentence_id"],
                                   ev["posting_id"].astype(str), ev["tag"], ev["key"]),
                        reference, cfg)
    out = compute(comps, None, reference, cfg, collected=collected,
                  temporal_cfg=_temporal_config_of(run_dir))
    out["run"] = run_dir.name
    from . import strata
    by = strata.load(run_dir) or {}
    idn = {cid: (v.get("indonesia") or {}).get("n_postings")
           for cid, v in (by.get("competencies") or {}).items()} or None
    out["summary"]["order"] = order_comparison(comps, out["competencies"],
                                               indonesian_postings=idn)
    out["summary"]["variants"] = variants(collected, comps, reference, cfg)
    (run_dir / out_name).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    return out


def _temporal_config_of(run_dir: Path):
    """The settings the run's time analysis recorded (runs since temporal-v2), else None."""
    from dataclasses import fields
    from .temporal import TemporalConfig
    report = run_dir / "report.json"
    if not report.is_file():
        return None
    stored = (json.loads(report.read_text(encoding="utf-8")).get("temporal") or {}).get("config")
    if not stored:
        return None
    known = {f.name for f in fields(TemporalConfig)}
    return TemporalConfig(**{k: v for k, v in stored.items() if k in known})


def load(run_dir: Path) -> dict | None:
    f = Path(run_dir) / FILE_NAME
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def main(argv=None) -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d = FutureConfig()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--aggregation", default=d.aggregation,
                    choices=["max", "prevalence_weighted_mean"])
    ap.add_argument("--min-member-share", type=float, default=d.min_member_share)
    ap.add_argument("--min-member-postings", type=int, default=d.min_member_postings,
                    help="1 = the share alone")
    ap.add_argument("--mean-ignores-floor", action="store_true",
                    help="under the mean rule, let members under the floor add their part")
    ap.add_argument("--floor-level", default=d.floor_level, choices=["member", "report_skill"])
    ap.add_argument("--no-category-links", action="store_true")
    ap.add_argument("--editions-must-agree", action="store_true",
                    help="sensitivity check: a lift only for a skill rising in both editions; "
                         "give it another --out-name")
    ap.add_argument("--no-compound-terms", action="store_true",
                    help="a term such as 'ci/cd' matches only as an exact key")
    ap.add_argument("--include-unchecked-rows", action="store_true",
                    help="ENGINEERING EXERCISE: let rows that nobody compared with the report "
                         f"give a lift. Written as {EXERCISE_FILE_NAME}, never as the side "
                         "file a profile carries")
    ap.add_argument("--out-name", default=None,
                    help="another file name for an ablation, so the run's side file is kept")
    a = ap.parse_args(argv)
    cfg = FutureConfig(aggregation=a.aggregation, min_member_share=a.min_member_share,
                       min_member_postings=a.min_member_postings,
                       mean_honours_floor=not a.mean_ignores_floor,
                       floor_level=a.floor_level, use_category_links=not a.no_category_links,
                       match_compound_terms_inside=not a.no_compound_terms,
                       checked_rows_only=not a.include_unchecked_rows,
                       editions_must_agree=a.editions_must_agree)
    out_name = a.out_name or (EXERCISE_FILE_NAME if a.include_unchecked_rows else FILE_NAME)
    out = write(Path(a.run), cfg, out_name=out_name)
    print(json.dumps({"written": out_name,
                      **{k: out[k] for k in ("version", "run", "notice", "config", "files",
                                             "sources", "persistence_with_the_prior",
                                             "summary")}},
                     indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
