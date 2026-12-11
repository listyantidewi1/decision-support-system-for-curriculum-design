"""One assessable competency statement per valid group, checked against its evidence.

Proposal §3.3.1: "sistem merumuskan satu pernyataan kompetensi yang diawali
kata kerja operasional (Krathwohl, 2002) dan dapat dinilai", and a statement
without enough support in its evidence is rejected or re-anchored.

Two ways to write the statement, for the two kinds of pipeline:

  deterministic  (P1: NLP and rules, no LLM). The verb is the one the postings
                 themselves use most in the group; the object is taken from the
                 most frequent phrase with that verb; the technologies are the
                 ones that share sentences with the group. Every word comes
                 from the evidence, so it is grounded by construction. It is
                 also stiff: it reads like the postings, not like a curriculum.

  llm            (P2 / P3). A model is given the group's evidence package and
                 asked for a statement in a fixed JSON shape. Its answer is
                 NOT trusted: the verb must be an operational verb of the table,
                 every technology it names must be in the group's own list, and
                 the grounding score must reach the threshold. If any check
                 fails, the deterministic statement is used and the failure is
                 recorded.

The verb table (VERBS) assigns each operational verb a level of Krathwohl's
cognitive process dimension. It is a first version written by the developer and
has NOT been reviewed by an expert; the table carries a version so a reviewed
one can replace it without confusion.

How a phrase is read (`split_verb_object`, `read_phrase`) follows word-order rules
of English and Indonesian, each with a switch in `ReadingConfig` (EXP-038):

  * a run of coordinated verbs continues only across a joiner ("and", "or", a
    comma): "create and execute test cases" is create + execute acting on "test
    cases", not three verbs acting on "cases";
  * a past participle that opens a phrase is a modifier ("automated testing");
  * the word after a joiner that ends a run of verbs is a verb even when the table
    does not know it, when it has the shape of the run's verbs ("troubleshoot and
    resolve issues"; "plan and refine together" has no object, not the object
    "refine");
  * a pair the corpus writes as the OBJECT of other verbs ("execute test cases",
    "maintain test automation") is a compound noun where it opens a phrase that
    stands in a noun's place in its sentences: the Reader of `competency.structure`
    decides, phrase by phrase, and passes the pairs in;
  * after an Indonesian light verb ("melakukan review") the statement stays
    Indonesian, and an English noun phrase ends at a comma or an Indonesian word;
  * the method's default verb is never put in front of a phrase that opens with a
    verb of its own ("Perform Implement automated build");
  * a statement whose only word after its verb is shaped like an adjective or is an
    adverb was cut before its noun: a fragment ("Build strong", "Operate global");
  * after the review of 2026-11-22: a verb list with a comma left out ("design implement
    and maintain"), an -ing word written with its noun as an object ("logging tools")
    after a joiner, a preposition after a verb the table lacks ("report on"), only the
    meN-/ber- forms as Indonesian verbs, a statement whose light verb acts on a noun
    naming a thing ("Perform test cases": `Statement.names_work` False), and a default
    statement built from a phrase that names no tool.
Every switch off gives the reading of `deterministic-v1` (run e0_pool_all_v9).
"""
from __future__ import annotations

import dataclasses
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .grouping import SPECIFIC_WORK_VERBS, Group, _verb_en

# The rule statement's method and version. v2 (2026-11-22, EXP-038): the reading rules
# of `ReadingConfig`; v1 is every switch off. v2.4 (2026-12-04, EXP-062): the researcher's
# answers (4) and (6) of 2026-12-03, `participation_verb_reads_as_light` and
# `kind_adjective_names_the_object`.
RULE_METHOD = "deterministic-v2.4"
VERB_TABLE_VERSION = "verbs-v2.3-sourced-unreviewed"
VERB_TABLE = Path(__file__).resolve().parent / "verbs" / "bloom_verbs_v2.tsv"
# A statement that lists every tool of a group is a tool list, not a
# competency. First trial (EXP-019): several accepted statements named 7 or 8.
MAX_TECHNOLOGIES_IN_STATEMENT = 3
GROUNDING_VERSION = "grounding-lexical-v1"
LEVELS = ("remember", "understand", "apply", "analyze", "evaluate", "create")


def load_verb_table(path: Path = VERB_TABLE) -> dict[str, dict]:
    """verb -> {lang, level, process, also, basis}. The file and its sources are
    in `competency/verbs/`; read SOURCES.md before changing a row."""
    out: dict[str, dict] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        cells = line.split("\t")
        if len(cells) != 6:
            raise ValueError(f"{path.name} line {n}: 6 tab-separated cells expected, got {len(cells)}")
        verb, lang, level, process, also, basis = (c.strip() for c in cells)
        also_levels = [a for a in also.split(",") if a]
        if (level not in LEVELS or lang not in ("en", "id") or verb in out
                or any(a not in LEVELS or a == level for a in also_levels)):
            raise ValueError(f"{path.name} line {n}: bad or repeated row for {verb!r}")
        out[verb] = {"lang": lang, "level": level, "process": process, "also": also_levels,
                     "basis": basis}
    return out


def verb_table_sha256(path: Path = VERB_TABLE) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


VERB_INFO: dict[str, dict] = load_verb_table()
# base form -> cognitive process category (Anderson & Krathwohl)
VERBS: dict[str, str] = {v: row["level"] for v, row in VERB_INFO.items()}
INDONESIAN_VERBS = {v for v, row in VERB_INFO.items() if row["lang"] == "id"}
# Verbs that say only "do it": the work is named by the noun after them
# ("perform code reviews" is reviewing; "melakukan pengujian" is menguji).
LIGHT_VERBS = {"perform", "melakukan", "melaksanakan", "menjalankan"}
# Verbs that say only that one TAKES PART in work: they name no work of their own and no
# cognitive level (the researcher, 2026-11-23: "Kata kerja 'mendukung' juga belum jelas level
# kognitifnya"). `formulate.too_general` holds a statement built on one back as a general
# duty; `ReadingConfig.participation_verb_gives_way` lets the part's own work speak first.
PARTICIPATION_VERBS = {"support", "assist", "help", "participate", "contribute",
                       "mendukung", "membantu", "berpartisipasi", "berkontribusi"}
NOMINAL_TABLE = Path(__file__).resolve().parent / "verbs" / "deverbal_nouns_v1.tsv"
NOMINALS_VERSION = "deverbal-nouns-v1.1"


def load_nominals(path: Path = NOMINAL_TABLE) -> dict[str, dict]:
    """noun -> {lang, verb}: nouns made from a verb, with that verb."""
    out: dict[str, dict] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        cells = [c.strip() for c in line.split("\t")]
        if len(cells) != 3 or cells[1] not in ("en", "id") or cells[2] not in VERB_INFO \
                or cells[0] in out:
            raise ValueError(f"{path.name} line {n}: bad or repeated row: {line!r}")
        out[cells[0]] = {"lang": cells[1], "verb": cells[2]}
    return out


NOMINALS: dict[str, dict] = load_nominals()
_STOP = {"a", "an", "the", "and", "or", "of", "to", "for", "in", "on", "with", "using", "by",
         "at", "as", "our", "your", "their", "is", "are", "dan", "atau", "yang", "untuk",
         "dengan", "di", "ke", "dari", "pada", "dalam", "menggunakan", "serta", "new"}
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.\-]*")


def _forms() -> dict[str, str]:
    """Every inflected form in the action lexicon -> its base verb."""
    from fivetag.lexicon import load
    lx, out = load(), {}
    for section in ("verbs", "soft-verbs"):
        for line in lx.lines("actions", section):
            for form in line:
                out[form] = line[0]
    for v, row in VERB_INFO.items():
        if row["basis"] == "NOM":        # met only through its noun; never opens a phrase
            continue
        out.setdefault(v, v)
        if row["lang"] == "en":          # verbs the extractor's lexicon does not inflect
            stem = v[:-1] if v.endswith("e") else v
            for form in (v + ("es" if v.endswith(("s", "x", "ch", "sh")) else "s"),
                         stem + "ing", stem + "ed", v + "d" if v.endswith("e") else v + "ed"):
                out.setdefault(form, v)
    return out


_FORMS: dict[str, str] | None = None


def base_verb(word: str) -> str | None:
    global _FORMS
    if _FORMS is None:
        _FORMS = _forms()
    base = _FORMS.get(word.lower())
    return base if base in VERBS and VERB_INFO[base]["basis"] != "NOM" else None


@dataclass(frozen=True)
class ReadingConfig:
    """The rules that read a phrase into its verbs and its object. Each has a switch;
    all off is the reading of deterministic-v1 (EXP-038 gives the cases behind each)."""
    # "create and execute test cases": a verb continues a run of verbs only after a joiner
    # ("and", "or", "and/or", "serta", a comma); a verb form right after a verb opens the
    # object ("test cases"), it is not one more verb
    verb_run_needs_a_joiner: bool = True
    # "automated testing", "integrated solutions": a past participle that opens a phrase
    # describes the noun; it is not the verb of the phrase
    participle_is_a_modifier: bool = True
    # "troubleshoot and resolve issues", "plan and refine together": the word after a joiner
    # that ends a run of verbs is a verb the table does not know, never the object, when it
    # has the shape of the run's verbs (English: the same ending -ing / -s / none and no noun
    # suffix; Indonesian: the meN- or ber- prefix). "design and implementation of X": a noun
    # made from a verb, joined to the verbs and followed by "of", is one more verb.
    word_after_a_joiner_is_a_verb: bool = True
    # "melakukan review": a noun after an Indonesian light verb keeps the statement Indonesian
    light_verb_keeps_its_language: bool = True
    # "unit testing sesuai jadwal", "review, testing": an English noun phrase named by a noun
    # made from a verb ends at a comma or at an Indonesian word
    noun_phrase_ends_at_a_list_or_indonesian_word: bool = True
    # "Perform Implement automated build": the default verb is never put in front of a phrase
    # that opens with a verb of its own
    no_doubled_verb: bool = True
    # "Create detailed": a statement whose words after the verb end in any word shaped like
    # a past participle is a fragment (v1 knew only the participles of the verb table)
    participle_ends_a_fragment: bool = True
    # "Build strong", "Perform functional", "Apply today": a statement whose only word after
    # its verb is shaped like an adjective (competency.structure.looks_like_an_adjective) or
    # is an adverb was cut before its noun: a fragment. The twin of the structure rule
    # `lone_adjective_is_not_an_object`, for a statement built from a literal object
    lone_adjective_is_a_fragment: bool = True
    # the part of a family made of the phrases the reader found no verb in ("test cases",
    # "automated testing") counts no verb from them when its statement is built (v1 read
    # "test cases" there as the verb "test" again)
    part_without_a_level_counts_no_verb: bool = True
    # ---- added after the review of 2026-11-22 (EXP-038); each False = the reading above
    # "design implement and maintain APIs": a verb form right after a verb that is itself
    # followed by a joiner and a verb is one more verb of the run (a comma left out)
    missing_comma_in_a_verb_list: bool = True
    # "monitoring and logging tools": after a joiner, an -ing word followed by a noun that
    # the corpus writes together as the OBJECT of other verbs ("use logging tools", in at
    # least `StructureConfig.min_compound_groups` posting groups) describes that noun: the
    # object starts at it. The pairs come from `competency.structure.Reader`
    gerund_before_an_object_noun_is_a_modifier: bool = True
    # (v2.1, EXP-043) "monitoring and observability tools": a phrase that OPENS with an
    # -ing word, a joiner and a noun phrase is a noun phrase, not "monitor" plus an object,
    # when the corpus writes that -ing word with the noun that closes the noun phrase as
    # an object ("use monitoring tools"): both words describe the tools
    joined_gerunds_describe_their_noun: bool = True
    # "monitor and report on KPIs", "designing and working with databases": a preposition
    # (on, with, upon) right after a verb the table does not know belongs to that verb;
    # the object follows it
    preposition_after_an_unknown_verb_joins_it: bool = True
    # "Perform test cases", "Perform operating systems": after a verb that only says "do
    # it" (`LIGHT_VERBS`) the work is named by the noun; a statement whose head noun names
    # no activity (not a noun of `deverbal_nouns_v1.tsv`, singular or plural, not an -ing
    # form, not an Indonesian noun of activity by its shape) names a thing, not work.
    # `Statement.names_work` is False and a note says so; the competency is marked, never
    # dropped. It is NOT folded into `is_fragment` (a whole statement is not a cut one; the
    # formulation's tests hold that); the chain must give the contract this flag
    light_verb_needs_a_work_noun: bool = True
    # "Perform Angular based development": the method's default statement is built from
    # the group's most frequent phrase that names none of the group's technologies (a
    # statement names no tool: the researcher, 2026-11-20); the top phrase when all do
    default_phrase_names_no_tool: bool = True
    # (v2.2, the researcher 2026-11-28: a general duty is rewritten to the more specific work
    # most of its own postings name) a statement built on a verb that only says one takes
    # part (`PARTICIPATION_VERBS`) takes, when at least half of the part's postings use it,
    # the verb that names specific work by itself (`grouping.SPECIFIC_WORK_VERBS`, on the
    # part's level) with the object most written with it ("Support integrations" ->
    # "Integrate systems", 199 of 357 postings integrate); else, when its object is a noun of
    # an activity on the part's level, the verb is read as a light verb ("Support data
    # migration" -> "Perform data migration"). Otherwise the statement stays, and
    # `formulate.too_general` holds it back as a general duty.
    participation_verb_gives_way: bool = True
    # (v2.3, the blind check of EXP-049, 2026-12-02) ... the light verb stands in only when
    # the noun of the activity has a word that names what is worked on ("data migration",
    # "incident management"). A bare one ("support integration", "support delivery",
    # "support implementation") is mostly the purpose of another task, said of things
    # that differ from posting to posting, and names no work: the statement stays on its
    # participation verb and is held back as a general duty ("mendukung implementasi", the
    # researcher's example of 2026-11-23). Two reviewers called "Perform integration" (11
    # postings: data, system and monitoring integration) a general duty. A word names what is
    # worked on when it is a content word that is not an article, an adjective or a manner
    # word, a vague or plain modifier, a general or empty noun (`formulate.GENERIC_OBJECTS`,
    # ...: "system implementation", "project delivery" name nothing definite; the developer's
    # registered reading), nor another noun of an activity ("integration and delivery").
    # English reads the activity before "of" ("migration of legacy data"); Indonesian reads
    # the first word, and a "yang" clause is a quality, not the object. On the path where the
    # phrase keeps its own verb, that verb is no word of the object.
    light_verb_needs_a_named_object: bool = True
    # (v2.3, the adversarial check of 2026-12-02) ... and only on a part whose postings state a
    # level: "perform" is the method's wording and never sets the cognitive level (the
    # researcher, 2026-11-20)
    light_verb_never_sets_the_level: bool = True
    # (v2.4, the researcher's answer (4) of 2026-12-03: "mendukung user acceptance testing"
    # becomes a competency on the level of its activity) a phrase whose only verbs say that
    # one takes part (`PARTICIPATION_VERBS`, alone or with a light verb) in front of a noun
    # of an activity that names what is worked on (`light_verb_needs_a_named_object`'s test)
    # is read like a light verb: the activity is the work, and its verb sets the phrase's
    # level, so the phrase counts on that level of its family ("support user acceptance
    # testing" with the family's testing, C5), not on the level the verb table gives
    # "support". A bare activity ("support testing") keeps its participation verb and stays
    # a general duty (her answer (2)). Off: the participation verb is the phrase's verb and
    # its level (v2.3), and `_work_behind_participation` checks the level before the object.
    # The grouping (`grouping.WorkReader`) keeps reading such a phrase's object AS WRITTEN:
    # this rule changes a phrase's verb and level, not the work the grouping keys it on (run
    # v18, EXP-062: keyed on the words before the activity, "support incident management"
    # left its part and a data-analysis family merged into a data-development one).
    participation_verb_reads_as_light: bool = True
    # (v2.4, her answer (6) of 2026-12-03: an adjective that names a kind of work counts, as
    # in "continuous integration") an adjective standing right against the noun of the
    # activity (English: just before it; Indonesian: just after it) names what kind of work
    # it is, and so names its object ("continuous integration", "automated testing",
    # "integrasi berkelanjutan"), unless it is a quality word (`qualifiers.QUALITY_TERMS`,
    # `formulate._QUALITY_ID`), a vague or general modifier (`formulate.VAGUE_MODIFIERS`,
    # `structure._GENERAL_MODIFIERS`, `structure._PLAIN_ADJECTIVES`), a manner word (-ly,
    # `_NO_OBJECT_WORDS`) or a manner adjective (`_MANNER_ADJECTIVES`): those say how well,
    # how carefully or how often, never which kind. Off: an adjective never counts (v2.3)
    kind_adjective_names_the_object: bool = True
    version: str = RULE_METHOD


READING = ReadingConfig()
# every repair off: the reading of deterministic-v1, for the ablation
LEGACY_READING = ReadingConfig(**{f: False for f in (
    "verb_run_needs_a_joiner", "participle_is_a_modifier", "word_after_a_joiner_is_a_verb",
    "light_verb_keeps_its_language", "noun_phrase_ends_at_a_list_or_indonesian_word",
    "no_doubled_verb", "participle_ends_a_fragment", "lone_adjective_is_a_fragment",
    "part_without_a_level_counts_no_verb", "missing_comma_in_a_verb_list",
    "gerund_before_an_object_noun_is_a_modifier", "preposition_after_an_unknown_verb_joins_it",
    "joined_gerunds_describe_their_noun",
    "light_verb_needs_a_work_noun", "default_phrase_names_no_tool",
    "participation_verb_gives_way", "light_verb_needs_a_named_object",
    "light_verb_never_sets_the_level", "participation_verb_reads_as_light",
    "kind_adjective_names_the_object")},
    version="deterministic-v1")

# English plural endings that are not plurals
_NOT_PLURAL = {"series", "species", "news", "analytics", "physics", "mathematics", "logistics",
               "economics", "kubernetes", "windows", "devops", "mlops", "aiops", "finops"}


def singular(word: str) -> str:
    """The singular of an English noun, lower-cased, by its ending: 'platforms' ->
    'platform', 'technologies' -> 'technology', 'processes' -> 'process'. Words that
    do not look plural come back as they are."""
    w = word.lower()
    if (len(w) <= 3 or not w.endswith("s") or w.endswith(("ss", "is", "us"))
            or w in _NOT_PLURAL):
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("sses", "shes", "ches", "xes", "zes")):
        return w[:-2]
    return w[:-1]


def _mark(trace: dict | None, rule: str) -> None:
    if trace is not None:
        trace[rule] = trace.get(rule, 0) + 1


@dataclass
class Statement:
    text: str
    verb: str
    object: str
    technologies: list[str]
    krathwohl: str
    language: str                       # en | id
    method: str                         # RULE_METHOD (deterministic-v2) | llm | ...
    # evidence | default (the method's verb) | light verb (a noun label behind "perform") |
    # phrase as written (a phrase with a verb of its own, no default verb in front)
    verb_source: str
    grounding: float = 0.0
    ungrounded: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    object_source: str = "phrase"       # phrase | knowledge (the object the phrases share)
    krathwohl_source: str = "statement verb"   # postings | statement verb | none
    # False when the statement names a thing, not work ("Perform test cases";
    # `ReadingConfig.light_verb_needs_a_work_noun`); the contract should treat it as it
    # treats a fragment (competency/pipeline.py passes it on)
    names_work: bool = True
    # the area written with a general object because the tools around the phrases point to
    # it (grouping-v2.2, `Group.tool_area`); `object` stays what the phrases wrote
    area_from_tools: str = ""
    # the verb that only says one takes part ("support") which gave way to the work the part
    # names (`ReadingConfig.participation_verb_gives_way`); "" when none did. The written
    # statement must then keep that work (`formulate.FormulateConfig.writer_keeps_the_rule_s_work`)
    gave_way_from: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _words(text: str) -> list[str]:
    return [w.rstrip(".").lower() for w in _WORD.findall(text)]


def grounding(statement_text: str, group: Group, verb: str = "", verb_source: str = "") -> tuple[float, list[str]]:
    """Share of the statement's content words that occur in the group's own
    evidence (member phrases, technologies, knowledge context). A default verb
    ("Explain", "Demonstrate") is supplied by the method, not by the postings,
    and is left out of the count rather than counted as grounded."""
    vocab: set[str] = set()
    for m in group.members:
        vocab.update(_words(m["text"]))
    for t in (group.technologies + group.knowledge_context
              + list(getattr(group, "knowledge_objects", []))):
        vocab.update(_words(t["text"]))
    vocab |= {base_verb(w) or w for w in list(vocab)}
    words = [w for w in _words(statement_text) if w not in _STOP]
    if verb_source in ("default", "light verb") and words and words[0] == verb.lower():
        words = words[1:]
    if not words:
        return 0.0, []
    missing = [w for w in words if w not in vocab and (base_verb(w) or w) not in vocab]
    return 1.0 - len(missing) / len(words), missing


def _join(names: list[str], language: str) -> str:
    if len(names) == 1:
        return names[0]
    conj = " dan " if language == "id" else " and "
    return ", ".join(names[:-1]) + conj + names[-1]


_JOINERS = ("and", "or", "dan", "atau", "&", "/")
# joiners of a run of verbs under the v2 reading ("develop and/or maintain", "membuat serta
# memelihara"); v1 knew only _JOINERS
_RUN_JOINERS = frozenset(_JOINERS) | {"and/or", "dan/atau", "serta", "+"}
_ID_MARKS = {"dan", "yang", "untuk", "dengan", "dalam", "atau", "serta", "pada", "memiliki",
             "mampu", "minimal", "pengalaman", "kami", "anda", "sebagai", "lulusan", "bidang",
             "menguasai", "kemampuan", "bekerja", "di", "dari", "akan", "tim"}
_EN_MARKS = {"and", "the", "of", "with", "to", "in", "for", "experience", "our", "you", "we",
             "is", "are", "as", "or", "will", "team", "work", "on", "a", "an"}
# suffixes that make an English word a noun, never a verb ("observability", "deployment")
_NOUN_SUFFIXES = ("tion", "sion", "ment", "ity", "ness", "ance", "ence", "ism", "ship")
# words that can follow a joiner without being a verb: determiners, pronouns, prepositions
_NOT_A_VERB = {"the", "a", "an", "our", "your", "their", "its", "his", "her", "this", "that",
               "these", "those", "all", "any", "other", "with", "to", "for", "of", "in", "on",
               "at", "by", "from", "as", "into", "across", "within", "through", "via", "more",
               "most", "new", "yang", "untuk", "dengan", "di", "ke", "dari", "pada", "dalam"}
# the Indonesian active prefixes meN- (mem-, men-, meng-, meny-, and me- before l, r, w, y)
# and ber-: "metode", "mesin", "media" are nouns, not verbs (review of EXP-038)
_ID_VERB_PREFIXES = ("mem", "men", "meng", "meny", "mel", "mer", "mew", "mey", "ber")
# words with those prefixes that are not verbs ("dan berbagai sistem": various)
_ID_NOT_VERBS = {"berbagai", "beragam", "beberapa", "berikut", "berikutnya", "merek", "mental"}
# English adverbs that do not end in -ly (time words too: "apply today"), and words in -ly
# that are not adverbs ("and supply chains", "product family"); used here to skip an adverb
# inside a run of verbs and by competency.structure to end an object (EXP-038)
_ADVERBS = {"together", "well", "alone", "ahead", "apart", "away", "abroad", "again", "also",
            "too", "fast", "hard", "late", "soon", "often", "always", "never", "forward",
            "onward", "here", "there", "now", "anywhere", "everywhere", "elsewhere",
            "overseas", "onsite", "upfront", "today", "tomorrow", "tonight", "yesterday",
            "even", "just", "still", "already", "yet", "very", "quite", "rather", "instead",
            "anyway", "anyhow", "regardless"}
_LY_NOT_ADVERBS = {"family", "supply", "assembly", "anomaly", "reply", "ally", "rally",
                   "monopoly", "italy", "july", "apply", "comply", "rely", "imply", "multiply",
                   "butterfly", "jelly", "bully", "folly", "holly", "lily", "belly"}


def is_adverb(word: str) -> bool:
    """An English adverb by its shape ("effectively", "independently") or one of the
    common adverbs without -ly ("together", "well", "today"); "supply" and "family" are not.
    A technology name of the lexicon, or a word in -ly written with a capital and not all in
    capitals, is a name ("Plotly", "Bitly"), not an adverb (review of EXP-038)."""
    w = word.lower()
    if w in _ADVERBS:
        return True
    if not (len(w) > 4 and w.endswith("ly") and w not in _LY_NOT_ADVERBS):
        return False
    if word[:1].isupper() and not word.isupper():
        return False
    from .structure import _tool_words
    return w not in _tool_words()


def _ending(word: str) -> str:
    w = word.lower()
    return "ing" if w.endswith("ing") else "s" if (w.endswith("s") and not w.endswith("ss")) \
        else "base"


def _is_participle(word: str, base: str) -> bool:
    """'automated' (of automate), 'integrated': a past participle, not the verb's base."""
    w = word.lower()
    return w.endswith("ed") and w != base


def _shaped_like_the_run(word: str, first_word: str, indonesian: bool) -> bool:
    """Could `word`, right after a joiner, be one more verb of a run that opened with
    `first_word`? Coordinated verbs share their form: 'troubleshoot and resolve',
    'building and consuming', 'mengembangkan dan memaintain'. An English word written
    with a capital inside the phrase is a name, not a verb ('design and Quillo dashboards')."""
    w = word.lower()
    if not w or not w[0].isalpha() or w in _NOT_A_VERB or w in NOMINALS:
        return False
    if indonesian:
        return w.startswith(_ID_VERB_PREFIXES) and w not in _ID_NOT_VERBS
    if word[:1].isupper():
        return False
    return _ending(w) == _ending(first_word) and not w.endswith(_NOUN_SUFFIXES)


_VERB_PARTICLES = {"on", "with", "upon"}


def closing_noun(words: Sequence[str]) -> str:
    """The word that closes the noun phrase `words` opens, when it has at least two words
    ("observability tools" -> 'tools'): the phrase ends at a preposition, an Indonesian
    function word or a list comma. '' otherwise."""
    np = []
    for raw in words:
        w = raw.strip(",.;:()\"'")
        if not w or w.lower() in _NP_END or w.lower() in _NP_END_ID:
            break
        np.append(w)
        if raw.rstrip(")\"'").endswith((",", ";")):
            break
    return np[-1] if len(np) >= 2 and np[-1][:1].isalpha() else ""


def split_verb_object(text: str, compounds: frozenset | set | None = None,
                      rules: ReadingConfig | None = None,
                      trace: dict | None = None,
                      modifiers: frozenset | set | None = None) -> tuple[list[str], str]:
    """'design, develop and test web apps' -> (['design', 'develop', 'test'], 'web apps').
    A phrase that does not open with a verb of the table, or has nothing after
    the verbs, comes back as ([], the phrase).

    `compounds`: (verb form, singular noun) pairs the corpus writes as the object of
    other verbs ("test case"); a phrase that opens with one is a noun phrase.
    `modifiers`: (-ing form, singular noun) pairs the corpus writes as the object of other
    verbs ("logging tool"): after a joiner such a pair opens the object.
    `trace` counts the rules that acted, by name, for the run report."""
    rules = rules or READING
    words = text.split()
    whole = text.strip(" ,.")
    w0 = words[0].strip(",.") if words else ""
    first = base_verb(w0) if words else None
    if not first or len(words) < 2:
        return [], whole
    if rules.participle_is_a_modifier and _is_participle(w0, first):
        _mark(trace, "a past participle opens the phrase: a modifier, not its verb")
        return [], whole
    if compounds and not words[0].endswith(","):
        if (w0.lower(), singular(words[1].strip(",.;:()\"'"))) in compounds:
            _mark(trace, "the phrase opens with a compound noun the corpus writes as an object")
            return [], whole
    if (modifiers and rules.joined_gerunds_describe_their_noun and len(words) >= 4
            and w0.lower().endswith("ing") and not words[0].endswith(",")
            and words[1].strip(",.").lower() in _RUN_JOINERS):
        closing = closing_noun(words[2:])
        if closing and (w0.lower(), singular(closing)) in modifiers:
            _mark(trace, "an -ing word and a word joined to it both describe the noun that "
                         "closes the phrase")
            return [], whole
    indonesian = first in INDONESIAN_VERBS
    joiners = _RUN_JOINERS if rules.verb_run_needs_a_joiner else _JOINERS
    verbs, k = [first], 1
    joined = words[0].endswith(",")
    while k < len(words):
        raw = words[k]
        w = raw.strip(",.")
        low = w.lower()
        if low in joiners:
            joined, k = True, k + 1
            continue
        b = base_verb(w)
        if b and (joined or not rules.verb_run_needs_a_joiner):
            if (joined and modifiers and rules.gerund_before_an_object_noun_is_a_modifier
                    and low.endswith("ing") and k + 1 < len(words)
                    and (low, singular(words[k + 1].strip(",.;:()\"'"))) in modifiers):
                # "monitoring and testing tools": "testing tools" is written as an object
                _mark(trace, "an -ing word before a noun it is written with as an object "
                             "describes the noun")
                break
            if b not in verbs:
                verbs.append(b)
            joined, k = raw.endswith(","), k + 1
            continue
        if b and rules.verb_run_needs_a_joiner and rules.missing_comma_in_a_verb_list                 and k + 2 < len(words) and words[k + 1].strip(",.").lower() in joiners                 and base_verb(words[k + 2].strip(",."))                 and _ending(w) == _ending(words[k + 2].strip(",.")):
            # "design implement and maintain APIs": a comma was left out of a verb list
            _mark(trace, "a verb right after a verb and before a joined verb: a comma left out")
            if b not in verbs:
                verbs.append(b)
            joined, k = False, k + 1
            continue
        if b:                                   # a verb form right after a verb, no joiner
            _mark(trace, "a verb form right after a verb opens the object")
            break
        if (joined and modifiers and rules.gerund_before_an_object_noun_is_a_modifier
                and low.endswith("ing") and k + 1 < len(words)
                and (low, singular(words[k + 1].strip(",.;:()\"'"))) in modifiers):
            # "monitoring and logging tools": "logging tools" is written as an object
            _mark(trace, "an -ing word before a noun it is written with as an object "
                         "describes the noun")
            break
        if joined and rules.word_after_a_joiner_is_a_verb:
            if low.endswith("ly") and is_adverb(low) and k + 1 < len(words):
                k += 1                          # "and continuously improve": an adverb
                continue                        # ("and supply chains": not an adverb)
            nxt = words[k + 1].strip(",.").lower() if k + 1 < len(words) else ""
            if NOMINALS.get(low, {}).get("lang") == "en" and (nxt == "of" or k + 1 == len(words)):
                # "design and implementation of X", "design and development": the noun is
                # one more activity, not the object of the verbs
                _mark(trace, "a noun made from a verb, joined to the verbs, is one more verb")
                if NOMINALS[low]["verb"] not in verbs:
                    verbs.append(NOMINALS[low]["verb"])
                k += 2 if nxt == "of" else 1    # its object follows "of"; or there is none
                break
            if _shaped_like_the_run(w, w0, indonesian):
                _mark(trace, "a word after a joiner is a verb the table does not know")
                joined, k = raw.endswith(","), k + 1
                if (rules.preposition_after_an_unknown_verb_joins_it and not indonesian
                        and not joined and k + 1 < len(words)
                        and words[k].strip(",.").lower() in _VERB_PARTICLES):
                    # "report on KPIs", "working with databases": the preposition is the
                    # verb's; the object follows it
                    _mark(trace, "a preposition after a verb the table does not know joins it")
                    k += 1
                continue
        break
    obj = " ".join(words[k:]).strip(" ,.")
    return (verbs, obj) if obj else ([], whole)


_NP_END = {"for", "with", "using", "in", "on", "to", "of", "across", "by", "from", "through",
           "within", "into", "at", "as", "via", "including", "and", "or", "&", "/", "that",
           "which", "based", "per"}


@dataclass(frozen=True)
class Reading:
    """What one hard-skill phrase says: which verbs, acting on what.

    how        verb            the phrase opens with its verb(s): "develop web applications"
               deverbal        it names the work with a noun made from a verb:
                               "web application development", "pengujian aplikasi"
               light+deverbal  the same behind a verb that only says "do it":
                               "perform code reviews", "melakukan pengujian"
               none            a noun phrase that names no work ("programming languages")
    verbs      the verbs, read from the noun where that is how the work is named
    obj        the object when the phrase gives it in place: after the verb, after an
               Indonesian noun ("pengembangan aplikasi web"), or after "of"
    modifier   English noun phrases only: the words before the noun ("web application").
               Whether they are its object ("web application development") or describe it
               ("automated testing") cannot be told from the phrase alone.
    nominal    the noun phrase as written, for a statement that keeps it"""
    verbs: tuple[str, ...]
    how: str
    indonesian: bool
    obj: str = ""
    modifier: str = ""
    nominal: str = ""
    light: str = ""             # the light verb in front of the noun ("melakukan"), if any


_FRAGMENT_JOINERS = {"and", "or", "&", "/", "dan", "atau", "serta", ","}
# quality words that are nouns: as the object of a verb they name work
_QUALITY_NOUNS = {"quality", "reliability", "scalability", "maintainability", "security",
                  "performance", "availability", "usability", "accessibility", "efficiency",
                  "stability", "kualitas", "keamanan", "kinerja", "keandalan"}


_ED_NOUNS = {"speed", "embed", "breed", "hundred", "shred", "feed", "seed", "need"}


_HEAD_END = {"for", "with", "using", "in", "on", "to", "of", "across", "by", "from", "through",
             "within", "into", "at", "as", "via", "including", "that", "which", "per",
             "and", "or", "&", "/", ","}


# Indonesian nouns shaped pe-...-an that name a thing or a person, not an activity
_ID_NOT_ACTIVITY = {"perusahaan", "pelanggan", "peraturan", "perangkat", "pengalaman",
                    "pekerjaan", "persyaratan", "perlengkapan", "peralatan", "perkantoran"}


def names_work_noun(word: str, indonesian: bool = False) -> bool:
    """Does this noun name an activity? A noun made from a verb of `deverbal_nouns_v1.tsv`,
    singular or plural ("maintenance", "code reviews", "pengujian"), an English -ing form
    ("testing"), or an Indonesian noun of activity by its shape. A verb of the table used
    as a noun is NOT enough: "test plans", "design documents" name things."""
    w = word.strip(",.;:()\"'").lower()
    if not w:
        return False
    if w in NOMINALS or (not indonesian and singular(w) in NOMINALS):
        return True
    if indonesian:
        # the shapes of Indonesian nouns of activity: pe(N)-/per- ... -an ("pembuatan",
        # "perancangan") and the borrowed -asi ("konfigurasi", "dokumentasi")
        return len(w) > 6 and ((w.startswith("pe") and w.endswith("an")
                                and w not in _ID_NOT_ACTIVITY) or w.endswith("asi"))
    return len(w) > 4 and w.endswith("ing")


def light_verb_names_no_work(text: str) -> bool:
    """A statement that opens with a verb that only says "do it" ("Perform", "Melakukan")
    and whose head noun names no activity: "Perform test cases", "Perform operating
    systems". The head is the last word before a preposition or a list in English, the
    first word in Indonesian. A statement with no word after the verb is not judged here."""
    words = [w for w in text.split() if w.strip(",.;:()\"'")]
    if len(words) < 2 or words[0].lower() not in LIGHT_VERBS:
        return False
    indonesian = words[0].lower() in INDONESIAN_VERBS
    rest = [w.strip(",.;:()\"'") for w in words[1:]]
    while rest and rest[0].lower() in {"the", "a", "an", "our", "your", "their", "all"}:
        rest = rest[1:]
    if not rest:
        return False
    if indonesian:
        # head first; a mixed phrase ("regresi testing") may name its work in English
        np = []
        for w in rest[:4]:
            if w.lower() in _HEAD_END or w.lower() in _NP_END_ID:
                break                       # "perangkat keras untuk pengujian": ends here
            np.append(w)
        return not any(names_work_noun(w, True) or names_work_noun(w) for w in np)
    end = next((i for i, w in enumerate(rest) if i > 0 and (w.lower() in _HEAD_END
                                                            or w.endswith(","))), len(rest))
    np = rest[:end]
    # a noun of activity anywhere before the head counts too when it is the head's
    # complement ("testing of APIs" is cut before "of"); only the head is read here
    return not names_work_noun(np[-1])


def is_fragment(text: str, rules: ReadingConfig | None = None) -> bool:
    """A statement made from a phrase that was cut before its object, so that it
    names no work. It is an extraction error (EXP-030, EXP-033).

    The words after the statement's first verb are read one by one: a plain noun
    ("web applications", "code", "test plans") means there is an object, and the
    statement is not a fragment. Without a plain noun, it is a fragment when
      - nothing follows the verb ("Perform");
      - it ends in a quality word or a participle ("Write clean", "Design
        scalable", "Perform deliver integrated");
      - it is a list of verb forms joined by commas or "and", at least half of
        them bare verbs rather than work-nouns ("Perform Design, develop",
        "Perform building, documenting", "Perform Creates, implements, ...");
      - after a verb that only says "do it", a single bare verb ("Perform deliver").
    A single work-noun ("Perform debugging", "Melakukan pemrograman") or a list
    of work-nouns ("Perform debugging, troubleshooting") names work: not a fragment.

    Since deterministic-v2 (`participle_ends_a_fragment`) any word shaped like a past
    participle counts as one, not only the verbs of the table: "Create detailed" (an
    extractor cut before "test plans", EXP-038) names no work. A statement that is whole
    but names a thing rather than work ("Perform test cases") is not a fragment: see
    `light_verb_names_no_work` and `Statement.names_work`."""
    from .qualifiers import QUALITY_TERMS
    rules = rules or READING
    # a comma is kept as a word of its own: it joins a list
    words = ["," if w == "," else w.strip(",.;:()\"'").lower()
             for w in text.replace(",", " , ").split()]
    words = [w for w in words if w]
    if not words:
        return True
    rest = words[1:]
    content = [w for w in rest if w not in _FRAGMENT_JOINERS
               and w not in {"the", "a", "an", "of", "to", "for", "with", "yang", "untuk"}]
    if not content:
        return True
    if (rules.lone_adjective_is_a_fragment and len(content) == 1
            and words[0] not in INDONESIAN_VERBS and content[0] not in _QUALITY_NOUNS
            and content[0] not in NOMINALS):
        from .structure import looks_like_an_adjective
        # the word as written: a capital marks a name ("Use Plotly")
        written = next((w.strip(",.;:()\"'") for w in text.split()[1:]
                        if w.strip(",.;:()\"'").lower() == content[0]), content[0])
        if looks_like_an_adjective(written) or is_adverb(written):
            return True                          # "Build strong", "Apply today": cut
    joined = len(content) < len(rest) and any(w in _FRAGMENT_JOINERS for w in rest)
    first_is_a_verb = bool(base_verb(words[0])) and words[0] not in LIGHT_VERBS
    skip = {"the", "a", "an", "of", "to", "for", "with", "yang", "untuk"}

    def kind_of(w: str, after_a_joiner: bool) -> str | None:
        """'quality', 'work-noun', 'verb', 'participle', or None for a plain noun."""
        if w in QUALITY_TERMS:
            return "quality"
        # (v2, `word_after_a_joiner_is_a_verb`) right after a joiner, a word of the verb
        # table in the form of the first verb is a verb, not the noun it can also be
        # ("Train and support", "Plan and design")
        if (rules.word_after_a_joiner_is_a_verb and first_is_a_verb and after_a_joiner
                and base_verb(w) == w and _ending(w) == _ending(words[0])):
            return "verb"
        if w in NOMINALS:
            return "work-noun"
        b = base_verb(w)
        if b:
            if w.endswith("ed") and w != b:
                return "participle"
            if w.endswith("s") and w != b and not joined:
                return None                      # "test plans", "create prototypes": a noun
            return "verb"
        if (rules.participle_ends_a_fragment and len(w) > 4 and w.endswith("ed")
                and w not in _ED_NOUNS):
            return "participle"                  # "Create detailed": cut before its noun
        # (v2) a word right after a joiner with the shape of the first verb is a verb the
        # table does not know: "Improve and innovate"
        if (rules.word_after_a_joiner_is_a_verb and after_a_joiner
                and _shaped_like_the_run(w, words[0], words[0] in INDONESIAN_VERBS)):
            return "verb"
        return None

    kinds = []
    after_a_joiner = joined_verb = False
    for w in rest:
        if w in _FRAGMENT_JOINERS:
            after_a_joiner, joined_verb = True, False
            continue
        if w in skip:
            continue
        if w in _QUALITY_NOUNS:
            return False                         # "improve reliability": a quality named as an object
        kind = kind_of(w, after_a_joiner)
        # (v2, `verb_run_needs_a_joiner`) the word right after a verb reached through a
        # joiner opens the object: "Review and approve designs" names its object
        opens_object = (rules.verb_run_needs_a_joiner and joined_verb and not after_a_joiner)
        if kind is None or (opens_object and kind not in ("quality", "participle")):
            return False                         # a plain noun: the statement has an object
        kinds.append(kind)
        joined_verb, after_a_joiner = kind == "verb" and after_a_joiner, False
    if kinds[-1] in ("quality", "participle"):
        return True
    if joined and kinds.count("verb") * 2 >= len(kinds):
        return True
    return words[0] in LIGHT_VERBS and all(k == "verb" for k in kinds)


# Indonesian words that end an English noun phrase inside a mixed phrase
# ("unit testing sesuai jadwal", "testing dan validasi")
_NP_END_ID = {"dan", "atau", "serta", "yang", "untuk", "dengan", "di", "ke", "dari", "pada",
              "dalam", "secara", "sesuai", "agar", "terhadap", "oleh", "sebagai", "seperti",
              "melalui", "berdasarkan", "menggunakan", "guna", "bagi"}


def read_phrase(text: str, compounds: frozenset | set | None = None,
                rules: ReadingConfig | None = None, trace: dict | None = None,
                modifiers: frozenset | set | None = None) -> Reading:
    rules = rules or READING
    verbs, obj = split_verb_object(text, compounds, rules, trace, modifiers)
    light_like = (LIGHT_VERBS | PARTICIPATION_VERBS if rules.participation_verb_reads_as_light
                  else LIGHT_VERBS)
    if verbs and any(v not in light_like for v in verbs):
        return Reading(tuple(verbs), "verb", verbs[0] in INDONESIAN_VERBS, obj)
    # (v2.4, `participation_verb_reads_as_light`) a participation verb is read as a light
    # verb only in front of an activity that names what is worked on; otherwise the phrase
    # keeps it as its verb, exactly as in v2.3 ("support testing" stays a general duty)
    took_part = bool(verbs) and any(v in PARTICIPATION_VERBS for v in verbs)
    as_written = Reading(tuple(verbs), "verb", bool(verbs) and verbs[0] in INDONESIAN_VERBS, obj)

    def stands_in(head_word: str, indonesian: bool) -> bool:
        """The activity the reader found is the one the named-object test reads, and it
        names its object; a mismatch keeps the participation verb (the careful side)."""
        words_np = (obj or "").split()
        act, named = _activity_and_named_object(words_np, indonesian,
                                                rules.kind_adjective_names_the_object)
        if not (named and act == head_word):
            return False
        _mark(trace, "a participation verb before an activity that names its object is read "
                     "as a light verb")
        if rules.kind_adjective_names_the_object and not _activity_and_named_object(
                words_np, indonesian, False)[1]:
            _mark(trace, "an adjective that names a kind of work names the object")
        return True
    np_text = obj if verbs else text.strip(" ,.")
    kind = "light+deverbal" if verbs else "deverbal"
    light = verbs[0] if verbs and rules.light_verb_keeps_its_language else ""
    raw = [w for w in np_text.split() if w.strip(" ,.;:()[]\"'")]
    words = [w.strip(" ,.;:()[]\"'") for w in raw]
    low = [w.lower() for w in words]
    # Indonesian: the noun comes first and its object follows it
    if low and NOMINALS.get(low[0], {}).get("lang") == "id":
        if took_part and not stands_in(low[0], True):
            return as_written
        nominal = np_text
        if rules.noun_phrase_ends_at_a_list_or_indonesian_word:
            end = next((i for i in range(1, len(low)) if low[i] in _NP_END_ID
                        or raw[i - 1].rstrip(")]\"'").endswith((",", ";"))), len(low))
            nominal = " ".join(words[:end])
        return Reading((NOMINALS[low[0]]["verb"],), kind, True, " ".join(words[1:]), "", nominal,
                       light)
    # English: the noun closes the noun phrase
    cut = next((i for i, w in enumerate(low) if w in _NP_END), len(low))
    nominal, after_of_end = np_text, len(low)
    if rules.noun_phrase_ends_at_a_list_or_indonesian_word:
        # the noun phrase also ends at a list comma or at an Indonesian word; "X of Y"
        # stays together ("development of web apps")
        def ends(i):
            return i > 0 and (low[i] in _NP_END_ID
                              or raw[i - 1].rstrip(")]\"'").endswith((",", ";")))
        list_end = next((i for i in range(len(low)) if ends(i)), len(low))
        if list_end < cut:
            _mark(trace, "an English noun phrase ends at a list comma or an Indonesian word")
            cut = list_end
        end = next((i for i in range(len(low))
                    if ends(i) or (low[i] in _NP_END and low[i] != "of")), len(low))
        nominal = " ".join(words[:end]) or np_text
        after_of_end = end
    head = cut - 1
    if head >= 0 and NOMINALS.get(low[head], {}).get("lang") == "en":
        if took_part and not stands_in(low[head], False):
            return as_written
        after_of = (" ".join(words[cut + 1:after_of_end])
                    if cut < len(low) and low[cut] == "of" else "")
        return Reading((NOMINALS[low[head]]["verb"],), kind, False, after_of,
                       " ".join(words[:head]), nominal, light)
    if verbs:                               # a light verb with an ordinary object: "perform tasks"
        return Reading(tuple(verbs), "verb", verbs[0] in INDONESIAN_VERBS, obj)
    return Reading((), "none", False, "", "", np_text)


def _mostly_indonesian(texts) -> bool | None:
    """True/False by a vote of function words over the sentences; None when
    there is nothing to vote on."""
    idn = eng = 0
    for t in texts:
        for w in _words(t):
            idn += w in _ID_MARKS
            eng += w in _EN_MARKS
    return None if idn + eng == 0 else idn > eng


def _names_a_tool(text: str, tools: list[str]) -> bool:
    """Does the phrase name a technology: one of the group's (`tools`), as whole words, or
    a word written with a capital that the lexicons v2/v3 list as a technology ("Angular
    based development")?"""
    low = text.lower()
    if any(re.search(r"(?<![a-z0-9])" + re.escape(t.lower()) + r"(?![a-z0-9])", low)
           for t in tools):
        return True
    from .structure import _tool_words
    names = _tool_words()
    return any(w[:1].isupper() and w.lower() in names
               for w in (x.strip(",.;:()\"'") for x in text.split()[0:]))


def _opens_with_own_verb(text: str) -> str | None:
    """The verb a phrase opens with (a verb of the table or a light verb), if any."""
    first = (text.split() or [""])[0].strip(",.;:()\"'")
    low = first.lower()
    if low in LIGHT_VERBS:
        return low
    b = base_verb(first)
    if b and not _is_participle(first, b):
        return b
    return None


_AREA_ID = {"seluler": "mobile", "situs": "website", "antarmuka": "interface"}
_AREA_ACRONYMS = frozenset({"api", "erp", "ui", "ux", "ai", "iot", "llm", "sql", "crm", "etl"})


def with_tool_area(st: "Statement", area: str) -> "Statement":
    """A competency whose phrases name only a general noun, and whose area was read from
    the tools around them (`Group.tool_area`), writes that area with the noun: "Develop
    applications" becomes "Develop mobile applications", "Mengembangkan aplikasi" becomes
    "Mengembangkan aplikasi mobile" (the researcher, 2026-11-22). The area is a word of
    knowledge, never a tool name. It goes right before the head noun in English, right
    after it in Indonesian; nothing is written when the statement already says the area
    in any form ("mobile-first applications", "aplikasi seluler"). `object` and the
    lexical grounding stay those of the phrases; `area_from_tools` and a note say where
    the area comes from."""
    obj = (st.object or "").strip()
    if not area or not obj:
        return st
    said = {_AREA_ID.get(w, w) for raw in st.text.lower().split()
            for w in re.split(r"[-/]", raw.strip(",.;:()")) if w}
    if area.lower() in said or (area.lower() + "s") in said:
        return st
    words = obj.split()
    shown = area.upper() if area.lower() in _AREA_ACRONYMS else area
    new_obj = (" ".join([words[0], shown, *words[1:]]) if st.language == "id"
               else " ".join([*words[:-1], shown, words[-1]]))
    text, n = re.subn(rf"(?<![\w-]){re.escape(obj)}(?![\w-])", new_obj, st.text, count=1)
    if not n:
        return st
    return dataclasses.replace(st, text=text, area_from_tools=area, notes=list(st.notes) + [
        f"the area '{area}' is read from the tools named with the phrases, which themselves "
        f"name only '{obj}'"])


def deterministic_statement(group: Group, max_technologies: int = 0,
                            rules: ReadingConfig | None = None) -> Statement:
    """The rule statement of a group (`_deterministic_statement`), with the area its tools
    point to when the group carries one (`with_tool_area`)."""
    return with_tool_area(_deterministic_statement(group, max_technologies, rules),
                          getattr(group, "tool_area", "") or "")


# nouns that end in -ly; any other such word is read as a manner word ("timely delivery")
_LY_NOUNS = {"supply", "family", "assembly", "anomaly", "anomalies", "rally", "reply", "monopoly",
             "ally", "belly", "jelly", "lily", "melly", "poly", "italy"}
# `ReadingConfig.light_verb_needs_a_named_object`: its word lists (named-object-words-v2;
# v2 adds `_MANNER_ADJECTIVES` and `_KIND_RIGHT_AFTER_THE_ACTIVITY` below, 2026-12-04).
# Words that join two items of an object; a separator between two activity nouns makes them a
# coordination ("integration & delivery"), not one activity with its kind
_OBJECT_JOINERS = {"and", "or", "&", "/", "-", "\u2013", "+", "and/or", "dan", "atau", "serta",
                   "dan/atau"}
# English: the activity stands before the preposition ("migration of legacy data",
# "integration with payment gateways")
_OBJECT_PREPOSITIONS = {"of", "with", "to", "for", "into", "across", "from", "in", "on"}
_SPACED_COMPOUNDS = {("end", "to", "end"): "end-to-end", ("day", "to", "day"): "day-to-day",
                     ("on", "time"): "on-time"}
# manner and quality words no ending shows, and Indonesian words that name no object; an open
# list by nature: a word it lacks counts as naming the object
_NO_OBJECT_WORDS = {
    "smooth", "proper", "rapid", "better", "more", "on-time", "daily", "ongoing", "overall",
    "full", "final", "quick", "fast", "good", "great", "easy",
    "ini", "itu", "tersebut", "kami", "kita", "mereka", "anda", "harian", "sehari-hari", "mulus",
    "lancar", "sukses", "penuh", "lengkap", "akhir", "berkelanjutan", "tepat", "waktu", "cepat",
    "baik", "efektif", "efisien", "rutin", "utama"}
# (named-object-words-v2, `ReadingConfig.kind_adjective_names_the_object`) adjectives shaped
# like a kind ("-ous", "-ive", "-ful", "-ual", a past participle) that say how carefully, how
# intensely or how well work is done, never which kind: "proactive monitoring", "rigorous
# testing", "detailed analysis", "improved deployment"
_MANNER_ADJECTIVES = {"proactive", "rigorous", "meticulous", "careful", "thoughtful",
                      "extensive", "intensive", "continual", "detailed", "focused", "dedicated",
                      "sophisticated", "improved", "enhanced", "streamlined", "simplified",
                      "accelerated", "expanded", "increased"}
# words of `_NO_OBJECT_WORDS` that name a kind when they stand right after the Indonesian
# activity: "integrasi berkelanjutan" is continuous integration (elsewhere: "ongoing")
_KIND_RIGHT_AFTER_THE_ACTIVITY = {"berkelanjutan"}


def _activity_and_named_object(words: list, indonesian: bool,
                               kind_adjective: bool = True) -> tuple[str, bool]:
    """(the noun of the activity, whether a word of the object names what is worked on), for
    `ReadingConfig.light_verb_needs_a_named_object`. "data migration", "incident management",
    "migration of legacy data" and "integration testing" (a noun of an activity directly at
    the head names its kind: the researcher, 2026-11-28, "pengujian integrasi") name their
    object. "the implementation", "timely delivery", "integration and delivery" (two
    activities joined) and "system implementation" (a general noun) do not; a general noun
    counts only with an activity whose verb names specific work by itself ("application
    deployment", as "Deploy applications" is a competency: `formulate.SPECIFIC_VERBS`).
    `kind_adjective` (`ReadingConfig.kind_adjective_names_the_object`, the researcher's answer
    (6) of 2026-12-03): an adjective right against the activity names its kind ("continuous
    integration", "automated testing") unless it is a quality, vague, general or manner word;
    off, an adjective never counts (v2.3). English: the activity stands before a preposition,
    else last; Indonesian: first, and a "yang" or "secara" clause is a quality."""
    from .formulate import (CATEGORY_OBJECTS, EMPTY_OBJECTS, GENERIC_OBJECTS,  # noqa: I001
                            PLACEHOLDER_OBJECTS, SPECIFIC_VERBS, VAGUE_MODIFIERS,
                            _OBJ_DETERMINERS, _QUALITY_ID)        # formulate imports this module
    from .qualifiers import QUALITY_TERMS
    from .structure import (_DETERMINERS, _GENERAL_MODIFIERS, _PLAIN_ADJECTIVES, is_adjective,
                            looks_like_an_adjective)
    items: list[list] = []                 # [word, a joiner or comma stands before it]
    joined = False
    for raw in words:
        core = str(raw).lower().strip(",.;:()\"'")
        if not core or core in _OBJECT_JOINERS:
            joined = joined or core in _OBJECT_JOINERS
            continue
        items.append([core, joined])
        joined = str(raw).rstrip().endswith(",")
    for seq, one in _SPACED_COMPOUNDS.items():
        k = len(seq)
        i = 0
        while i + k <= len(items):
            if tuple(w for w, _ in items[i:i + k]) == seq:
                items[i:i + k] = [[one, items[i][1]]]
            i += 1
    if not items:
        return "", False
    low = [w for w, _ in items]
    if indonesian:
        cut = next((i for i, w in enumerate(low) if i and w in ("yang", "secara")), len(items))
        items = items[:cut]
        head, before, after = items[0], [], items[1:]
    else:
        i = next((i for i, w in enumerate(low) if i and w in _OBJECT_PREPOSITIONS), None)
        if i is not None:
            head, before, after = items[i - 1], items[:i - 1], items[i + 1:]
        else:
            head, before, after = items[-1], items[:-1], []
    nom = NOMINALS.get(head[0]) or NOMINALS.get(singular(head[0])) or {}
    v = nom.get("verb", "")
    specific = (_verb_en(v) or v) in SPECIFIC_WORK_VERBS or v in SPECIFIC_VERBS
    never = EMPTY_OBJECTS | PLACEHOLDER_OBJECTS | VAGUE_MODIFIERS
    category = (GENERIC_OBJECTS | CATEGORY_OBJECTS) - never
    plain = _STOP | _DETERMINERS | _OBJ_DETERMINERS | _NO_OBJECT_WORDS | set(_QUALITY_ID)

    def names(w: str, at_head: bool) -> bool:
        if kind_adjective and at_head and w in _KIND_RIGHT_AFTER_THE_ACTIVITY:
            return True                    # "integrasi berkelanjutan"
        if not any(ch.isalpha() for ch in w) or w in plain or w in never or singular(w) in never:
            return False
        if w in PARTICIPATION_VERBS or w in LIGHT_VERBS:
            return False
        if w in NOMINALS or singular(w) in NOMINALS:
            return at_head                 # its kind ("integration testing"), not a second activity
        if w in category or singular(w) in category:
            return specific
        if w.endswith("ly") and len(w) > 4 and w not in _LY_NOUNS:
            return False                   # a manner word ("timely delivery")
        if looks_like_an_adjective(w) or is_adjective(w):
            # (v2.4) an adjective right against the activity names its kind ("continuous
            # integration"), unless it says how well, how carefully or how often
            return (kind_adjective and at_head and w not in QUALITY_TERMS
                    and w not in _GENERAL_MODIFIERS and w not in _PLAIN_ADJECTIVES
                    and w not in _MANNER_ADJECTIVES)
        return True
    named = any(names(w, bool(not indonesian and j == len(before) - 1 and not head[1]))
                for j, (w, _) in enumerate(before))
    if indonesian:
        named = named or any(names(w, bool(j == 0 and not sep)) for j, (w, sep) in enumerate(after))
    else:                                  # after a preposition every content noun is the object
        named = named or any(names(w, True) for w, _ in after)
    return head[0], named


def _work_behind_participation(group: Group, verb: str, obj: str, wanted_level: str | None,
                                objects: dict, known: list,
                                named_object: bool = True, needs_level: bool = True,
                                notes: list | None = None, kind_adjective: bool = True,
                                object_first: bool = True) -> tuple | None:
    """(verb, object, source, note) of the work a participation verb stands in front of
    (`ReadingConfig.participation_verb_gives_way`), or None when the part names none.
    `named_object` (`ReadingConfig.light_verb_needs_a_named_object`): the light verb
    stands in only for a noun of an activity with a word that names what is worked on;
    `needs_level` (`ReadingConfig.light_verb_never_sets_the_level`): and only on a part
    whose postings state a level. A light verb declined is recorded in `notes`.
    `kind_adjective`: `ReadingConfig.kind_adjective_names_the_object`. `object_first`
    (`ReadingConfig.participation_verb_reads_as_light`, v2.4): a bare activity is recorded as
    bare before its level is compared; a phrase whose activity names its object has already
    been read on the activity's level, so what reaches this point on another level is the
    part's shared object, and it still does not stand in (counted in the run report)."""
    n = max(1, group.n_postings)
    counts: Counter = Counter()
    written: dict[str, list[str]] = {}
    for r in getattr(group, "verbs", None) or []:
        v = r["verb"]
        en = _verb_en(v) or v
        if (v in PARTICIPATION_VERBS or v in LIGHT_VERBS or en not in SPECIFIC_WORK_VERBS
                or (wanted_level and VERBS.get(v) != wanted_level)):
            continue
        counts[en] += r["n_postings"]
        written.setdefault(en, []).append(v)
    if counts:
        en, k = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if 2 * min(k, n) >= n:
            forms = written[en]
            new_obj = next((o["text"] for o in known if any(f in o.get("verbs", []) for f in forms)),
                           None)
            if new_obj is None:
                local = Counter()
                for f in forms:
                    local.update(objects.get(f, {}))
                new_obj = min(local.items(), key=lambda kv: (-kv[1], kv[0]))[0] if local else None
            if new_obj:
                new_verb = en if en in forms else forms[0]
                return (new_verb, new_obj, "evidence",
                        f"'{verb}' names no work of its own: {min(k, n)} of the part's {n} "
                        f"postings use '{en}', which names the work, with '{new_obj}'")
    words = [w for w in obj.split() if w.strip(",.;:()")]
    if not words:
        return None
    indonesian = verb in INDONESIAN_VERBS
    if named_object:
        head, named = _activity_and_named_object(words, indonesian, kind_adjective)
    else:
        head, named = (words[0] if indonesian else words[-1]).lower().strip(",.;:()"), True
    nom = NOMINALS.get(head) or NOMINALS.get(singular(head))
    if not nom or nom.get("lang") != ("id" if indonesian else "en"):
        return None

    def bare() -> None:
        if notes is not None:
            notes.append(f"'{verb}' kept: '{obj}' names no object of the activity "
                         f"'{head}', so the light verb does not stand in (a bare activity "
                         f"after '{verb}' is mostly the purpose of another task)")
    if object_first and not named:
        bare()
        return None
    if not wanted_level and needs_level:
        if notes is not None:
            notes.append(f"'{verb}' kept: the part's postings state no level, and the light "
                         f"verb never sets one")
        return None
    if wanted_level and VERBS.get(nom["verb"]) != wanted_level:
        if notes is not None:
            notes.append(f"'{verb}' kept: the activity '{head}' is on another level "
                         f"('{VERBS.get(nom['verb'])}') than the part ('{wanted_level}')")
        return None
    if not named:
        bare()
        return None
    light = "melakukan" if indonesian else "perform"
    clean = " ".join(w.strip(",.;:()") if i == len(words) - 1 else w for i, w in enumerate(words))
    share = next((f" ('{k['text']}' is shared by {k['n_postings']} of the part's "
                  f"{n} postings)" for k in known if k.get("text") == clean
                  and "n_postings" in k), "")
    return (light, clean, "light verb",
            f"'{verb}' names no work of its own: '{head}' is the work, a noun of the verb "
            f"'{nom['verb']}' on the part's level" + share)


def _deterministic_statement(group: Group, max_technologies: int = 0,
                             rules: ReadingConfig | None = None) -> Statement:
    """The P1 statement: built only from what the postings wrote.

    The statement is a VERB and its OBJECT and nothing else (the researcher,
    2026-11-20: "Perform programming", not "Perform programming using Python,
    PHP and JavaScript"). The tools and technology of a competency are listed
    beside it, with the soft skills and work behaviours; they are not part of
    what the competency is. `max_technologies` above 0 puts tool names back,
    for an ablation only.

    The object is the knowledge the group's phrases share
    (`group.knowledge_objects`, set by `competency.structure`): a competency is
    a verb plus a knowledge. The verb is the one most used with that object.
    Without that list (a group never passed through `structure.annotate`) the
    most frequent literal object of the most frequent verb is used."""
    rules = rules or READING
    verbs: Counter = Counter()
    objects: dict[str, Counter] = {}
    verb_led_evidence = 0
    cog = getattr(group, "cognitive", None) or {}
    wanted_level = cog.get("level")
    # the compound nouns the structure reader found in this part's phrases ("test cases"),
    # and the phrases (keys) it read as noun phrases through them: only those are read so
    # here ("Design systems that scale" keeps its verb where "design systems" does not)
    compounds = {tuple(p.split(" ", 1)) for p in cog.get("compound_nouns", [])} or None
    noun_keys = set(cog.get("compound_noun_phrases") or ())
    # the (-ing form, noun) pairs written as an object that occur in this part's phrases
    modifiers = {tuple(p.split(" ", 1)) for p in cog.get("gerund_modifiers", [])} or None

    def as_noun(text: str) -> bool:
        if not compounds:
            return False
        if not noun_keys:                    # a part described before the keys were kept
            return True
        from .evidence import canonical_key
        return canonical_key(text, "SH") in noun_keys
    # A part cut from a family for the phrases that open with no verb has no verb by
    # construction: none is counted from its phrases (v1 counted "test cases" as "test")
    no_verb_part = (rules.part_without_a_level_counts_no_verb
                    and bool(getattr(group, "family_id", ""))
                    and getattr(group, "level", None) is None and "read_from" in cog)
    for m in group.members:
        # only an action or soft-skill phrase can open with a verb: the
        # knowledge term "design patterns" is not the verb "design"
        cp = compounds if as_noun(m["text"]) else None
        found, obj = (split_verb_object(m["text"], cp, rules, None, modifiers)
                      if m["tag"] in ("SH", "SS") and not no_verb_part else ([], ""))
        if found and all(v in LIGHT_VERBS or (rules.participation_verb_reads_as_light
                                              and v in PARTICIPATION_VERBS) for v in found) and \
                read_phrase(m["text"], cp, rules, None, modifiers).how == "light+deverbal":
            found = []                       # "perform code reviews": the work is in the noun
            # (v2.4) so is "support user acceptance testing"
        if found:
            # in a part cut for one level, the phrase speaks through its verb on
            # that level ("design and maintain X" is "maintain X" on C3)
            lead = ([v for v in found if VERBS.get(v) == wanted_level] or found)[0]
            verbs[lead] += m["n_postings"]
            objects.setdefault(lead, Counter())[obj] += m["n_postings"]
            verb_led_evidence += m["n_evidence"]
    notes: list[str] = []
    object_source = "phrase"
    # The statement must speak for the group. Verb-led phrases set it only when
    # they are at least half of the group's evidence; otherwise the group is
    # mostly nouns ("programming", "code reviews") and its most frequent phrase
    # is used with a default verb chosen by that phrase's tag.
    label = cog.get("nominal_label")
    known = [k for k in getattr(group, "knowledge_objects", []) if k.get("verbs")]

    # label and object are compared by posting groups when the structure reader counted
    # them so (one employer's template must not decide), else by postings
    by_groups = (label or {}).get("compare_by") == "posting groups"

    def size(row):
        return row.get("n_posting_groups", row["n_postings"]) if by_groups else row["n_postings"]
    # (EXP-038) the noun label names the statement only where the part names its work
    # mostly with nouns: `structure.split_by_level` says so in `names_the_statement`
    # (review of EXP-038) a label the structure reader let name the statement by its posting
    # groups (`names_it_by_its_posting_groups`) is not compared again
    if wanted_level and label and label.get("names_the_statement", True) and (
            not known or label.get("names_it_by_its_posting_groups")
            or size(label) > size(known[0])):
        # Most of this part names its work with a noun ("unit testing", "pemrograman")
        # and no object could be read for it. The noun phrase is kept as written; the
        # level is that of the noun's verb. "Perform" here is wording, not a level.
        obj = label["text"]
        indonesian = label.get("indonesian")
        if indonesian is None:
            indonesian = bool(_mostly_indonesian(s.get("sentence_text", "")
                                                 for s in group.samples))
        verb = "melakukan" if indonesian else "perform"
        source, object_source = "light verb", "noun phrase"
        notes.append(f"the work is named by a noun made from a verb: the level '{wanted_level}' "
                     f"is the level of that verb, not of '{verb}'")
    elif known and (wanted_level or (verbs and verb_led_evidence * 2 >= group.n_evidence)):
        # The object the part's phrases share, whether they state it after a verb
        # ("develop web applications") or through a noun ("web application
        # development"). Of the verbs used with it, the one on the part's level:
        # the verb of a statement signals its level.
        on_level = [v for v in known[0]["verbs"] if VERBS.get(v) == wanted_level]
        obj, verb, object_source = known[0]["text"], (on_level or known[0]["verbs"])[0], "knowledge"
        source = "evidence"
        notes.append(f"the object is shared by {known[0]['n_postings']} of the group's "
                     f"{group.n_postings} postings ({known[0]['share']:.0%})"
                     + (f", {known[0]['n_posting_groups']} employer/template groups"
                        if "n_posting_groups" in known[0] else ""))
    elif verbs and verb_led_evidence * 2 >= group.n_evidence:
        verb = sorted(verbs, key=lambda v: (-verbs[v], v))[0]
        obj = sorted(objects[verb], key=lambda o: (-objects[verb][o], o))[0]
        source = "evidence"
    else:
        top = group.members[0]
        if rules.default_phrase_names_no_tool and group.members:
            # (review of EXP-038) the statement names no tool: the most frequent phrase that
            # names none of the group's technologies, of the top phrase's tag
            tools = [t["text"] for t in group.technologies if t.get("text")]
            clean = next((m for m in group.members if m["tag"] == top["tag"]
                          and not _names_a_tool(m["text"], tools)), None)
            if clean is not None and clean is not top:
                notes.append(f"the most frequent phrase '{top['text']}' names a tool: the next "
                             f"phrase that names none is used")
                top = clean
        obj = top["text"]
        id_words = {"dan", "yang", "untuk", "dengan", "struktur", "konsep", "prinsip", "kerja"}
        indonesian = any(w in id_words for w in _words(obj)) and not any(
            w in ("and", "of", "the") for w in _words(obj))
        # a one-word label ("pemrograman") says nothing about its language:
        # ask the sentences it was taken from
        vote = _mostly_indonesian(s.get("sentence_text", "") for s in group.samples)
        if vote is not None and not indonesian and not any(
                w in ("and", "of", "the") for w in _words(obj)):
            indonesian = vote
        default = {"SH": ("perform", "melakukan"), "KN": ("explain", "menjelaskan"),
                   "SS": ("demonstrate", "menunjukkan")}[top["tag"]]
        verb = default[1] if indonesian else default[0]
        source = "default"
        notes.append("the group is mostly noun phrases: the verb is the method's default "
                     f"for a {top['tag']} phrase")
        own = _opens_with_own_verb(obj) if top["tag"] in ("SH", "SS") else None
        words0 = obj.split()
        if own and as_noun(obj) and len(words0) > 1 and (
                words0[0].strip(",.").lower(), singular(words0[1].strip(",.;:()\"'"))) in compounds:
            own = None                   # "test cases": a compound noun, not a verb
        if own and rules.no_doubled_verb:
            # (EXP-038) the phrase opens with a verb of its own ("Implement automated
            # build", "Develop and maintain"): the default verb is not put in front of it
            verb, source = own, "phrase as written"
            notes[-1] = ("the phrase opens with a verb of its own: it is the statement as "
                         "written, without the method's default verb")
    gave_way = ""
    if rules.participation_verb_gives_way and verb in PARTICIPATION_VERBS:
        part_obj = obj
        if source == "phrase as written" and rules.light_verb_needs_a_named_object:
            # the phrase keeps its own verb ("support delivery"): that verb is no word of
            # the object, nor are the verbs joined to it ("support and maintain integration";
            # the adversarial checks of 2026-12-02)
            toks = obj.split()
            run = toks[0].rstrip().endswith(",")
            toks = toks[1:]
            while toks:
                core = toks[0].lower().strip(",.;:()")
                if core in _OBJECT_JOINERS or core in _RUN_JOINERS:
                    run = True
                elif not (run and (base_verb(core) or core in LIGHT_VERBS
                                   or core in PARTICIPATION_VERBS)):
                    break
                toks = toks[1:]
            part_obj = " ".join(toks)
        found = _work_behind_participation(group, verb, part_obj, wanted_level, objects, known,
                                           rules.light_verb_needs_a_named_object,
                                           rules.light_verb_never_sets_the_level, notes,
                                           rules.kind_adjective_names_the_object,
                                           rules.participation_verb_reads_as_light)
        if found:
            gave_way = verb
            verb, obj, source, note = found
            notes.append(note)
    language = "id" if verb in INDONESIAN_VERBS else "en"
    techs = [t["text"] for t in group.technologies[:max_technologies]
             if t["text"].lower() not in obj.lower()]
    text = (obj[:1].upper() + obj[1:] if source == "phrase as written"
            else f"{verb.capitalize()} {obj}")
    # "using X" belongs to an action. A knowledge statement ("Explain
    # algorithms") keeps its technologies in the evidence package only.
    if VERBS[verb] == "understand":
        techs = []
    if techs and group.stream == "technical":
        text += (" menggunakan " if language == "id" else " using ") + _join(techs, language)
    # The level is what the postings' verbs ask for. A default verb is the
    # method's wording, so its level is never reported as the level demanded.
    read = (getattr(group, "cognitive", None) or {}).get("level")
    if read and source == "light verb":
        level, level_source = read, "deverbal noun"
    elif read:
        level, level_source = read, "postings"
        if VERBS[verb] != read:
            notes.append(f"the statement's verb '{verb}' is on the level '{VERBS[verb]}'; the "
                         f"postings' verbs ask for '{read}'")
    elif source in ("default", "phrase as written"):
        level, level_source = "not stated", "none"
        notes.append("no cognitive level: the postings of this group use no verb")
    else:
        level, level_source = VERBS[verb], "statement verb"
    st = Statement(text, verb, obj, techs, level, language, rules.version, source,
                   notes=notes, object_source=object_source, krathwohl_source=level_source,
                   gave_way_from=gave_way)
    if rules.light_verb_needs_a_work_noun and light_verb_names_no_work(text):
        st.names_work = False
        notes.append("the verb only says 'do it' and the noun after it names a thing, not "
                     "an activity: the statement names no work")
    st.grounding, st.ungrounded = grounding(text, group, verb, source)
    return st


# ------------------------------------------------------------------- LLM path
SYSTEM = (
    "You write one competency statement for a vocational software-engineering curriculum "
    "from evidence extracted from job postings. Rules: (1) one sentence that starts with ONE "
    "operational verb from the allowed list; (2) it must be assessable: an action on an "
    "object, optionally with a context; (3) use ONLY what the evidence shows: do not add "
    "technologies, tools or topics that are not listed; (4) write in the language named in "
    "the request; (5) name at most three technologies, the most frequent ones, or none. "
    "Answer with JSON only: "
    '{"statement": "...", "verb": "...", "object": "...", "technologies": ["..."]}')


def build_llm_messages(group: Group, language: str) -> list[dict]:
    allowed = sorted(v for v in VERBS if (v in INDONESIAN_VERBS) == (language == "id"))
    payload = {
        "language": "Indonesian" if language == "id" else "English",
        "allowed_verbs": allowed,
        "phrases_from_postings": [{"text": m["text"], "postings": m["n_postings"]}
                                  for m in group.members[:25]],
        "technologies_named_with_them": [t["text"] for t in group.technologies],
        "related_knowledge": [k["text"] for k in group.knowledge_context],
    }
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def check_llm_statement(raw: str | None, group: Group, language: str,
                        min_grounding: float) -> tuple[Statement | None, list[str]]:
    """(accepted statement or None, reasons for rejection)."""
    reasons: list[str] = []
    try:
        obj = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip()))
    except (ValueError, TypeError):
        return None, ["INVALID: not JSON"]
    if not isinstance(obj, dict) or not isinstance(obj.get("statement"), str) \
            or not obj["statement"].strip():
        return None, ["INVALID: no statement"]
    text = " ".join(obj["statement"].split())
    first = _words(text)[:1]
    verb = base_verb(first[0]) if first else None
    if verb is None or first[0] != verb:
        reasons.append("INVALID: does not start with an allowed operational verb")
    elif (verb in INDONESIAN_VERBS) != (language == "id"):
        reasons.append("INVALID: verb is not in the requested language")
    allowed_tech = {t["text"].lower() for t in group.technologies}
    techs = [t for t in obj.get("technologies") or [] if isinstance(t, str)]
    foreign = [t for t in techs if t.lower() not in allowed_tech]
    if foreign:
        reasons.append(f"UNSUPPORTED: technologies not in the evidence: {foreign}")
    named = [t["text"] for t in group.technologies
             if re.search(r"(?<![A-Za-z0-9])" + re.escape(t["text"]) + r"(?![A-Za-z0-9])", text,
                          re.I)]
    if max(len(techs), len(named)) > MAX_TECHNOLOGIES_IN_STATEMENT:
        reasons.append(f"INVALID: more than {MAX_TECHNOLOGIES_IN_STATEMENT} technologies named")
    score, missing = grounding(text, group)
    if score < min_grounding:
        reasons.append(f"UNSUPPORTED: grounding {score:.2f} < {min_grounding:.2f}; "
                       f"not in the evidence: {missing[:8]}")
    if reasons:
        return None, reasons
    return Statement(text, verb, str(obj.get("object") or ""), techs, VERBS[verb], language,
                     "llm", "evidence", score, missing), []


def unchecked_llm_statement(group: Group, call) -> Statement:
    """ABLATION ONLY ("P3 without the deterministic verifier"): the model's
    statement is used as it comes. Its grounding is still MEASURED, so the
    ablation can report how many unsupported statements the checks would have
    stopped, but nothing is rejected."""
    fallback = deterministic_statement(group)
    raw = call(build_llm_messages(group, fallback.language))
    try:
        obj = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip()))
        text = " ".join(str(obj["statement"]).split())
    except (ValueError, TypeError, KeyError):
        fallback.notes.append("LLM answer unusable even without checks: rule statement used")
        return fallback
    first = _words(text)[:1]
    verb = (base_verb(first[0]) if first else None) or fallback.verb
    st = Statement(text, verb, str(obj.get("object") or ""),
                   [t for t in obj.get("technologies") or [] if isinstance(t, str)],
                   VERBS.get(verb, "apply"), fallback.language, "llm-unchecked", "evidence")
    st.grounding, st.ungrounded = grounding(text, group)
    _, reasons = check_llm_statement(raw, group, fallback.language, 0.8)
    if reasons:
        st.notes.append("would have been rejected: " + "; ".join(reasons))
    return st


def llm_statement(group: Group, call, min_grounding: float = 0.8) -> Statement:
    """`call(messages) -> raw text`. Falls back to the deterministic statement,
    with the reasons recorded, when the model's answer does not pass."""
    fallback = deterministic_statement(group)
    raw = call(build_llm_messages(group, fallback.language))
    st, reasons = check_llm_statement(raw, group, fallback.language, min_grounding)
    if st is not None:
        return st
    fallback.notes.append("LLM statement rejected: " + "; ".join(reasons))
    return fallback
