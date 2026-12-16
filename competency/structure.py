"""The inside of a competency: an operational verb and the knowledge it acts on.

The researcher's definition (2026-11-20): a competency is a VERB plus a
KNOWLEDGE. "Develop machine learning algorithms": "develop" is the verb, placed
on the taxonomy by the verb table; "machine learning algorithms" is the
knowledge; the tools and technology that support it (Python, ...) are listed
beside the competency, not inside its statement.

A hard-skill phrase already has this shape, so this module takes it apart:

  verbs               the operational verbs the postings use for the group's
                      work, each with its taxonomy level and its postings. A
                      coordinated group ("design, develop and test web apps")
                      gives each of its verbs.
  knowledge objects   what those verbs act on: the object the group's phrases
                      SHARE. Postings rarely write the same object twice
                      ("scalable REST APIs for internal services", "secure
                      REST APIs", "REST APIs"), so the exact object is not
                      counted; its head is. For every phrase the noun phrase
                      after the verb is cut at the first preposition, and the
                      head word is taken (the last word in English, the first
                      in Indonesian). The most shared head is then lengthened
                      one word at a time for as long as more than half of its
                      postings keep the longer form: "APIs" -> "REST APIs".
                      The step is repeated on the remaining phrases, so a group
                      lists several knowledge objects, each with its postings
                      and the verbs used with it.

Why not the KNOWLEDGE tag itself. The extractor tags a term KNOWLEDGE when it
stands alone ("knowledge of design patterns"); when a verb governs it the whole
phrase is a hard skill. Measured on the whole pool (EXP-028): under 1% of
hard-skill phrases contain a term that is tagged KNOWLEDGE anywhere in the
corpus. So the object of the verb is read from the phrase, and whether the same
term is also tagged KNOWLEDGE elsewhere is reported as a flag
(`tagged_knowledge`), not required.

What this is not: there is no part-of-speech tagger here. "Head" is a rule
about word order and a list of prepositions; an adjective at the end of a
truncated span ("Write clean") is taken for a head. Such objects are extraction
errors passing through, and their support is reported so they can be seen.

Version 2 (2026-11-22, EXP-038), each rule with a switch in `StructureConfig`
(`LEGACY` = every switch off = version 1; with `statement.LEGACY_READING` it gave
back all 943 rule statements of run e0_pool_all_v9 word for word):
  * the shared object is chosen by counting employer/template POSTING GROUPS, not
    postings, so one employer's template cannot win; singular and plural of a head
    are counted together ("platform", "platforms") (`count_posting_groups`,
    `pool_singular_and_plural`);
  * a coordinated object is credited to each of its conjuncts when the part before
    "and" is a noun phrase of its own ("REST endpoints and partner webhooks"); a lone
    modifier shares the head after it ("web and mobile applications")
    (`split_coordinated_objects`);
  * the head of an object is a noun: trailing adverbs are not part of the object
    ("tasks effectively"), and an object ending in a quality adjective, a participle
    or an adverb gives none ("Create detailed", "refine together") (`head_must_be_a_noun`);
    an object ends where a clause begins and a pronoun is never one ("the way they
    render" is "way"; "Benchmark them" has none) (`pronoun_or_clause_is_not_an_object`); an
    object of one word shaped like an adjective was cut before its noun ("Perform
    manual", "Maintain conceptual") (`lone_adjective_is_not_an_object`);
  * "of" and "as" do not always end the object: after a word of quantity or part
    ("parts of the onboarding process") the object is what follows "of"; after another noun, "of ..." stays as its
    complement ("causes of outages"); "infrastructure as code" and "X as a service" are
    terms (`read_past_of`, `keep_of_complement`, `keep_as_terms`);
  * a pair of English words the corpus writes as the OBJECT of other verbs ("execute
    test cases") opens a noun phrase ("test cases"), not a verb and its object, where
    the phrase stands in a noun's place; at the start of a duty or after a subject it
    keeps its verb ("You'll design systems that ..."); where the sentence does not say
    (after "and", a comma, "to") the phrase's other units vote (`compound_nouns`); the
    reading is made unit by unit (`Reader.noun_reading`);
  * a quality adjective does not lengthen the object ("scalable applications" ->
    "applications"): the quality belongs to the formulation (`no_quality_in_object`);
  * the words before a noun made from a verb are its object only when postings write
    the verb with them in a fair share of the noun phrase's postings ("professional
    development" is not "develop professional") (`confirm_by_share`);
  * the noun label ("pemrograman") names a statement only when most of the part's
    units name their work with a noun (`noun_label_needs_majority`);
  * families are merged through a statement only when its object names specific
    work (`names_specific_work`, wider list of general nouns) (`wide_general_nouns`);
  * two review candidates on one level do not keep the same rule statement:
    `distinguish_same_statements` names what tells them apart, from their own
    evidence or from the O*NET class of their tools (classes of tools used in any
    software work left out), or records the pair (`distinguish_same_statements`,
    `distinguish_by_tool_area`). It needs each competency's status, so it runs on the
    competencies after the contract; competency/pipeline.py must call it there (not yet
    wired in at the time of writing: see the developer's report of 2026-11-22).

After the review of 2026-11-22 (same switches' version): "of" is read past only after
words of quantity or part, never after a noun of knowing ("develop an understanding of
X" is not develop + X); a participle after a noun ends the object ("issues related to
X" -> "issues", `participle_after_a_noun_ends_the_object`); an object that names work is
preferred over a first object that names none when it is shared by half as many posting
groups (`prefer_object_that_names_work`); a noun label written by twice the posting groups
of the first object names the statement (`noun_label_wins_by_groups`); the tool area of
(h) is counted by posting groups where the rows carry them, and not given to an
Indonesian statement.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import dataclasses

from . import CHAIN_LEXICON
from .evidence import Evidence, canonical_key
from .grouping import Describer, Group, GroupingConfig
from .statement import (INDONESIAN_VERBS, LIGHT_VERBS, READING, VERBS, ReadingConfig,
                        base_verb, is_adverb, read_phrase, singular, split_verb_object)

STRUCTURE_VERSION = "verb-knowledge-v2.1"
_BREAK_EN = {"for", "with", "using", "in", "on", "to", "of", "across", "that", "which", "by",
             "from", "through", "within", "into", "at", "as", "via", "including", "such",
             "while", "where", "when", "based", "per", "like", "so", "under", "over", "before",
             "after", "during", "against", "towards", "toward", "between", "among", "without"}
_BREAK_ID = {"untuk", "dengan", "yang", "di", "pada", "dalam", "serta", "menggunakan", "sesuai",
             "agar", "dan", "atau", "ke", "dari", "secara", "sebagai", "guna", "terhadap",
             "oleh", "seperti", "termasuk", "melalui", "berdasarkan", "antara", "berbasis"}
_LEAD = {"the", "a", "an", "our", "your", "their", "its", "all", "any", "some", "various",
         "multiple", "both", "these", "those", "this", "that", "other", "new", "and", "or", "&"}
_GLUE = {"and", "or", "&", "/"}
# Krathwohl's cognitive processes in Bloom's order, with the usual codes
LEVELS = ("remember", "understand", "apply", "analyze", "evaluate", "create")
BLOOM_CODE = {level: f"C{i}" for i, level in enumerate(LEVELS, 1)}


@dataclass(frozen=True)
class StructureConfig:
    min_vocabulary_postings: int = 3      # a KNOWLEDGE term must be seen this often to count
    max_object_words: int = 4
    keep_longer_form_at: float = 0.5      # lengthen the head while MORE than this share agrees
    max_items: int = 8                    # verbs / knowledge objects listed per competency
    min_item_postings: int = 2
    # "highest level asked for": the highest level that at least this share of
    # the verb-using postings ask for (one posting must not set it)
    highest_level_floor: float = 0.20
    # a cognitive level becomes a competency of its own when at least this many
    # postings of the group use a verb on it
    min_variant_postings: int = 2
    # "mobile development": the object is completed to the most frequent phrase
    # with that verb ("develop mobile applications") only when at least this
    # many postings write that phrase
    min_completion_postings: int = 5
    # ---- version 2 (EXP-038); each switch False gives version 1
    # (d) the shared object, its longer form and its verbs are chosen by employer/template
    # posting groups, not by postings (one template must not win)
    count_posting_groups: bool = True
    # (d) "platform" and "platforms" are one head
    pool_singular_and_plural: bool = True
    # (v2.1, the researcher 2026-11-28: a general duty takes the more specific work most of
    # its postings name) spelling variants of a modifier count as one when deciding whether
    # the shared object takes it: "microservices", "microservice" and "microservices-based"
    # architectures are one longer form (18 of 22 postings in run v14; each alone fell
    # short of the majority, so the statement said only "architectures"). The form shown is
    # the one most written. English only (an Indonesian modifier follows its head).
    merge_modifier_variants: bool = True
    # (d) "REST endpoints and partner webhooks": each conjunct that is a noun phrase of its
    # own (two words or more, or a plural) is credited; a lone modifier shares the head
    split_coordinated_objects: bool = True
    # (c, d) the head of an object is a noun. English: adverbs at the end of an object are
    # not part of it ("perform tasks effectively" -> "tasks"); a chunk whose last word is
    # then a quality adjective, a participle or an adverb was cut before its noun or has
    # none ("Create detailed", "Write clean", "plan and refine together") and gives no object
    head_must_be_a_noun: bool = True
    # (c) an object ends where a clause begins, at a subject or relative pronoun or a
    # subordinating conjunction ("the way they render" -> "way", never the verb "render";
    # "ledger widgets once they ship" -> "ledger widgets"), and a pronoun is never a
    # knowledge object: it points to something named elsewhere ("Benchmark them")
    pronoun_or_clause_is_not_an_object: bool = True
    # (c) English: an object of ONE word that is not a plural and has the shape of an
    # adjective (-ous, -ful, -ical, -ional, -ual, -ive, -able, -ible, -less) or is a general
    # modifier was cut before its noun and gives no object ("Perform comparative" from a span
    # cut before "and statistical checks", "Maintain conceptual", "Develop technical"). Nouns
    # with those endings ("initiative", "deliverable") are in _NOUNS_WITH_ADJECTIVE_ENDINGS
    lone_adjective_is_not_an_object: bool = True
    # (c, review of EXP-038) English: a participle after a noun opens a reduced relative
    # clause ("issues related to X", "code developed by others"): the object ends before it
    # ("issues", "code") instead of being refused as cut before its noun. Part of
    # `head_must_be_a_noun`; a participle after an adjective or an adverb ("highly
    # detailed") still gives no object
    participle_after_a_noun_ends_the_object: bool = True
    # (b) "parts of the onboarding process": after these words the object is what follows
    # "of" (English words of quantity or part only). NOT the nouns of knowing or using: in
    # "develop an understanding of X" or "maintain knowledge of X" the verb does not act on
    # X (develop + X would be create, C6, and the employer or product named as X became the
    # object: review of EXP-038, 409 postings on v9); "understanding of X" stays the object
    read_past_of: bool = True
    of_is_followed_after: tuple[str, ...] = (
        "part", "parts", "portion", "portions", "piece", "pieces", "aspect", "aspects", "range",
        "variety", "number", "set", "sets", "suite", "series", "array", "host", "lot", "lots",
        "majority", "kind", "kinds", "type", "types", "sort", "sorts", "all", "most", "some",
        "many", "each", "any", "one", "both", "rest", "bulk", "whole")
    # (b) "causes of outages": after any other noun, "of ..." is kept as the object's
    # complement; it is shown when more than `keep_longer_form_at` of the object's
    # groups write the same complement
    keep_of_complement: bool = True
    # (b) "infrastructure as code", "software as a service": the field's terms built with
    # "as" (English) or "sebagai" (Indonesian) are not cut at it
    keep_as_terms: bool = True
    as_terms: tuple[str, ...] = ("as code", "as a service", "sebagai kode", "sebagai layanan")
    # (case 17) the words before a noun made from a verb are its object ("web application
    # development" -> develop + web applications) only when postings write the verb with
    # them as its object in at least this share of the postings of the noun phrase. On v9:
    # "develop professional" 2 of 222 (0.9%) is held back; "review code" 117 of 2,524 (4.6%)
    # and "develop software" 136 of 1,615 (8.4%) are kept (a share of 0.10 lost them)
    confirm_by_share: bool = True
    confirm_min_share: float = 0.02
    # (a) a verb form + noun that postings write as the object of other verbs ("execute test
    # cases") in at least `min_compound_groups` posting groups can open a noun phrase ("test
    # cases": no verb). A unit is read by where it stands: where a verb is expected (at the
    # start of a sentence or a bullet, after a subject or a modal: "You'll design systems
    # that ...") it keeps its verb; where a noun is (a heading or label, after a determiner
    # or a preposition) it is a noun phrase; where the sentence does not say (after "to",
    # "and", "or", a comma) the phrase's other units vote, by posting groups; on a tie the
    # pair decides: object groups >= `compound_share` x the pair's verb-position groups
    compound_nouns: bool = True
    min_compound_groups: int = 3
    compound_share: float = 1.0
    # (d) the object is not lengthened by a quality adjective ("scalable applications" ->
    # "applications"): a quality says how well, the formulation's qualifiers carry it; the
    # knowledge is the noun phrase without it (competency.qualifiers.QUALITY_TERMS)
    no_quality_in_object: bool = True
    # (e) the noun label names the statement only when more than this share of the part's
    # units with a level name their work with a noun
    noun_label_needs_majority: bool = True
    noun_label_min_share: float = 0.5
    # (e, review of EXP-038) ... or when the label is written by at least this many times
    # the posting groups of the part's first object ("shell scripting" in 180 groups against
    # "tests" in 79): compared by groups, as the objects are
    noun_label_wins_by_groups: bool = True
    noun_label_win_ratio: float = 2.0
    # (d, review of EXP-038) when the most shared object names no work (only empty, goal,
    # people, quality, manner or ability words: "needs", "expertise"), the next object that
    # names work is the part's first object if its posting groups are at least this share
    # of the first one's ("Support needs" 8 groups -> "Support system integration" 8)
    prefer_object_that_names_work: bool = True
    prefer_work_min_ratio: float = 0.5
    # (f) a statement links families only when its object names specific work: not only
    # general nouns, quality nouns or general modifiers (`WIDE_GENERAL_NOUNS`)
    wide_general_nouns: bool = True
    # (h) two review candidates on one level do not keep the same rule statement
    distinguish_same_statements: bool = True
    # a modifier tells a competency apart when it is in at least this many of its posting
    # groups, this share of the groups that write its object, and the others' share of it
    # is at most `distinguish_max_other_ratio` of its own
    distinguish_min_groups: int = 3
    distinguish_min_share: float = 0.10
    distinguish_max_other_ratio: float = 0.5
    # the O*NET category of its tools tells it apart (`distinguish_by_tool_area`; off = only
    # its own modifiers do) when it covers at least this share of its tool mentions that
    # have a category (those of `area_classes_left_out` count in the share but never name
    # the area), and the tools of that category are named in at least
    # `distinguish_min_area_postings` of the competency's postings (summed over the tools:
    # a few mentions do not make a 219-posting competency the work of that category)
    distinguish_by_tool_area: bool = True
    distinguish_min_tool_share: float = 0.4
    distinguish_min_area_postings: float = 0.10
    # the tool mentions with a category must come from at least this many posting groups
    # (postings where the technology rows carry no group count) before an area is read
    distinguish_min_tool_mentions: int = 3
    # O*NET classes that never name the area of a competency's work: classes of tools used
    # in any kind of software work (programming languages and development environments,
    # office, collaboration, project, version-control and code-hosting software), and
    # classes that put tools of different areas together in the derivation table
    # (ONET_DERIVATION.tsv): "Operating system software" holds iOS and Android beside
    # Linux and Windows, so it cannot say mobile, server or desktop; "Data base user
    # interface and query software" holds SQL beside AWS, PyTorch and pandas; "Expert
    # system software" holds only Ansible; "Application server software" holds GitHub,
    # GitLab and Bitbucket beside Docker and Kubernetes
    area_classes_left_out: tuple[str, ...] = (
        "Object or component oriented development software", "Development environment software",
        "Project management software", "Content workflow software", "File versioning software",
        "Office suite software", "Word processing software", "Spreadsheet software",
        "Presentation software", "Electronic mail software", "Video conferencing software",
        "Internet browser software", "Document management software",
        "Desktop publishing software", "Operating system software",
        "Data base user interface and query software", "Expert system software",
        "Application server software")
    max_modifiers: int = 8                # modifiers listed per knowledge object
    version: str = STRUCTURE_VERSION


LEGACY = StructureConfig(
    count_posting_groups=False, pool_singular_and_plural=False, split_coordinated_objects=False,
    head_must_be_a_noun=False, pronoun_or_clause_is_not_an_object=False,
    lone_adjective_is_not_an_object=False, participle_after_a_noun_ends_the_object=False,
    confirm_by_share=False, read_past_of=False,
    keep_of_complement=False,
    keep_as_terms=False, compound_nouns=False, no_quality_in_object=False,
    noun_label_needs_majority=False, noun_label_wins_by_groups=False,
    prefer_object_that_names_work=False,
    wide_general_nouns=False, distinguish_same_statements=False, version="verb-knowledge-v1")

# words that keep "of ..." or "as ..." inside an object as its complement; the head is
# the word before them
_TAIL_START = {"of", "as", "sebagai"}
# words in -ed that are nouns, and (`is_adverb`) the adverbs without -ly and the words in
# -ly that are not adverbs: listed once in competency.statement, so a phrase's verbs and
# its object are read with the same lists
from .statement import _ED_NOUNS  # noqa: E402

# (c, `pronoun_or_clause_is_not_an_object`) a subject or relative pronoun, or a
# subordinating conjunction, opens a clause inside an object ("the way they render",
# "ledger widgets once they ship"); a pronoun as the head of an object points elsewhere
_CLAUSE_START = {"i", "you", "he", "she", "we", "they", "who", "whom", "whose", "what",
                 "whatever", "how", "why", "if", "once", "unless", "because", "although",
                 "though", "whether", "until", "whereas", "whenever", "wherever",
                 "saya", "aku", "kami", "kita", "anda", "kamu", "dia", "ia", "mereka", "jika",
                 "apabila", "karena", "meskipun", "walaupun", "sehingga", "supaya"}
_NOT_A_HEAD = {"it", "them", "us", "me", "him", "itself", "themselves", "ourselves",
               "yourself", "yourselves", "everything", "anything", "something", "nothing",
               "everyone", "anyone", "someone", "one", "ones"}
_CLITICS = ("'s", "’s", "'re", "’re", "'ll", "’ll", "'ve", "’ve", "'d", "’d", "'m", "’m")
# (c, `lone_adjective_is_not_an_object`) the endings of English adjectives, and the nouns
# that have one of them (they can stand alone as an object). "manual" and "professional"
# are not listed: alone, as an object, they were in v9 a span cut before the rest of a
# coordinated noun phrase ("manual [and ...] testing") and the benefit line "professional
# [development]" (EXP-038, case 17)
_ADJECTIVE_ENDINGS = ("ous", "ful", "ical", "ional", "ual", "ive", "able", "ible", "less")
_NOUNS_WITH_ADJECTIVE_ENDINGS = {
    "initiative", "objective", "executive", "alternative", "incentive", "narrative",
    "perspective", "representative", "directive", "archive", "drive", "motive", "derivative",
    "collective", "relative", "imperative", "deliverable", "variable", "table", "cable",
    "timetable", "receivable", "payable", "individual", "visual", "ritual", "vertical",
    "chemical", "handful", "executable", "serverless", "primitive", "observable",
    "collectible", "consumable", "wearable"}
# common adjectives (and ordinals) without those endings that are written alone where a
# span was cut ("build the next [generation of ...]")
_PLAIN_ADJECTIVES = {"global", "local", "digital", "social", "intelligent", "smart", "next",
                     "previous", "first", "last"}


def _is_pronoun(word: str, table: set[str]) -> bool:
    """A word of `table` ("what's" is "what"), unless written in capitals: "IT" and "US"
    are names."""
    w = word.lower()
    for clitic in _CLITICS:
        if w.endswith(clitic) and len(w) > len(clitic):
            w = w[:-len(clitic)]
            break
    return w in table and not (len(word) > 1 and word.isupper())


def looks_like_an_adjective(word: str) -> bool:
    """A word that is not a plural and is a general modifier ("strong", "technical"), one of
    `_PLAIN_ADJECTIVES`, or ends like an English adjective ("conceptual", "continuous",
    "seamless") without being one of the nouns that end so ("initiative", "deliverable").
    A technology name of the lexicon is a name, whatever its ending ("Ansible")."""
    w = word.lower()
    if looks_plural_word(w) or w in _tool_words():
        return False
    return (w in _GENERAL_MODIFIERS or w in _PLAIN_ADJECTIVES
            or (len(w) > 4 and w.endswith(_ADJECTIVE_ENDINGS)
                and w not in _NOUNS_WITH_ADJECTIVE_ENDINGS))


def _participle_shaped(word: str) -> bool:
    """A word shaped like an English past participle ("related", "developed"), not one of
    the nouns in -ed ("speed") and not a quality adjective of competency.qualifiers."""
    w = word.lower()
    return len(w) > 4 and w.endswith("ed") and w not in _ED_NOUNS and not is_quality_adjective(w)


def is_adjective(word: str) -> bool:
    """A quality adjective of competency.qualifiers, or a word shaped like a past
    participle ("detailed", "automated"): it describes a noun, it is never one. The
    quality NOUNS of that list ("quality", "reliability") are nouns: "product quality"."""
    from .qualifiers import QUALITY_TERMS
    from .statement import _QUALITY_NOUNS
    w = word.lower()
    return (w in QUALITY_TERMS and w not in _QUALITY_NOUNS) or (
        len(w) > 4 and w.endswith("ed") and w not in _ED_NOUNS)


def is_quality_adjective(word: str) -> bool:
    """A quality adjective of competency.qualifiers ("scalable", "high-performance",
    "secure"): it says how well, not what. Its quality nouns ("reliability") are nouns."""
    from .qualifiers import QUALITY_TERMS
    from .statement import _QUALITY_NOUNS
    w = word.lower()
    return w in QUALITY_TERMS and w not in _QUALITY_NOUNS


# (a) where a verb is expected: at the start of a sentence or a bullet, or after a subject or
# a modal ("you design systems", "will design systems"). Where a noun is: after a determiner,
# after a preposition (a base form there cannot be a verb; an -ing form can: "experience in
# building systems"), or as a heading or a label. The sentence does not say after "to" (an
# infinitive or a preposition: "ability to design systems", "contribute to design systems"),
# after "and", "or" or a comma (a list of duties or a list of things), or after another word
_SUBJECTS_AND_MODALS = {"you", "we", "they", "i", "will", "ll", "would", "can", "could",
                        "should", "must", "may", "might", "shall"}
_DETERMINERS = {"the", "a", "an", "our", "your", "their", "its", "his", "her", "this", "that",
                "these", "those", "any", "some", "each", "every", "such", "no"}
_PREPOSITIONS = {"of", "with", "in", "on", "for", "about", "across", "into", "from", "by", "at",
                 "through", "within", "via", "including", "like", "around", "over", "under",
                 "between", "among", "per", "without", "towards", "toward", "regarding"}
_BULLET_ENDS = (":", "-", "–", "—", "•", "*", ";", "·", ")", ".", "|", ">")
_WORD_RE = None


def phrase_position(e: Evidence) -> str:
    """Where a phrase stands in its sentence: "verb" where a verb is expected (the start of
    the sentence or of a bullet, after a subject or a modal); "noun" where a noun is (as a
    heading or a label: title case, or followed by a colon; after a determiner; after a
    preposition, unless the phrase opens with an -ing form); "?" where the sentence does not
    say (after "to", "and", "or", a comma or another word)."""
    global _WORD_RE
    if _WORD_RE is None:
        import re
        _WORD_RE = re.compile(r"[A-Za-z']+")
    sent = e.sentence_text or ""
    before, after = sent[:e.start].rstrip(), sent[e.end:].lstrip()
    words = e.text.split()
    if after.startswith(":") or (len(words) >= 2 and all(w[:1].isupper() for w in words[:2])):
        return "noun"                       # "Test Automation:", "Design System Management"
    if not before or before.endswith(_BULLET_ENDS):
        return "verb"
    if before.endswith((",", "/", "&", "+")):
        return "?"                          # a list: of duties or of things
    prev = _WORD_RE.findall(before)
    last = prev[-1].lower().split("'")[-1] if prev else ""
    if last in _SUBJECTS_AND_MODALS:
        return "verb"
    if last in _DETERMINERS:
        return "noun"
    if last in _PREPOSITIONS:
        return "?" if words and words[0].lower().endswith("ing") else "noun"
    return "?"


def object_chunk(obj: str, indonesian: bool, cfg: StructureConfig | None = None,
                 trace: Counter | None = None) -> list[str]:
    """The noun phrase right after the verb: words up to the first preposition,
    without leading determiners and without punctuation. Version 2 (`cfg`) reads
    past "of" after a word of quantity or part ("parts of the onboarding process" ->
    "onboarding process"), keeps "of ..." after another noun as its complement ("causes
    of outages") and keeps the terms of `as_terms` ("infrastructure as code"). It ends the
    object where a clause begins ("the way they render" -> "way") and gives none for an
    object that is not a noun: a pronoun ("them"), a lone adjective ("manual"), or a chunk
    ending in a quality word, a participle or an adverb. `trace` counts the rules that
    acted, by name, for the run report."""
    cfg = cfg or StructureConfig()
    stop = _BREAK_ID if indonesian else _BREAK_EN
    raw = [w for w in obj.split() if w.strip(" ,.;:()[]\"'")]
    words = [w.strip(" ,.;:()[]\"'") for w in raw]
    out: list[str] = []
    in_tail = False                       # inside a kept complement ("of issues", "as code")
    i = 0
    while i < len(words):
        w = words[i]
        low = w.lower()
        if in_tail and (low in _GLUE or raw[i - 1].rstrip(")]\"'").endswith((",", ";"))):
            break                         # the complement ends at a list
        if in_tail and out and out[-1].lower() == "of" and low in _LEAD:
            i += 1                        # "integrity of our process": "of process"
            continue
        if cfg.pronoun_or_clause_is_not_an_object and _is_pronoun(w, _CLAUSE_START):
            # "the way they render": a clause opens; its verb is never the object
            if out and trace is not None:
                trace["a pronoun opens a clause: the object ends before it"] += 1
            break
        if low in stop:
            rest = " ".join(x.lower() for x in words[i:])
            term = next((t for t in cfg.as_terms if t.split()[0] == low
                         and (rest == t or rest.startswith(t + " "))), None) \
                if cfg.keep_as_terms and not in_tail and out else None
            if term:
                n = len(term.split())
                out.extend(words[i:i + n])
                in_tail, i = True, i + n
                if trace is not None:
                    trace["object kept whole across 'as' (a term of the field)"] += 1
                continue
            if low == "of" and not indonesian and not in_tail:
                core = [x for x in out if x.lower() not in _LEAD]
                if cfg.read_past_of and not core:
                    i += 1                # "building of solutions": the object follows "of"
                    continue
                if cfg.read_past_of and core[-1].lower() in cfg.of_is_followed_after:
                    out, i = [], i + 1    # "parts of the onboarding process": after "of"
                    if trace is not None:
                        trace["object read past 'of' (a word of quantity or part)"] += 1
                    continue
                if cfg.keep_of_complement and core:
                    out.append(w)         # "causes of outages": "of outages" is the complement
                    in_tail, i = True, i + 1
                    if trace is not None:
                        trace["'of ...' kept as the complement of the object's head"] += 1
                    continue
            break
        out.append(w)
        i += 1
    while out and out[0].lower() in _LEAD:
        out.pop(0)
    while out and (out[-1].lower() in _GLUE or out[-1].lower() in _TAIL_START):
        out.pop()
    core0, tail0 = _core(out)
    if len(tail0) - 1 > cfg.max_object_words and not indonesian:
        # a complement is as long as an object at most; its head side is kept
        out = core0 + tail0[:1] + tail0[-cfg.max_object_words:]
    if cfg.head_must_be_a_noun and out and not indonesian:
        core, tail = _core(out)
        # "perform tasks effectively", "causes of outages quickly": an adverb at the end
        # is not part of the object
        end = tail if tail else core
        keep = 2 if tail else 0               # a complement keeps at least "of X"
        n = len(end)
        while len(end) > keep and (is_adverb(end[-1]) or end[-1].lower() in _GLUE):
            end.pop()
        if core and len(end) < n and trace is not None:
            trace["an adverb at the end of an object is not part of it"] += 1
        out = core + tail
        if (cfg.participle_after_a_noun_ends_the_object and len(core) > 1 and not tail
                and _participle_shaped(core[-1])):
            # "issues related [to X]", "code developed [by]": a participle after a noun opens
            # a reduced relative clause; the object ends before it
            j = len(core) - 1
            while j > 0 and _participle_shaped(core[j - 1]):
                j -= 1
            before = core[j - 1].lower() if j > 0 else ""
            if before and before not in _GLUE and before not in _LEAD and not (
                    is_adjective(before) or is_adverb(before) or looks_like_an_adjective(before)):
                core = core[:j]
                out = core
                if trace is not None:
                    trace["a participle after a noun opens a clause: the object ends "
                          "before it"] += 1
        if not core or is_adjective(core[-1]) or is_adverb(core[-1]):
            if trace is not None:
                trace["an object whose last word is not a noun gives no object "
                      "(cut before its noun, or none)"] += 1
            return []
    if cfg.pronoun_or_clause_is_not_an_object and out:
        core, _ = _core(out)
        head = core[0] if indonesian else core[-1]
        if _is_pronoun(head, _NOT_A_HEAD) or _is_pronoun(head, _CLAUSE_START):
            if trace is not None:
                trace["a pronoun is not an object"] += 1
            return []                     # "Apply them", "Build it"
    if cfg.lone_adjective_is_not_an_object and out and not indonesian:
        core, tail = _core(out)
        if len(core) == 1 and not tail and looks_like_an_adjective(core[0]):
            if trace is not None:
                trace["an object of one adjective-shaped word was cut before its noun"] += 1
            return []                     # "Perform manual", "Maintain conceptual"
    return out


def _core(chunk: Sequence[str]) -> tuple[list[str], list[str]]:
    """(the words up to the head, a kept complement: "of issues", "as code")."""
    for i, w in enumerate(chunk):
        if i > 0 and w.lower() in _TAIL_START:
            return list(chunk[:i]), list(chunk[i:])
    return list(chunk), []


def _gram(chunk: list[str], n: int, indonesian: bool,
          pool: bool = False, merge: bool = False) -> tuple[str, ...] | None:
    """The n words at the head side of the chunk, lower-cased. With `pool` the head
    word is put in the singular, so "API" and "APIs" are one head. With `merge` (English)
    each word before the head is put in one spelling ("microservices-based",
    "microservice" and "microservices" are "microservice"; `grouping._norm_word`). A kept
    complement ("of issues") is not part of the head side."""
    core, _ = _core(chunk)
    if len(core) < n:
        return None
    part = core[:n] if indonesian else core[-n:]
    edge = part[-1] if indonesian else part[0]
    if edge.lower() in _GLUE:
        return None
    words = [w.lower() for w in part]
    if pool and not indonesian:
        words[-1] = singular(words[-1])
    if merge and not indonesian and len(words) > 1:
        from .grouping import _norm_word
        # a quality word keeps its spelling, so that it is still known as one and never
        # lengthens the object ("high-quality software" stays "software": run v15 had made
        # "highquality" of it, which the quality check no longer recognised)
        words[:-1] = [w if is_quality_adjective(w) else (_norm_word(w) or w)
                      for w in words[:-1]]
    return tuple(words)


def _form(chunk: Sequence[str], n: int, indonesian: bool) -> str:
    core, _ = _core(chunk)
    return " ".join(core[:n] if indonesian else core[-n:])


def object_conjuncts(obj: str, indonesian: bool, cfg: StructureConfig | None = None,
                     trace: Counter | None = None) -> list[list[str]]:
    """The object's chunk, or one chunk per conjunct of a coordinated object (English):
    "REST endpoints and partner webhooks" -> [REST endpoints], [partner webhooks];
    "ledger logic and endpoints" -> [ledger logic], [endpoints]. A part before "and"
    that is a single word and not a plural is a modifier and shares the head after it:
    "web and mobile applications", "unit and integration tests" stay one chunk."""
    cfg = cfg or StructureConfig()
    chunk = object_chunk(obj, indonesian, cfg, trace)
    if indonesian or not cfg.split_coordinated_objects or not chunk:
        return [chunk] if chunk else []
    core, tail = _core(chunk)
    # where the commas were: read again from the raw text, up to the chunk's last word
    raw = [w for w in obj.split() if w.strip(" ,.;:()[]\"'")]
    comma_after = set()
    j = 0
    for w in raw:
        s = w.strip(" ,.;:()[]\"'")
        if j < len(core) and s == core[j]:
            if w.rstrip(")]\"'").endswith((",", ";")):
                comma_after.add(j)
            j += 1
    segments: list[list[str]] = [[]]
    for k, w in enumerate(core):
        if w.lower() in _GLUE or w.lower() == "and/or":
            if segments[-1]:
                segments.append([])
            continue
        segments[-1].append(w)
        if k in comma_after and k < len(core) - 1:
            segments.append([])
    segments = [s for s in segments if s]
    if len(segments) < 2:
        return [chunk]
    out: list[list[str]] = []
    pending: list[str] = []
    for s in segments[:-1]:
        if len(s) >= 2 or looks_plural_word(s[0]):
            out.append(pending + s if not pending else pending + ["and"] + s)
            pending = []
        else:
            pending = pending + (["and"] if pending else []) + s
    last = segments[-1]
    out.append((pending + ["and"] + last) if pending else last)
    if len(out) < 2:
        return [chunk]
    if trace is not None:
        trace["coordinated object credited to each conjunct"] += 1
    out[-1] = out[-1] + tail
    return out


def looks_plural_word(word: str) -> bool:
    return singular(word) != word.lower()


def shared_objects(rows: Sequence[tuple], n_group_postings: int,
                   cfg: StructureConfig, vocabulary: dict[str, dict] | None = None,
                   trace: Counter | None = None) -> list[dict]:
    """`rows` are (posting_id, verbs, chunk, indonesian[, posting_group]) of the
    verb-led phrases of one group; a phrase with a coordinated object gives one row
    per conjunct. Returns its knowledge objects, the most shared first.

    The head, its longer form and the order of its verbs are chosen by the number of
    POSTING GROUPS (employers or templates) that write them, then by postings
    (`count_posting_groups`; without a group a posting is its own). Each object also
    lists its `modifiers`: the words right before it (after it, in Indonesian), by
    posting groups, which tell kinds of the object apart ("web applications"). The
    object is not lengthened by a quality adjective (`no_quality_in_object`):
    "scalable applications" is "applications"; `trace["quality"]` counts those."""
    vocabulary = vocabulary or {}
    pool = cfg.pool_singular_and_plural
    remaining = []
    for r in rows:
        # a chunk that has no head word (it is only a joining word, or only a complement
        # such as "of issues") names no object; it gave a crash the first time such a
        # phrase stood in a family (EXP-075: the phrases attached by the work they name)
        if not r[2] or _gram(r[2], 1, r[3], pool) is None:
            continue
        group = r[4] if (len(r) > 4 and cfg.count_posting_groups) else r[0]
        remaining.append((r[0], r[1], r[2], r[3], group))

    def key(r):
        return (r[3],) + _gram(r[2], 1, r[3], pool)

    def rank(kv):                         # most groups, then most postings, then the text
        gs, ps = kv[1]
        return (-len(gs), -len(ps), kv[0])
    out: list[dict] = []
    while remaining and len(out) < cfg.max_items:
        heads: dict[tuple, tuple[set, set]] = defaultdict(lambda: (set(), set()))
        for r in remaining:
            k = key(r)
            heads[k][0].add(r[4])
            heads[k][1].add(r[0])
        head, (head_groups, head_postings) = min(heads.items(), key=rank)
        if len(head_postings) < cfg.min_item_postings:
            break
        current = [r for r in remaining if key(r) == head]
        n = 1
        while n < cfg.max_object_words:
            longer: dict[tuple, tuple[set, set]] = defaultdict(lambda: (set(), set()))
            for r in current:
                g = _gram(r[2], n + 1, r[3], pool, cfg.merge_modifier_variants)
                if g:
                    longer[g][0].add(r[4])
                    longer[g][1].add(r[0])
            if not longer:
                break
            best, (best_groups, best_postings) = min(longer.items(), key=rank)
            if (len(best_groups) <= cfg.keep_longer_form_at * len({r[4] for r in current})
                    or len(best_postings) < cfg.min_item_postings):
                break
            # the word the longer form adds: before the head in English, after it in Indonesian
            if cfg.no_quality_in_object and is_quality_adjective(
                    best[n] if head[0] else best[0]):
                if trace is not None:
                    trace["quality"] += 1           # "scalable applications" stays "applications"
                break
            current = [r for r in current
                       if _gram(r[2], n + 1, r[3], pool, cfg.merge_modifier_variants) == best]
            n += 1
        forms: dict[str, tuple[set, set]] = defaultdict(lambda: (set(), set()))
        form_units: Counter = Counter()
        tails: dict[str, set] = defaultdict(set)
        tail_form: dict[str, Counter] = defaultdict(Counter)
        mods: dict[str, tuple[set, set]] = defaultdict(lambda: (set(), set()))
        mod_forms: dict[str, Counter] = defaultdict(Counter)
        verb_groups: dict[str, tuple[set, set]] = defaultdict(lambda: (set(), set()))
        postings, groups = set(), set()
        for posting, verbs, chunk, idn, group in current:
            forms[_form(chunk, n, idn)][0].add(group)
            forms[_form(chunk, n, idn)][1].add(posting)
            form_units[_form(chunk, n, idn)] += 1
            postings.add(posting)
            groups.add(group)
            core, tail = _core(chunk)
            if tail:
                t = " ".join(w.lower() for w in tail)
                tails[t].add(group)
                tail_form[t][" ".join(tail)] += 1
            mod = (core[n] if idn and len(core) > n else
                   core[-n - 1] if not idn and len(core) > n else None)
            if mod and mod.lower() not in _GLUE:
                mods[mod.lower()][0].add(group)
                mods[mod.lower()][1].add(posting)
                mod_forms[mod.lower()][mod] += 1
            for v in verbs:
                verb_groups[v][0].add(group)
                verb_groups[v][1].add(posting)
        # the written form ("platforms" or "platform") most posting groups use, then most
        # postings (v1: most units)
        text = (min(forms.items(), key=rank)[0] if cfg.count_posting_groups
                else max(sorted(form_units), key=lambda s: form_units[s]))
        if cfg.keep_of_complement and tails:
            # "sources" + "of issues": the complement most of the object's groups write
            t, gs = max(sorted(tails.items()), key=lambda kv: len(kv[1]))
            if len(gs) > cfg.keep_longer_form_at * len(groups):
                text += " " + max(sorted(tail_form[t]), key=lambda s: tail_form[t][s])
        out.append({
            "text": text, "n_postings": len(postings), "n_posting_groups": len(groups),
            "share": round(len(postings) / max(1, n_group_postings), 4),
            "verbs": [v for v, _ in sorted(verb_groups.items(), key=rank)[:3]],
            "tagged_knowledge": canonical_key(text, "KN") in vocabulary,
            # `text` lower-cased (it is compared across competencies), `form` as most written
            "modifiers": [{"text": m, "n_posting_groups": len(gs), "n_postings": len(ps),
                           "form": max(sorted(mod_forms[m]), key=lambda f: mod_forms[m][f])}
                          for m, (gs, ps) in sorted(mods.items(), key=rank)[:cfg.max_modifiers]]})
        remaining = [r for r in remaining if key(r) != head]
    if out and not object_names_work(out[0]["text"]):
        if trace is not None:
            trace["first object names no work"] += 1
        if cfg.prefer_object_that_names_work:
            top = out[0].get("n_posting_groups", out[0]["n_postings"])
            better = next((o for o in out[1:] if object_names_work(o["text"])
                           and o.get("n_posting_groups", o["n_postings"])
                           >= cfg.prefer_work_min_ratio * top), None)
            if better is not None:
                out.remove(better)
                better["preferred_over"] = out[0]["text"]
                out.insert(0, better)
                if trace is not None:
                    trace["an object that names work preferred"] += 1
    return out


def object_names_work(text: str) -> bool:
    """Does an object say what work? Not when every word of it is an empty, goal, people,
    quality, manner or ability word or a general modifier ("needs", "expertise", "strong
    relationships"). Kind nouns ("applications", "systems") do name work here."""
    words = [w.strip(",.;:()").lower() for w in text.split()]
    content = [w for w in words if w and w not in {"the", "a", "an", "and", "or", "of", "dan",
                                                   "atau", "for", "to"}]
    return any(w not in _no_work_words() for w in content)


@lru_cache(maxsize=1)
def _no_work_words() -> frozenset[str]:
    from .qualifiers import QUALITY_TERMS
    return frozenset(_NOT_WORK_OBJECTS | _EMPTY_NOUNS | _QUALITY_NOUNS_EN_ID
                     | _GOAL_AND_PEOPLE_NOUNS | _GENERAL_MODIFIERS | _PLAIN_ADJECTIVES
                     | _MANNER_AND_ABILITY_NOUNS | {t for t in QUALITY_TERMS if " " not in t})


class Reader:
    """Reads every hard-skill phrase of a corpus once: its verbs and its object.

    A phrase that opens with a verb states its object. A phrase that names its
    work with a noun made from a verb ("web application development", "unit
    testing") gives the verb, but in English not always the object: the words
    before the noun are its object in "web application development" and only
    describe it in "automated testing". The phrase alone cannot tell, so the
    corpus is asked:

      confirmed   some posting writes the verb with those very words as its
                  object ("develop web applications"): they are the object;
      completed   the words open an object that postings do write with that
                  verb, in at least `min_completion_postings` postings ("mobile"
                  -> "develop mobile applications"): the most frequent such
                  object is taken, and marked as completed;
      unconfirmed neither: the phrase counts for the level of its verb and
                  gives no object. Its statement keeps the noun phrase.

    Indonesian nouns ("pengembangan aplikasi web") and "development of X" give
    their object in place and need no such check.

    Version 2 (`confirm_by_share`): the verb with those words as its object must be
    written in at least `confirm_min_share` as many postings as the noun phrase itself,
    so two cut spans "develop professional" do not make 222 postings of "professional
    development" an object "professional" (EXP-038, case 17). The same share holds for
    a completion.

    Version 2: the corpus is also asked which phrases open with a COMPOUND NOUN. A
    verb form followed by a noun that postings write as the object of another verb
    ("execute test cases", "maintain test automation") in at least
    `min_compound_groups` posting groups can be one. A phrase that opens with such a
    pair ("test cases", "Design System Management") is a noun phrase, and "test" is
    not its verb, where it stands in a noun's place (`phrase_position`: a heading or
    a label, after a determiner or a preposition); where a verb is expected (at the
    start of a sentence or a bullet, after a subject or a modal) it keeps its verb:
    "You'll design systems that ...". Where the sentence does not say (after "to",
    "and", "or", a comma) the phrase's other units decide: the posting groups that
    write it where a noun is expected against those that write it where a verb is; a
    tie goes to the pair (`compound_share`). The reading is therefore made per UNIT:
    `noun_reading(e)` says which, and `row`, `parts`, `how` take it. `hits` keeps,
    per reading, the rules that acted on it, for the report."""

    def __init__(self, evidence: Sequence[Evidence], cfg: StructureConfig,
                 posting_group: dict[str, str] | None = None,
                 reading: ReadingConfig | None = None):
        self.cfg = cfg
        self.rules = reading or READING
        self.posting_group = posting_group or {}
        self.reading: dict[tuple[str, bool], object] = {}     # (text, noun?) -> Reading
        self.hits: dict[tuple[str, bool], tuple[str, ...]] = {}
        self.compounds: frozenset = frozenset()        # pairs that can open a noun phrase
        # (-ing form, singular noun) pairs written as an object ("use logging tools"): after
        # a joiner they open the object (ReadingConfig.gerund_before_an_object_noun_is_a_modifier)
        self.gerund_pairs: frozenset = frozenset()
        self._candidate_keys: frozenset = frozenset()  # phrases (keys) opening with one
        self.noun_keys: frozenset = frozenset()        # ... read as noun phrases after "to"
        # pair -> (posting groups writing it as an object, groups opening a phrase with it
        # where a verb is expected, ... where a noun is expected)
        self.compound_support: dict[tuple, tuple[int, int, int]] = {}
        self.noun_key_votes: dict[str, tuple[int, int]] = {}
        if cfg.compound_nouns:
            self.compounds, self.noun_keys = self._find_compounds(evidence)
        seen: dict[tuple, set] = defaultdict(set)
        forms: dict[tuple, Counter] = defaultdict(Counter)
        # (verb, modifier) -> postings of the noun phrase ("professional development")
        self._as_noun: dict[tuple, set] = defaultdict(set)
        self.too_rare_to_confirm = 0      # distinct phrases the share held back (report)
        self._parts: dict[tuple[str, bool], list[list[str]]] = {}
        for e in evidence:
            if e.tag != "SH":
                continue
            noun = self.noun_reading(e)
            r = self._read(e.text, noun)
            if r.obj:                                   # the object is stated in the phrase
                for chunk in self.parts(e.text, noun):
                    for v in r.verbs:
                        key = (v, self._norm(chunk))
                        seen[key].add(e.posting_id)
                        forms[key][tuple(chunk)] += 1
            elif cfg.confirm_by_share and r.how != "verb" and r.modifier and r.verbs:
                words = object_chunk(r.modifier, False, cfg)
                if words:
                    self._as_noun[(r.verbs[0], self._norm(words))].add(e.posting_id)
        self._seen, self._forms = seen, forms
        self._by_start: dict[tuple, list[tuple]] = defaultdict(list)
        for key in seen:
            self._by_start[(key[0], key[1][:1])].append(key)
        self._rows: dict[tuple[str, bool], tuple[tuple[str, ...], list[str], bool, str]] = {}

    def noun_reading(self, e: Evidence) -> bool:
        """Is this unit a noun phrase that opens with a compound noun ("test cases")?
        Only a phrase opening with a pair the corpus writes as an object can be. Where
        its sentence says (`phrase_position`) the sentence decides; where it does not
        (after "to", "and", a comma) the phrase's units that stand where the sentence
        does say decide, by posting groups; a tie goes to the pair (`compound_share`)."""
        if e.key not in self._candidate_keys:
            return False
        pos = phrase_position(e)
        if pos == "verb":
            return False
        return True if pos == "noun" else e.key in self.noun_keys

    def _group(self, posting: str) -> str:
        return self.posting_group.get(posting, posting) if self.cfg.count_posting_groups \
            else posting

    def _find_compounds(self, evidence: Sequence[Evidence]) -> tuple[frozenset, frozenset]:
        """(the (verb form, singular noun) pairs the corpus writes as the object of other
        verbs in at least `min_compound_groups` posting groups, the keys of the phrases
        opening with one that are read as noun phrases); see the class notes. The
        compound is an English construction: a pair is counted as an object only after
        an English verb (after "melakukan" the Indonesian noun phrase "review kode" is
        head-first), and its second word is a content word, never a preposition or a
        joiner ("troubleshooting terhadap", "designs based on")."""
        from .statement import _NOT_A_VERB, _NP_END, _NP_END_ID, _RUN_JOINERS
        no_pair = _NOT_A_VERB | _RUN_JOINERS | _NP_END | _NP_END_ID | _BREAK_EN | _BREAK_ID
        per_text: dict[str, tuple] = {}
        as_object: dict[tuple, set] = defaultdict(set)
        ing_as_object: dict[tuple, set] = defaultdict(set)
        key_pair: dict[str, tuple] = {}
        votes: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
        for e in evidence:
            if e.tag != "SH":
                continue
            pairs = per_text.get(e.text)
            if pairs is None:
                words = e.text.split()
                first = second = None
                if len(words) >= 2 and not words[0].endswith(","):
                    w0, w1 = words[0].strip(",.;:()\"'"), words[1].strip(",.;:()\"'")
                    b0 = base_verb(w0)
                    if b0 and w1 and w1.lower() not in no_pair and not w1[0].isdigit():
                        first = (w0.lower(), singular(w1))
                verbs, obj = split_verb_object(e.text, None, self.rules)
                ow = obj.split() if verbs and verbs[0] not in INDONESIAN_VERBS else []
                third = None
                if len(ow) >= 2 and not ow[0].endswith(","):
                    a, b = ow[0].strip(",.;:()\"'"), ow[1].strip(",.;:()\"'")
                    if base_verb(a) and b and b.lower() not in no_pair and not b[0].isdigit():
                        second = (a.lower(), singular(b))
                    if (len(a) > 4 and a.isalpha() and a.lower().endswith("ing") and b
                            and b.lower() not in no_pair and b[0].isalpha()):
                        third = (a.lower(), singular(b))     # "use logging tools"
                pairs = per_text[e.text] = (first, second, third)
            g = self._group(e.posting_id)
            if pairs[0]:
                key_pair[e.key] = pairs[0]
                votes[e.key][phrase_position(e)].add(g)
            if pairs[1]:
                as_object[pairs[1]].add(g)
            if pairs[2]:
                ing_as_object[pairs[2]].add(g)
        cfg = self.cfg
        pairs_out = {p for p, gs in as_object.items() if len(gs) >= cfg.min_compound_groups}
        self.gerund_pairs = frozenset(p for p, gs in ing_as_object.items()
                                      if len(gs) >= cfg.min_compound_groups)
        self._candidate_keys = frozenset(k for k, p in key_pair.items() if p in pairs_out)
        pair_votes: dict[tuple, tuple[set, set]] = defaultdict(lambda: (set(), set()))
        for key, pair in key_pair.items():
            if pair in pairs_out:
                pair_votes[pair][0].update(votes[key]["verb"])
                pair_votes[pair][1].update(votes[key]["noun"])
        noun_keys = set()
        for key, pair in key_pair.items():
            if pair not in pairs_out:
                continue
            v, n = len(votes[key]["verb"]), len(votes[key]["noun"])
            if n > v or (n == v and len(as_object[pair])
                         >= cfg.compound_share * len(pair_votes[pair][0])):
                noun_keys.add(key)
                self.noun_key_votes[key] = (v, n)
        for p in pairs_out:
            self.compound_support[p] = (len(as_object[p]), len(pair_votes[p][0]),
                                        len(pair_votes[p][1]))
        return frozenset(pairs_out), frozenset(noun_keys)

    def _noun(self, text: str, noun: bool | None) -> bool:
        """`noun` as given for a unit; None (a phrase without its sentence): its key's vote."""
        if noun is None:
            return bool(self.noun_keys) and canonical_key(text, "SH") in self.noun_keys
        return bool(noun) and bool(self.compounds)

    def _read(self, text: str, noun: bool | None = None):
        noun = self._noun(text, noun)
        r = self.reading.get((text, noun))
        if r is None:
            trace: dict = {}
            r = self.reading[(text, noun)] = read_phrase(
                text, self.compounds if noun else None, self.rules, trace,
                self.gerund_pairs or None)
            self.hits[(text, noun)] = tuple(trace)
        return r

    def rules_that_acted(self, e: Evidence) -> tuple[str, ...]:
        """The reading rules that acted on this unit (for the run report)."""
        noun = self.noun_reading(e)
        self.parts(e.text, noun)
        return self.hits.get((e.text, self._noun(e.text, noun)), ())

    def parts(self, text: str, noun: bool | None = None) -> list[list[str]]:
        """The object's chunks: one per conjunct of a coordinated object (version 2),
        else the one chunk of `row`."""
        noun = self._noun(text, noun)
        if (text, noun) in self._parts:
            return self._parts[(text, noun)]
        r = self._read(text, noun)
        if r.verbs and r.obj:
            trace: Counter = Counter()
            parts = object_conjuncts(r.obj, r.indonesian, self.cfg, trace)
            if trace:
                self.hits[(text, noun)] = self.hits.get((text, noun), ()) + tuple(trace)
        else:
            chunk = self.row(text, noun)[1]
            parts = [chunk] if chunk else []
        self._parts[(text, noun)] = parts
        return parts

    def _norm(self, chunk: Sequence[str]) -> tuple[str, ...]:
        core, _ = _core(chunk)
        words = [w.lower() for w in core]
        if words and self.cfg.pool_singular_and_plural:
            words[-1] = singular(words[-1])
        elif words and len(words[-1]) > 3 and words[-1].endswith("s") \
                and not words[-1].endswith("ss"):
            words[-1] = words[-1][:-1]                  # "applications" and "application" agree
        return tuple(words)

    def row(self, text: str, noun: bool | None = None
            ) -> tuple[tuple[str, ...], list[str], bool, str]:
        """(verbs, object words, Indonesian?, how the object was read). `noun`: the
        unit's `noun_reading`; None reads the phrase by its key's vote."""
        noun = self._noun(text, noun)
        if (text, noun) in self._rows:
            return self._rows[(text, noun)]
        r = self._read(text, noun)
        cfg = self.cfg
        if not r.verbs:
            out = ((), [], False, "none")
        elif r.obj:
            out = (r.verbs, object_chunk(r.obj, r.indonesian, cfg), r.indonesian, "stated")
        elif r.how == "verb" or not r.modifier:
            out = (r.verbs, [], r.indonesian, "no object")
        else:
            words = object_chunk(r.modifier, False, cfg)
            norm = self._norm(words)
            verb = r.verbs[0]
            exact = (verb, norm)
            out = (r.verbs, [], False, "unconfirmed")
            # (v2) the verb + object form must be written often enough beside the noun phrase
            floor = (cfg.confirm_min_share * len(self._as_noun.get(exact, ()))
                     if cfg.confirm_by_share else 0)
            if words and len(self._seen.get(exact, ())) >= max(cfg.min_item_postings, floor):
                out = (r.verbs, list(max(sorted(self._forms[exact]),
                                         key=lambda f: self._forms[exact][f])), False, "confirmed")
            elif words:
                longer = [k for k in self._by_start.get((verb, norm[:1]), ())
                          if len(k[1]) == len(norm) + 1
                          and tuple(w.lower() for w in k[1][:len(norm)]) == tuple(
                              w.lower() for w in words)]
                if longer:
                    best = max(longer, key=lambda k: (len(self._seen[k]), k))
                    if len(self._seen[best]) >= max(cfg.min_completion_postings, floor):
                        out = (r.verbs, list(max(sorted(self._forms[best]),
                                                 key=lambda f: self._forms[best][f])),
                               False, "completed")
                if out[3] == "unconfirmed" and len(self._seen.get(exact, ())) >= \
                        cfg.min_item_postings:
                    self.too_rare_to_confirm += 1
        self._rows[(text, noun)] = out
        return out

    def how(self, text: str, noun: bool | None = None) -> str:
        return self._read(text, noun).how


def cognitive_profile(verb_postings: dict[str, set], n_group_postings: int,
                      cfg: StructureConfig) -> dict:
    """The cognitive level the POSTINGS ask for, read from their own verbs.

    The researcher's correction (2026-11-20): a level must not come from a verb
    the method supplied. A group of the noun "pemrograman" was shown as "apply"
    because the statement was given the default verb "perform", while its
    postings wrote "membangun" and "menulis" (create).

    Each verb is placed on the taxonomy by the verb table. A posting counts once
    for a level however many verbs of that level it uses, and for every level
    it uses. `level` is the level most postings ask for (a tie goes to the
    higher one). `highest` is the highest level asked for by at least
    `highest_level_floor` of the postings that use a verb. When fewer than
    `min_item_postings` postings use a verb, no level is given."""
    by_level: dict[str, set] = defaultdict(set)
    for verb, ps in verb_postings.items():
        if verb in VERBS:
            by_level[VERBS[verb]] |= ps
    with_verb = set().union(*by_level.values()) if by_level else set()
    n = len(with_verb)
    out = {"level": None, "code": None, "share": None, "highest": None,
           "n_postings_with_a_verb": n,
           "share_of_group_postings": round(n / max(1, n_group_postings), 4), "levels": []}
    if n < cfg.min_item_postings:
        out["basis"] = "too few of the group's postings use a verb: no level can be read"
        return out
    rows = [{"level": lv, "code": BLOOM_CODE[lv], "n_postings": len(by_level[lv]),
             "share": round(len(by_level[lv]) / n, 4)}
            for lv in reversed(LEVELS) if by_level.get(lv)]
    top = max(rows, key=lambda r: (r["n_postings"], LEVELS.index(r["level"])))
    high = next((r for r in rows if r["share"] >= cfg.highest_level_floor), top)
    out.update(level=top["level"], code=top["code"], share=top["share"],
               highest={"level": high["level"], "code": high["code"], "share": high["share"]},
               levels=rows, basis="verbs written in the postings")
    return out


def split_by_level(groups: Sequence[Group], evidence: Sequence[Evidence], n_postings: int,
                   grouping_cfg: GroupingConfig | None = None,
                   posting_group: dict[str, str] | None = None,
                   cfg: StructureConfig | None = None,
                   reading: ReadingConfig | None = None,
                   only_levels: dict | None = None) -> tuple[list[Group], dict]:
    """One competency per cognitive level of each group.

    The researcher (2026-11-20): "apply web programming" and "develop a website"
    are two different competencies on two different cognitive levels; where a
    group holds several verbs, make related competencies, one per level, and
    say how many postings ask for each. Nobody should be misled by one level
    standing for a whole group, and institutions of different levels use the
    result.

    A group of phrases that mean the same work (a FAMILY) is cut by the level
    of the verbs its phrases open with:

      * a phrase belongs to every level its verbs sit on ("design and maintain
        databases" is in the create part and in the apply part);
      * each part is described exactly like a group (its own phrases, postings,
        tools, soft skills, work behaviours) and gets its own verbs and its
        own shared knowledge object;
      * phrases that open with no verb ("programming", "unit testing") form a
        part without a level: the postings name the work and say nothing of
        the level;
      * a level that fewer than `min_variant_postings` postings ask for makes
        no competency; its units are counted in the report.

    The parts keep the family's validity status (it was judged on the meaning
    of the whole group). Because a phrase can be in two parts, the parts'
    postings add up to more than the family's.

    The report records what each reading rule of version 2 did (units and
    postings it acted on), the compound nouns found, and the noun labels that
    did not name a statement because the part's units are mostly verb-led.

    `only_levels` (evidence id -> levels): a unit named there is put on those levels
    only, not on every level its verbs sit on. It is how a rare phrase that joined a line
    by that line's verb and object stays out of the family's other lines
    (`join_rare_to_lines`, EXP-077); every other unit is placed as always."""
    cfg, gcfg = cfg or StructureConfig(), grouping_cfg or GroupingConfig()
    only_levels = only_levels or {}
    describer = Describer(evidence, n_postings, gcfg, posting_group)
    vocabulary = knowledge_vocabulary(evidence, cfg)
    reader = Reader(evidence, cfg, posting_group, reading)
    by_id = {e.evidence_id: e for e in evidence}
    pgroup = posting_group or {}
    out: list[Group] = []
    too_small = 0
    read_as: Counter = Counter()
    labels_refused: list[dict] = []
    labels_by_groups = 0
    lengthen: Counter = Counter()                 # objects not lengthened, and why
    rule_units: Counter = Counter()
    rule_postings: dict[str, set] = defaultdict(set)
    rule_examples: dict[str, Counter] = defaultdict(Counter)
    seen_units: set = set()
    noun_of: dict[str, bool] = {}                 # evidence id -> read as a compound noun phrase
    for g in groups:
        for eid in g.evidence_ids:
            e = by_id[eid]
            if e.tag == "SH" and eid not in seen_units:
                seen_units.add(eid)
                noun_of[eid] = reader.noun_reading(e)
                for rule in reader.rules_that_acted(e):
                    rule_units[rule] += 1
                    rule_postings[rule].add(e.posting_id)
                    rule_examples[rule][e.key] += 1
    for g in groups:
        by_level: dict[str | None, list[Evidence]] = defaultdict(list)
        for eid in g.evidence_ids:
            e = by_id[eid]
            verbs = reader.row(e.text, noun_of[eid])[0] if e.tag == "SH" else ()
            allowed = only_levels.get(eid)
            if not verbs and (allowed is None or None in allowed):
                by_level[None].append(e)
            for level in {VERBS[v] for v in verbs}:
                if allowed is None or level in allowed:
                    by_level[level].append(e)
        order = [lv for lv in reversed(LEVELS) if lv in by_level] + (
            [None] if None in by_level else [])
        family_postings = len({by_id[i].posting_id for i in g.evidence_ids})
        with_verb = len({e.posting_id for lv in order if lv for e in by_level[lv]})
        for level in order:
            part = by_level[level]
            postings = {e.posting_id for e in part}
            if level is not None and len(postings) < cfg.min_variant_postings:
                too_small += len(part)
                continue
            verb_postings: dict[str, set] = defaultdict(set)
            rows = []
            kinds: Counter = Counter()                  # how the units of this part were read
            nominal: dict[str, set] = defaultdict(set)  # noun phrases that gave no object
            nominal_form: dict[str, Counter] = defaultdict(Counter)
            nominal_idn: dict[str, bool] = {}
            compounds_here: set = set()
            compound_keys: set = set()
            gerunds_here: set = set()
            for e in part:
                noun = noun_of.get(e.evidence_id, False)
                if reader.gerund_pairs and e.tag == "SH":
                    ws = [w.strip(",.;:()\"'") for w in e.text.split()]
                    for a, b in zip(ws, ws[1:]):
                        if b and (a.lower(), singular(b)) in reader.gerund_pairs:
                            gerunds_here.add(f"{a.lower()} {singular(b)}")
                    # "monitoring and observability tools": the opening -ing word with the
                    # noun that closes the phrase (ReadingConfig.joined_gerunds_describe_their_noun)
                    if len(ws) >= 4 and ws[0].lower().endswith("ing"):
                        from .statement import closing_noun
                        last = closing_noun(e.text.split()[2:])
                        if last and (ws[0].lower(), singular(last)) in reader.gerund_pairs:
                            gerunds_here.add(f"{ws[0].lower()} {singular(last)}")
                if noun:
                    w = e.text.split()
                    compound_keys.add(e.key)
                    compounds_here.add(" ".join((w[0].strip(",.").lower(),
                                                 singular(w[1].strip(",.;:()\"'")))))
                if level is None:
                    kinds["no verb"] += 1
                    continue
                verbs, chunk, idn, obj_how = reader.row(e.text, noun)
                on_level = [v for v in verbs if VERBS[v] == level]
                how = reader.how(e.text, noun)
                kinds["verb" if how == "verb" else "noun made from a verb"] += 1
                read_as[(how, obj_how)] += 1
                for v in on_level:
                    verb_postings[v].add(e.posting_id)
                if on_level and chunk:
                    group = pgroup.get(e.posting_id, e.posting_id)
                    for piece in reader.parts(e.text, noun):
                        rows.append((e.posting_id, on_level, piece, idn, group))
                elif on_level and how != "verb":
                    r = reader._read(e.text, noun)
                    nominal[e.key].add(e.posting_id)
                    nominal_form[e.key][r.nominal or e.text] += 1
                    # "melakukan review": the statement stays in the light verb's language
                    nominal_idn[e.key] = r.indonesian or (
                        reader.rules.light_verb_keeps_its_language
                        and r.light in INDONESIAN_VERBS)
            n = len(postings)
            code = BLOOM_CODE.get(level)
            v = dataclasses.replace(
                g, group_id=f"{g.group_id}@{code or 'none'}", family_id=g.group_id, level=level,
                **describer.describe(part))
            v.verbs = sorted(
                ({"verb": w, "krathwohl": level, "n_postings": len(ps), "share": round(len(ps) / n, 4)}
                 for w, ps in verb_postings.items()),
                key=lambda r: (-r["n_postings"], r["verb"]))[:cfg.max_items]
            v.knowledge_objects = shared_objects(rows, n, cfg, vocabulary, lengthen)
            v.cognitive = {
                "level": level, "code": code, "n_postings": n,
                "share_of_family_postings": round(n / max(1, family_postings), 4),
                "n_family_postings": family_postings,
                "n_family_postings_with_a_verb": with_verb,
                "read_from": dict(kinds),
                "basis": ("the verbs of the postings, and nouns made from a verb" if level else
                          "the postings name this work with a noun that carries no verb: "
                          "no level can be read")}
            if compounds_here:
                # the pairs, and the phrases (keys) read as noun phrases through them: the
                # statement reads these phrases the same way (statement.deterministic_statement)
                v.cognitive["compound_nouns"] = sorted(compounds_here)
                v.cognitive["compound_noun_phrases"] = sorted(compound_keys)
            if gerunds_here:
                # (-ing form, noun) pairs written as an object, in this part's phrases: the
                # statement reads "monitoring and logging tools" the same way
                v.cognitive["gerund_modifiers"] = sorted(gerunds_here)
            if nominal:
                top = max(nominal, key=lambda k: (len(nominal[k]), k))
                forms = nominal_form[top]
                n_noun, n_verb = kinds["noun made from a verb"], kinds["verb"]
                share_noun = n_noun / max(1, n_noun + n_verb)
                names = (not cfg.noun_label_needs_majority
                         or share_noun > cfg.noun_label_min_share)
                label_groups = len({pgroup.get(p, p) for p in nominal[top]})
                first = v.knowledge_objects[0] if v.knowledge_objects else None
                first_groups = first.get("n_posting_groups", first["n_postings"])                     if first is not None else 0
                # by groups: twice the first object's; or, when the first object names no
                # work ("expertise"), as the preferred object would be (the label names work)
                wins = bool(not names and cfg.noun_label_needs_majority
                            and cfg.noun_label_wins_by_groups and first is not None
                            and (label_groups >= cfg.noun_label_win_ratio * first_groups
                                 or (cfg.prefer_object_that_names_work
                                     and not object_names_work(first["text"])
                                     and label_groups >= cfg.prefer_work_min_ratio
                                     * first_groups)))
                names = names or wins
                v.cognitive["nominal_label"] = {
                    "text": max(sorted(forms), key=lambda f: forms[f]),
                    "n_postings": len(nominal[top]),
                    "n_posting_groups": len({pgroup.get(p, p) for p in nominal[top]}),
                    "indonesian": nominal_idn[top],
                    "compare_by": "posting groups" if cfg.count_posting_groups else "postings",
                    "share_of_units_named_by_a_noun": round(share_noun, 4),
                    "names_the_statement": names,
                    "names_it_by_its_posting_groups": wins}
                if wins:
                    labels_by_groups += 1
                if not names:
                    labels_refused.append({"competency_id": "comp-" + v.group_id,
                                           "label": v.cognitive["nominal_label"]["text"],
                                           "share_of_units_named_by_a_noun": round(share_noun, 4)})
            out.append(v)
    out.sort(key=lambda v: (-v.n_postings, v.group_id))
    report = {"structure_version": cfg.version,
              "reading_version": (reading or READING).version,
              "n_families": len(groups), "n_competencies_by_level": len(out),
              "by_level": dict(Counter(v.cognitive["code"] or "none" for v in out)),
              "n_families_with_more_than_one_level": sum(
                  1 for n in Counter(v.family_id for v in out if v.level).values() if n > 1),
              "n_units_on_a_level_too_small_to_stand": too_small,
              "min_variant_postings": cfg.min_variant_postings,
              "units_with_a_level_by_how_they_were_read": {
                  f"{how}, object {obj}": n for (how, obj), n in sorted(read_as.items())},
              "min_completion_postings": cfg.min_completion_postings,
              # what each rule of the v2 reading did (EXP-038), on the families' units
              "reading_rules_that_acted": {
                  rule: {"n_units": rule_units[rule], "n_postings": len(rule_postings[rule]),
                         "n_distinct_phrases": len(rule_examples[rule])}
                  for rule in sorted(rule_units)},
              "compound_nouns": {
                  "n_pairs_written_as_an_object": len(reader.compounds),
                  "n_units_read_as_noun_phrases": sum(noun_of.values()),
                  "n_phrases_read_as_noun_phrases": len(
                      {by_id[i].key for i, noun in noun_of.items() if noun}),
                  "n_phrases_whose_units_after_to_are_read_as_nouns": len(reader.noun_keys),
                  "n_ing_noun_pairs_written_as_an_object": len(reader.gerund_pairs),
                  "min_compound_groups": cfg.min_compound_groups,
                  "compound_share": cfg.compound_share,
                  "most_supported": [
                      {"pair": " ".join(p), "posting_groups_as_object": s[0],
                       "posting_groups_opening_a_phrase_where_a_verb_is_expected": s[1],
                       "posting_groups_opening_a_phrase_where_a_noun_is_expected": s[2]}
                      for p, s in sorted(reader.compound_support.items(),
                                         key=lambda kv: (-kv[1][0], kv[0]))[:25]]},
              "n_objects_not_lengthened_by_a_quality_word": lengthen["quality"],
              "n_noun_labels_naming_the_statement_by_posting_groups": labels_by_groups,
              "noun_label_win_ratio": (cfg.noun_label_win_ratio
                                       if cfg.noun_label_wins_by_groups else None),
              "objects_naming_no_work": {
                  "n_parts_whose_most_shared_object_names_no_work":
                      lengthen["first object names no work"],
                  "n_parts_given_an_object_that_names_work_instead":
                      lengthen["an object that names work preferred"],
                  "min_ratio_of_posting_groups": (cfg.prefer_work_min_ratio
                                                  if cfg.prefer_object_that_names_work
                                                  else None)},
              "noun_labels_not_naming_the_statement": {
                  "n": len(labels_refused), "min_share_of_units_named_by_a_noun":
                      cfg.noun_label_min_share, "examples": labels_refused[:30]},
              # (v2) noun phrases whose modifier a few verb + object spans would have confirmed
              "n_noun_phrases_not_confirmed_by_too_few_verb_object_spans":
                  reader.too_rare_to_confirm,
              "confirm_min_share": cfg.confirm_min_share if cfg.confirm_by_share else None,
              "counted_by": "posting groups" if cfg.count_posting_groups else "postings"}
    return out, report


def knowledge_vocabulary(evidence: Sequence[Evidence], cfg: StructureConfig) -> dict[str, dict]:
    """KNOWLEDGE key -> {"text": most frequent form, "n_postings": corpus-wide}."""
    postings: dict[str, set] = defaultdict(set)
    forms: dict[str, Counter] = defaultdict(Counter)
    for e in evidence:
        if e.tag == "KN":
            postings[e.key].add(e.posting_id)
            forms[e.key][e.text] += 1
    return {k: {"text": max(sorted(forms[k]), key=lambda s: forms[k][s]), "n_postings": len(p)}
            for k, p in postings.items() if len(p) >= cfg.min_vocabulary_postings}


def knowledge_in(obj: str, vocabulary: dict[str, dict], max_words: int = 6) -> str | None:
    """The key of the longest KNOWLEDGE-tagged term that is the object or sits
    inside it as whole words. Used only to measure how often that happens."""
    words = [w.strip(" ,.;:()") for w in obj.split()]
    words = [w for w in words if w]
    for n in range(min(max_words, len(words)), 0, -1):
        best, best_n = None, 0
        for i in range(len(words) - n + 1):
            key = canonical_key(" ".join(words[i:i + n]), "KN")
            row = vocabulary.get(key)
            if row and row["n_postings"] > best_n:
                best, best_n = key, row["n_postings"]
        if best:
            return best
    return None


# Nouns too general to show that two families are the same work: "Develop
# solutions" or "Troubleshoot issues" is said of very different work. The first
# run of the merge linked unrelated families through such statements into
# catch-all families of thousands of postings (EXP-033).
GENERIC_NOUNS = {
    "application", "applications", "solution", "solutions", "system", "systems", "software",
    "feature", "features", "product", "products", "service", "services", "project", "projects",
    "process", "processes", "tool", "tools", "platform", "platforms", "issue", "issues",
    "problem", "problems", "task", "tasks", "work", "development", "operations", "operation",
    "initiatives", "results", "value", "things", "impact", "quality", "experience", "experiences",
    "support", "environment", "environments", "technology", "technologies", "functionality",
    "aplikasi", "solusi", "sistem", "fitur", "produk", "layanan", "proyek", "proses", "masalah",
    "pekerjaan", "pengembangan", "teknologi"}

# (f, EXP-038) The second v9 merge linked families through "Maintain standards", "Build
# relationships", "Develop skills", "Create culture", "Perform duties", "Support team",
# "Optimize performance"... A statement links families only when its object names WHAT
# work; these words do not, alone or together:
#   - the empty nouns the formulation marks too general (copied from
#     competency.formulate.EMPTY_OBJECTS, 2026-11-21: formulate imports this module);
#   - quality nouns ("performance", "reliability": of what?);
#   - goals, people and the employer's own words (skills, culture, team, duties, users);
#   - general modifiers, plain adjectives and the quality adjectives of
#     competency.qualifiers ("essential functions", "digital solutions", "scalable systems");
#   - manners, abilities and ideas ("way", "expertise", "capabilities", "insights") and the
#     category nouns the formulation adds ("components").
# "web", "website", "app" are NOT here: "Develop web applications" names work (EXP-030).
_EMPTY_NOUNS = {
    "solution", "solutions", "solusi", "work", "pekerjaan", "task", "tasks", "tugas", "things",
    "value", "impact", "results", "initiatives", "change", "changes", "perubahan", "standard",
    "standards", "standar", "relationship", "relationships", "hubungan", "technology",
    "technologies", "teknologi", "operation", "operations", "experience", "experiences",
    "environment", "environments", "support", "functionality", "development", "pengembangan",
    "hal", "nilai", "dampak", "hasil", "inisiatif", "operasi", "pengalaman", "lingkungan",
    "dukungan", "fungsionalitas"}
_QUALITY_NOUNS_EN_ID = {
    "quality", "reliability", "scalability", "maintainability", "security", "performance",
    "availability", "usability", "accessibility", "efficiency", "stability", "productivity",
    "effectiveness", "excellence", "health", "integrity", "consistency", "accuracy", "speed",
    "kualitas", "keamanan", "kinerja", "keandalan", "efisiensi", "produktivitas", "stabilitas"}
_GOAL_AND_PEOPLE_NOUNS = {
    "skill", "skills", "culture", "cultures", "team", "teams", "duty", "duties", "function",
    "functions", "decision-making", "decisions", "strategy", "strategies", "plan", "plans",
    "success", "growth", "goal", "goals", "objective", "objectives", "need", "needs",
    "expectation", "expectations", "outcome", "outcomes", "opportunity", "opportunities",
    "improvement", "improvements", "user", "users", "customer", "customers", "client",
    "clients", "business", "businesses", "stakeholder", "stakeholders", "people", "partner",
    "partners", "partnership", "partnerships", "community", "communities", "organization",
    "connection", "connections",
    "organisation", "company", "member", "members", "colleague", "colleagues", "career",
    "keterampilan", "budaya", "tim", "fungsi", "strategi", "rencana", "kebutuhan", "pelanggan",
    "pengguna", "bisnis", "mitra", "perusahaan", "karier"}
_GENERAL_MODIFIERS = {
    "essential", "key", "core", "other", "related", "various", "multiple", "different", "new",
    "existing", "overall", "high", "higher", "best", "good", "great", "strong", "effective",
    "technical", "strategic", "relevant", "important", "appropriate", "necessary", "additional",
    "general", "daily", "day-to-day", "assigned", "all", "any", "such", "own", "complex",
    "critical", "successful", "innovative", "end-to-end", "overall", "long-term", "meaningful",
    "lasting", "positive", "strong", "close", "collaborative", "personal", "professional",
    "current", "internal", "external", "future", "upcoming", "ongoing", "large", "small",
    "major", "minor", "simple", "basic", "modern", "custom", "cutting-edge", "next-generation",
    "cross-functional", "real", "real-world", "full", "entire", "whole", "specific", "certain",
    "teknis", "baru", "berbagai", "utama", "penting", "internal", "eksternal"}
# the category nouns the formulation adds to these (competency.formulate.CATEGORY_OBJECTS,
# copied 2026-11-22): a bare component or tool is as general as a bare application
_MORE_CATEGORY_NOUNS = {"component", "components", "komponen", "perangkat", "alat", "situs"}
# a manner, an ability or an idea is not a work either: "Improve way", "Apply expertise"
# and "Develop capabilities" linked unrelated families in the measurement on v9 (EXP-038)
_MANNER_AND_ABILITY_NOUNS = {
    "way", "ways", "manner", "approach", "approaches", "practice", "practices", "expertise",
    "knowledge", "ability", "abilities", "capability", "capabilities", "competence",
    "competency", "competencies", "talent", "talents", "potential", "mindset", "passion",
    "insight", "insights", "idea", "ideas", "thing", "cara", "keahlian", "pengetahuan",
    "kemampuan", "kompetensi", "ide", "wawasan"}
# nouns that name a KIND of artefact ("software", "platform", "service"): too general to
# link two families, but as the modifier of an object they say which kind it is ("software
# issues", "platform services") and so can tell two competencies apart (h)
CATEGORY_NOUNS: frozenset = frozenset(
    (GENERIC_NOUNS - _EMPTY_NOUNS - _QUALITY_NOUNS_EN_ID - _GOAL_AND_PEOPLE_NOUNS)
    | _MORE_CATEGORY_NOUNS)


def _wide_general() -> set[str]:
    from .qualifiers import QUALITY_TERMS
    return (GENERIC_NOUNS | _EMPTY_NOUNS | _QUALITY_NOUNS_EN_ID | _GOAL_AND_PEOPLE_NOUNS
            | _GENERAL_MODIFIERS | _PLAIN_ADJECTIVES | _MORE_CATEGORY_NOUNS
            | _MANNER_AND_ABILITY_NOUNS | {t for t in QUALITY_TERMS if " " not in t})


WIDE_GENERAL_NOUNS: frozenset = frozenset(_wide_general())


def names_specific_work(statement: str, wide: bool = True) -> bool:
    """True when the statement's object says WHAT work: not empty, and not only
    general nouns ("Develop web applications" yes; "Develop solutions" no). With
    `wide` (version 2) the general words are `WIDE_GENERAL_NOUNS`: "Maintain
    standards", "Build relationships", "Optimize performance" name no work."""
    from .statement import LIGHT_VERBS, base_verb
    general = WIDE_GENERAL_NOUNS if wide else GENERIC_NOUNS
    words = [w.strip(",.;:()").lower() for w in statement.split()]
    words = [w for w in words if w]
    if not words:
        return False
    rest = words[1:]
    while rest and (rest[0] in LIGHT_VERBS or (words[0] in LIGHT_VERBS and base_verb(rest[0]))):
        rest = rest[1:]
    content = [w for w in rest if w not in {"the", "a", "an", "and", "or", "dan", "atau", "of", "for"}]
    return bool(content) and not all(w in general for w in content)


def merge_same_statement(families: Sequence[Group], parts: Sequence[Group],
                         evidence: Sequence[Evidence], n_postings: int,
                         grouping_cfg: GroupingConfig | None = None,
                         posting_group: dict[str, str] | None = None,
                         cfg: StructureConfig | None = None,
                         reading: ReadingConfig | None = None) -> tuple[list[Group], dict]:
    """Families whose parts get the SAME statement on the SAME level are one family.

    The clusterer separates one piece of work by its wording: "develop web
    applications" (verb) and "web application development" (noun) fell into two
    families whose centres were too far apart to merge, and both gave "Develop
    web applications" on C6 (EXP-030). Here the parts' rule statements are
    compared: two families that share one (level, statement) are merged, and so
    on transitively. A part without a level, or whose statement is a fragment
    or names no specific work ("Develop solutions"), does not link families.

    The merged family keeps the id, label, validity status and cohesion of its
    largest member; its evidence is the union; `merged_from` names the others.

    Version 2 (`wide_general_nouns`): "Maintain standards", "Build relationships",
    "Optimize performance" name no specific work and link nothing; the report
    counts the parts whose statement the wider list held back."""
    from .statement import deterministic_statement, is_fragment
    cfg = cfg or StructureConfig()
    parent = {g.group_id: g.group_id for g in families}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    first: dict[tuple[str, str], str] = {}
    links = []
    held_back: Counter = Counter()          # statements the wider list held back
    for p in parts:
        if not p.level or p.family_id not in parent:
            continue
        text = deterministic_statement(p, rules=reading).text
        if is_fragment(text) or not names_specific_work(text, wide=False):
            continue
        if cfg.wide_general_nouns and not names_specific_work(text, wide=True):
            held_back[(p.level, text)] += 1
            continue
        key = (p.level, text.lower())
        other = first.setdefault(key, p.family_id)
        if other != p.family_id and find(other) != find(p.family_id):
            parent[find(p.family_id)] = find(other)
            links.append({"statement": text, "level": p.level, "families": [other, p.family_id]})
    held = {"n_parts_whose_statement_is_too_general_to_link": sum(held_back.values()),
            "statements_too_general_to_link": [
                {"statement": t, "level": lv, "n_parts": n}
                for (lv, t), n in sorted(held_back.items(), key=lambda kv: (-kv[1], kv[0]))[:40]],
            "general_words": "WIDE_GENERAL_NOUNS" if cfg.wide_general_nouns else "GENERIC_NOUNS"}
    sets: dict[str, list[Group]] = defaultdict(list)
    for g in families:
        sets[find(g.group_id)].append(g)
    if all(len(v) == 1 for v in sets.values()):
        return list(families), {"n_families_before": len(families), "n_merged_sets": 0,
                                "n_families_merged_away": 0, "links": [], **held}
    describer = Describer(evidence, n_postings, grouping_cfg or GroupingConfig(), posting_group)
    by_id = {e.evidence_id: e for e in evidence}
    out: list[Group] = []
    for members in sets.values():
        if len(members) == 1:
            out.append(members[0])
            continue
        members.sort(key=lambda g: (-g.n_postings, g.group_id))
        base = members[0]
        ids = sorted({i for g in members for i in g.evidence_ids})
        merged = dataclasses.replace(
            base, merged_from=list(base.merged_from) + [g.group_id for g in members[1:]],
            **describer.describe([by_id[i] for i in ids]))
        out.append(merged)
    out.sort(key=lambda g: (-g.n_postings, g.group_id))
    return out, {"n_families_before": len(families),
                 "n_merged_sets": sum(1 for v in sets.values() if len(v) > 1),
                 "n_families_merged_away": sum(len(v) - 1 for v in sets.values()),
                 "links": links[:200], **held}


# ------------------------------------------------ a rare phrase joins its line (EXP-077)
LINE_JOIN_VERSION = "line-join-v1"
# the statements whose line a rare phrase may join: the verb is one the postings wrote
# ("evidence"), or it is the method's wording before a noun made from a verb ("light verb")
_JOINABLE_VERB_SOURCES = ("evidence", "light verb")
_MATCH_STRIP = ",.;:()\"'[]"


def match_words(text: str) -> frozenset:
    """The words of a phrase, or of a statement's object, as the line join compares them:
    lower case, no punctuation, no hyphen, singular, an Indonesian noun as its English word;
    joining and function words are left out."""
    from .grouping import ID_NOUN_EN, _GLUE as glue, _norm_word
    from .statement import _STOP
    out = set()
    for raw in text.replace(",", " ").split():
        w = raw.strip(_MATCH_STRIP).lower()
        if not w or w in glue or w in _STOP:
            continue
        out.add(_norm_word(ID_NOUN_EN.get(w, w)))
    return frozenset(out)


def join_rare_to_lines(families: Sequence[Group], parts: Sequence[Group],
                       evidence: Sequence[Evidence], n_postings: int,
                       grouping_cfg: GroupingConfig | None = None,
                       posting_group: dict[str, str] | None = None,
                       cfg: StructureConfig | None = None,
                       reading: ReadingConfig | None = None,
                       max_rounds: int = 10) -> tuple[list[Group], list[Group], dict, dict]:
    """A hard-skill phrase that is in no family joins the LINE whose verb and object it
    writes (`GroupingConfig.rare_phrase_joins_its_line`, EXP-077).

    `families` and `parts` are the families and their lines (one part per cognitive level)
    as they stand after the same-statement merge. A loose phrase joins a line when:

      1. the line's family is one `grouping.attach_by_work` would accept (technical, valid,
         not a catch-all and not the remainder of one, ONE work in at least
         `merge_min_share` of its postings) and the phrase names that work
         (`WorkReader.unit_key`);
      2. the line's rule statement has a verb the postings wrote, and the phrase writes
         that verb on the line's level; or the statement's verb is only the method's
         wording before a noun made from a verb ("Perform unit testing"), and the phrase
         names its work on that level with a noun too, not with another verb;
      3. the phrase writes every word of the statement's object (`match_words`).

    The phrase counts on the lines it matched ONLY (`split_by_level(only_levels=...)`), not
    on every level its verbs sit on. Where lines of several families match, the family
    with the most postings takes it. A join must not change a statement: where a line's
    rule statement differs after the joined phrases are counted, that line's joins are
    undone and the lines are cut again, until no statement differs. A phrase cannot make a
    new line, and where a phrase goes does not depend on any other loose phrase.

    The families' validity status, cohesion and centre are not recomputed; their
    description and work profile are, and the joined phrases are marked `attached`.
    Returns (families, parts, the split report of the final cut, a report)."""
    from .grouping import WorkReader, _ATTACH_KINDS, _MERGEABLE, _units, _verb_en
    from .statement import deterministic_statement
    cfg, gcfg = cfg or StructureConfig(), grouping_cfg or GroupingConfig()
    by_id = {e.evidence_id: e for e in evidence}
    grouped = {i for g in families for i in g.evidence_ids}
    loose = [e for e in evidence
             if e.tag == "SH" and e.tag in gcfg.competency_tags and e.evidence_id not in grouped]
    wreader = WorkReader(evidence, gcfg, reading)
    sreader = Reader(evidence, cfg, posting_group, reading)
    describer = Describer(evidence, n_postings, gcfg, posting_group)
    by_work: dict[tuple, list[Group]] = defaultdict(list)
    for g in families:
        p = g.work_profile or {}
        if (g.stream != "technical" or (g.split_into and not g.divided_by_tool_area)
                or p.get("catch_all") or g.status_code not in _MERGEABLE
                or p.get("kind") not in _ATTACH_KINDS or not p.get("main")
                or (p.get("share") or 0.0) < gcfg.merge_min_share):
            continue
        by_work[(p["kind"], p["main"])].append(g)
    eligible = {g.group_id for gs in by_work.values() for g in gs}
    # the lines of those families: (level, the statement's verb or None, its object words)
    lines: dict[str, list[tuple]] = defaultdict(list)
    before: dict[str, str] = {}
    line_kinds: Counter = Counter()
    for p in parts:
        st = deterministic_statement(p, rules=reading)
        before[p.group_id] = st.text
        if p.family_id not in eligible:
            continue
        if not p.level:
            line_kinds["no level: takes no join"] += 1
            continue
        if st.verb_source not in _JOINABLE_VERB_SOURCES:
            line_kinds[f"verb source '{st.verb_source}': takes no join"] += 1
            continue
        words = match_words(st.object)
        if not words:
            line_kinds["no object word: takes no join"] += 1
            continue
        verb = _verb_en(st.verb.lower()) if st.verb_source == "evidence" else None
        lines[p.family_id].append((p.level, verb, words))
        line_kinds["a verb of the postings" if verb else "a noun made from a verb"] += 1
    joins: dict[str, dict[str, set]] = defaultdict(dict)    # family -> {evidence id: levels}
    why: Counter = Counter()
    for e in loose:
        k = wreader.unit_key(e)
        if k.kind not in _ATTACH_KINDS:
            why["the phrase names " + ("no work" if k.kind == "none" else "only a " + k.kind
                                       + ("" if k.kind == "tool" else " noun"))] += 1
            continue
        candidates = by_work.get((k.kind, k.value))
        if not candidates:
            why["no family names that work"] += 1
            continue
        noun = sreader.noun_reading(e)
        verbs = sreader.row(e.text, noun)[0]
        on: dict[str, set] = defaultdict(set)
        for v in verbs:
            on[VERBS[v]].add(_verb_en(v))
        by_noun = sreader.how(e.text, noun) != "verb"
        words = match_words(e.text)
        fits = []
        for g in candidates:
            got = {level for level, verb, obj in lines.get(g.group_id, ())
                   if level in on and obj <= words
                   and (by_noun if verb is None else verb in on[level])}
            if got:
                fits.append((g, got))
        if not fits:
            why["a family names that work, but no line of it has the phrase's verb and "
                "object"] += 1
            continue
        best, got = min(fits, key=lambda f: (-f[0].n_postings, f[0].group_id))
        joins[best.group_id][e.evidence_id] = set(got)
        why["joined a line"] += 1
    n_matched = sum(len(v) for v in joins.values())
    code_of = {p.group_id: (p.family_id, p.level) for p in parts}
    undone_lines: set = set()
    odd: set = set()
    rounds = 0
    while True:
        rounds += 1
        new_families, only = [], {}
        for g in families:
            more = joins.get(g.group_id)
            if not more:
                new_families.append(g)
                continue
            was = {canonical_key(m["text"], m["tag"]) for m in g.members if m.get("attached")}
            marks = {i for i in g.evidence_ids if by_id[i].key in was} | set(more)
            units = _units(g, by_id) + [by_id[i] for i in sorted(more)]
            new = dataclasses.replace(g, **describer.describe(units, marks))
            new.work_profile = wreader.profile(units)
            new_families.append(new)
            only.update(more)
        new_families.sort(key=lambda g: (-g.n_postings, g.group_id))
        new_parts, split_report = split_by_level(new_families, evidence, n_postings, gcfg,
                                                 posting_group, cfg, reading, only_levels=only)
        changed = [p.group_id for p in new_parts
                   if p.group_id in before
                   and deterministic_statement(p, rules=reading).text != before[p.group_id]]
        undo = []
        for pid in changed:
            fam, level = code_of[pid]
            if any(level in lv for lv in joins.get(fam, {}).values()):
                undo.append((pid, fam, level))
            else:
                odd.add(pid)
        if not undo or rounds >= max_rounds:
            break
        for pid, fam, level in undo:
            undone_lines.add(pid)
            for i in list(joins[fam]):
                joins[fam][i].discard(level)
                if not joins[fam][i]:
                    del joins[fam][i]
    joined = {i: lv for v in joins.values() for i, lv in v.items()}
    grew = Counter()
    for fam, v in joins.items():
        for lv in v.values():
            for level in lv:
                grew[(fam, level)] += 1
    sizes = sorted(grew.values(), reverse=True)
    report = {
        "switch": True, "version": LINE_JOIN_VERSION,
        "n_units_in_no_family": len(loose),
        "n_units_that_matched_a_line": n_matched,
        "n_units_joined": len(joined),
        "n_postings_of_joined_units": len({by_id[i].posting_id for i in joined}),
        "n_units_joined_on_two_or_more_lines": sum(1 for lv in joined.values() if len(lv) > 1),
        "n_lines_that_grew": len(grew),
        "n_families_that_grew": sum(1 for v in joins.values() if v),
        "largest_growth_of_a_line_in_units": sizes[:5],
        "n_families_that_name_one_work": len(eligible),
        "lines_of_those_families_by_their_statement": dict(sorted(line_kinds.items())),
        "units_by_outcome_at_the_first_match": dict(sorted(why.items())),
        "rounds": rounds,
        "n_lines_whose_joins_were_undone_because_the_statement_would_change": len(undone_lines),
        "n_lines_whose_statement_changed_without_a_join_of_their_own": len(odd),
        "n_lines_before": len(parts), "n_lines_after": len(new_parts),
        "lines_are_the_same": {p.group_id for p in parts} == {p.group_id for p in new_parts},
        "min_share": gcfg.merge_min_share,
        "joined_evidence_ids": sorted(joined)}
    return new_families, new_parts, split_report, report


# ------------------------------------------------ (h) one statement, one competency
ONET_DERIVATION = f"fivetag/lexicons/{CHAIN_LEXICON}/ONET_DERIVATION.tsv"


def onet_categories() -> dict[str, str]:
    """technology name (lower case) -> its O*NET class, from the table that derived the
    chain's lexicon from O*NET (CC BY 4.0). In v5 that is O*NET 31.0 "Software Skills" and
    the class is the element name; in v2 it was the commodity title of O*NET 30.2 (the
    same wording for every tool both releases list)."""
    from fivetag.lexicon import LEXICON_ROOT
    out: dict[str, str] = {}
    lines = (LEXICON_ROOT / CHAIN_LEXICON / "ONET_DERIVATION.tsv").read_text(encoding="utf-8").splitlines()
    for line in lines[1:]:
        cells = line.split("\t")
        if len(cells) < 3:
            continue
        example, title, entry = cells[0].strip(), cells[1].strip(), cells[2].strip()
        for name in (entry.replace(" !cs", "").strip(), example):
            if name:
                out.setdefault(name.lower(), title)
    return out


def area_words(title: str) -> str:
    """An O*NET commodity title worded as knowledge: the class of software without the
    word 'software' ("Web platform development software" -> "web platform development";
    an acronym keeps its capitals: "enterprise resource planning ERP")."""
    words = title.split()
    if words and words[-1].lower() == "software":
        words = words[:-1]
    text = " ".join(w if (w.isupper() and len(w) > 1) else w.lower() for w in words)
    return text.replace("data base", "database")


# (h) Objects that name no work: the area of a competency's tools does not make "Maintain
# standards" or "Build relationships" name work, so it is not added to them (they stay
# equal and are recorded; the formulation marks them too general or the same).
_NOT_WORK_OBJECTS = {
    "standard", "standards", "standar", "relationship", "relationships", "hubungan", "value",
    "values", "nilai", "impact", "dampak", "result", "results", "hasil", "initiative",
    "initiatives", "inisiatif", "change", "changes", "perubahan", "thing", "things", "hal",
    "experience", "experiences", "pengalaman", "work", "pekerjaan", "task", "tasks", "tugas",
    "environment", "environments", "lingkungan", "practice", "practices", "excellence"}


@lru_cache(maxsize=1)
def _tool_words() -> frozenset[str]:
    """The technology names of the chain's lexicon (v5: v1 + O*NET 31.0 + ESCO v1.2.1),
    lower-cased. Until 2026-12-11 this was the union of v2 and v3."""
    from fivetag.lexicon import load
    return frozenset(load(CHAIN_LEXICON).words("technologies"))


def distinguish_same_statements(competencies: list[dict], cfg: StructureConfig | None = None,
                                is_candidate=None) -> dict:
    """The researcher's rule (2026-11-22): no two review candidates on one level keep
    the same rule statement. When they do, each statement is made to name what tells
    it apart, from the competency's OWN evidence:

      1. a modifier of its object that its phrases share and the others' do not
         (`distinguish_min_groups`, `distinguish_min_share`,
         `distinguish_max_other_ratio`): "Develop applications" -> "Develop web
         applications". A general modifier or plain adjective ("existing", "digital"),
         a quality word, an empty, goal or people noun, or a tool name never tells
         competencies apart; a noun naming a kind of artefact does (`CATEGORY_NOUNS`:
         "Troubleshoot software issues");
      2. else the area its tools point to: the O*NET commodity title most of its
         tools belong to (lexicon v2's derivation table; `distinguish_min_tool_share` of
         its categorised tool mentions, named in `distinguish_min_area_postings` of its
         postings), worded as knowledge, never a tool name, in brackets because the
         taxonomy supplied it: "Develop applications (web platform development)". The
         classes of tools used in any software work (`area_classes_left_out`:
         languages, IDEs, office, collaboration, version control) name no area. Not
         for an object that names no work (`_NOT_WORK_OBJECTS`, goals, qualities,
         people: "Maintain standards"): its tools do not make it work. The ESCO
         derivation of lexicon v3 is not used: its ICT fields (0611, 0612, 0613) are
         too broad to tell two competencies apart;
      3. else the statements stay equal and the pair is recorded: each competency
         names the others in `statement.same_statement_as`, for the formulation to
         mark until a rewrite.
    Same work is merged by grouping, not here. A new statement that would equal the
    statement of another candidate on the level is not used. The review candidates
    are the competencies with the status kandidat tinjauan or siap ditelaah formal.

    `competencies` are the pipeline's dicts (statement, cognitive, evidence); they are
    changed in place: `statement.text` is the new statement, `statement.text_before`
    the old one, `statement.distinguished_by` says how; a modifier also becomes part of
    `statement.object` (`object_before` keeps the old one); the lists of relatives
    (`family.competencies`) show the new statement. Run it after the contract has given
    every competency its status. Returns the report."""
    from . import STATUS_CANDIDATE, WORKING_STATUSES
    cfg = cfg or StructureConfig()
    if is_candidate is None:
        def is_candidate(c):
            return (c.get("contract") or {}).get("status", STATUS_CANDIDATE) in WORKING_STATUSES
    report = {"rule": "two review candidates on one level do not keep the same rule statement",
              "switch": "distinguish_same_statements", "on": cfg.distinguish_same_statements,
              "n_candidates": 0, "n_sets_with_the_same_statement": 0,
              "n_competencies_in_them": 0, "n_told_apart_by_a_modifier": 0,
              "n_told_apart_by_the_area_of_their_tools": 0, "n_left_equal": 0,
              "n_not_given_an_area_because_the_object_names_no_work": 0,
              "n_modifiers_added_in_brackets": 0,
              "settings": {"min_groups": cfg.distinguish_min_groups,
                           "min_share": cfg.distinguish_min_share,
                           "max_other_ratio": cfg.distinguish_max_other_ratio,
                           "by_tool_area": cfg.distinguish_by_tool_area,
                           "min_tool_share": cfg.distinguish_min_tool_share,
                           "min_area_postings": cfg.distinguish_min_area_postings,
                           "min_tool_mentions": cfg.distinguish_min_tool_mentions,
                           "tool_area_counted_by": "posting groups where the rows carry them, "
                                                   "else postings",
                           "taxonomy": "O*NET classes of the chain's lexicon (" + ONET_DERIVATION + ")",
                           "classes_left_out": list(cfg.area_classes_left_out),
                           "kind_nouns_that_may_tell_apart": sorted(CATEGORY_NOUNS)},
              "changes": [], "pairs_left_equal": []}
    cands = [c for c in competencies if is_candidate(c)]
    report["n_candidates"] = len(cands)

    def level_of(c):
        return (c.get("cognitive") or {}).get("code") or "none"
    sets: dict[tuple, list[dict]] = defaultdict(list)
    for c in cands:
        sets[(level_of(c), c["statement"]["text"].lower())].append(c)
    dup = [v for v in sets.values() if len(v) > 1]
    report["n_sets_with_the_same_statement"] = len(dup)
    report["n_competencies_in_them"] = sum(len(v) for v in dup)
    if not cfg.distinguish_same_statements or not dup:
        for members in dup:                 # switched off: listed in the report only
            _record_equal(members, report, mark=False)
        return report
    taken = {(level_of(c), c["statement"]["text"].lower()) for c in cands}
    tools = _tool_words()
    onet = onet_categories()
    # words that say nothing about WHICH work (the plain adjectives "intelligent", "digital"
    # and "next" among them); a noun naming a kind of artefact is not one of them here
    # ("software issues" against "database issues")
    general = WIDE_GENERAL_NOUNS - CATEGORY_NOUNS

    def is_tool(word: str, c: dict) -> bool:
        w = word.lower()
        own = {t["text"].lower() for t in c["evidence"].get("technologies", [])}
        parts = [p for p in w.replace("/", "-").split("-") if p]
        return any(x in tools or "." + x in tools or x in own for x in [w] + parts)

    forms: dict[str, dict[str, str]] = {}     # competency -> modifier -> its written form

    def profile(c):
        st = c["statement"]
        k = next((k for k in c["evidence"].get("knowledge_objects", [])
                  if k["text"] == st.get("object")), None) \
            if st.get("object_source") == "knowledge" else None
        if not k:
            return {}, 1                      # no object of its own: no modifier to compare
        forms[c["competency_id"]] = {m["text"]: m.get("form") or m["text"]
                                     for m in k.get("modifiers", [])}
        total = k.get("n_posting_groups", k["n_postings"])
        return {m["text"]: m.get("n_posting_groups", m["n_postings"])
                for m in k.get("modifiers", [])}, max(1, total)

    left_out = set(cfg.area_classes_left_out)

    def area(c):
        weight: Counter = Counter()
        total = 0
        for t in c["evidence"].get("technologies", []):
            title = onet.get(t["text"].lower()) or onet.get(canonical_key(t["text"], "TT"))
            # counted by posting groups where the row carries them, so one template's tool
            # list does not decide the area (as for the objects, `count_posting_groups`)
            n = t.get("n_posting_groups", t["n_postings"])
            if title:
                total += n
            # a language, an IDE, office or version-control software names no area of work;
            # it still counts in the share, so a minority of web tools beside many
            # operating systems and languages does not make the work web work
            if title and title not in left_out:
                weight[title] += n
        if not weight or total < cfg.distinguish_min_tool_mentions:
            return None, 0.0
        title, w = max(sorted(weight.items()), key=lambda kv: kv[1])
        named = sum(t["n_postings"] for t in c["evidence"].get("technologies", [])
                    if (onet.get(t["text"].lower())
                        or onet.get(canonical_key(t["text"], "TT"))) == title)
        if named < cfg.distinguish_min_area_postings * c.get("n_postings", 0):
            return None, 0.0
        return title, w / total

    def rewrite(c, extra: str, by: str) -> tuple[str, str | None]:
        """(new statement, new object or None when the object stays)."""
        st = c["statement"]
        obj = st.get("object") or ""
        old = st["text"]
        if by == "modifier" and obj and old.lower().endswith(obj.lower()):
            new_obj = (f"{obj} {extra}" if st.get("language") == "id" else f"{extra} {obj}")
            return old[:len(old) - len(obj)] + new_obj, new_obj
        # the area of the tools comes from a taxonomy, not from the postings' words: it is
        # added in brackets ("Develop applications (web platform development)")
        return f"{old} ({extra})", None

    from .qualifiers import QUALITY_TERMS
    not_work = (_NOT_WORK_OBJECTS | _QUALITY_NOUNS_EN_ID | _GOAL_AND_PEOPLE_NOUNS
                | _GENERAL_MODIFIERS | _MANNER_AND_ABILITY_NOUNS
                | {t for t in QUALITY_TERMS if " " not in t})

    def names_work(c) -> bool:
        words = [w.strip(",.;:()").lower() for w in (c["statement"].get("object") or "").split()]
        content = [w for w in words if w and w not in {"the", "a", "an", "and", "or", "of",
                                                       "dan", "atau"}]
        return any(w not in not_work for w in content)

    for members in dup:
        lvl = level_of(members[0])
        profiles = {c["competency_id"]: profile(c) for c in members}
        chosen: dict[str, tuple[str, str | None, str, dict]] = {}
        for c in members:
            mods, total = profiles[c["competency_id"]]
            obj_words = set((c["statement"].get("object") or "").lower().split())
            options = []
            for m, g in mods.items():
                if (g < cfg.distinguish_min_groups or g / total < cfg.distinguish_min_share
                        or m in general or m in obj_words or is_tool(m, c)
                        or not m[:1].isalpha()):
                    continue
                share = g / total
                if all(profiles[o["competency_id"]][0].get(m, 0)
                       / profiles[o["competency_id"]][1] <= cfg.distinguish_max_other_ratio * share
                       for o in members if o is not c):
                    options.append((g, share, m))
            for g, share, m in sorted(options, key=lambda x: (-x[0], -x[1], x[2])):
                new, new_obj = rewrite(c, forms.get(c["competency_id"], {}).get(m, m), "modifier")
                if (lvl, new.lower()) not in taken:
                    # a modifier that could not be put before the object is added in brackets
                    chosen[c["competency_id"]] = (new, new_obj, "modifier" if new_obj
                                                  else "modifier, in brackets", {
                        "modifier": m, "n_posting_groups": g, "share_of_object_groups":
                            round(share, 4)})
                    break
        rest = [c for c in members if c["competency_id"] not in chosen]
        if len(rest) > 1 and cfg.distinguish_by_tool_area:
            # the area words come from O*NET in English: an Indonesian statement is not
            # given them (it would mix two languages); it stays equal and is recorded
            areas = {c["competency_id"]: area(c) if names_work(c)
                     and c["statement"].get("language") != "id" else (None, 0.0)
                     for c in rest}
            report["n_not_given_an_area_because_the_object_names_no_work"] += sum(
                1 for c in rest if not names_work(c))
            counts = Counter(a for a, s in areas.values() if a and s >= cfg.distinguish_min_tool_share)
            for c in rest:
                title, share = areas[c["competency_id"]]
                if not title or share < cfg.distinguish_min_tool_share or counts[title] > 1:
                    continue
                new, _ = rewrite(c, area_words(title), "area")
                if (lvl, new.lower()) not in taken:
                    chosen[c["competency_id"]] = (new, None, "area of its tools", {
                        "onet_commodity_title": title, "share_of_tool_mentions": round(share, 4),
                        "area": area_words(title)})
        for c in members:
            if c["competency_id"] not in chosen:
                continue
            new, new_obj, by, detail = chosen[c["competency_id"]]
            st = c["statement"]
            taken.add((lvl, new.lower()))
            report["changes"].append({"competency_id": c["competency_id"], "level": lvl,
                                      "before": st["text"], "after": new, "by": by, **detail})
            st["text_before"], st["text"] = st["text"], new
            if new_obj:
                st["object_before"], st["object"] = st.get("object"), new_obj
            st["distinguished_by"] = {"by": by, **detail}
            st.setdefault("notes", []).append(
                f"another review candidate on this level had the same statement; "
                f"this one is told apart by {by}" + (
                    " (O*NET category of its tools; grounding was measured before)"
                    if not by.startswith("modifier") else ""))
            report["n_told_apart_by_a_modifier" if by.startswith("modifier")
                   else "n_told_apart_by_the_area_of_their_tools"] += 1
            if by == "modifier, in brackets":
                report["n_modifiers_added_in_brackets"] += 1
        left = defaultdict(list)
        for c in members:
            left[c["statement"]["text"].lower()].append(c)
        for same in left.values():
            if len(same) > 1:
                _record_equal(same, report)
    # every competency lists its relatives with their statements: they show the new one
    new_text = {ch["competency_id"]: ch["after"] for ch in report["changes"]}
    for c in competencies if new_text else ():
        for r in (c.get("family") or {}).get("competencies") or ():
            if r.get("competency_id") in new_text:
                r["statement"] = new_text[r["competency_id"]]
    return report


def _record_equal(members: list[dict], report: dict, mark: bool = True) -> None:
    ids = [c["competency_id"] for c in members]
    for c in members if mark else ():
        c["statement"]["same_statement_as"] = [i for i in ids if i != c["competency_id"]]
    report["n_left_equal"] += len(members)
    report["pairs_left_equal"].append({
        "statement": members[0]["statement"]["text"],
        "level": (members[0].get("cognitive") or {}).get("code"),
        "competency_ids": ids})


def annotate(groups: Sequence[Group], evidence: Sequence[Evidence],
             cfg: StructureConfig | None = None,
             posting_group: dict[str, str] | None = None,
             reading: ReadingConfig | None = None) -> dict:
    """Fills `verbs` and `knowledge_objects` of every group; returns a report.
    `posting_group` (employer/template groups) lets the shared object be chosen by
    groups (version 2); without it every posting is its own group."""
    cfg = cfg or StructureConfig()
    vocabulary = knowledge_vocabulary(evidence, cfg)
    reader = Reader(evidence, cfg, posting_group, reading)
    pgroup = posting_group or {}
    by_id = {e.evidence_id: e for e in evidence}
    tagged: dict[str, bool] = {}
    n_units = n_with_verb = n_with_tagged = n_from_noun = n_noun_units = 0
    rule_units: Counter = Counter()
    lengthen: Counter = Counter()
    for g in groups:
        verb_postings: dict[str, set] = defaultdict(set)
        rows, postings = [], set()
        for eid in g.evidence_ids:
            e = by_id[eid]
            postings.add(e.posting_id)
            if e.tag != "SH":
                continue
            noun = reader.noun_reading(e)
            n_noun_units += noun
            verbs, chunk, idn, _ = reader.row(e.text, noun)
            if e.text not in tagged:
                tagged[e.text] = knowledge_in(e.text, vocabulary) is not None
            n_units += 1
            n_with_verb += bool(verbs)
            n_from_noun += bool(verbs) and reader.how(e.text, noun) != "verb"
            n_with_tagged += tagged[e.text]
            for v in verbs:
                verb_postings[v].add(e.posting_id)
            if verbs and chunk:
                for piece in reader.parts(e.text, noun):
                    rows.append((e.posting_id, list(verbs), piece, idn,
                                 pgroup.get(e.posting_id, e.posting_id)))
            for rule in reader.rules_that_acted(e):
                rule_units[rule] += 1
        n = max(1, len(postings))
        g.verbs = sorted(
            ({"verb": v, "krathwohl": VERBS.get(v, "not in the verb table"),
              "n_postings": len(p), "share": round(len(p) / n, 4)}
             for v, p in verb_postings.items() if len(p) >= cfg.min_item_postings),
            key=lambda r: (-r["n_postings"], r["verb"]))[:cfg.max_items]
        g.knowledge_objects = shared_objects(rows, n, cfg, vocabulary, lengthen)
        g.cognitive = cognitive_profile(verb_postings, len(postings), cfg)
    with_obj = [g for g in groups if g.knowledge_objects]
    return {"structure_version": cfg.version, "n_groups": len(groups),
            "n_hard_skill_units_in_groups": n_units,
            "n_units_with_a_verb": n_with_verb,
            "n_units_whose_verb_is_read_from_a_noun": n_from_noun,
            "n_units_containing_a_term_tagged_knowledge": n_with_tagged,
            "n_knowledge_terms_in_vocabulary": len(vocabulary),
            "min_vocabulary_postings": cfg.min_vocabulary_postings,
            "n_groups_with_a_knowledge_object": len(with_obj),
            "n_groups_whose_first_object_is_tagged_knowledge": sum(
                1 for g in with_obj if g.knowledge_objects[0]["tagged_knowledge"]),
            "keep_longer_form_at": cfg.keep_longer_form_at,
            "n_groups_with_a_cognitive_level": sum(1 for g in groups if g.cognitive.get("level")),
            "cognitive_level_distribution": dict(Counter(
                g.cognitive["code"] for g in groups if g.cognitive.get("level"))),
            "highest_level_floor": cfg.highest_level_floor,
            # version 2 (EXP-038): how many units each reading rule acted on; the switches
            "reading_version": (reading or READING).version,
            "n_units_by_reading_rule": dict(sorted(rule_units.items())),
            "n_compound_noun_pairs_written_as_an_object": len(reader.compounds),
            "n_units_read_as_compound_noun_phrases": n_noun_units,
            "n_objects_not_lengthened_by_a_quality_word": lengthen["quality"],
            "n_groups_whose_most_shared_object_names_no_work":
                lengthen["first object names no work"],
            "n_groups_given_an_object_that_names_work_instead":
                lengthen["an object that names work preferred"],
            "objects_counted_by": ("posting groups" if cfg.count_posting_groups and posting_group
                                   else "postings"),
            "switches": {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)
                         if isinstance(getattr(cfg, f.name), bool)}}
