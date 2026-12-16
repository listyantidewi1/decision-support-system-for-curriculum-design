"""E0 — rule / dictionary extraction: "baseline paling transparan dan berbiaya rendah".

No model, no training, no network. Every span is produced by a named rule over a
versioned lexicon (`fivetag.lexicon`), so each prediction can be explained in one
line and reproduced from the manifest.

The rules implement the annotation guideline (AG-RPL-LIMA-v3.0) as far as word
lists and patterns can:

  dict        an entry of a lexicon                       TT, SS, WB, KN, SH
  version     a technology keeps its version number       6.10  "Java 17"
  acronym     full name + bracketed acronym is one span   6.6   "Amazon Web Services (AWS)"
  verb-led    action verb(s) + object, cut before         6.2, 6.8, 4.1
              "using / for / in / ..."                    "Develop REST APIs"
  soft-verb   the same for interpersonal verbs            "Collaborate with QA teams"
  head        <modifiers> + principles / concepts / ...   7.2   "Agile principles"
  suffix      <modifiers> + development                   7.4   "web development"
  job titles  technologies inside a job title are dropped 7.10

and resolve overlaps the way the guideline does: the longest span of a tag wins
(6.4), a technology may sit inside an action phrase (6.9), nothing else may.

Rules v3 (after the root-cause trace of EXP-038) add nine rules where the trace
found E0 departing from the guideline; each has a switch in `RulesConfig` (off =
the v2 behaviour of that rule; all off = e0-rules-v2 exactly) and counts how
often it changed a decision (`E0Rules.rule_report`):

  employer_voice          a verb whose subject is the employer ("we build", "our
                          team will deliver", "<X> is committed to") opens no span,
                          nor does an activity noun in such a clause ("We specialise
                          in mobile app development"); whole employer sentences are
                          the sentence filter's (zoning)
  purpose_clause          a purpose or goal clause whose verb names an outcome and
                          whose object is a generic outcome ("... to support
                          planning decisions", "while maintaining service quality")
                          opens no hard-skill span, and a purpose clause ends the
                          object in front of it (C4, C6)
  generic_outcome         a verb whose whole object is a pure outcome ("deliver
                          value", "create impact", "build the future") opens no
                          hard-skill span anywhere (C6)
  relational              relationship / trust / team building and developing
                          others are SS (C5); developing oneself ("develop your
                          skills", "professional development") is no skill of the job

The verdicts of purpose_clause, generic_outcome and relational read the object item by
item (split at "and"/"or"/commas in front of its first preposition) and act only when
every item qualifies; an outcome is generic only when nothing but degree, quality or
other outcome words stand in front of its head ("improve search results" stays).
  activity_noun_knowledge an activity noun that modifies a knowledge head
                          ("programming languages", "programming or scripting
                          languages", "bahasa pemrograman") is knowledge, not a
                          hard skill (7.1, 7.9)
  activity_noun_modifiers an activity noun keeps the words in front of it that
                          change its meaning ("server-side programming", 6.4)
  verb_form_noun          a verb form that begins a compound noun ("test cases",
                          "release notes", "training data") or is the subject of
                          the clause ("Training is offered") is no action; when the
                          compound itself names an action ("test automation") it is
                          an activity noun (SH) on its own
  quality_words           the comma-list repair of v2 knows more quality words and
                          reads past an article ("maintain a stable, secure ...")
  shared_activity_head    "unit and integration testing" is one phrase: the
                          modifiers share the activity noun

`score` is the rule's fixed confidence, not a probability: 1.0 for a dictionary
hit, lower for a pattern. The router (E6) reads it for trigger (a), which takes
0.40 <= score < 0.75 as uncertain. The v3 spans keep that scheme, so they move some
sentences across trigger (a): an activity noun lengthened by its modifiers ("server-side
programming", rule "dict:activity_noun+modifier") is a pattern like the suffix rule (0.6,
uncertain; the bare noun was 0.9), an activity noun read as knowledge ("programming
languages", "head:activity-knowledge") is a head pattern (0.7, uncertain), an activity
compound ("Test automation", "verb-form-noun:activity") is a dictionary noun of the rules
(0.9; v2 read it as a verb phrase, 0.6), and every phrase a v3 rule drops was a 0.6 span.

A rule baseline is expected to be weak on anything not in its lists. That is
the point of having it: it is the floor the other conditions are read against.
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import re
from dataclasses import dataclass

from .base import Pred, dedupe, make_pred
from .lexicon import DEFAULT_VERSION, Lexicon, load

RULES_VERSION = "e0-rules-v3"

SCORE_DICT = 1.0
SCORE_ACTIVITY = 0.9
SCORE_HEAD = 0.7
SCORE_VERB = 0.6
SCORE_SUFFIX = 0.6

MAX_OBJECT_TOKENS = 8
MAX_MODIFIERS = 4
# generic nouns that may follow "<x> development" without making it something else
GENERIC_TAIL = {"experience", "skills", "skill", "expertise", "background", "knowledge"}

CONJ = {"and", "or", "dan", "atau", "serta", "&"}
# words after which a base-form verb really is a verb ("to develop", "will design")
BASE_CONTEXT = {"to", "will", "can", "must", "should", "you'll", "we'll", "you", "we", "they",
                "also", "then", "help", "mampu", "dapat", "bisa", "akan", "harus"}
# ... and after which an -ing form is ("experience in developing")
ING_CONTEXT = BASE_CONTEXT | {"for", "in", "of", "with", "by", "on", "experience",
                              "including", "like", "while", "when"}

# Rules v2 (EXP-035). In v1 a comma ended a verb's object, which cut two frequent
# patterns before their noun: a list of qualities ("Write clean, efficient,
# maintainable, and well-tested parser code" -> "Write clean") and a list of verbs that
# goes on with a verb the lexicon lacks ("Design, develop, and manage databases"
# -> "Design, develop"). 97 competencies of run e0_pool_all_v8 were such cut phrases.
# The quality words a listed object may open with; the most frequent were taken
# from the words that ended those cut phrases.
QUALITY_MODIFIERS = {
    "clean", "scalable", "secure", "high-quality", "robust", "reliable", "responsive",
    "high-performance", "high-performing", "performant", "intuitive", "efficient", "modular",
    "quality", "fast", "flexible", "large-scale", "user-centric", "user-centered",
    "user-centred", "seamless", "reusable", "user-friendly", "available", "highly-available",
    "maintainable", "clear", "testable", "readable", "well-tested", "well-documented",
    "well-structured", "well-designed", "well-architected", "resilient", "fault-tolerant",
    "extensible", "stable", "accessible", "interactive", "dynamic", "lightweight", "elegant",
    "consistent", "simple", "concise", "idiomatic", "compliant", "cost-effective",
    "cost-efficient", "cloud-native", "production-ready", "production-grade",
    "enterprise-grade", "mission-critical", "data-driven", "real-time", "cross-platform",
    "mobile-friendly", "pixel-perfect", "beautiful", "engaging", "innovative", "modern",
    "optimized", "optimised", "automated", "distributed", "low-latency", "end-to-end",
    "full-stack", "custom", "complex", "critical", "new", "existing", "efficient", "secure",
    "safe", "smooth", "visually", "appealing", "polished", "delightful", "inclusive"}
# noun endings: a word with one is not taken for an unlisted verb in a verb list
_NOUNISH = ("tion", "sion", "ment", "ness", "ity", "ance", "ence", "ship", "ware", "ics",
            "ism", "ist", "or", "er")
# an Indonesian verb: the meN- or ber- prefix ("mengevaluasi", "mengelola", "berkolaborasi")
_ID_VERB = re.compile(r"^(?:me|ber)[a-z]{4,}$")

# ======================================================================= rules v3
# EXP-038 repairs. Word lists of the v3 rules. They are rule-level lists (the lexicon
# files are versioned by hash and stay untouched); their values are starting
# values to be registered, not tuned on any gold data.


@dataclass(frozen=True)
class RulesConfig:
    """The switches of the v3 rules. Each switch off gives the v2 behaviour of its
    rule, so the effect of each rule can be measured alone (ablation); all off is
    exactly e0-rules-v2."""
    employer_voice: bool = True
    purpose_clause: bool = True
    generic_outcome: bool = True
    relational: bool = True
    activity_noun_knowledge: bool = True
    activity_noun_modifiers: bool = True
    verb_form_noun: bool = True
    quality_words: bool = True
    shared_activity_head: bool = True

    @classmethod
    def v2(cls) -> "RulesConfig":
        """Every v3 rule off: the rules of e0-rules-v2."""
        return cls(**{f.name: False for f in dataclasses.fields(cls)})

    def without(self, *names: str) -> "RulesConfig":
        """This configuration with the named rules switched off (an ablation)."""
        known = {f.name for f in dataclasses.fields(self)}
        bad = set(names) - known
        if bad:
            raise ValueError(f"unknown E0 rule switch(es) {sorted(bad)}; known: {sorted(known)}")
        return dataclasses.replace(self, **{n: False for n in names})

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


# One plain sentence per rule: what the dashboard and the run report say it does.
RULE_DESCRIPTIONS = {
    "employer_voice": "A verb whose subject is the employer (we, our team, kami, or a "
                      "company that 'is committed to' something) states the employer's "
                      "activity, not a requirement of the candidate, and opens no span; so does "
                      "an activity noun in the clause of such a subject ('We specialise in "
                      "mobile app development'), unless the clause requires, seeks or wants "
                      "something ('we need', 'we are looking for') or a person or a requirement "
                      "noun ends it first. A 'we' after the candidate ('you will help us ... as "
                      "we build') and 'kami' after a preposition ('bersama kami') are kept. "
                      "Whole employer, benefit or culture sentences are left to the sentence "
                      "filter (zoning); this rule removes only phrases.",
    "purpose_clause": "A purpose or goal clause ('to ...' after a finished phrase, 'in order "
                      "to', 'so that', 'while', 'untuk', 'agar', 'guna' before a verb) opens no "
                      "hard-skill span when its verb names an outcome (support, deliver, "
                      "improve, maintain) and every item of its object is a generic outcome "
                      "(decision-making, quality, standards, solutions, customers, on time, "
                      "faster), or its verb makes something (build, create, develop) and every "
                      "item is an outcome no technical work produces (value, impact, a fairer "
                      "world): the head of its noun phrase decides (of the last, when 'and' "
                      "joins several: 'to support analytics and reporting needs'), and a "
                      "second action in the clause is read on its own ('to deliver features "
                      "and serve enterprise customers' stays), since the clause says why "
                      "('Tune queries to improve database performance': the why is trailing "
                      "context, C4; a name such as 'Value at Risk' is no outcome; an item of "
                      "work, 'to build data pipelines', keeps the phrase; C6). 'while', "
                      "'so that' and 'agar' end the object in front of them, and so does 'to' "
                      "followed by a verb of a closed list the lexicon lacks (ensure, identify, "
                      "track, ...) once the object has two words besides function words "
                      "('Develop tools to track orders' keeps the infinitive that says what the "
                      "tools are).",
    "generic_outcome": "A verb of outcome or making whose object is a pure outcome (value, "
                       "impact, results, outcomes, growth, success, the future, a difference) "
                       "names no technical work and opens no hard-skill span wherever it "
                       "stands (convention C6: 'add value to the business'). Every item of the "
                       "object must be one. An abstract outcome (value, impact, outcomes, the "
                       "future, a difference) is one whatever noun stands in front of it "
                       "('improve patient outcomes'); a concrete one (results, life, world, "
                       "growth, change) only with nothing but degree, quality or other outcome "
                       "words in front: 'improve search results', 'improve battery life' stay. "
                       "A name is no outcome ('Value at Risk models').",
    "relational":"Building or keeping relationships, trust, rapport, consensus or "
                  "collaboration, building, leading or supporting a team, and developing "
                  "other people's skills or growth are soft skills (SS, convention C5); "
                  "growing one's own skills, career or expertise ('develop your skills', "
                  "'professional development') is no skill of the job and gets no span. Every "
                  "item of the object must be such (section 5 asks for SH before SS: 'improve "
                  "payment security and customer trust' stays SH); work done for a team "
                  "('support the team in month-end reporting'), a relationship of data or "
                  "systems ('relationships between tables') and the skills of an artefact "
                  "('custom Alexa skills') stay as they were.",
    "activity_noun_knowledge": "An activity noun that modifies a knowledge head, alone or "
                               "beside another modifier ('programming languages', 'programming "
                               "language(s)', 'programming or scripting languages', "
                               "'scripting/programming language', 'bahasa pemrograman', "
                               "'bahasa programming', 'dasar pemrograman'), is part of a "
                               "knowledge phrase (KN) and forms no hard-skill span (rules "
                               "7.1, 7.9).",
    "activity_noun_modifiers": "An activity noun keeps the words in front of it that change "
                               "its meaning ('server-side programming', 'functional "
                               "programming', 'low level programming'; in Indonesian the words "
                               "after it, 'pemrograman web'), but not an evaluative, degree, "
                               "manner or quantity word, an adverb, the particle of a phrasal "
                               "verb ('carry out'), a preposition, a verb or a technology name "
                               "(rule 6.4).",
    "verb_form_noun": "A verb form that begins a compound noun ending there ('test cases', "
                      "'release notes', 'training data', 'operating systems': punctuation, a "
                      "function word, a preposition or a finite verb follows, not another noun) "
                      "or is the subject of its clause ('Training is offered on site') names a "
                      "thing, not an action, and opens no verb-led span; before another noun "
                      "('Test data loaders') it stays a verb as in v2. When the compound "
                      "itself names an action ('test automation', 'release management', "
                      "'design reviews') it is an activity noun, a hard skill of its own words "
                      "only (prompt v1). An object that goes on past such a compound stops at "
                      "a second action ('and conduct ...') or a list item that lost its "
                      "punctuation.",
    "quality_words": "The comma list of quality words in front of an object (v2) also knows "
                     "the quality words the trace found missing (detailed, comprehensive, "
                     "intelligent, usable, ...) and reads past an article ('maintain a "
                     "stable, secure environment').",
    "shared_activity_head": "Modifiers joined by 'and'/'or' before one activity noun share it "
                            "('Perform unit and integration testing' is one phrase, not "
                            "'Perform unit').",
}

# (a) employer voice --------------------------------------------------------
EMPLOYER_SUBJECTS = frozenset({"we", "we're", "we've", "we'll", "we'd", "kami", "kita"})
# words that may stand between a subject and its verb: auxiliaries, "to", verbs of
# intent and aspiration ("we strive to create", "kami berupaya membangun")
SUBJECT_LINK = frozenset({
    "to", "is", "are", "am", "was", "were", "be", "been", "being", "will", "would", "can",
    "could", "shall", "should", "may", "might", "must", "do", "does", "did", "have", "has",
    "had", "also", "always", "still", "now", "then", "together", "all", "both", "just", "only",
    "even", "already", "further", "help", "helps", "helping", "continue", "continues", "strive",
    "strives", "striving", "aim", "aims", "aiming", "seek", "seeks", "want", "wants", "need",
    "needs", "love", "loves", "plan", "plans", "intend", "intends", "hope", "try", "tries",
    "work", "works", "exist", "exists", "looking", "committed", "dedicated", "driven",
    "devoted", "determined", "proud", "excited", "thrilled", "here", "akan", "sedang", "telah",
    "sudah", "terus", "selalu", "juga", "untuk", "ingin", "bisa", "dapat", "mampu", "siap",
    "berkomitmen", "berdedikasi", "bertujuan", "berupaya", "berusaha", "membantu", "bekerja"})
# a finite link: "our <noun>" counts as the subject only across one of these
# ("our team will build", "our goal is to build"; not "with our teams to define")
FINITE_LINK = frozenset({
    "is", "are", "am", "was", "were", "will", "would", "can", "could", "shall", "should",
    "may", "might", "must", "do", "does", "did", "have", "has", "had", "help", "helps",
    "continue", "continues", "strive", "strives", "aim", "aims", "seek", "seeks", "want",
    "wants", "need", "needs", "love", "loves", "plan", "plans", "intend", "intends", "hope",
    "try", "tries", "work", "works", "exist", "exists", "akan", "sedang", "telah", "sudah",
    "ingin", "bisa", "dapat", "mampu", "siap", "berkomitmen", "berdedikasi", "bertujuan",
    "berupaya", "berusaha", "membantu", "bekerja"})
# "<X> is committed to building ...": an aspiration adjective after is/are ...
ASPIRATION_LINK = frozenset({"committed", "dedicated", "driven", "devoted", "determined",
                             "proud", "excited", "thrilled"})
# ... or an aspiration verb in the third person, with a subject in front of it
ASPIRATION_VERBS = frozenset({"strives", "aims", "seeks", "exists", "berkomitmen",
                              "berdedikasi", "bertujuan", "berupaya", "berusaha"})
# "we help you design ...": the "you" of a helping verb is not the subject
HELP_VERBS = frozenset({"help", "helps", "helping", "enable", "enables", "let", "lets",
                        "membantu"})
# a subject that is the candidate or the role, not the employer ("This role exists to
# build ..." states the duty of the role)
NOT_EMPLOYER = frozenset({"you", "you're", "you'll", "you've", "anda", "kamu", "i", "i'm",
                          "candidate", "candidates", "applicant", "applicants", "person",
                          "individual", "someone", "somebody", "who", "which", "that", "yang",
                          "role", "roles", "position", "positions", "job", "jobs", "opening",
                          "vacancy", "posisi", "peran", "jabatan", "lowongan"})
# the candidate as a subject earlier in the sentence makes a later "we" the team the
# candidate joins ("You will contribute to how we evaluate our models"), not the employer
CANDIDATE_SUBJECTS = frozenset({"you", "you're", "you'll", "you've", "anda", "kamu"})
# The clause of an employer subject also holds activity nouns that name the employer's
# business, not a requirement ("We specialise in mobile app development", "Our team has a
# tradition of pair programming", "Kami bergerak di bidang pengembangan aplikasi"; review of
# e0-rules-v3). The clause is read from the verb after the subject to the end of the
# clause, and not at all when that verb (or a word linking it to the subject) requires,
# seeks or wants something: its object is then the candidate's requirement ("we need",
# "we are looking for", "we value", "kami mencari"). Base forms; their -s/-ing/-ed forms
# count too.
REQUIRE_VERBS = frozenset({
    "require", "need", "expect", "want", "look", "seek", "search", "hire", "recruit", "value",
    "prefer", "welcome", "encourage", "invite", "ask", "consider", "see", "hear", "find",
    "meet", "love", "hope", "wish", "like", "appreciate", "rely", "count", "open", "accept",
    "mencari", "membutuhkan", "memerlukan", "mengharapkan", "menginginkan", "mengundang",
    "membuka", "merekrut", "menerima", "menyambut", "mengutamakan"})
# ... and the clause ends at a word for a person (what follows describes the candidate: "We
# are a team of engineers doing backend development"), at a requirement noun ("we would
# like to see experience in ..."), at a new subject or a conditional
PERSON_WORDS = frozenset({
    "individual", "individuals", "professional", "professionals", "talent", "talents",
    "candidate", "candidates", "applicant", "applicants", "person", "people", "someone",
    "somebody", "anyone", "hire", "hires", "graduate", "graduates", "teammate", "teammates",
    "colleague", "colleagues", "member", "members", "kandidat", "pelamar", "seseorang",
    "orang", "lulusan", "talenta"})
REQUIREMENT_NOUNS = frozenset({
    "experience", "experiences", "skills", "skill", "expertise", "background", "knowledge",
    "proficiency", "familiarity", "understanding", "ability", "abilities", "requirement",
    "requirements", "qualification", "qualifications", "pengalaman", "kemampuan", "keahlian",
    "pengetahuan", "pemahaman", "kualifikasi", "persyaratan"})
CLAUSE_OPENERS = frozenset({"if", "when", "whether", "who", "whom", "jika", "apabila", "bila",
                            "kalau", "we", "you", "they", "i", "kami", "kita", "anda", "kamu"})
# verbs that state what a business does, read as the finite verb after "our <noun>" ("Our
# company focuses on ...", "Our studio specialises in ...")
EMPLOYER_VERBS = frozenset({"focus", "specialise", "specialize", "offer", "serve", "operate",
                            "partner", "power", "believe", "combine", "work", "practise",
                            "practice", "invest", "spend", "strive", "solve", "empower",
                            "help", "build", "develop", "create", "deliver", "design", "run"})
# Indonesian "kami"/"kita" after one of these is "us", an object ("bersama kami", "dengan
# tim kami"), not the subject "we"
OBJECT_PREPS = frozenset({"dengan", "bersama", "untuk", "kepada", "bagi", "pada", "dari", "di",
                          "ke", "oleh", "antara", "tentang"})
# words ending in -ly that are not adverbs
_LY_NOUNS = frozenset({"family", "supply", "apply", "reply", "assembly", "rally", "italy",
                       "july", "anomaly", "monopoly", "ally", "bully", "jelly", "belly"})

# (b) purpose and goal clauses ---------------------------------------------------
# the verbs of the lexicon that name a result rather than a technical act
OUTCOME_VERBS = frozenset({"support", "deliver", "improve", "maintain", "memelihara"})
# verbs of making take part only with an outcome that no technical work produces
# ("... to build a fairer world", "a chance to create impact"); "to build solutions" or "to
# develop products" stay, since a product can be work (trace case 8)
CREATION_VERBS = frozenset({"build", "create", "develop", "membangun", "membuat",
                            "mengembangkan"})
CREATION_OUTCOMES = frozenset({"value", "values", "impact", "impacts", "world", "future",
                               "futures", "lives", "life", "difference", "success", "growth",
                               "change", "outcomes", "results", "opportunities", "legacy",
                               "nilai", "dampak", "dunia", "perubahan", "kesuksesan",
                               "pertumbuhan"})
# the outcomes among them that are abstract: no noun in front makes them a thing that is
# worked on ("patient outcomes", "client impact", "a multi-genre future"), unlike "test
# results", "battery life" or "a game world" (fix of the review repair: requiring only
# degree words in front of every outcome had brought back 11 slogans per 30,000 sentences)
ABSTRACT_OUTCOMES = frozenset({"value", "values", "impact", "impacts", "future", "futures",
                               "difference", "outcomes", "legacy", "nilai", "dampak"})
# words that take an infinitive as their complement: "ability to deliver" is a skill
INFINITIVE_TAKERS = frozenset({
    "ability", "abilities", "able", "unable", "capable", "capability", "capacity", "required",
    "require", "requires", "requirement", "need", "needs", "needed", "want", "wants", "wanted",
    "expected", "expect", "expects", "responsible", "responsibility", "how", "what", "where",
    "when", "experience", "experienced", "willing", "willingness", "eager", "eagerness",
    "ready", "readiness", "asked", "tasked", "trained", "hired", "chance", "is", "are", "be",
    "been", "was", "were", "will", "would", "should", "must", "can", "could", "you",
    "yourself", "someone", "somebody", "candidate", "candidates", "person", "individual",
    "professional", "professionals", "and", "or", "mampu", "kemampuan", "jawab", "bertugas",
    "dibutuhkan", "diharapkan", "harus", "wajib", "siap", "bersedia", "dapat", "bisa", "akan",
    "diminta", "mau"})
GOAL_OPENERS = frozenset({"while", "whilst", "sambil", "seraya"})
# a purpose infinitive whose verb the lexicon lacks ends a hard-skill object only after
# this many words of object (not function words): a lone noun is often specified by the
# infinitive ("tools to detect anomalies")
MIN_OBJECT_WORDS_BEFORE_PURPOSE = 2
PURPOSE_CONJ = frozenset({"agar", "supaya", "sehingga", "guna", "demi"})
# heads of a generic outcome: a business outcome, a quality goal, a time, a whom,
# a generic product of work (convention C6: "a generic business outcome ... gets no span")
GENERIC_OUTCOMES = frozenset({
    "business", "businesses", "operations", "growth", "success", "goals", "goal", "objectives",
    "objective", "needs", "need", "priorities", "strategy", "strategies", "initiatives",
    "initiative", "efforts", "mission", "vision", "value", "values", "outcomes", "outcome",
    "results", "result", "impact", "benefits", "excellence", "expectations", "satisfaction",
    "decision-making", "decisions", "decision", "insights", "requirements", "opportunities",
    "transformation", "innovation", "change", "continuity", "advantage", "edge", "market",
    "markets", "revenue", "sales", "profitability", "costs",
    "standards", "standard", "quality", "efficiency", "productivity", "velocity", "speed",
    "agility", "performance", "reliability", "availability", "stability", "scalability",
    "security", "compliance", "accuracy", "visibility", "consistency", "resilience", "uptime",
    "safety", "integrity", "functionality", "usability", "experience", "experiences",
    "governance", "accountability", "alignment", "clarity", "transparency", "momentum",
    "flexibility", "focus",
    "time", "schedule", "schedules", "timelines", "deadlines",
    # an object that names only a degree is an outcome ("... so that teams deliver faster")
    "faster", "quicker", "sooner", "better", "smarter",
    "customers", "customer", "clients", "client", "users", "user", "stakeholders", "partners",
    "team", "teams", "people", "employees", "colleagues", "organization", "organisation",
    "organizations", "organisations", "company", "companies", "enterprise", "enterprises",
    "community", "communities", "society", "world", "future", "lives",
    "solutions", "solution", "projects", "project", "products", "product", "service", "work",
    "activities", "processes", "process",
    "it", "them", "this", "these", "those", "everything",
    "bisnis", "operasional", "pertumbuhan", "keputusan", "tujuan", "target", "nilai",
    "kebutuhan", "kualitas", "mutu", "standar", "kinerja", "efisiensi", "produktivitas",
    "kepuasan", "pelanggan", "klien", "pengguna", "tim", "perusahaan", "organisasi", "solusi",
    "proyek", "layanan"})
# prepositions: the head of an object is its last word before the first of these
HEAD_PREPS = frozenset({
    "with", "across", "between", "among", "amongst", "within", "of", "to", "for", "in", "on",
    "at", "through", "by", "from", "into", "as", "via", "toward", "towards", "throughout",
    "around", "over", "under", "onto", "upon", "against", "about", "including", "like",
    "dengan", "antar", "antara", "di", "ke", "dari", "untuk", "dalam", "bersama", "terhadap",
    "pada", "yang", "seperti"})
# an object is read item by item (review of e0-rules-v3): its items are split at "and",
# "or" and commas in front of its first preposition (a complement after a preposition
# belongs to the item in front of it), and before a determiner that follows a word of the
# item, which starts a new noun phrase ("the dashboards our leaders trust": the item is
# "the dashboards")
NP_STARTERS = frozenset({"the", "a", "an", "our", "your", "their", "its", "his", "her", "my",
                         "this", "these", "those"})
# words in front of an outcome noun that leave it a pure outcome: degree and evaluation words
# ("measurable results", "lasting value", "high standards"); any other word in front of it,
# a noun above all, names a thing that is worked on ("search results", "battery life", "test
# results", "database performance"): then the object is no pure outcome
OUTCOME_QUALIFIERS = frozenset({
    "measurable", "tangible", "real", "positive", "lasting", "long-term", "long-lasting",
    "sustainable", "sustained", "significant", "maximum", "maximal", "superior", "greatest",
    "biggest", "big", "bigger", "huge", "massive", "true", "genuine", "direct", "high",
    "higher", "highest", "great", "greater", "incredible", "amazing", "outstanding",
    "exceptional", "extraordinary", "unparalleled", "unmatched", "optimal", "optimum",
    "overall", "shared", "mutual", "collective", "global", "social", "societal", "economic",
    "financial", "commercial", "strategic", "operational", "organizational", "organisational",
    "continued", "ongoing", "better", "brighter", "fairer", "safer", "healthier", "greener",
    "digital", "maximized", "maximised", "improved", "increased", "enhanced", "superb",
    "nyata", "positif", "maksimal", "optimal", "berkelanjutan", "terbaik", "lebih"})

# (c) relationships, teams, self-development ---------------------------------------
RELATIONAL_HEADS = frozenset({
    "relationship", "relationships", "rapport", "trust", "consensus", "partnership",
    "partnerships", "alliance", "alliances", "collaboration", "collaborations", "teamwork",
    "camaraderie", "goodwill", "credibility", "hubungan", "relasi", "kemitraan",
    "kepercayaan", "kerjasama", "kolaborasi"})
RELATIONAL_VERBS = frozenset({"build", "develop", "maintain", "create", "improve", "support",
                              "facilitate", "deliver", "membangun", "mengembangkan",
                              "memelihara"})
# a technical word in front of the head (or, in Indonesian, after it), or as the head of
# its complement ("relationships between tables", "relasi antar tabel", "consensus across
# distributed nodes"), makes it a data or system relationship, not a relationship
TECHNICAL_RELATION = frozenset({"entity", "entities", "data", "table", "tables", "database",
                                "databases", "object", "objects", "class", "classes", "model",
                                "models", "schema", "schemas", "key", "keys", "foreign",
                                "graph", "graphs", "many-to-many", "one-to-many",
                                "parent-child", "node", "nodes", "record", "records", "field",
                                "fields", "column", "columns", "row", "rows", "service",
                                "services", "microservices", "system", "systems", "component",
                                "components", "module", "modules", "dataset", "datasets",
                                "variable", "variables", "replicas", "replica",
                                "tabel", "entitas", "objek", "kelas", "basis", "sistem",
                                "relasional"})
# prepositions that open the complement of a relationship word
RELATION_PREPS = frozenset({"between", "among", "amongst", "across", "within", "of", "antar",
                            "antara"})
PEOPLE_HEADS = frozenset({"team", "teams", "talent", "people", "staff", "colleagues", "peers",
                          "juniors", "others", "members", "teammates", "mentees", "tim",
                          "anggota", "rekan", "talenta", "karyawan", "staf", "pegawai",
                          "personel", "bawahan", "sdm"})
# a person's possessive in front of a capacity word makes it that person's capacity, also
# when a technology follows ("develop your skills for a cloud certificate")
PERSON_POSSESSIVES = frozenset({"your", "their", "his", "her", "my", "our", "own", "anda",
                                "kamu"})
# "<career / professional / personal> growth": the growth of a person, like the "<x>
# development" suffix below
GROWTH_HEADS = frozenset({"growth", "development", "progression", "advancement"})
PEOPLE_VERBS = frozenset({"build", "develop", "grow", "lead", "train", "coach", "mentor",
                          "scale", "support", "create", "membangun", "mengembangkan"})
# a verb of service: with a team followed by "with / on / in ..." it names the work done
# for the team, which stays as it was
WORK_FOR_VERBS = frozenset({"support"})
ID_SELF_DEV_HEADS = frozenset({"keterampilan", "karier", "karir", "diri", "potensi",
                               "keahlian", "kompetensi"})
SELF_DEV_HEADS = frozenset({
    "skills", "skill", "skillset", "skillsets", "career", "careers", "mindset", "expertise",
    "knowledge", "talents", "competencies"}) | ID_SELF_DEV_HEADS
# ... and only with a verb of growth: "apply your expertise", "integrate plugins and skills"
# are not self-development
SELF_DEV_VERBS = frozenset({"develop", "build", "grow", "improve", "maintain", "enhance",
                            "expand", "broaden", "deepen", "sharpen", "strengthen", "upgrade",
                            "advance", "keep", "gain", "acquire", "mengembangkan", "membangun",
                            "memelihara", "meningkatkan"})
# at most this many words between the verb and the capacity word ("develop new technical
# skills"); a longer object is about something else ("develop ... mobile applications
# Expertise in Swift" has lost a bullet boundary)
MAX_SELF_DEV_OBJECT = 4
# a reflexive is the object only as its first word ("develop yourself"); after a noun it
# is emphatic ("build the parser yourself")
REFLEXIVES = frozenset({"yourself", "yourselves", "myself", "themselves", "himself", "herself",
                        "ourselves"})
# "<x> development" where x names a person's own growth or the growth of people
SELF_DEV_MODIFIERS = frozenset({"professional", "personal", "career", "careers", "self", "own",
                                "individual", "skill", "skills"})
TEAM_DEV_MODIFIERS = frozenset({"team", "teams", "talent", "people", "staff", "leadership",
                                "employee", "employees", "member", "members"})

# (d) activity nouns -------------------------------------------------------------
# a knowledge head after an English activity noun: "programming languages"; or the
# head of a generic technology group (7.9): "debugging tools", "testing frameworks",
# "application programming interface"
ACTIVITY_KNOWLEDGE_HEADS = frozenset({"language", "languages", "concept", "concepts",
                                      "principle", "principles", "fundamental",
                                      "fundamentals", "basics", "paradigm", "paradigms",
                                      "theory", "theories", "logic", "foundations",
                                      "interface", "interfaces", "tool", "tools", "framework",
                                      "frameworks", "technique", "techniques", "methodology",
                                      "methodologies", "method", "methods", "library",
                                      "libraries"})
# a knowledge head before an Indonesian one: "bahasa pemrograman", "dasar pemrograman"
ID_KNOWLEDGE_HEADS = frozenset({"bahasa", "dasar", "dasar-dasar", "konsep", "logika",
                                "prinsip", "teori", "paradigma", "metodologi", "fundamental"})
# after one of these nouns "dasar" is their adjective, "basic", not the noun "basics":
# "kemampuan dasar pemrograman" is a basic ability in programming
ID_ABILITY_NOUNS = frozenset({"kemampuan", "pengetahuan", "pemahaman", "keterampilan",
                              "keahlian", "kompetensi", "ilmu", "skill"})
# an Indonesian deverbal noun, pe(N)-...-an ("pemrograman", "pengujian")
_ID_NOUN = re.compile(r"^pe[a-z]{3,}an$")
# Indonesian words that mark a sentence as Indonesian (then an English activity noun in
# it takes no English modifiers in front of it: "Keahlian programming")
ID_FUNCTION = frozenset({"dan", "yang", "untuk", "dengan", "pada", "dalam", "serta", "atau",
                         "di", "ke", "dari", "adalah", "memiliki", "mampu", "menguasai"})
# Indonesian words after a noun that are not its modifiers
ID_NOT_MODIFIER = frozenset({"lainnya", "lain", "lebih", "sangat", "cukup", "juga", "akan",
                             "sudah", "telah", "menjadi", "merupakan", "diutamakan", "minimal",
                             "maksimal", "wajib", "dll", "dsb", "tertentu", "apapun", "apa",
                             "seperti", "tersebut", "ini", "itu"})
# verbs missing from the lexicon that stand in front of an activity noun
# ("Conduct parser code reviews", "execute manual testing"): not modifiers
NON_LEXICON_VERBS = frozenset({
    "conduct", "execute", "reduce", "participate", "drive", "own", "run", "do", "handle",
    "manage", "oversee", "provide", "enable", "ensure", "use", "utilize", "utilise",
    "leverage", "practice", "practise", "promote", "champion", "embrace", "follow", "adopt",
    "introduce", "establish", "enforce", "include", "involve", "require", "need", "join",
    "learn", "teach", "assist", "contribute", "complete", "carry", "undertake", "plan",
    "prepare", "guide", "master", "know", "understand", "enjoy", "love", "like", "want",
    "lead", "mentor", "coach", "perform", "apply", "approach",
    # imperatives that open a duty bullet ("Spearhead parser debugging")
    "spearhead", "solve", "enhance", "accelerate", "streamline", "strengthen", "tackle",
    "boost", "expand", "extend", "standardize", "standardise", "simplify", "modernize",
    "modernise", "resolve", "investigate", "identify", "diagnose", "fix", "demonstrate",
    "gain", "acquire", "bring", "take", "make", "give", "get", "keep", "help", "speed",
    "elevate", "advance", "embed", "instill", "uphold", "encourage", "foster", "mature",
    # verbs that open a purpose infinitive ("... to share", "... to keep")
    "share", "achieve", "meet", "allow", "find", "reach", "align", "comply",
    "minimize", "minimise", "maximize", "maximise", "prevent", "protect", "detect",
    "verify", "validate", "measure", "track", "capture", "gather", "collect", "inform",
    "empower", "unlock", "accommodate", "address", "assess",
    # a second action after "and" ("Review processes and recommend changes")
    "recommend", "propose"})
# words in front of an activity noun that are no modifier of it: prepositions and
# wh-words ("besides manual testing", "days where manual testing"), section headers
# ("Requirements Programming ...")
NOT_ACTIVITY_MODIFIER = frozenset({
    "alongside", "besides", "beyond", "despite", "except", "per", "versus", "vs", "via",
    "where", "when", "while", "whilst", "which", "what", "how", "why", "whose", "whether",
    "qualifications", "qualification", "requirements", "requirement", "responsibilities",
    "duties", "tasks", "competencies", "skillset", "comfort", "comfortable", "interest",
    "interests", "passion", "kualifikasi", "persyaratan", "tanggung", "jawab",
    # the particle of a phrasal verb ("carry out regression testing", "set up code review")
    "out", "up", "off", "down", "back", "away"})
# words in front of an activity noun that do not change what the work is
EVALUATIVE = frozenset({
    "good", "great", "strong", "excellent", "solid", "proven", "extensive", "deep", "basic",
    "advanced", "sound", "thorough", "rigorous", "effective", "efficient", "clean", "careful",
    "constructive", "regular", "frequent", "ongoing", "continuous", "daily", "weekly", "timely",
    "hands-on", "practical", "professional", "commercial", "demonstrated", "demonstrable",
    "proficient", "competent", "fluent", "expert", "expert-level", "intermediate", "junior",
    "senior", "previous", "prior", "relevant", "modern", "latest", "current", "standard",
    "typical", "mainstream", "popular", "common", "major", "key", "main", "core", "various",
    "different", "multiple", "several", "many", "some", "more", "most", "one", "two", "three",
    "four", "five", "additional", "similar", "related", "specific", "certain", "own", "quality",
    "high-quality", "robust", "reliable", "best", "better", "broad", "wide", "keen",
    "outstanding", "exceptional", "working", "real-world", "day-to-day", "formal", "informal",
    "independent", "active", "years", "year", "months", "month", "experience", "skills",
    "skill", "knowledge", "expertise", "background", "proficiency", "understanding",
    "familiarity", "exposure", "level", "plus", "foundation", "than", "six", "seven", "eight",
    "nine", "ten", "twenty", "dozen", "least", "minimum", "maximum", "deeper", "stronger",
    "broader", "greater", "wider", "comprehensive", "insightful", "assigned", "detailed",
    "systematic", "methodical", "proactive", "quarterly", "monthly", "annual", "periodic",
    "routine", "occasional", "technical", "meaningful", "valuable", "would", "could", "should",
    "might", "may", "must", "shall", "and/or", "or/and",
    # degree and manner words that say how well or how much, not what the work is
    # ("equivalent programming experience", "rapid debugging", "complex debugging")
    "equivalent", "preferred", "contemporary", "rapid", "quick", "quicker", "fast", "faster",
    "general", "necessary", "normal", "immediate", "helpful", "consistent", "targeted",
    "high-standard", "in-depth", "deep-dive", "intricate", "complex", "flexible", "used",
    "required", "desired", "desirable", "applicable", "appropriate", "sufficient", "adequate",
    "significant", "considerable", "substantial", "recent", "successful", "thoughtful",
    "written",
    "le", "la", "les", "de", "des", "du", "et", "un", "une", "der", "die", "das", "und",
    "dasar", "lanjut", "lanjutan", "menengah", "baik", "kuat", "tinggi"})
# one meaning-changing modifier written as two words, one of which is evaluative on its
# own ("general", "level"): "general purpose programming languages" must not become
# "purpose programming languages", nor "low level programming" bare "programming" (6.4)
COMPOUND_MODIFIERS = frozenset({"general purpose", "high level", "low level", "system level",
                                "systems level", "kernel level"})

# (e) verb forms that begin a compound noun ------------------------------------------
# a verb form directly followed by one of its nouns names a thing ("test cases")
VERB_NOUN_COMPOUNDS = {
    "test": frozenset({"case", "cases", "scenario", "scenarios", "plan", "plans", "script",
                       "scripts", "suite", "suites", "data", "result", "results", "report",
                       "reports", "strategy", "strategies", "automation", "planning",
                       "coverage", "environment", "environments", "execution", "framework",
                       "frameworks", "tool", "tools", "harness", "harnesses", "driven",
                       "engineer", "engineers", "documentation", "artifacts", "artefacts",
                       "procedures", "management", "phase", "phases", "cycle", "cycles"}),
    "testing": frozenset({"framework", "frameworks", "tool", "tools", "strategy", "strategies",
                          "methodologies", "methodology", "practices", "techniques",
                          "environment", "environments", "process", "processes", "standards",
                          "phase", "phases", "cycle", "cycles", "team", "teams",
                          "procedures"}),
    "release": frozenset({"note", "notes", "readiness", "management", "cycle", "cycles",
                          "process", "processes", "schedule", "schedules", "train", "trains",
                          "candidate", "candidates", "pipeline", "pipelines", "planning",
                          "plan", "plans", "engineer", "engineers", "cadence", "branch",
                          "branches", "quality", "documentation"}),
    "training": frozenset({"data", "dataset", "datasets", "set", "sets", "manual", "manuals",
                           "material", "materials", "session", "sessions", "program",
                           "programs", "programme", "programmes", "course", "courses",
                           "budget", "budgets", "module", "modules", "opportunities", "plan",
                           "plans", "pipeline", "pipelines", "run", "runs", "job", "jobs",
                           "schedule", "schedules", "documentation", "content", "videos",
                           "workshops", "needs", "records", "provided"}),
    "building": frozenset({"code", "codes", "block", "blocks", "permit", "permits",
                           "management", "maintenance", "inspections", "regulations",
                           "materials"}),
    "operating": frozenset({"system", "systems", "procedure", "procedures", "model", "models",
                            "costs", "expenses", "budget", "income", "profit", "rhythm",
                            "cadence", "hours"}),
    "monitoring": frozenset({"tool", "tools", "dashboard", "dashboards", "solution",
                             "solutions", "platform", "platforms", "stack", "stacks",
                             "framework", "frameworks", "software", "agent", "agents"}),
    "design": frozenset({"document", "documents", "doc", "docs", "spec", "specs",
                         "specification", "specifications", "review", "reviews", "decision",
                         "decisions", "token", "tokens", "file", "files", "guidelines",
                         "thinking"}),
    "document": frozenset({"management", "control", "controls", "storage", "processing",
                           "repository", "repositories"}),
    "review": frozenset({"process", "processes", "cycle", "cycles", "meeting", "meetings",
                         "board", "boards", "session", "sessions", "comments"}),
    "research": frozenset({"paper", "papers", "findings", "institution", "institutions", "lab",
                           "labs", "publications", "interests", "background", "community",
                           "group", "groups", "scientist", "scientists", "assistant",
                           "assistants", "engineer", "engineers", "team", "teams", "topics",
                           "areas", "questions", "methods"}),
    "support": frozenset({"ticket", "tickets", "desk"}),
    "debugging": frozenset({"tool", "tools", "technique", "techniques", "session",
                            "sessions"}),
    "profiling": frozenset({"tool", "tools"}),
    "secure": frozenset({"coding", "development", "practices"}),
}
# ... and those of the compounds above that themselves name an action: an activity noun
# (prompt v1: "an activity noun that itself names a technical action is SH even
# without a verb"), kept as a hard skill of its own words where v2 read its first word
# as a verb ("Test automation with a browser driver" -> "Test automation")
VERB_FORM_ACTIVITIES = {
    "test": frozenset({"automation", "planning", "management", "execution"}),
    "release": frozenset({"management", "planning"}),
    "design": frozenset({"review", "reviews"}),
    "document": frozenset({"management", "processing", "control"}),
    "secure": frozenset({"coding", "development"}),
}
# a verb form followed by one of these is the subject of its clause ("Testing is ...")
FINITE_AFTER = frozenset({"is", "are", "was", "were", "will", "would", "has", "have", "had",
                          "can", "could", "may", "might", "must", "should", "shall", "does",
                          "isn't", "aren't", "wasn't", "won't", "can't", "cannot"})

# (f) more quality words ------------------------------------------------------------
# the trace's missing words (detailed, comprehensive, intelligent, usable, lasting,
# convenient, observable) and the quality words that ended cut phrases in a sample
# of 30,000 sentences of run e0_pool_all_v9
QUALITY_ADDED_V3 = frozenset({
    "detailed", "comprehensive", "intelligent", "usable", "lasting", "convenient",
    "observable", "structured", "practical", "thoughtful", "valuable", "distinctive",
    "attractive", "repeatable", "reproducible", "standardized", "standardised", "event-driven",
    "opinionated", "parameterized", "parameterised", "integrated", "effective", "cutting-edge",
    "leading-edge", "state-of-the-art", "self-contained", "autonomous", "actionable",
    "sophisticated", "cloud-based", "production-quality", "impactful", "best-in-class",
    "world-class", "composable", "iterative", "high-volume", "high-availability",
    "high-concurrency", "high-throughput", "auditable", "well-defined", "well-organized",
    "well-organised", "well-engineered", "well-crafted", "accurate", "precise", "timely",
    "on-time", "predictable", "trustworthy", "multi-region", "empathetic", "thorough",
    "rigorous", "insightful", "meaningful", "compelling", "exceptional", "high-performant",
    "personalized", "personalised", "immersive", "streamlined", "unified"})
QUALITY_MODIFIERS_V3 = frozenset(QUALITY_MODIFIERS) | QUALITY_ADDED_V3
DETERMINERS = frozenset({"a", "an", "the"})


def _rule_lists_sha256() -> str:
    """Identity of the rules' own word lists, patterns and limits (the lexicon has its own
    hash), so a run can be tied to the exact lists: every upper-case module constant that
    is a set, a tuple, a dict of sets, a number, a string or a regular expression."""
    blob: dict = {}
    for name, value in globals().items():
        if not name.isupper() or name == "RULE_LISTS_SHA256":
            continue
        if isinstance(value, (set, frozenset, tuple)):
            blob[name] = sorted(value)
        elif isinstance(value, dict) and value and all(isinstance(v, (set, frozenset))
                                                       for v in value.values()):
            blob[name] = {k: sorted(v) for k, v in value.items()}   # VERB_NOUN_COMPOUNDS, ...
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            blob[name] = value
        elif isinstance(value, str):
            blob[name] = value                      # RULES_VERSION, _OPEN, _CLOSE
        elif isinstance(value, re.Pattern):
            blob[name] = [value.pattern, value.flags]   # _ID_VERB, _ID_NOUN, _VERSION, ...
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode("utf-8")).hexdigest()


def _plain(word: str) -> str:
    return word.replace("‑", "-").replace("‐", "-")


def _stems(word: str) -> list[str]:
    """The word and the base forms it can be an -s, -ing or -ed form of ("seeks", "looking",
    "valued", "sharing", "planning")."""
    w = _plain(word)
    stems = [w]
    if w.endswith("ies") or w.endswith("ied"):
        stems.append(w[:-3] + "y")
    if w.endswith("es"):
        stems.append(w[:-2])
    if w.endswith("s"):
        stems.append(w[:-1])
    for suffix in ("ing", "ed"):
        if w.endswith(suffix) and len(w) > len(suffix) + 2:
            stem = w[:-len(suffix)]
            stems += [stem, stem + "e"]
            if len(stem) > 2 and stem[-1] == stem[-2]:
                stems.append(stem[:-1])           # "planning", "planned"
    return stems


def _form_of(word: str, verbs: frozenset) -> bool:
    """Is `word` one of these base-form verbs or its -s, -ing or -ed form?"""
    return any(s in verbs for s in _stems(word))


def _base_in(word: str, verbs: frozenset) -> str:
    """The base form among `verbs` that `word` is a form of ("" when none)."""
    return next((s for s in _stems(word) if s in verbs), "")


def _norm_term(text: str) -> str:
    """'Object Oriented Programming' and 'object-oriented programming' alike."""
    return " ".join(re.split(r"[\s\-]+", _plain(text.lower()))).strip()


_TOKEN = re.compile(r"\S+")
_OPEN = "([{\"'“‘"
_CLOSE = ".,;:!?)]}\"'”’"
_CLAUSE_END = set(".;:!?")
_VERSION = re.compile(r"\s+v?\d+(?:\.\d+)*\+?(?![A-Za-z0-9])"
                      r"(?!\s*\+?\s*(?:years?|yrs?|tahun|bulan|months?)\b)", re.I)
_PAREN = re.compile(r"\s*\(([A-Za-z0-9.+#/\- ]{1,40})\)")


@dataclass
class Tok:
    start: int
    end: int
    low: str
    punct: bool = False            # a bullet or dash on its own
    opens: bool = False            # had an opening bracket before it
    trail: str = ""                # closing punctuation stripped from its end

    @property
    def breaks(self) -> bool:
        return bool(self.trail) and any(c in ".,;:!?)" for c in self.trail)

    @property
    def ends_clause(self) -> bool:
        return any(c in _CLAUSE_END for c in self.trail)


def tokenize(sentence: str) -> list[Tok]:
    toks = []
    for m in _TOKEN.finditer(sentence):
        s, e = m.span()
        opens = False
        while s < e and sentence[s] in _OPEN:
            opens = opens or sentence[s] in "(["
            s += 1
        trail_start = e
        while trail_start > s and sentence[trail_start - 1] in _CLOSE:
            trail_start -= 1
        # keep "C++"-style and "(AWS)"-style characters out of this: only closers
        trail = sentence[trail_start:e]
        e = trail_start
        if s >= e or not any(c.isalnum() for c in sentence[s:e]):
            toks.append(Tok(m.start(), m.end(), sentence[m.start():m.end()], punct=True))
            continue
        toks.append(Tok(s, e, sentence[s:e].lower().replace("’", "'"), opens=opens,
                        trail=trail))
    return toks


@dataclass(frozen=True)
class _Cand:
    start: int
    end: int
    label: str
    score: float
    rule: str
    obj_start: int = -1            # verb-led only: where the object begins

    @property
    def length(self) -> int:
        return self.end - self.start

    def inside(self, other: "_Cand") -> bool:
        return other.start <= self.start and self.end <= other.end

    def overlaps(self, other: "_Cand") -> bool:
        return self.start < other.end and other.start < self.end


def _is_acronym_of(short: str, long: str) -> bool:
    initials = "".join(w[0] for w in re.split(r"[\s\-]+", long) if w and w[0].isalnum())
    return len(short) >= 2 and short.replace(".", "").lower() == initials.lower()


def _is_phrase(rule: str) -> bool:
    """A verb-led or soft-verb phrase, including the v3 re-tagged ones."""
    return rule.split(":", 1)[0] in ("verb-led", "soft-verb")


class E0Rules:
    """The E0 condition. Its output depends only on the lexicon and `config`; the
    instance also counts how often each v3 rule changed a decision
    (`rule_report`), which never changes an output."""
    name = "E0"

    def __init__(self, lexicon: Lexicon | None = None, version: str = DEFAULT_VERSION,
                 config: RulesConfig | None = None):
        lx = self.lexicon = lexicon or load(version)
        self.config = config or RulesConfig()
        self._dict = [
            ("TT", lx.patterns("technologies"), SCORE_DICT, "dict:technology"),
            ("SS", lx.patterns("soft_skills"), SCORE_DICT, "dict:soft_skill"),
            ("WB", lx.patterns("work_behaviors"), SCORE_DICT, "dict:work_behavior"),
            ("KN", lx.patterns("knowledge", "terms"), SCORE_DICT, "dict:knowledge_term"),
            ("KN", lx.patterns("knowledge", "groups"), SCORE_DICT, "dict:knowledge_group"),
            ("SH", lx.patterns("actions", "activity-nouns"), SCORE_ACTIVITY, "dict:activity_noun"),
        ]
        self._known = (lx.words("technologies") | lx.words("knowledge", "terms"))
        self._hard = self._verb_forms(lx.lines("actions", "verbs"))
        self._soft = self._verb_forms(lx.lines("actions", "soft-verbs"))
        self._any_verb = set(self._hard) | set(self._soft)
        self._base = {f: forms[0] for forms in (lx.lines("actions", "verbs")
                                                + lx.lines("actions", "soft-verbs"))
                      for f in forms}
        self._stops = lx.words("boundaries", "stops")
        self._function = lx.words("boundaries", "function-words")
        lead = lx.words("boundaries", "lead-ins")
        self._lead_words = {w.split()[0] for w in lead} | {w for w in lead if " " not in w}
        self._heads = lx.words("knowledge", "heads")
        self._heads_first = lx.words("knowledge", "heads-first")
        self._suffix = lx.words("actions", "activity-suffix")
        self._titles = lx.words("boundaries", "title-heads")
        self._activity_nouns = lx.words("actions", "activity-nouns")
        self._kn_terms_norm = {_norm_term(e.text) for e in lx.entries("knowledge", "terms")}
        # v3 (a): base verbs whose -s form is a finite verb after "our <noun>"
        self._finite_bases = (NON_LEXICON_VERBS | REQUIRE_VERBS | EMPLOYER_VERBS
                              | frozenset(self._base.values()))
        self._fired: collections.Counter = collections.Counter()
        self._n_sentences = 0

    @staticmethod
    def _verb_forms(lines: list[list[str]]) -> dict[str, str]:
        """form -> kind: 'base', 'ing', 's', or 'any' (single-form, Indonesian)."""
        out: dict[str, str] = {}
        for forms in lines:
            if len(forms) == 1:
                out[forms[0]] = "any"
                continue
            base_forms = {forms[0]} | {f for f in forms if not f.endswith(("ing", "s"))}
            for f in forms:
                out[f] = "base" if f in base_forms else ("ing" if f.endswith("ing") else "s")
        return out

    # ------------------------------------------------------------- reporting
    def _fire(self, what: str) -> None:
        self._fired[what] += 1

    def reset_rule_counts(self) -> None:
        self._fired.clear()
        self._n_sentences = 0

    def rule_report(self) -> dict:
        """What the v3 rules did since construction (or the last reset): for the run
        report and the dashboard. `fired` counts candidate decisions a rule changed;
        the final spans can differ a little after overlap resolution."""
        by_rule: dict[str, int] = collections.Counter()
        for key, n in self._fired.items():
            by_rule[key.split(":", 1)[0]] += n
        return {"rules_version": RULES_VERSION, "rules_word_lists_sha256": RULE_LISTS_SHA256,
                "switches": self.config.as_dict(),
                "n_sentences": self._n_sentences, "fired_by_rule": dict(sorted(by_rule.items())),
                "fired": dict(sorted(self._fired.items())),
                "rules": {k: RULE_DESCRIPTIONS[k] for k in self.config.as_dict()}}

    # ------------------------------------------------------------ dictionary
    def _dictionary(self, sentence: str) -> list[_Cand]:
        out = []
        for label, patterns, score, rule in self._dict:
            for pat in patterns:
                for m in pat.finditer(sentence):
                    s, e = m.span()
                    r = rule
                    if label == "TT":
                        v = _VERSION.match(sentence, e)
                        if v:
                            e, r = v.end(), rule + "+version"
                    if rule in ("dict:technology", "dict:knowledge_term"):
                        p = _PAREN.match(sentence, e)
                        if p:
                            inner, outer = p.group(1).strip(), sentence[s:e]
                            if (_is_acronym_of(inner, outer) or _is_acronym_of(outer, inner)
                                    or inner.lower() in self._known):
                                e, r = p.end(), r + "+acronym"
                    out.append(_Cand(s, e, label, score, r))
        return out

    # -------------------------------------------------------------- verb-led
    def _start_ok(self, toks: list[Tok], i: int, kind: str, last_end: int) -> bool:
        if i == 0 or kind == "any":
            return True
        prev = toks[i - 1]
        if prev.punct or prev.ends_clause:
            return True
        if prev.low.endswith("ly") and not prev.breaks and i >= 2 and kind != "s":
            return toks[i - 2].low in BASE_CONTEXT      # "will proactively automate"
        if prev.breaks:                               # a comma: only as a coordination
            return i - 1 == last_end
        if kind == "s":
            return False
        if prev.low in CONJ:
            return i - 2 == last_end
        if prev.low in BASE_CONTEXT:
            return True
        return kind == "ing" and prev.low in ING_CONTEXT

    @staticmethod
    def _coordinated(toks: list[Tok], i: int, last_end: int) -> bool:
        """Does toks[i] continue the previous span's list ("..., and deliver ...")?"""
        if i == 0 or last_end < 0:
            return False
        prev = toks[i - 1]
        return (prev.breaks and not prev.ends_clause and i - 1 == last_end) or \
            (prev.low in CONJ and i - 2 == last_end)

    @staticmethod
    def _quality(toks: list[Tok], x: int, words=QUALITY_MODIFIERS) -> bool:
        """A quality word, or an intensifier in front of one ("highly scalable")."""
        if _plain(toks[x].low) in words:
            return True
        return (toks[x].low.endswith("ly") and not toks[x].breaks and x + 1 < len(toks)
                and _plain(toks[x + 1].low) in words)

    def _past_qualities(self, toks: list[Tok], first: int, k: int,
                        v3: bool = False) -> int | None:
        """Rules v2. The object toks[first..k] ends in a comma. When it is only quality
        words ("Write clean, efficient, maintainable, and well-tested parser code"), the index
        of the first word after the listed qualities (where the noun starts); None when
        the object is not such a list or no noun follows (then the comma ends it, as in v1).
        Rules v3 (`v3=True`): more quality words, and an article may open the list."""
        n = len(toks)
        words = QUALITY_MODIFIERS_V3 if v3 else QUALITY_MODIFIERS
        if v3 and first < k and _plain(toks[first].low) in DETERMINERS:
            first += 1
        if not all(self._quality(toks, x, words) for x in range(first, k + 1)):
            return None
        m = k + 1
        for _ in range(10):
            if m >= n:
                return None
            tk = toks[m]
            if tk.punct or tk.opens or tk.low in self._stops:
                return None
            if tk.low in CONJ:
                # "clean, and test it": a verb after the conjunction starts a new action
                if m + 1 < n and toks[m + 1].low in self._any_verb \
                        and not self._quality(toks, m + 1, words):
                    return None
                m += 1
                continue
            if self._quality(toks, m, words):
                if tk.breaks and tk.trail != ",":    # the clause ends on a quality: no noun
                    return None
                m += 1
                continue
            return m
        return None

    def _verb_like(self, tk: Tok, kind: str) -> bool:
        """Can this word be one more verb of a coordinated verb list of this form?"""
        w = tk.low
        if tk.punct or tk.opens or not w.isalpha() or w in self._stops or w in self._function \
                or w in self._known or w in self._heads:
            return False
        if w in self._any_verb:
            return True
        if kind == "ing":
            return w.endswith("ing") and len(w) > 5
        if kind == "any":                             # Indonesian
            return bool(_ID_VERB.match(w))
        if kind == "base":
            return (len(w) >= 3 and not w.endswith(("ing", "s"))
                    and not any(w.endswith(e) and len(w) > len(e) + 2 for e in _NOUNISH))
        return False

    def _verb_series(self, toks: list[Tok], j: int, kind: str) -> int | None:
        """Rules v2. toks[j], a verb of the list, ends with a comma and the next word is
        not a verb of the lexicon. When the list goes on with verb-like words and ends
        with a conjunction and a verb ("design, develop, and manage databases";
        "designing, developing, extending, and supporting custom tools"; "merancang,
        mengimplementasikan, dan mengevaluasi proses"), the index of its last verb."""
        n, m = len(toks), j + 1
        for _ in range(6):
            final = m < n and toks[m].low in CONJ
            if final:
                m += 1
            if m >= n or not self._verb_like(toks[m], kind):
                return None
            if final:
                return None if toks[m].breaks else m   # its object must follow
            if toks[m].trail == ",":                   # "..., extending, ..."
                m += 1
                continue
            if not toks[m].trail and m + 1 < n and toks[m + 1].low in CONJ:   # "extend and ship"
                m += 1
                continue
            return None
        return None

    # ------------------------------------------------------- v3: decisions
    @staticmethod
    def _lost_boundary(sentence: str, toks: list[Tok], x: int) -> bool:
        """Is toks[x] a capitalised word ("Development", "Hands-on") right after a
        lower-case one: the start of a list item that lost its punctuation?"""
        if x < 1 or toks[x - 1].punct or toks[x].punct:
            return False
        raw = sentence[toks[x].start:toks[x].end]
        return (raw[:1].isupper() and raw[1:].islower()
                and sentence[toks[x - 1].start].islower())

    def _closes_compound(self, sentence: str, toks: list[Tok], x: int, start: bool,
                         starts=frozenset()) -> bool:
        """Rules v3 (e, review). Does the noun toks[x] of a verb-form compound end its noun
        phrase? It does before punctuation, a bracket, a function or stop word, a
        preposition, a generic tail word ("experience"), a finite word, a word where a
        dictionary term starts (`starts`: "test plans code review" lost its comma), or a
        list item that lost its punctuation ("Test cases must ...", "test plans and ...",
        "test cases for ..."). It does not before another noun: in "Test data loaders"
        or "Secure development environments" the first word is the verb, as in v2. A
        conjunction closes it, except at the start of a phrase when a verb follows the
        conjunction ("Review processes and recommend changes": two parallel actions)."""
        n = len(toks)
        if toks[x].breaks or x + 1 >= n:
            return True
        after = toks[x + 1]
        if after.punct or after.opens or after.start in starts:
            return True
        w = _plain(after.low)
        if w in CONJ:
            if not start or x + 2 >= n or toks[x + 2].punct:
                return True
            nxt = toks[x + 2].low
            return not (nxt in self._any_verb or _form_of(nxt, NON_LEXICON_VERBS))
        return (self._lost_boundary(sentence, toks, x + 1) or w in self._function
                or w in self._stops or w in HEAD_PREPS or w in GENERIC_TAIL or w in FINITE_AFTER)

    def _noun_use(self, sentence: str, toks: list[Tok], i: int, start: bool = True,
                  starts=frozenset()) -> bool:
        """Rules v3 (e). Is the verb form toks[i] used as a noun: the first word of a
        compound noun that ends there ("test cases", "release notes", "training data";
        `_closes_compound`) or the subject of its clause ("Training is offered on site")?
        `start`: toks[i] would open a phrase. Inside an object, after "and", a compound
        whose noun itself names an action is a noun also before another noun ("Write test
        plans and test automation scripts")."""
        t = toks[i]
        if t.breaks or i + 1 >= len(toks):
            return False
        nxt = toks[i + 1]
        if nxt.punct or nxt.opens:
            return False
        w1, w2 = _plain(t.low), _plain(nxt.low)
        if w2 in FINITE_AFTER:
            return True
        if w2 not in VERB_NOUN_COMPOUNDS.get(w1, ()):
            return False
        if not start and w2 in VERB_FORM_ACTIVITIES.get(w1, ()):
            return True
        return self._closes_compound(sentence, toks, i + 1, start, starts)

    def _activity_compound(self, sentence: str, toks: list[Tok], i: int,
                           starts=frozenset()) -> bool:
        """Rules v3 (e). Is toks[i..i+1] a compound that itself names an action ("test
        automation", "release management") and ends there (`_closes_compound`)? Then it is
        an activity noun; "test automation scripts" names a thing."""
        if i + 1 >= len(toks) or toks[i].breaks or toks[i + 1].punct or toks[i + 1].opens:
            return False
        if _plain(toks[i + 1].low) not in VERB_FORM_ACTIVITIES.get(_plain(toks[i].low), ()):
            return False
        return self._closes_compound(sentence, toks, i + 1, False, starts)

    def _unlisted_verb_at(self, toks: list[Tok], x: int) -> bool:
        """Rules v3 (b). Does a verb the lexicon lacks begin at toks[x] ("identify",
        "quickly identify")? After "to" inside an object it opens a purpose infinitive,
        which ends the object as a verb of the lexicon already does in v2."""
        n = len(toks)
        if x >= n or toks[x].punct or toks[x].opens:
            return False
        w = _plain(toks[x].low)
        if w.endswith("ly") and w not in _LY_NOUNS and not toks[x].breaks and x + 1 < n:
            x += 1                                # "to quickly identify"
            if toks[x].punct or toks[x].opens:
                return False
            w = _plain(toks[x].low)
        return w in NON_LEXICON_VERBS and toks[x].low not in self._any_verb

    def _content_words(self, toks: list[Tok], a: int, b: int) -> int:
        """How many words of toks[a..b-1] are not function words or conjunctions."""
        return sum(1 for x in range(a, b) if not toks[x].punct
                   and toks[x].low not in self._function and toks[x].low not in CONJ)

    def _v2_object_end(self, toks: list[Tok], k: int, limit: int) -> int:
        """Rules v3 (b). The purpose infinitive at toks[k] ("to identify ...") now ends an
        object; the index where v2's object went on to: the last word before punctuation,
        a bracket or a stop word, at the first comma or clause end, before "and/or/to"
        and a verb of the lexicon, within the object's limit."""
        n, end, x = len(toks), k, k + 1
        while x < n and x <= limit:
            tk = toks[x]
            if tk.punct or tk.opens or tk.low in self._stops:
                break
            if (tk.low in CONJ or tk.low == "to") and x + 1 < n \
                    and toks[x + 1].low in self._any_verb:
                break
            end = x
            if tk.breaks:
                break
            x += 1
        return end

    def _employer_voice(self, toks: list[Tok], i: int) -> bool:
        """Rules v3 (a). Walking back from the verb over auxiliaries, adverbs, 'to' and
        verbs of intent: is its subject the employer? "we build", "we are committed to
        building", "our team will deliver", "kami membangun", "<company> is committed
        to creating"; not "we expect you to build", "work with our teams to define"."""
        saw_be = saw_asp = saw_asp_verb = False
        k = i - 1
        for _ in range(8):
            if k < 0:
                return False
            tk = toks[k]
            if tk.punct:
                return False
            w = _plain(tk.low)
            if w in EMPLOYER_SUBJECTS:
                if w in ("kami", "kita") and self._object_pronoun(toks, k):
                    return False                   # "bergabung dengan kami untuk membangun"
                # "You will contribute to how we evaluate ...": the team the candidate joins
                return not any(_plain(toks[x].low) in CANDIDATE_SUBJECTS for x in range(k))
            link = not tk.breaks and (
                w in SUBJECT_LINK
                or (w.endswith("ly") and len(w) > 4 and w not in _LY_NOUNS)
                or (w in ("you", "anda") and k >= 1
                    and _plain(toks[k - 1].low) in HELP_VERBS))
            if link:
                saw_be = saw_be or w in ("is", "are")
                saw_asp = saw_asp or w in ASPIRATION_LINK
                saw_asp_verb = saw_asp_verb or w in ASPIRATION_VERBS
                k -= 1
                continue
            # toks[k] is the word the verb hangs on: its subject, or not a subject at all
            if w in NOT_EMPLOYER or w in self._function or w in CONJ:
                return False
            # "our (engineering) team will ...", "our engineers will ...": a possessive
            # subject has a finite word right after it; in "Cooperate with our marketing
            # team to help build ..." the team is the object of "with", not a subject
            adjacent = _plain(toks[k + 1].low) if k + 1 < i else ""
            if adjacent in FINITE_LINK and not tk.breaks:
                for back in (1, 2):
                    if k - back < 0:
                        break
                    b = toks[k - back]
                    if b.punct or b.breaks:
                        break
                    if _plain(b.low) == "our":
                        before = _plain(toks[k - back - 1].low) if k - back >= 1 else ""
                        return before not in HEAD_PREPS
                    if _plain(b.low) in self._function or b.low in CONJ:
                        break
            if w in self._titles:                      # "the engineer will build": the role
                return False
            return (saw_be and saw_asp) or saw_asp_verb   # "<X> is committed to", "<X> strives to"
        return False

    def _finite(self, w: str) -> bool:
        """A finite verb after a possessive subject ("our company focuses", "our team
        practises", "our platform has")."""
        w = _plain(w)
        return (w in FINITE_LINK or self._hard.get(w) == "s" or self._soft.get(w) == "s"
                or (w.endswith("s") and not w.endswith("ss")
                    and _form_of(w, self._finite_bases)))

    def _object_pronoun(self, toks: list[Tok], k: int) -> bool:
        """Is the Indonesian "kami"/"kita" at toks[k] an object ("bersama kami", "dengan
        tim kami": "us", "our team" after a preposition), not a subject?"""
        def prep(x: int) -> bool:
            return x >= 0 and not toks[x].punct and _plain(toks[x].low) in OBJECT_PREPS
        if prep(k - 1):
            return True
        return (k >= 2 and not toks[k - 1].punct and toks[k - 1].low not in self._function
                and prep(k - 2))

    def _employer_regions(self, sentence: str, toks: list[Tok]) -> list[tuple[int, int]]:
        """Rules v3 (a, review). The clauses whose subject is the employer, as token index
        ranges from the verb to the end of the clause ("We specialise in mobile app
        development for banks", "Our team has a long habit of pair programming", "Kami
        bergerak di bidang pengembangan aplikasi"). None when the verb, or a word linking
        it to the subject, requires, seeks or wants ("we need", "we are looking for",
        "kami mencari"), or when the candidate is a subject earlier in the sentence. A
        clause ends at a word for a person, a requirement noun ("experience"), a new
        subject or a conditional, a requiring verb, or the end of the clause."""
        n, out = len(toks), []
        for p, t in enumerate(toks):
            if t.punct:
                continue
            w = _plain(t.low)
            subj = None
            if w in EMPLOYER_SUBJECTS:
                if w in ("kami", "kita") and self._object_pronoun(toks, p):
                    continue                       # "bergabung bersama tim kami untuk ..."
                subj = p
            elif w == "our" and (p == 0 or toks[p - 1].punct or toks[p - 1].ends_clause
                                 or "," in toks[p - 1].trail):
                # "Our company focuses on ...": "our", one or two nouns, a finite verb
                for q in (p + 1, p + 2):
                    if q + 1 >= n or toks[q].punct or toks[q].breaks:
                        break
                    wq = _plain(toks[q].low)
                    if wq in self._function or wq in PERSON_WORDS or wq in self._titles \
                            or wq in CONJ:
                        break
                    if not toks[q + 1].punct and self._finite(toks[q + 1].low):
                        subj = q
                        break
            if subj is None:
                continue
            if any(_plain(toks[x].low) in CANDIDATE_SUBJECTS for x in range(p)):
                continue                           # "you will help us ... as we build"
            v, required = subj + 1, False
            while v < n and not toks[v].punct and not toks[v - 1].breaks:
                wv = _plain(toks[v].low)
                if _form_of(wv, REQUIRE_VERBS):
                    required = True
                    break
                if wv in SUBJECT_LINK or (wv.endswith("ly") and wv not in _LY_NOUNS):
                    v += 1
                    continue
                break
            if required or v >= n or toks[v].punct or toks[v - 1].breaks:
                continue
            e = None
            for x in range(v, n):
                tk = toks[x]
                wx = _plain(tk.low)
                if tk.punct:
                    break
                if x > v and (wx in CLAUSE_OPENERS or wx in PERSON_WORDS or wx in self._titles
                              or wx in REQUIREMENT_NOUNS or self._people_word(wx)
                              or _form_of(wx, REQUIRE_VERBS)):
                    break
                e = x
                if tk.ends_clause:
                    break
            if e is not None:
                out.append((v, e))
        return out

    def _object_head(self, toks: list[Tok], j: int, end: int, indonesian: bool) -> str:
        """The head word of the object toks[j+1..end]: in English its last word before
        the first preposition; in Indonesian (head first) its first word."""
        return self._object_head_at(toks, j, end, indonesian)[0]

    def _object_head_at(self, toks: list[Tok], j: int, end: int,
                        indonesian: bool) -> tuple[str, int]:
        """`_object_head` and the index of that word (-1 when there is none)."""
        head, at, started = "", -1, False
        for k in range(j + 1, end + 1):
            w = _plain(toks[k].low)
            if indonesian:
                if w in self._function or w in CONJ:
                    continue
                return w, k
            if w in HEAD_PREPS:
                if started:
                    break
                continue                       # a leading preposition: "deliver on time"
            if w in self._function or w in CONJ or not any(c.isalnum() for c in w):
                continue
            head, at, started = w, k, True
        return head, at

    def _purpose_context(self, toks: list[Tok], i: int) -> bool:
        """Rules v3 (b). Does the verb toks[i] open a purpose or goal clause?"""
        p = i - 1
        if p >= 0 and toks[p].low.endswith("ly") and not toks[p].breaks \
                and toks[p].low not in _LY_NOUNS:
            p -= 1                                # "to continuously improve"
        if p < 0:
            return False
        prev = toks[p]
        if prev.punct or prev.ends_clause:
            return False
        w = _plain(prev.low)
        if w in GOAL_OPENERS and not prev.breaks:
            return True                           # "while maintaining service quality"
        if w in ("to", "untuk") and not prev.breaks:
            if p < 1:
                return False                      # "To support ..." opens the sentence
            q = toks[p - 1]
            if q.punct or q.ends_clause:
                return False
            if q.breaks:
                return True                       # "..., to deliver ..."
            wq = _plain(q.low)
            if re.fullmatch(r"(?:i{1,3}|iv|v|\d)", wq) and p >= 2:
                wq = _plain(toks[p - 2].low)      # "a Developer II to support"
            return not (wq in INFINITIVE_TAKERS or wq in self._titles)
        for k in range(i - 1, max(-1, i - 7), -1):   # "so that teams can deliver", "agar"
            tk = toks[k]
            if tk.punct or tk.ends_clause:
                return False
            if self._purpose_word_at(toks, k):
                return True
            wk = _plain(tk.low)
            if wk == "that" and k >= 1 and _plain(toks[k - 1].low) == "so":
                return True
            if tk.breaks:
                return False
        return False

    def _purpose_word_at(self, toks: list[Tok], k: int) -> bool:
        """Rules v3 (b). Does toks[k] open a purpose clause: "agar", "supaya", "sehingga",
        "demi", and "guna" only in front of a verb ("guna meningkatkan"; in "tepat guna",
        "serba guna" it means "use")?"""
        w = _plain(toks[k].low)
        if w not in PURPOSE_CONJ:
            return False
        if w != "guna":
            return True
        return (k + 1 < len(toks) and not toks[k].trail and not toks[k + 1].punct
                and (bool(_ID_VERB.match(toks[k + 1].low)) or toks[k + 1].low in self._any_verb))

    @staticmethod
    def _people_word(w: str) -> bool:
        w = _plain(w)
        return (w[:-2] if w.endswith("'s") else w) in PEOPLE_HEADS

    def _name_at(self, sentence: str, toks: list[Tok], x: int) -> bool:
        """Is toks[x] a capitalised word after a lower-case one: a name ("custom Alexa
        skills", "validate Value at Risk models")?"""
        if x < 1 or toks[x].punct or toks[x - 1].punct or toks[x - 1].ends_clause:
            return False
        return sentence[toks[x].start].isupper() and sentence[toks[x - 1].start].islower()

    def _items(self, toks: list[Tok], j: int, end: int,
               indonesian: bool) -> list[tuple[int, int]]:
        """Rules v3 (review). The items of the object toks[j+1..end] that a verdict reads,
        as (first, last) token indexes. The object is split at "and"/"or"/a comma in front
        of its first preposition (a complement after a preposition belongs to the item in
        front of it: "relationships with clients and vendors" is one item) and, in English,
        before a determiner that follows a word of the item ("the dashboards our leaders
        trust" -> "the dashboards", "our leaders trust"). Each item is (first, last,
        verb): `verb` is the index of the verb that opens an item that is a second action
        ("... and ensure their continued success": a verb of the closed list the lexicon
        lacks, or an Indonesian meN-/ber- verb), -1 for an item that is a noun phrase."""
        def qualities_only(first: int, last: int) -> bool:
            # "high-quality, scalable and secure solutions": a list of qualities in front
            # of one noun is not a list of items (rules v2)
            words = [x for x in range(first, last + 1) if toks[x].low not in self._function]
            return bool(words) and all(self._quality(toks, x, QUALITY_MODIFIERS_V3)
                                       for x in words)

        def verb_at(x: int) -> bool:
            w = _plain(toks[x].low)
            return ((_form_of(w, NON_LEXICON_VERBS) and w not in self._known)
                    or (indonesian and bool(_ID_VERB.match(w))))

        def only_a_verb(first: int, last: int) -> bool:
            words = [x for x in range(first, last + 1) if toks[x].low not in self._function]
            return len(words) == 1 and verb_at(words[0])

        items: list[tuple[int, int]] = []
        a, content, complement, k = j + 1, False, False, j + 1
        while k <= end:
            tk = toks[k]
            w = _plain(tk.low)
            if content and w in HEAD_PREPS:
                complement = True                 # the complement stays with its item ...
            if complement:
                # ... unless a second action follows it: "build trust with partners and
                # drive adoption"
                if w in CONJ and k + 1 <= end and verb_at(k + 1):
                    items.append((a, k - 1))
                    a, content, complement = k + 1, False, False
                k += 1
                continue
            if tk.punct or w in CONJ:
                if w in CONJ and qualities_only(a, k - 1):
                    k += 1
                    continue
                if k > a:
                    items.append((a, k - 1))
                a, content = k + 1, False
                k += 1
                continue
            if content and not indonesian and w in NP_STARTERS and not only_a_verb(a, k - 1):
                items.append((a, k - 1))
                a, content = k, False
            if w not in self._function:
                content = True
            if "," in tk.trail and k < end and not qualities_only(a, k):
                items.append((a, k))
                a, content = k + 1, False
            k += 1
        if a <= end:
            items.append((a, end))
        read: list[tuple[int, int, int]] = []
        for a, b in items:
            first = next((x for x in range(a, b + 1)
                          if _plain(toks[x].low) not in self._function), None)
            if first is None:
                continue
            read.append((a, b, first if read and verb_at(first) else -1))
        return read

    def _item_head(self, toks: list[Tok], a: int, b: int, indonesian: bool) -> tuple[str, int]:
        """The head of the item toks[a..b] (`_object_head_at`), passing over an emphatic
        reflexive ("build the parser yourself") or an adverb ("embrace change positively")
        at its end."""
        head, hk = self._object_head_at(toks, a - 1, b, indonesian)
        while hk - 1 >= a and not indonesian and (
                head in REFLEXIVES or (head.endswith("ly") and head not in _LY_NOUNS)):
            head, hk = self._object_head_at(toks, a - 1, hk - 1, indonesian)
        return head, hk

    @staticmethod
    def _outcome_neutral(w: str) -> bool:
        """A word that may stand beside an outcome noun and leave it a pure outcome: a
        degree, evaluation or quality word, another outcome word ("business value",
        "customer satisfaction"), an adverb."""
        return (w in EVALUATIVE or w in QUALITY_MODIFIERS_V3 or w in OUTCOME_QUALIFIERS
                or w in GENERIC_OUTCOMES or w in CREATION_OUTCOMES
                or (w.endswith("'s") and w[:-2] in GENERIC_OUTCOMES)
                or (w.endswith("ly") and w not in _LY_NOUNS)
                or not any(c.isalnum() for c in w))

    def _pure_outcome(self, sentence: str, toks: list[Tok], a: int, b: int, heads,
                      indonesian: bool, strict: bool = True) -> bool:
        """Rules v3 (b, C6; review). Is the item toks[a..b] a pure outcome: its head is one
        of `heads`, it is not a name ("Value at Risk"), and nothing but function words and
        `_outcome_neutral` words stand in front of it (in Indonesian: after it)? "deliver
        measurable business value", "maintain high quality standards" are; "improve search
        results", "improve battery life", "maintain test results" are not.
        `strict=False` (an item of a purpose clause): the head alone decides, as in the
        first v3; the clause already says why, which C4 leaves out as trailing context, so
        "... to maintain code quality" or "... to improve application stability" is the
        reason for the work in front of it, not a second skill (fix of the review repair,
        which had brought back 287 such clauses on the 30k sample)."""
        head, hk = self._item_head(toks, a, b, indonesian)
        if hk < 0 or head not in heads:
            return False
        if self._name_at(sentence, toks, hk) and not (
                head in ABSTRACT_OUTCOMES and _plain(toks[hk - 1].low) in self._function):
            return False                          # "Value at Risk"; not "the Future of X"
        if not strict or head in ABSTRACT_OUTCOMES:
            # an abstract outcome stays one whatever names it ("patient outcomes",
            # "business-driven outcomes", "client impact"); a noun in front of a concrete
            # one names a thing that is worked on ("test results", "battery life")
            return True
        if indonesian:
            mods = []
            for x in range(hk + 1, b + 1):
                w = _plain(toks[x].low)
                if w in HEAD_PREPS or w in CONJ:
                    break
                mods.append(x)
                if toks[x].breaks:
                    break
        else:
            mods = range(a, hk)
        return all(_plain(toks[x].low) in self._function or toks[x].low in CONJ
                   or self._outcome_neutral(_plain(toks[x].low)) for x in mods)

    def _shared_heads(self, toks: list[Tok], items: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """An item made only of degree, quality or outcome words joined to the next item
        shares that item's head ("measurable customer and business impact", "innovative
        and sustainable outcomes"): the two are read as one. "software and value" are
        two."""
        out: list[tuple[int, int]] = []
        for a, b in items:
            if out:
                pa, pb = out[-1]
                words = [x for x in range(pa, pb + 1)
                         if _plain(toks[x].low) not in self._function
                         and any(c.isalnum() for c in toks[x].low)]
                if words and a - pb <= 2 \
                        and all(self._outcome_neutral(_plain(toks[x].low)) for x in words):
                    out[-1] = (pa, b)
                    continue
            out.append((a, b))
        return out

    def _technical_relation(self, toks: list[Tok], a: int, hk: int, indonesian: bool) -> bool:
        """Rules v3 (c). Is the relationship word toks[hk] one of data or systems: a
        technical word in front of it ("entity relationships"), after it in Indonesian
        ("relasi tabel"), or as the head of its complement ("relationships between tables
        in PostgreSQL", "relasi antar tabel", "consensus across distributed nodes")?"""
        n = len(toks)
        if not indonesian and hk > a and _plain(toks[hk - 1].low) in TECHNICAL_RELATION:
            return True
        x = hk + 1
        if x >= n or toks[hk].breaks or toks[x].punct:
            return False
        w = _plain(toks[x].low)
        if indonesian and w in TECHNICAL_RELATION:
            return True
        if w not in RELATION_PREPS:
            return False
        last = None
        for y in range(x + 1, min(n, x + 6)):
            t = toks[y]
            wy = _plain(t.low)
            if t.punct or t.opens or wy in CONJ or (wy in HEAD_PREPS and last is not None):
                break
            if wy not in self._function:
                if indonesian:
                    return wy in TECHNICAL_RELATION   # head first: "antar tabel"
                last = wy
            if t.breaks:
                break
        return last in TECHNICAL_RELATION

    def _item_kind(self, sentence: str, toks: list[Tok], a: int, b: int, end: int,
                   base: str, indonesian: bool, tech: frozenset) -> str:
        """Rules v3 (c, review). What the item toks[a..b] of a hard-skill verb's object
        is: "relationship" (build trust, rapport, relationships: SS), "team" (build,
        lead or train a team or other people: SS), "self" (one's own skills, career or
        growth), or "" (anything else, a technical object above all)."""
        head, hk = self._item_head(toks, a, b, indonesian)
        if hk < 0:
            return ""
        n = len(toks)
        if head in RELATIONAL_HEADS and base in RELATIONAL_VERBS:
            return "" if self._technical_relation(toks, a, hk, indonesian) else "relationship"
        if self._people_word(head) and base in PEOPLE_VERBS:
            # "Support the finance team in month-end reporting": the work done for a team,
            # also when a stop word ("in", "by", "for", "through") has ended the object
            nx = hk + 1
            work_for = (base in WORK_FOR_VERBS and nx < n and not toks[hk].breaks
                        and not toks[nx].punct and _plain(toks[nx].low) != "of"
                        and (_plain(toks[nx].low) in HEAD_PREPS or toks[nx].low in self._stops))
            return "" if work_for else "team"
        growth = (not indonesian and head in GROWTH_HEADS and hk > a
                  and _plain(toks[hk - 1].low) in SELF_DEV_MODIFIERS
                  and base in (SELF_DEV_VERBS | WORK_FOR_VERBS))   # "support career growth"
        if not (growth or (head in SELF_DEV_HEADS and base in SELF_DEV_VERBS)):
            return ""
        if hk - a > MAX_SELF_DEV_OBJECT or (hk > a and self._lost_boundary(sentence, toks, hk)):
            return ""
        # read head first, an English capacity word with a noun after it is a modifier
        # ("mengembangkan Knowledge Graph")
        if (indonesian and head not in ID_SELF_DEV_HEADS and hk < end and not toks[hk].breaks
                and _plain(toks[hk + 1].low) not in self._function
                and _plain(toks[hk + 1].low) not in HEAD_PREPS
                and toks[hk + 1].low not in CONJ):
            return ""
        if not any(_plain(toks[x].low) in PERSON_POSSESSIVES for x in range(a, hk)):
            # the skills of an artefact: a technology or a name in front of the capacity
            # word ("custom Alexa skills") or after "for"/"of" ("skills for our AI agent")
            if any(x in tech or self._name_at(sentence, toks, x) for x in range(a, hk)):
                return ""
            nx = hk + 1
            if nx < n and not toks[hk].breaks and _plain(toks[nx].low) in ("for", "of"):
                for x in range(nx + 1, min(n, nx + 4)):
                    if toks[x].punct:
                        break
                    if x in tech or self._name_at(sentence, toks, x):
                        return ""
                    if toks[x].breaks:
                        break
        return "self"

    def _develops_people(self, toks: list[Tok], j: int, end: int) -> bool:
        """Does the object name other people whose skills or growth are developed ("the
        skills of the team", "career growth of engineers", "keterampilan teknis tim")?"""
        after_of = False
        for x in range(j + 1, end + 1):
            w = _plain(toks[x].low)
            if self._people_word(w) or (after_of and (w in self._titles or w in PERSON_WORDS)):
                return True
            after_of = after_of or w == "of"
        return False

    def _v3_verdict(self, sentence: str, toks: list[Tok], i: int, j: int, end: int,
                    label: str, forms: dict[str, str], coordinated: bool,
                    last_drop: str, tech: frozenset = frozenset()) -> tuple[str, str]:
        """For a verb-led candidate: (why it is dropped, "") or ("", what it becomes:
        "relationship" / "team-building" / "people-development" = re-tagged SS);
        ("", "") keeps it as it is. The object is read item by item (`_items`): an outcome
        is dropped and a relationship re-tagged only when every item read is one, since a
        technical item makes the phrase a hard skill (section 5: SH is asked before SS)."""
        cfg = self.config
        if cfg.employer_voice and ((coordinated and last_drop == "employer_voice")
                                   or self._employer_voice(toks, i)):
            return "employer_voice", ""
        if label != "SH" or end <= j or not (cfg.purpose_clause or cfg.relational
                                             or cfg.generic_outcome):
            return "", ""
        indonesian = forms.get(toks[i].low) == "any"
        base = self._base.get(toks[i].low, toks[i].low)
        items = self._items(toks, j, end, indonesian)
        main = [(a, b) for a, b, v in items if v < 0]
        if not main:
            return "", ""
        # an item that is a second action ("and ensure their continued success") is read
        # with its own verb; one that names an outcome adds no work to the phrase
        second = [(v, b) for a, b, v in items if v >= 0]
        any_outcome = GENERIC_OUTCOMES | CREATION_OUTCOMES

        def second_outcome(v: int, b: int, strict: bool = True) -> bool:
            return v < b and self._pure_outcome(sentence, toks, v + 1, b, any_outcome,
                                                indonesian, strict)

        def second_kind(v: int, b: int) -> str:
            if v >= b:
                return "none"                     # a bare verb: no object, no work
            if second_outcome(v, b):
                return "outcome"
            vb = _base_in(toks[v].low, NON_LEXICON_VERBS) or _plain(toks[v].low)
            return self._item_kind(sentence, toks, v + 1, b, end, vb, indonesian, tech)
        heads = (GENERIC_OUTCOMES if base in OUTCOME_VERBS
                 else CREATION_OUTCOMES if base in CREATION_VERBS else None)
        # in a purpose clause the noun phrases in front of a second action are read as one
        # (the head of the last decides, as in the first v3): "and" there mostly joins
        # modifiers of one head ("to support analytics and reporting needs") or outcomes
        # ("to improve coverage and efficiency"); a second action is read on its own
        # ("to deliver features and serve enterprise customers" keeps the phrase)
        first_second = min((v for v, b in second), default=end + 1)
        np_last = max((b for a, b in main if b < first_second), default=-1)
        if cfg.purpose_clause and heads is not None and np_last >= 0 and (
                (coordinated and last_drop == "purpose_clause")
                or (not coordinated and self._purpose_context(toks, i))) \
                and self._pure_outcome(sentence, toks, main[0][0], np_last, heads,
                                       indonesian, False) \
                and all(self._pure_outcome(sentence, toks, a, b, heads, indonesian, False)
                        for a, b in main if b > first_second) \
                and all(second_outcome(v, b, False) for v, b in second):
            return "purpose_clause", ""
        if cfg.relational:
            first = next((k for k in range(j + 1, end + 1)
                          if _plain(toks[k].low) not in self._function
                          and toks[k].low not in CONJ), None)
            if first is not None and _plain(toks[first].low) in REFLEXIVES:
                return "self_development", ""     # "develop yourself"
            kinds = [self._item_kind(sentence, toks, a, b, end, base, indonesian, tech)
                     for a, b in self._shared_heads(toks, main)]   # "strong and trusting"
            others = [second_kind(v, b) for v, b in second]
            if all(k in ("relationship", "team") for k in kinds) and \
                    all(k in ("relationship", "team", "outcome", "none") for k in others):
                # "build strong relationships", "build a high-performing team": SS (C5)
                return "", "relationship" if kinds[0] == "relationship" else "team-building"
            if all(k == "self" for k in kinds) and \
                    all(k in ("self", "outcome", "none") for k in others) and \
                    not (forms.get(toks[i].low) == "ing" and j == i and end == j + 1):
                if self._develops_people(toks, j, end):
                    return "", "people-development"   # "develop the skills of the team" (C5)
                return "self_development", ""     # "develop your skills"
        # C6 wherever it stands: "deliver value to the business", "build the future"
        if cfg.generic_outcome and base in (OUTCOME_VERBS | CREATION_VERBS) \
                and all(self._pure_outcome(sentence, toks, a, b, CREATION_OUTCOMES, indonesian)
                        for a, b in self._shared_heads(toks, main)) \
                and all(second_outcome(v, b) for v, b in second):
            return "generic_outcome", ""
        return "", ""

    def _shares_activity_head(self, toks: list[Tok], j: int, k: int, acts: dict) -> bool:
        """Rules v3. "Perform unit and integration testing": the object so far is one
        word that, with the head of the activity noun after the conjunction, is itself
        an activity noun of the lexicon ("unit testing")."""
        if k - 1 != j + 1 or toks[j + 1].breaks or k + 1 >= len(toks):
            return False
        nxt = acts.get(toks[k + 1].start)
        if nxt is None:
            return False
        head = nxt[1].split()[-1]
        return f"{_plain(toks[j + 1].low)} {head}" in self._activity_nouns

    def _verb_led(self, sentence: str, toks: list[Tok], forms: dict[str, str], label: str,
                  rule: str, verb_tokens: set[int], activity_starts,
                  tech: frozenset = frozenset(), starts: frozenset = frozenset()) -> list[_Cand]:
        """Verb-led phrases. v3: `tech`, the indexes of the tokens a technology name
        covers; `starts`, the offsets where a dictionary term starts."""
        cfg = self.config
        out, n, i, last_end = [], len(toks), 0, -9
        last_drop = ""                            # v3: why the previous candidate was dropped
        boundary = -1                             # v3 (e): a lost item boundary an object stopped at
        while i < n:
            t = toks[i]
            if t.punct or t.low not in forms or not (
                    i == boundary or self._start_ok(toks, i, forms[t.low], last_end)):
                i += 1
                continue
            if cfg.verb_form_noun and self._noun_use(sentence, toks, i, True, starts):
                if label == "SH" and self._activity_compound(sentence, toks, i, starts):
                    # v3 (e): "Test automation with a browser driver" -> the activity noun alone
                    out.append(_Cand(t.start, toks[i + 1].end, "SH", SCORE_ACTIVITY,
                                     "verb-form-noun:activity"))
                    self._fire("verb_form_noun:activity")
                    i += 2
                    continue
                self._fire(f"verb_form_noun:start:{label}")      # v3 (e): "test cases"
                i += 1
                continue
            coordinated = self._coordinated(toks, i, last_end)
            j = i                                     # the verb group: "design, develop and test"
            j_known = None                            # v2: where the group of known verbs ended
            while True:
                nxt = j + 1
                if nxt < n and toks[j].trail in ("", ",") and toks[nxt].low in CONJ \
                        and not toks[nxt].breaks and nxt + 1 < n and toks[nxt + 1].low in forms:
                    j = nxt + 1
                    continue
                if nxt < n and toks[j].trail == "," and toks[nxt].low in forms:
                    j = nxt
                    continue
                if toks[j].trail == ",":                  # v2: the list goes on with
                    last = self._verb_series(toks, j, forms[t.low])   # verbs not listed
                    if last is not None:
                        j_known, j = j, last
                break
            end = None
            purpose_cut = None                        # v3 (b): the clause cut off the object
            extended = False                          # v3 (e): the object went on past a compound
            if not toks[j].breaks:
                k, limit = j + 1, j + MAX_OBJECT_TOKENS
                while k < n and k <= limit:
                    tk = toks[k]
                    if tk.punct or tk.opens or tk.low in self._stops:
                        break
                    if cfg.purpose_clause and k > j + 1 and (
                            tk.low in GOAL_OPENERS or self._purpose_word_at(toks, k)
                            or (tk.low == "so" and k + 1 < n and toks[k + 1].low == "that")):
                        self._fire(f"purpose_clause:object-ends:{label}")
                        break           # v3 (b): "... while maintaining ...", "so that", "agar"
                    # v3 (e, review): past a compound noun, where v2 had ended the object, it
                    # stops at a second action ("... and test cases and conduct reviews") and
                    # at a list item that lost its punctuation ("test cases Hands-on ...")
                    if extended and ((tk.low in CONJ and k + 1 < n
                                      and _form_of(toks[k + 1].low, NON_LEXICON_VERBS))
                                     or self._lost_boundary(sentence, toks, k)):
                        self._fire(f"verb_form_noun:object-stops:{label}")
                        if self._lost_boundary(sentence, toks, k):
                            boundary = k          # a verb there opens the next item
                        break
                    # a lone noun made by a hard-skill verb is often specified by the
                    # infinitive after it ("Develop services to score ...", "build tools to
                    # detect ..."): the cut needs two words of object there
                    if cfg.purpose_clause and k > j + 1 and tk.low == "to" \
                            and self._unlisted_verb_at(toks, k + 1) \
                            and (label != "SH" or self._content_words(toks, j + 1, k)
                                 >= MIN_OBJECT_WORDS_BEFORE_PURPOSE):
                        self._fire(f"purpose_clause:object-ends-unlisted-verb:{label}")
                        purpose_cut = (k, self._v2_object_end(toks, k, limit))
                        break           # v3 (b): "... to identify trends", "... to ensure ..."
                    if (tk.low in CONJ or tk.low == "to") and k + 1 < n:
                        next_verb = toks[k + 1].low in self._any_verb
                        if next_verb and cfg.verb_form_noun \
                                and self._noun_use(sentence, toks, k + 1, False, starts) \
                                and not self._activity_compound(sentence, toks, k + 1, starts):
                            next_verb = False          # v3 (e): "test plans and test cases"
                            extended = True
                            self._fire(f"verb_form_noun:object:{label}")
                        next_act = toks[k + 1].start in activity_starts
                        if next_act and cfg.shared_activity_head and tk.low in CONJ \
                                and self._shares_activity_head(toks, j, k, activity_starts):
                            next_act = False           # v3: "unit and integration testing"
                            self._fire(f"shared_activity_head:{label}")
                        if (next_verb or next_act
                                or (toks[k + 1].low.endswith("ly") and k + 2 < n
                                    and toks[k + 2].low in self._any_verb)):
                            break
                    end = k
                    if tk.breaks:
                        # v2: a comma inside a list of qualities does not end the object
                        head = None
                        if tk.trail == ",":
                            head = self._past_qualities(toks, j + 1, k)
                            if head is None and cfg.quality_words:
                                head = self._past_qualities(toks, j + 1, k, v3=True)
                                if head is not None:
                                    self._fire(f"quality_words:{label}")
                        if head is None:
                            break
                        limit += head - k                 # the list does not count
                        k = head
                        continue
                    k += 1
                while end is not None and end > j and (toks[end].low in self._function
                                                       or toks[end].low in CONJ):
                    end -= 1
                if end is not None and end <= j:
                    end = None
            if end is None and j_known is not None:
                # v2's longer verb list found no object: a list of verbs is no hard skill
                # ("apply, and believe", "build, solve, and operate"), so back to v1
                j = j_known
            if end is None and j > i:
                end = j                               # "developing and deploying": verbs alone
            if (end is not None and forms[t.low] == "ing" and j == i
                    and toks[end].low in self._heads):
                end = None                            # "testing principles" is a topic (7.4)
            if end is None:
                i = j + 1
                continue
            verb_tokens.update(range(i, j + 1))
            obj = toks[j + 1].start if end > j else toks[end].end
            if purpose_cut is not None:
                # the words of the purpose clause were inside the phrase in v2: a dictionary
                # word among them ("reliable" in "to ensure reliable releases") stays out
                out.append(_Cand(toks[purpose_cut[0]].start, toks[purpose_cut[1]].end, label,
                                 SCORE_VERB, "shadow:purpose_clause"))
            drop, relabel = self._v3_verdict(sentence, toks, i, j, end, label, forms,
                                             coordinated, last_drop, tech)
            last_end, last_drop = end, drop
            # resume after the cut-off clause, where v2 resumed after the longer object
            i = end + 1 if purpose_cut is None else purpose_cut[1] + 1
            if drop:
                self._fire(f"{drop}:{label}" if drop != "self_development"
                           else "relational:self-development")
                # the dropped phrase still holds its words: a dictionary word inside it
                # ("reliable" in "deliver reliable solutions") stays out, as in v2 (6.9)
                out.append(_Cand(t.start, toks[end].end, label, SCORE_VERB, f"shadow:{drop}",
                                 obj))
                continue
            lab, rl = label, rule
            if relabel:                               # v3 (c): an interpersonal action
                lab, rl = "SS", f"soft-verb:{relabel}"
                self._fire(f"relational:{relabel}")
            out.append(_Cand(t.start, toks[end].end, lab, SCORE_VERB, rl, obj))
        return out

    # ---------------------------------------------------------- head patterns
    def _modifiers_before(self, toks: list[Tok], h: int, verb_tokens: set[int]) -> int:
        """Index of the first modifier token of the phrase whose head is toks[h]."""
        first = h
        for k in range(h - 1, max(-1, h - 1 - MAX_MODIFIERS), -1):
            tk = toks[k]
            if (tk.punct or tk.breaks or k in verb_tokens or tk.low in self._function
                    or tk.low in CONJ or tk.low in self._lead_words or tk.low in self._stops
                    or tk.low in self._suffix):
                break
            first = k
        return first

    def _head_patterns(self, toks: list[Tok], verb_tokens: set[int]) -> list[_Cand]:
        out, n = [], len(toks)
        for h, t in enumerate(toks):
            if t.punct:
                continue
            if t.low in self._heads:
                first = self._modifiers_before(toks, h, verb_tokens)
                if first < h and not toks[h].opens:
                    out.append(_Cand(toks[first].start, t.end, "KN", SCORE_HEAD, "head:knowledge"))
            if t.low in self._suffix:
                nxt = toks[h + 1] if h + 1 < n else None
                closed = (nxt is None or t.breaks or nxt.punct or nxt.low in self._function
                          or nxt.low in self._stops or nxt.low in CONJ
                          or nxt.low in GENERIC_TAIL)
                first = self._modifiers_before(toks, h, verb_tokens)
                if closed and first < h:
                    label, rule = "SH", "suffix:activity"
                    if self.config.relational:       # v3 (c): growth of a person or of people
                        last_mod = _plain(toks[h - 1].low)
                        if last_mod in SELF_DEV_MODIFIERS:
                            self._fire("relational:self-development-suffix")
                            continue
                        if last_mod in TEAM_DEV_MODIFIERS:
                            label, rule = "SS", "suffix:team-development"
                            self._fire("relational:team-development-suffix")
                        else:                        # "professional mobile development"
                            f0 = first
                            while first < h - 1 and _plain(toks[first].low) in SELF_DEV_MODIFIERS:
                                first += 1
                            if first != f0:
                                self._fire("relational:self-development-stripped")
                    out.append(_Cand(toks[first].start, t.end, label, SCORE_SUFFIX, rule))
            if t.low in self._heads_first and not t.breaks:
                last = h
                for k in range(h + 1, min(n, h + 1 + MAX_MODIFIERS - 1)):
                    tk = toks[k]
                    if tk.punct or tk.opens or tk.low in self._function or tk.low in CONJ \
                            or tk.low in self._stops:
                        break
                    last = k
                    if tk.breaks:
                        break
                if last > h:
                    out.append(_Cand(t.start, toks[last].end, "KN", SCORE_HEAD,
                                     "head-first:knowledge"))
        return out

    # ------------------------------------------------- v3: activity nouns (d)
    def _not_modifier(self, w: str) -> bool:
        """A word that cannot be a modifier of an activity noun: a function word, a
        lead-in, an evaluative or quantity word, a verb, a job title."""
        return (w in self._function or w in CONJ or w in self._lead_words or w in self._stops
                or w in self._suffix or w in EVALUATIVE or w in self._titles
                or w in self._any_verb or w in NON_LEXICON_VERBS
                or w in NOT_ACTIVITY_MODIFIER or w in HEAD_PREPS
                or (w.endswith("s") and w[:-1] in NON_LEXICON_VERBS)
                or (w.endswith("es") and w[:-2] in NON_LEXICON_VERBS)
                or (w.endswith("ly") and w not in _LY_NOUNS)        # an adverb
                or w.endswith("ing") or w.endswith("'s")
                or len(w) < 2 or not any(c.isalpha() for c in w))

    def _activity_modifiers(self, sentence: str, toks: list[Tok], h: int,
                            verb_tokens: set[int], tech: set[int]) -> int:
        """Index of the first word in front of toks[h] that changes what the activity
        is ("server-side", "functional"); stops at evaluative words, quantities, verbs,
        technology names, lead-ins, function words, punctuation, and at a lost item
        boundary (a lower-case word before a capitalised noun, or words glued together)."""
        first = h
        # an opening bracket or quote in front of the noun starts it ('quick "debugging')
        if toks[h].opens or (toks[h].start > 0 and sentence[toks[h].start - 1] in _OPEN):
            return first
        head_cap = sentence[toks[h].start].isupper()
        for k in range(h - 1, max(-1, h - 1 - MAX_MODIFIERS), -1):
            tk = toks[k]
            w = _plain(tk.low)
            raw = sentence[tk.start:tk.end]
            opens_clause = k == 0 or toks[k - 1].punct or toks[k - 1].ends_clause
            if (tk.punct or tk.breaks or k in verb_tokens or k in tech or self._not_modifier(w)
                    or (head_cap and not raw[:1].isupper())
                    # a Title-case word before a lower-case noun: a lost item boundary
                    or (not head_cap and raw[:1].isupper() and raw[1:].islower()
                        and not opens_clause)
                    or re.search(r"[a-z][A-Z]", raw)
                    # the word closes a compound noun with the word before it: an item of
                    # a list that lost its commas ("test plans code review", C3)
                    or (k > 0 and w in VERB_NOUN_COMPOUNDS.get(_plain(toks[k - 1].low), ()))):
                # "general purpose", "low level": one modifier written as two words
                if not (tk.punct or tk.breaks or k in verb_tokens or k in tech):
                    if first == k + 1 and f"{w} {_plain(toks[k + 1].low)}" in COMPOUND_MODIFIERS:
                        first = k
                    elif (k >= 1 and not toks[k - 1].punct and not toks[k - 1].breaks
                          and k - 1 not in verb_tokens and k - 1 not in tech
                          and f"{_plain(toks[k - 1].low)} {w}" in COMPOUND_MODIFIERS):
                        first = k - 1
                break
            first = k
            if tk.opens:
                break
        return first

    def _id_modifiers_after(self, toks: list[Tok], last: int, verb_tokens: set[int],
                            tech: set[int]) -> int:
        """Indonesian puts the modifier after the noun: "pemrograman web" (one word)."""
        k = last + 1
        if toks[last].trail or k >= len(toks):
            return last
        tk = toks[k]
        w = _plain(tk.low)
        if (tk.punct or tk.opens or k in verb_tokens or k in tech or self._not_modifier(w)
                or w in ID_NOT_MODIFIER or _ID_VERB.match(w)
                or re.match(r"^(?:di|ter)[a-z]{4,}$", w)):
            return last
        return k

    def _knowledge_head_after(self, sentence: str, toks: list[Tok], a: _Cand, f_tok: int,
                              l_tok: int | None) -> tuple[int | None, str]:
        """Rules v3 (d). The index of the knowledge head that the English activity noun
        `a` modifies, and how: right after it ("programming languages": "head"), or after
        a second modifier beside it ("programming or scripting languages", "programming/
        scripting languages": "shared-head"); (None, "") when it modifies none."""
        n = len(toks)
        is_head = self._activity_knowledge_head
        if l_tok is not None:
            if toks[l_tok].trail:
                return None, ""
            if is_head(toks, l_tok + 1):
                return l_tok + 1, "head"
            c, m = l_tok + 1, l_tok + 2
            if (m < n and toks[c].low in CONJ and not toks[c].trail and not toks[m].punct
                    and not toks[m].opens and not toks[m].trail and toks[m].low.isalpha()
                    and toks[m].low not in self._function and is_head(toks, m + 1)):
                return m + 1, "shared-head"
            return None, ""
        # the noun ends inside its token at a slash: "programming/scripting languages"
        t = toks[f_tok]
        rest = sentence[a.end:t.end]
        if (rest.startswith("/") and rest[1:].replace("-", "").isalpha() and not t.trail
                and is_head(toks, f_tok + 1)):
            return f_tok + 1, "shared-head"
        return None, ""

    @staticmethod
    def _activity_knowledge_head(toks: list[Tok], x: int) -> bool:
        """Is toks[x] a knowledge head after an activity noun ("languages", also written
        "language(s)")?"""
        if x >= len(toks) or toks[x].punct or toks[x].opens:
            return False
        w = _plain(toks[x].low)
        return (w[:-2] if w.endswith("(s") else w) in ACTIVITY_KNOWLEDGE_HEADS

    @staticmethod
    def _head_end(toks: list[Tok], h: int) -> int:
        """Where the knowledge head toks[h] ends, with the bracket of "language(s)"."""
        t = toks[h]
        return t.end + 1 if t.low.endswith("(s") and t.trail.startswith(")") else t.end

    def _activity_nouns_v3(self, sentence: str, toks: list[Tok], cands: list[_Cand],
                           verb_tokens: set[int]) -> list[_Cand]:
        cfg = self.config
        acts = [c for c in cands if c.rule == "dict:activity_noun"]
        if not acts:
            return cands
        n = len(toks)
        at_start = {t.start: x for x, t in enumerate(toks) if not t.punct}
        at_end = {t.end: x for x, t in enumerate(toks) if not t.punct}
        tech = {x for x, t in enumerate(toks) if not t.punct      # "Python/Java/Go" too
                and any(c.label == "TT" and c.start < t.end and t.start < c.end for c in cands)}
        knowledge = [c for c in cands if c.label == "KN"]
        # an English activity noun inside an Indonesian sentence takes no English
        # modifiers in front of it ("Keahlian programming")
        id_sentence = any(t.low in ID_FUNCTION for t in toks)
        removed, added = [], []
        for a in acts:
            f_tok, l_tok = at_start.get(a.start), at_end.get(a.end)
            indonesian = bool(_ID_NOUN.match(sentence[a.start:a.end].lower().split()[0]))
            whole = f_tok is not None and l_tok is not None
            if cfg.activity_noun_knowledge and f_tok is not None and not indonesian:
                # "programming languages"; with a modifier beside it, "programming or
                # scripting languages", "programming/scripting languages"
                h, how = self._knowledge_head_after(sentence, toks, a, f_tok, l_tok)
                if h is not None:
                    f = f_tok if id_sentence else \
                        self._activity_modifiers(sentence, toks, f_tok, verb_tokens, tech)
                    kc = _Cand(toks[f].start, self._head_end(toks, h), "KN", SCORE_HEAD,
                               "head:activity-knowledge")
                    added.append(kc)
                    knowledge.append(kc)
                    removed.append(a)
                    self._fire(f"activity_noun_knowledge:{how}")
                    continue
            if (cfg.activity_noun_knowledge and f_tok is None and l_tok is not None
                    and not indonesian and toks[l_tok].start < a.start
                    and sentence[a.start - 1] == "/" and not toks[l_tok].trail
                    and self._activity_knowledge_head(toks, l_tok + 1)):
                # the noun is the second of two words joined by a slash that share the head:
                # "scripting/programming languages" (review of e0-rules-v3)
                kc = _Cand(toks[l_tok].start, self._head_end(toks, l_tok + 1), "KN",
                           SCORE_HEAD, "head:activity-knowledge")
                added.append(kc)
                knowledge.append(kc)
                removed.append(a)
                self._fire("activity_noun_knowledge:shared-head")
                continue
            if cfg.activity_noun_knowledge and whole:
                # "bahasa pemrograman", and an English activity noun after an Indonesian
                # knowledge head: "bahasa programming", "dasar programming"
                p = f_tok - 1
                hw = _plain(toks[p].low) if p >= 0 else ""
                adjective = (p >= 1 and hw == "dasar"
                             and _plain(toks[p - 1].low) in ID_ABILITY_NOUNS)
                if p >= 0 and not toks[p].punct and not toks[p].breaks and not adjective \
                        and hw in ID_KNOWLEDGE_HEADS \
                        and (indonesian or hw != "fundamental" or id_sentence):
                    e = self._id_modifiers_after(toks, l_tok, verb_tokens, tech)
                    kc = _Cand(toks[p].start, toks[e].end, "KN", SCORE_HEAD,
                               "head-first:activity-knowledge")
                    added.append(kc)
                    knowledge.append(kc)
                    removed.append(a)
                    self._fire("activity_noun_knowledge:head-first")
                    continue
            if cfg.activity_noun_knowledge and any(
                    k.start <= a.start and a.end <= k.end and (k.start, k.end) != (a.start, a.end)
                    for k in knowledge):              # "object-oriented programming"
                removed.append(a)
                self._fire("activity_noun_knowledge:inside")
                continue
            if cfg.activity_noun_modifiers and whole:
                if not indonesian:
                    f = f_tok if id_sentence else \
                        self._activity_modifiers(sentence, toks, f_tok, verb_tokens, tech)
                    if f < f_tok:
                        start = toks[f].start
                        if _norm_term(sentence[start:a.end]) in self._kn_terms_norm:
                            added.append(_Cand(start, a.end, "KN", SCORE_DICT,
                                               "dict:knowledge_term~spacing"))
                            self._fire("activity_noun_modifiers:knowledge-term")
                        else:
                            added.append(_Cand(start, a.end, "SH", SCORE_SUFFIX,
                                               "dict:activity_noun+modifier"))
                            self._fire("activity_noun_modifiers:before")
                        removed.append(a)
                else:
                    e = self._id_modifiers_after(toks, l_tok, verb_tokens, tech)
                    if e > l_tok:
                        added.append(_Cand(a.start, toks[e].end, "SH", SCORE_SUFFIX,
                                           "dict:activity_noun+modifier"))
                        removed.append(a)
                        self._fire("activity_noun_modifiers:after")
        if not removed and not added:
            return cands
        gone = {id(c) for c in removed}
        return [c for c in cands if id(c) not in gone] + added

    # ------------------------------------------------ v3: employer clauses (a)
    def _employer_activities(self, sentence: str, toks: list[Tok],
                             cands: list[_Cand]) -> list[_Cand]:
        """Rules v3 (a, review). An activity noun, a "<x> development" phrase or an
        activity compound whose last word lies in a clause of the employer
        (`_employer_regions`) names the employer's business, not a requirement: no span.
        Verb-led phrases are judged by `_employer_voice`; technologies and knowledge stay."""
        nominal = [c for c in cands if c.label == "SH" and (
            c.rule.startswith("dict:activity_noun") or c.rule.startswith("suffix:")
            or c.rule == "verb-form-noun:activity")]
        if not nominal:
            return cands
        regions = self._employer_regions(sentence, toks)
        if not regions:
            return cands
        spans = [(toks[a].start, toks[b].end) for a, b in regions]
        gone = {id(c) for c in nominal
                if any(s < c.end <= e for s, e in spans)}
        if not gone:
            return cands
        for _ in gone:
            self._fire("employer_voice:activity-noun")
        return [c for c in cands if id(c) not in gone]

    # ------------------------------------------------------------ job titles
    def _title_regions(self, toks: list[Tok], verb_tokens: set[int]) -> list[tuple[int, int]]:
        out = []
        for h, t in enumerate(toks):
            if h == 0 or t.punct or t.low not in self._titles or h in verb_tokens:
                continue
            first = h
            for k in range(h - 1, max(-1, h - 4), -1):
                tk = toks[k]
                if tk.punct or tk.breaks or tk.low in self._function or tk.low in CONJ \
                        or k in verb_tokens:
                    break
                first = k
            out.append((toks[first].start, t.end))
        return out

    # ------------------------------------------------------------- resolving
    @staticmethod
    def _resolve(sentence: str, cands: list[_Cand],
                 titles: list[tuple[int, int]]) -> list[_Cand]:
        # v3: phrases dropped by a v3 rule are never output, but what sat inside them
        # stays inside them (6.9 below), exactly as when they were spans
        shadows = [c for c in cands if c.rule.startswith("shadow:")]
        cands = [c for c in cands if not c.rule.startswith("shadow:")]
        # 7.10: a dictionary hit inside a job title is part of the title, not a requirement
        cands = [c for c in cands
                 if not (c.rule.startswith("dict:") and c.label in ("TT", "KN")
                         and any(a <= c.start and c.end <= b for a, b in titles))]
        # 6.8: a verb whose whole object is technology names is "using X", not an action
        tech = sorted((c for c in cands if c.label == "TT"), key=lambda c: c.start)

        def only_technology(c: _Cand) -> bool:
            pos = c.obj_start
            for t in tech:
                if t.end <= pos:
                    continue
                if t.start > pos and sentence[pos:t.start].strip(" ,/&"):
                    break
                pos = max(pos, t.end)
            return pos >= c.end
        cands = [c for c in cands
                 if not (c.rule == "verb-led" and 0 <= c.obj_start < c.end
                         and only_technology(c))]
        # an "action phrase" that is really a dictionary term ("design patterns") is the term
        terms = [c for c in cands if c.rule.startswith("dict:") and c.label in ("KN", "TT")]
        cands = [c for c in cands
                 if not (c.label == "SH" and not c.rule.startswith("dict:")
                         and any(c.inside(t) for t in terms))]
        # 6.4: within one tag the longest span wins
        kept: list[_Cand] = []
        for c in sorted(cands, key=lambda c: (-c.length, -c.score, c.start, c.label)):
            if not any(k.label == c.label and k.overlaps(c) for k in kept):
                kept.append(c)
        # 6.9: only a technology may sit inside an action / soft-skill phrase
        phrases = [k for k in kept if _is_phrase(k.rule)]
        holders = phrases + shadows
        kept = [c for c in kept
                if c.label == "TT" or c in phrases
                or not any(c.inside(p) and c is not p for p in holders)]
        # different tags crossing without containment: keep the surer, then the longer
        out: list[_Cand] = []
        for c in sorted(kept, key=lambda c: (-c.score, -c.length, c.start, c.label)):
            crossing = [k for k in out if k.label != c.label and k.overlaps(c)
                        and not c.inside(k) and not k.inside(c)]
            same_extent = [k for k in out if k.label != c.label
                           and (k.start, k.end) == (c.start, c.end)]
            if not crossing and not same_extent:
                out.append(c)
        return out

    # ----------------------------------------------------------------- public
    def extract(self, sentence: str) -> list[Pred]:
        if not sentence or not sentence.strip():
            return []
        self._n_sentences += 1
        toks = tokenize(sentence)
        verb_tokens: set[int] = set()
        cands = self._dictionary(sentence)
        acts = {c.start: (c.end, sentence[c.start:c.end].lower())
                for c in cands if c.rule == "dict:activity_noun"}
        tts = [c for c in cands if c.label == "TT"]
        tech = frozenset(x for x, t in enumerate(toks) if not t.punct and any(
            c.start < t.end and t.start < c.end for c in tts)) if tts else frozenset()
        starts = frozenset(c.start for c in cands)
        cands += self._verb_led(sentence, toks, self._hard, "SH", "verb-led", verb_tokens, acts,
                                tech, starts)
        cands += self._verb_led(sentence, toks, self._soft, "SS", "soft-verb", verb_tokens, acts,
                                tech, starts)
        cands += self._head_patterns(toks, verb_tokens)
        if self.config.activity_noun_knowledge or self.config.activity_noun_modifiers:
            cands = self._activity_nouns_v3(sentence, toks, cands, verb_tokens)
        if self.config.employer_voice:
            cands = self._employer_activities(sentence, toks, cands)
        final = self._resolve(sentence, cands, self._title_regions(toks, verb_tokens))
        return dedupe(make_pred(sentence, c.start, c.end, c.label, score=c.score,
                                source=self.name, rule=c.rule) for c in final)

    # the scores are fixed per rule, not probabilities: the router's "uncertain
    # confidence" trigger must not read them (router-v2)
    scores_are_confidences = False

    def manifest(self) -> dict:
        return {"extractor": self.name, "rules_version": RULES_VERSION,
                "rules_switches": self.config.as_dict(),
                "rules_word_lists_sha256": RULE_LISTS_SHA256,
                **self.lexicon.manifest()}


RULE_LISTS_SHA256 = _rule_lists_sha256()
