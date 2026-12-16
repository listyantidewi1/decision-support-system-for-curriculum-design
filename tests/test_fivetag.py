"""Tests for fivetag/ — the extraction conditions E0–E6 and the classifiers D1–D3.

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_fivetag.py

No network, no API key, no spend, no download. The encoder tests train a tiny
randomly-initialised model on SYNTHETIC sentences for a few seconds; they prove
the training loop learns and round-trips through disk, not that any model is
good. The LLM tests use a fake client.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fivetag import TAG_CODES, synthetic                                   # noqa: E402
from fivetag import lexicon as lex                                         # noqa: E402
from fivetag.base import Extractor, Pred, make_pred, to_spans              # noqa: E402
from fivetag.e0_rules import E0Rules, tokenize                             # noqa: E402
from fivetag.evaluate import compare_full, score_full, score_partial      # noqa: E402
from fivetag.typing_d import (ABSTAIN, CONFLICT, CREDENTIAL, EXPERIENCE,   # noqa: E402
                              D1LexiconRegexPriority, D2TaxonomyAnchoredContext,
                              D3Consensus, TypingItem, evaluate_typing)

E0 = E0Rules()


def _got(sentence: str) -> set[tuple[str, str]]:
    return {(p.text, p.label) for p in E0.extract(sentence)}


# --------------------------------------------------------------------- lexicon
def test_lexicon_loads_every_file_and_has_a_stable_hash():
    lx = lex.load("v1")
    assert len(lx.sha256) == 64 and lx.version == "v1"
    assert lx.sha256 == lex.lexicon_sha256(lex.LEXICON_ROOT / "v1")
    for file, section in [("technologies", ""), ("soft_skills", ""), ("work_behaviors", ""),
                          ("knowledge", "heads"), ("knowledge", "terms"), ("knowledge", "groups"),
                          ("actions", "verbs"), ("actions", "activity-nouns"),
                          ("actions", "soft-verbs"), ("boundaries", "lead-ins"),
                          ("boundaries", "stops"), ("boundaries", "function-words"),
                          ("boundaries", "title-heads")]:
        assert lx.entries(file, section), f"{file}:{section} is empty"


def test_lexicon_hash_ignores_line_endings_but_not_content():
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "a", Path(tmp) / "b"
        for folder, nl in ((a, b"\n"), (b, b"\r\n")):
            folder.mkdir()
            for name in lex.FILES:
                (folder / f"{name}.txt").write_bytes(b"one" + nl + b"two" + nl)
        assert lex.lexicon_sha256(a) == lex.lexicon_sha256(b)
        (b / "actions.txt").write_bytes(b"one\r\nthree\r\n")
        assert lex.lexicon_sha256(a) != lex.lexicon_sha256(b)


def test_lexicon_parse_sections_and_case_sensitive_mark():
    got = lex.parse("# c\nPython\nGo !cs\n[verbs]\nbuild building\n")
    assert [e.text for e in got[""]] == ["Python", "Go"]
    assert got[""][1].case_sensitive and not got[""][0].case_sensitive
    assert got["verbs"][0].text == "build building"


def test_stops_keep_to_with_when_inside_the_span():
    stops = lex.load("v1").words("boundaries", "stops")
    assert {"using", "for", "in"} <= stops
    assert not ({"to", "with", "when"} & stops)


def test_missing_lexicon_version_is_an_error():
    try:
        lex.load("v999")
    except FileNotFoundError:
        return
    raise AssertionError("a missing lexicon version must not load")


# -------------------------------------------------------------------------- E0
def test_e0_is_an_extractor_and_is_deterministic():
    assert isinstance(E0, Extractor)
    s = "Develop REST APIs using Spring Boot and PostgreSQL."
    assert E0.extract(s) == E0.extract(s)
    m = E0.manifest()
    # the default dictionary is the project's (v5 since the researcher's decision of
    # 2026-12-11, EXP-068); v1 is still loadable by name for the earlier numbers
    assert lex.DEFAULT_VERSION == "v5" and m["lexicon_version"] == "v5"
    assert m["lexicon_sha256"] == lex.load().sha256 and m["rules_version"]
    assert lex.load("v1").sha256 != m["lexicon_sha256"]


def test_e0_rules_v2_read_through_a_list_of_qualities_or_verbs_to_the_object():
    """Rules v2 (EXP-035): in v1 a comma ended a verb's object, which cut 97
    competencies of the whole-pool run before their noun ("Write clean"). The repair
    must hold in rules v3 (the repairs of the EXP-038 trace), with its rules on and with
    every switch off. The sentences are invented."""
    from fivetag.e0_rules import RULES_VERSION, RulesConfig
    assert RULES_VERSION == "e0-rules-v3"
    for cfg in (RulesConfig(), RulesConfig.v2()):
        e0 = E0Rules(version="v2", config=cfg)

        def sh(s):
            return [s[p.start:p.end] for p in e0.extract(s) if p.label == "SH"]
        # a list of qualities in front of the object belongs to the object
        assert sh("Write clean, efficient, maintainable, and well-tested parser code.") == \
            ["Write clean, efficient, maintainable, and well-tested parser code"]
        assert sh("Build scalable, reusable, and maintainable ledger components.") == \
            ["Build scalable, reusable, and maintainable ledger components"]
        assert sh("deliver high‑quality, scalable web applications.") == \
            ["deliver high‑quality, scalable web applications"]
        # a verb list goes on with verbs the lexicon lacks, in the list's own form
        assert sh("Design, develop, and manage databases to support data integrity.")[0] == \
            "Design, develop, and manage databases"
        assert sh("Experience in designing, developing, extending, and supporting custom "
                  "tools.") == ["designing, developing, extending, and supporting custom tools"]
        assert sh("Tim ini merancang, mengimplementasikan, dan mengevaluasi proses QA "
                  "internal.") == ["merancang, mengimplementasikan, dan mengevaluasi proses QA "
                                   "internal"]
        # unchanged from v1: an object that already holds a noun ends at its comma; no
        # noun, no continuation; a noun is not taken for a verb of the list
        assert sh("Develop web applications, APIs, and microservices.") == \
            ["Develop web applications"]
        assert sh("Write clean.") == ["Write clean"]
        assert sh("Keep the code clean, and test it often.") == []
        assert sh("Design, develop, documentation and testing of systems.") == ["Design, develop"]


# ------------------------------- E0 rules v3 (the repairs of the EXP-038 trace)
# Every sentence below is invented for the test; none is taken from a posting.
def _spans(sentence: str, **switches) -> list[tuple[str, str]]:
    """(text, tag) of the spans of E0 rules v3 on lexicon v2, with the named switches."""
    from fivetag.e0_rules import RulesConfig
    e0 = E0Rules(version="v2", config=RulesConfig(**switches))
    return [(p.text, p.label) for p in e0.extract(sentence)]


def _sh(sentence: str, **switches) -> list[str]:
    return [t for t, label in _spans(sentence, **switches) if label == "SH"]


def test_e0_rules_v3_switches_off_give_back_the_v2_rules():
    from fivetag.e0_rules import RULE_DESCRIPTIONS, RulesConfig
    names = set(RulesConfig().as_dict())
    assert names == set(RULE_DESCRIPTIONS)                 # every rule says what it does
    assert all(RulesConfig().as_dict().values())
    assert not any(RulesConfig.v2().as_dict().values())
    assert RulesConfig().without("relational").relational is False
    try:
        RulesConfig().without("no_such_rule")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown switch must be refused")
    off = {n: False for n in names}
    # with every switch off, each v3 rule's case comes out as it did in v2
    assert _sh("We build secure payment platforms for retailers.", **off) == \
        ["build secure payment platforms"]
    assert _sh("Build reporting dashboards to support decision-making.", **off) == \
        ["Build reporting dashboards", "support decision-making"]
    assert ("Build strong relationships with clients and vendors", "SH") in \
        _spans("Build strong relationships with clients and vendors.", **off)
    assert _sh("Wajib memahami dasar pemrograman.", **off) == ["pemrograman"]
    assert _sh("Test cases must be reviewed by the lead.", **off) == \
        ["Test cases must be reviewed"]
    assert _sh("Build intelligent, usable dashboards for operators.", **off) == \
        ["Build intelligent"]
    m = E0Rules(version="v2").manifest()
    assert m["rules_version"] == "e0-rules-v3" and m["rules_switches"] == RulesConfig().as_dict()
    assert len(m["rules_word_lists_sha256"]) == 64


def test_e0_v3_employer_voice_opens_no_span():
    for s in ("We build secure payment platforms for retailers.",
              "Our team will deliver new mobile features every sprint.",
              "Kami mengembangkan aplikasi kasir untuk ratusan toko.",
              "The company is committed to creating an inclusive workplace."):
        assert _sh(s) == [], s
        assert _sh(s, employer_voice=False), s              # the ablation brings it back
    # the candidate, the role, or a "we" after the candidate is no employer voice
    assert _sh("We are looking for an engineer to build data pipelines.") == \
        ["build data pipelines"]
    assert _sh("We expect you to design database schemas.") == ["design database schemas"]
    assert _sh("You will help us decide how we evaluate our ranking models.") == \
        ["evaluate our ranking models"]
    assert _sh("This role exists to build and scale the billing platform.") == \
        ["build and scale the billing platform"]
    # "our team" is the subject only with a finite word after it; here it is the object
    # of "with" and the candidate builds
    assert _sh("Partner with our platform team to help build internal tooling.") == \
        ["build internal tooling"]
    # Indonesian "kami" after a preposition is "us", an object: the candidate develops
    assert _sh("Bergabunglah bersama tim kami untuk mengembangkan aplikasi kasir.") == \
        ["mengembangkan aplikasi kasir"]
    # an activity noun in the clause of an employer subject names its business (review)
    for s in ("We specialise in mobile app development for banks.",
              "Our studio focuses on web development and cloud consulting.",
              "Kami bergerak di bidang pengembangan aplikasi dan pemrograman web."):
        assert _sh(s) == [], s
        assert _sh(s, employer_voice=False), s
    # ... but not when the employer requires, seeks or wants it, or when it describes the
    # person hired
    assert _sh("We are looking for an engineer with mobile app development experience.") == \
        ["mobile app development"]
    assert _sh("We need strong programming skills.") == ["programming"]
    assert _sh("We are a team of engineers doing backend development.") == \
        ["engineers doing backend development"]


def test_e0_v3_purpose_and_goal_clauses_open_no_hard_skill_span():
    # a generic outcome after a finished action is its "why" (C4, C6)
    assert _sh("Build reporting dashboards to support decision-making.") == \
        ["Build reporting dashboards"]
    assert _sh("Refactor legacy modules while maintaining high quality standards.") == \
        ["Refactor legacy modules"]
    assert _sh("Automate the release process so that teams can deliver faster.") == \
        ["Automate the release process"]
    assert _sh("Membuat laporan penjualan agar tim dapat memelihara kualitas layanan.") == \
        ["Membuat laporan penjualan"]
    assert _sh("Grow with a team that helps clients to create lasting value.") == []
    # real skills after "to", and purpose clauses with an object of work, stay
    assert _sh("Ability to develop web applications.") == ["develop web applications"]
    assert _sh("Know how to configure Linux servers.") == ["configure Linux servers"]
    assert _sh("Responsible for designing database schemas.") == ["designing database schemas"]
    assert _sh("Work with designers to deliver new checkout features.") == \
        ["deliver new checkout features"]
    assert _sh("Work with stakeholders to build analytics solutions.") == \
        ["build analytics solutions"]
    assert _sh("Build reporting dashboards to support decision-making.",
               purpose_clause=False)[-1] == "support decision-making"
    # a purpose infinitive whose verb the lexicon lacks ends the object too (C4)
    assert _sh("Analyze log files to identify slow queries.") == ["Analyze log files"]
    assert _sh("Analyze log files to quickly identify slow queries.") == ["Analyze log files"]
    assert _sh("Analyze log files to identify slow queries.", purpose_clause=False) == \
        ["Analyze log files to identify slow queries"]
    # ... after at least two words of object: a lone noun is specified by the infinitive
    assert _sh("Develop tools to track customer orders.") == \
        ["Develop tools to track customer orders"]
    assert _spans("Communicate with clients to understand their goals.") == \
        [("Communicate with clients", "SS")]
    # ... but "to" before a noun is a preposition of the object (guideline 6.2 example)
    assert _sh("Deploy the services to cloud environments.") == \
        ["Deploy the services to cloud environments"]
    # in a purpose clause the head of each item decides (C4: the why is trailing context),
    # also with a noun in front of it; outside one the stricter C6 test holds (below)
    assert _sh("Profile slow endpoints to improve application stability.") == \
        ["Profile slow endpoints"]
    assert _sh("Review pull requests to maintain code quality and system reliability.") == \
        ["Review pull requests"]
    assert _sh("Profile slow endpoints to improve application stability.",
               purpose_clause=False) == ["Profile slow endpoints",
                                         "improve application stability"]
    # "and" in a purpose clause mostly joins modifiers of one head or two outcomes: the
    # head of the last noun phrase decides
    assert _sh("Build data marts to support analytics and reporting needs.") == \
        ["Build data marts"]
    assert _sh("Profile slow endpoints to improve coverage and efficiency.") == \
        ["Profile slow endpoints"]
    assert _sh("Refactor legacy modules while maintaining ethical and legal standards.") == \
        ["Refactor legacy modules"]
    # ... but an action of work in the clause keeps its own span
    assert "build data pipelines" in " ".join(
        _sh("Work with analysts to support reporting and build data pipelines."))
    # ... and a name is no outcome ("Value at Risk"), the lower-case words are
    assert _sh("Build risk engines to deliver Value at Risk figures.") == \
        ["Build risk engines", "deliver Value at Risk figures"]
    assert _sh("Build risk engines to deliver value at risk figures.") == \
        ["Build risk engines"]
    # "guna" opens a purpose clause only in front of a verb; "tepat guna" is "fit for use"
    assert _sh("Membuat laporan guna meningkatkan kinerja tim.") == ["Membuat laporan"]
    assert _sh("Membangun teknologi tepat guna untuk desa.") == \
        ["Membangun teknologi tepat guna"]


def test_e0_v3_a_pure_outcome_object_gets_no_hard_skill_span_anywhere():
    # convention C6: "add value to the business" is no tag, wherever it stands
    assert _sh("Deliver business value to customers.") == []
    assert _sh("Build the future of payments.") == []
    assert _sh("Create impact across every region.") == []
    assert _sh("Deliver business value to customers.", generic_outcome=False) == \
        ["Deliver business value to customers"]
    # an object of work stays, also with an outcome verb
    assert _sh("Improve search ranking for product pages.") == ["Improve search ranking"]
    assert _sh("Create reusable components for the design system.") == \
        ["Create reusable components"]
    # review: the object is a pure outcome only when nothing but degree, evaluation or
    # other outcome words stand in front of its head; a noun in front names a thing that is
    # worked on, and a capitalised head after a lower-case word is a name
    assert _sh("Deliver measurable results.") == []
    assert _sh("Deliver lasting business value.") == []
    # an abstract outcome stays one whatever noun names it; words of degree or outcome
    # joined by "and" share its head; a thing of work beside it keeps the phrase
    assert _sh("Improve patient outcomes across clinics.") == []
    assert _sh("Build the Future of Ledgers.") == []
    assert _sh("Deliver measurable customer and business impact.") == []
    assert _sh("Deliver software and value to clients.") == \
        ["Deliver software and value to clients"]
    assert _sh("Improve search results for the help centre.") == ["Improve search results"]
    assert _sh("Improve battery life on wearable devices.") == \
        ["Improve battery life on wearable devices"]
    assert _sh("Maintain test results in the release dashboard.") == ["Maintain test results"]
    assert _sh("Create a 3D game world for the arcade cabinet.") == ["Create a 3D game world"]
    assert _sh("You will maintain Value at Risk models.") == ["maintain Value at Risk models"]
    # ... and every item of the object must be one: a first item of work keeps the phrase
    assert _sh("Develop and evaluate retrieval models and report evaluation results.") == \
        ["Develop and evaluate retrieval models and report evaluation results"]
    # a team in front of an outcome clause is read before the outcome (C5)
    assert _spans("Develop a motivated team and ensure their lasting success.") == \
        [("Develop a motivated team and ensure their lasting success", "SS")]


def test_e0_v3_relationships_and_teams_are_soft_skills_and_self_development_is_none():
    for s, rule_text in (("Build strong relationships with clients and vendors.",
                          "Build strong relationships with clients and vendors"),
                         # qualities joined by "and" share the head
                         ("Builds strong and trusting relationships with partners and vendors.",
                          "Builds strong and trusting relationships with partners and vendors"),
                         ("Build and maintain trust with partner banks.",
                          "Build and maintain trust with partner banks"),
                         ("Build a high-performing team of data engineers.",
                          "Build a high-performing team of data engineers"),
                         ("Mengembangkan keterampilan teknis tim.",
                          "Mengembangkan keterampilan teknis tim")):
        assert _spans(s) == [(rule_text, "SS")], s
        assert (rule_text, "SH") in _spans(s, relational=False), s
    # growing one's own skills or career is no skill of the job
    assert _sh("Develop your skills in a supportive environment.") == []
    assert _sh("A yearly budget for professional development.") == []
    assert _sh("Background in professional mobile development.") == ["mobile development"]
    # a technical relationship, and capacities that are used rather than grown, stay SH
    assert _sh("Develop entity relationships in the data model.") == \
        ["Develop entity relationships"]
    assert _sh("Integrate plugins and skills with the agent runtime.") == \
        ["Integrate plugins and skills with the agent runtime"]
    # work done for a team stays the work; helping or training the team itself is SS
    assert _sh("Support finance teams with reporting and reconciliation requests.") == \
        ["Support finance teams with reporting and reconciliation requests"]
    assert _spans("Support the billing team.") == [("Support the billing team", "SS")]
    assert _spans("Train new team members on deployment tooling.") == \
        [("Train new team members on deployment tooling", "SS")]
    # ... also when a stop word ("in", "through", "by", "for") has ended the object (review)
    for s, rule_text in (("Support the payments team in quarterly reconciliation.",
                          "Support the payments team"),
                         ("Support the mobile teams through pairing sessions.",
                          "Support the mobile teams"),
                         ("Support partner teams by answering integration questions.",
                          "Support partner teams"),
                         ("Support the analytics team for ad hoc data pulls.",
                          "Support the analytics team")):
        assert (rule_text, "SH") in _spans(s) and ("SS" not in {lb for _, lb in _spans(s)}), s
    # a second verb before the capacity word, listed or not, makes it another action:
    # sharing knowledge with the team is not developing the team
    assert not [t for t, label in _spans(
        "Join design reviews to maintain readable code and share knowledge across the team.")
        if label == "SS"]
    # review: the object is read item by item; a technical item keeps the phrase SH
    # (section 5 asks for SH before SS), as does a relative clause ("our managers trust")
    assert _sh("Improve payment security and customer trust.") == \
        ["Improve payment security and customer trust"]
    assert _sh("Build the dashboards our managers trust.") == \
        ["Build the dashboards our managers trust"]
    assert _sh("Support end users and staff.") == ["Support end users and staff"]
    # ... a second action in the object ("and provide ...") is read with its own verb: other
    # work keeps the phrase SH, an outcome adds nothing
    assert _sh("Support engineering teams and provide operational support for backend "
               "systems.") == ["Support engineering teams and provide operational support"]
    assert _sh("Build trust with partners and drive adoption of the platform.") == \
        ["Build trust with partners and drive adoption"]
    assert _sh("Develop your skills and achieve your goals.") == []
    # ... a relationship of data or systems is technical, also when the complement says so
    assert _sh("Maintain relationships between tables in the warehouse.") == \
        ["Maintain relationships between tables"]
    assert _sh("Mengembangkan relasi antar tabel basis data.") == \
        ["Mengembangkan relasi antar tabel basis data"]
    assert _sh("Maintain consensus across distributed nodes.") == \
        ["Maintain consensus across distributed nodes"]
    # ... the skills of an artefact are no self-development; a person's own skills are
    assert _sh("Develop custom Alexa skills for home devices.") == \
        ["Develop custom Alexa skills"]
    assert _sh("Build new skills for our AI agent.") == ["Build new skills"]
    assert _sh("Develop your skills for a cloud certificate.") == []
    # ... the growth of other people is people development (C5), one's own is none
    assert _spans("Support career growth of engineers.") == \
        [("Support career growth of engineers", "SS")]
    assert _sh("Support your professional development.") == []
    assert _spans("Mengembangkan potensi karyawan.") == \
        [("Mengembangkan potensi karyawan", "SS")]


def test_e0_v3_an_activity_noun_before_a_knowledge_head_is_knowledge():
    # rules 7.1 and 7.9: "programming" in "programming languages" is no hard skill
    assert _spans("Proficiency in programming languages such as Python and Java.") == \
        [("programming languages", "KN"), ("Python", "TT"), ("Java", "TT")]
    assert _spans("Solid grasp of programming concepts.") == [("programming concepts", "KN")]
    assert _spans("Sangat menguasai bahasa pemrograman Kotlin.") == \
        [("bahasa pemrograman", "KN"), ("Kotlin", "TT")]
    assert _spans("Wajib memahami dasar pemrograman.") == [("dasar pemrograman", "KN")]
    assert _spans("Use of automated testing frameworks.") == \
        [("automated testing frameworks", "KN")]
    # ... also beside a second modifier that shares the head
    assert _spans("Some exposure to programming or scripting languages.") == \
        [("programming or scripting languages", "KN")]
    assert _spans("Good command of programming/scripting languages.") == \
        [("programming/scripting languages", "KN")]
    assert _spans("A grasp of general purpose programming languages helps.") == \
        [("general purpose programming languages", "KN")]
    assert _sh("Some exposure to programming or scripting languages.",
               activity_noun_knowledge=False) == ["programming"]
    # the activity itself stays a hard skill; after "kemampuan" the word "dasar" means
    # "basic" and is no knowledge head
    assert _sh("Excellent programming skills are essential.") == ["programming"]
    assert _sh("Mampu melakukan pemrograman web.") == ["melakukan pemrograman web"]
    assert _spans("Memiliki kemampuan dasar pemrograman Kotlin.") == \
        [("pemrograman", "SH"), ("Kotlin", "TT")]
    # an Indonesian sentence that borrows "fundamental" as the head
    assert _spans("Memahami fundamental pemrograman.") == [("fundamental pemrograman", "KN")]
    assert _sh("Wajib memahami dasar pemrograman.", activity_noun_knowledge=False) == \
        ["pemrograman"]
    # review: an English activity noun after an Indonesian knowledge head, a head written
    # "language(s)", and a slash in front of the noun
    assert _spans("Menguasai bahasa programming seperti Kotlin.") == \
        [("bahasa programming", "KN"), ("Kotlin", "TT")]
    assert _spans("Paham dasar programming dan basis data.") == [("dasar programming", "KN")]
    assert _spans("Fluent in a scripting/programming language.") == \
        [("scripting/programming language", "KN")]
    assert _spans("Knowledge of programming language(s) such as Go.") == \
        [("programming language(s)", "KN"), ("Go", "TT")]


def test_e0_v3_an_activity_noun_keeps_the_words_that_change_its_meaning():
    # rule 6.4: "server-side programming" must not shrink to "programming"
    assert _sh("Years of server-side programming.") == ["server-side programming"]
    assert _sh("Experience with functional programming and systems programming.") == \
        ["functional programming", "systems programming"]
    assert _sh("Pengalaman pemrograman web.") == ["pemrograman web"]
    # a modifier written as two words, one of them evaluative alone ("level")
    assert _sh("Some practice in low level programming.") == ["low level programming"]
    # ... but not a degree word, a technology name, or the end of a lost list item (C3)
    assert _sh("Comfortable with remote debugging and general debugging.") == \
        ["remote debugging", "debugging"]
    assert _sh("Comfortable with Python programming at work.") == ["programming"]
    assert _sh("Daily work: test plans code review and release planning.") == ["code review"]
    # a knowledge term of the lexicon written another way is that term
    assert _spans("Sound grasp of object-oriented programming.") == \
        [("object-oriented programming", "KN")]
    assert _sh("Years of server-side programming.", activity_noun_modifiers=False) == \
        ["programming"]
    # review: the particle of a phrasal verb and a manner word are no modifiers
    assert _sh("Carry out regression testing each sprint.") == ["regression testing"]
    assert _sh("Give thoughtful code reviews.") == ["code reviews"]


def test_e0_v3_a_verb_form_that_begins_a_compound_noun_is_no_action():
    assert _sh("Test cases must be reviewed by the lead.") == []
    assert _sh("Training is provided during the first month.") == []
    assert _sh("Knowledge of building codes is a plus.") == []
    assert _sh("Maintain the changelog, release notes and upgrade guides.") == \
        ["Maintain the changelog"]
    # a compound noun in an object no longer cuts it
    assert _sh("Write concise test plans and test cases for each release.") == \
        ["Write concise test plans and test cases"]
    # the verbs themselves are still verbs
    assert _sh("Test the checkout flow on several browsers.") == \
        ["Test the checkout flow on several browsers"]
    assert _sh("Train classification models on labelled data.") == \
        ["Train classification models on labelled data"]
    assert _sh("Test cases must be reviewed by the lead.", verb_form_noun=False) == \
        ["Test cases must be reviewed"]
    # a compound that itself names an action is an activity noun: a hard skill of its own
    # words, where v2 had read its first word as a verb (prompt v1)
    assert _sh("Test automation is a strong plus here.") == ["Test automation"]
    assert _sh("Test automation (browser and service level).") == ["Test automation"]
    assert _sh("Release management experience is required.") == ["Release management"]
    assert _sh("Design reviews and architecture decisions.") == ["Design reviews"]
    assert _sh("Write unit tests for the code you create, and contribute to test "
               "automation.") == ["Write unit tests", "test automation"]
    # ... and a thing when another noun follows it
    assert _sh("Write test plans and test automation scripts.") == \
        ["Write test plans and test automation scripts"]
    assert _sh("Test automation is a strong plus here.", verb_form_noun=False) == \
        ["Test automation is a strong plus here"]
    # review: a compound is a noun only when it ends the noun phrase; before another noun
    # the first word is the verb, as in v2; a verb after "and" makes it a verb too
    assert _sh("Test data migrations before each release.") == \
        ["Test data migrations before each release"]
    assert _sh("Secure development environments and CI runners.") == \
        ["Secure development environments and CI runners"]
    assert _sh("Review processes and recommend improvements.") == \
        ["Review processes and recommend improvements"]
    assert _sh("Build pipelines and test data flows end to end.") == \
        ["Build pipelines", "test data flows end to end"]
    # ... and an object that goes on past a compound stops at a second action or at a list
    # item that lost its punctuation
    assert _sh("Write test plans and test cases and conduct exploratory sessions.") == \
        ["Write test plans and test cases"]
    assert _sh("Write test plans and test cases Hands-on experience with Jira.") == \
        ["Write test plans and test cases"]
    # ... and a verb at that lost boundary opens the next item, which v2 had reached
    assert _sh("Create test plans and test cases Write and maintain parser scripts.") == \
        ["Create test plans and test cases", "Write and maintain parser scripts"]


def test_e0_v3_more_quality_words_and_shared_activity_nouns_complete_the_object():
    assert _sh("Write thorough, comprehensive and well-organised acceptance tests.") == \
        ["Write thorough, comprehensive and well-organised acceptance tests"]
    assert _sh("Build intelligent, usable dashboards for operators.") == \
        ["Build intelligent, usable dashboards"]
    assert _sh("Maintain a stable, secure build environment.") == \
        ["Maintain a stable, secure build environment"]
    assert _sh("Build intelligent, usable dashboards for operators.", quality_words=False) == \
        ["Build intelligent"]
    # modifiers joined by "and" share the activity noun after them
    assert _sh("Perform unit and integration testing of new services.") == \
        ["Perform unit and integration testing of new services"]
    assert _sh("Perform unit and integration testing of new services.",
               shared_activity_head=False) == ["Perform unit", "integration testing"]


# The frozen-v2 snapshot. Invented sentences (a fixed list from this file, and nonsense
# drawn with a fixed seed from a fixed vocabulary of the words the v3 rules read, lexicon
# words and punctuation) and the SHA-256 of what git HEAD's e0-rules-v2 returned for them
# (commit "fix(fivetag): E0 rules v2 no longer cut a phrase at a comma inside a list; ...",
# rules file e0-rules-v2): spans, tags, rule names, scores and order. Changing the
# vocabulary, the list or the draw changes the stored hashes.
_SNAPSHOT_WORDS = """
we we're our kami kita tim perusahaan you anda the a an of with in for by through to on at
as is are will can must also help committed build builds building develop developing
maintain support supporting deliver improve create design test testing release training
train secure review monitor monitoring operating document research debug debugging write
implement deploy configure automate analyze perform integrate collaborate communicate lead
mentor coach programming pemrograman scripting coding refactoring code reviews unit
integration regression manual automated languages language concepts principles
fundamentals tools frameworks techniques bahasa dasar konsep logika cases plans notes data
automation management scripts suites coverage environments systems codes team teams staff
members engineers developer relationships trust rapport consensus collaboration skills
career growth knowledge expertise yourself professional personal value impact results
future outcomes quality standards performance decision-making business customers projects
solutions time faster web mobile server-side functional low level general purpose APIs
pipelines dashboards services models platform applications databases schemas tables
entities nodes Python Java Kotlin AWS Docker React SQL clean scalable efficient detailed
comprehensive usable lasting high strong measurable reliable new and or dan while so that
agar guna untuk sehingga mengembangkan membangun memelihara membuat aplikasi sistem
keterampilan hubungan relasi tabel focuses specialise offer need looking seeking Value
Alexa , , , language(s) scripting/programming carry out thoughtful Alteryx Redshift
DynamoDB""".split()
_SNAPSHOT_FIXED = (
    "We build secure payment platforms for retailers.",
    "Build reporting dashboards to support decision-making.",
    "Refactor legacy modules while maintaining high quality standards.",
    "Membuat laporan penjualan agar tim dapat memelihara kualitas layanan.",
    "Build strong relationships with clients and vendors.",
    "Support the payments team in quarterly reconciliation.",
    "Improve payment security and customer trust.",
    "Develop your skills in a supportive environment.",
    "Proficiency in programming languages such as Python and Java.",
    "Some exposure to programming or scripting languages.",
    "Sangat menguasai bahasa pemrograman Kotlin.",
    "Years of server-side programming.",
    "Test cases must be reviewed by the lead.",
    "Write test plans and test cases and conduct exploratory sessions.",
    "Write thorough, comprehensive and well-organised acceptance tests.",
    "Perform unit and integration testing of new services.",
    "Deliver lasting business value.",
    "We specialise in mobile app development for banks.",
    "Fluent in a scripting/programming language.",
    "Membangun teknologi tepat guna untuk desa.",
)
SNAPSHOT_V2_SHA256 = {
    "v1": "f50d08b35c99cb66be8930e865330203c45101bfaafbd09e3cd802644d785d0a",
    "v2": "f501ccdbd8036e45b7041d2e95d8863cbb034df2cddaeeccd33f8053611dceeb",
}


def _snapshot_sentences(n: int = 3000, seed: int = 20261122) -> list[str]:
    import random
    rng = random.Random(seed)
    out = list(_SNAPSHOT_FIXED)
    for _ in range(n):
        words = [rng.choice(_SNAPSHOT_WORDS) for _ in range(rng.randint(3, 18))]
        if rng.random() < 0.6:
            words[0] = words[0][:1].upper() + words[0][1:]
        s = " ".join(words).replace(" ,", ",")
        out.append(s + rng.choice((".", "", ";", ":", "!")))
    return out


def _outputs_sha256(e0, sentences: list[str]) -> str:
    import hashlib
    rows = [[(p.start, p.end, p.label, p.rule, p.score) for p in e0.extract(s)]
            for s in sentences]
    return hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()


def test_e0_rules_v3_all_switches_off_reproduce_the_stored_v2_outputs():
    """The ablation baseline must be e0-rules-v2 exactly, not only on the few cases above:
    RulesConfig.v2() on the snapshot gives the outputs git HEAD's v2 gave, under lexicons
    v1 and v2 (review of e0-rules-v3)."""
    from fivetag.e0_rules import RulesConfig
    sentences = _snapshot_sentences()
    for lex, want in SNAPSHOT_V2_SHA256.items():
        got = _outputs_sha256(E0Rules(version=lex, config=RulesConfig.v2()), sentences)
        assert got == want, (lex, got)


def test_e0_v3_rule_report_counts_without_changing_outputs():
    sentences = ["We build secure payment platforms for retailers.",
                 "Build reporting dashboards to support decision-making.",
                 "Develop your skills in a supportive environment.",
                 "Solid grasp of programming concepts.",
                 "Test cases must be reviewed by the lead.",
                 "Deliver business value to customers."]
    e0 = E0Rules(version="v2")
    first = [e0.extract(s) for s in sentences]
    again = [e0.extract(s) for s in sentences]
    assert first == again == [E0Rules(version="v2").extract(s) for s in sentences]
    rep = e0.rule_report()
    assert rep["rules_version"] == "e0-rules-v3" and rep["n_sentences"] == 12
    for rule in ("employer_voice", "purpose_clause", "generic_outcome", "relational",
                 "activity_noun_knowledge", "verb_form_noun"):
        assert rep["fired_by_rule"].get(rule, 0) >= 2, (rule, rep["fired_by_rule"])
    assert set(rep["rules"]) == set(rep["switches"])
    e0.reset_rule_counts()
    assert e0.rule_report()["n_sentences"] == 0 and not e0.rule_report()["fired"]
    # an ablated rule never fires
    off = E0Rules(version="v2", config=E0Rules(version="v2").config.without("purpose_clause"))
    off.extract(sentences[1])
    assert "purpose_clause" not in off.rule_report()["fired_by_rule"]


def test_e0_offsets_always_match_the_text():
    for row in synthetic.generate(150, seed=7):
        for p in E0.extract(row["text"]):
            assert row["text"][p.start:p.end] == p.text and p.label in TAG_CODES


def test_e0_empty_and_boilerplate_sentences_give_nothing():
    assert E0.extract("") == [] and E0.extract("   ") == []
    assert E0.extract("Our office is located in Jakarta.") == []


def test_e0_technology_is_not_matched_inside_a_longer_word():
    assert ("Java", "TT") not in _got("Experience with JavaScript.")
    assert ("JavaScript", "TT") in _got("Experience with JavaScript.")
    assert ("Go", "TT") not in _got("We go to the office.")          # case-sensitive entry
    assert ("Go", "TT") in _got("Python, Java, and Go.")


def test_e0_list_items_are_separate_spans():
    assert {("Python", "TT"), ("Java", "TT"), ("Docker", "TT")} <= _got("Python, Java, Docker.")


def test_e0_version_number_stays_with_the_technology_but_years_do_not():
    assert ("Java 17", "TT") in _got("Experience with Java 17, Vue 3, and Python 3.11.")
    assert ("Python 3.11", "TT") in _got("Experience with Java 17, Vue 3, and Python 3.11.")
    got = _got("Experience with Python 3 years minimum.")
    assert ("Python", "TT") in got and ("Python 3", "TT") not in got


def test_e0_full_name_with_acronym_is_one_span():
    assert ("Amazon Web Services (AWS)", "TT") in _got("Experience with Amazon Web Services (AWS).")


def test_e0_action_is_cut_before_the_technology():
    got = _got("Build web applications using React.")
    assert ("Build web applications", "SH") in got and ("React", "TT") in got
    got = _got("Membangun aplikasi web menggunakan Laravel.")
    assert ("Membangun aplikasi web", "SH") in got and ("Laravel", "TT") in got


def test_e0_technology_may_sit_inside_an_action_but_knowledge_may_not():
    got = _got("Configure Kubernetes clusters.")
    assert ("Configure Kubernetes clusters", "SH") in got and ("Kubernetes", "TT") in got
    got = _got("Deploy to cloud platforms.")
    assert ("Deploy to cloud platforms", "SH") in got
    assert not any(label == "KN" for _, label in got)


def test_e0_generic_group_is_knowledge_never_a_technology():
    got = _got("Familiarity with NoSQL databases.")
    assert ("NoSQL databases", "KN") in got and ("NoSQL databases", "TT") not in got


def test_e0_ing_form_before_a_knowledge_head_is_a_topic_not_an_action():
    got = _got("Understanding of testing principles.")
    assert ("testing principles", "KN") in got and not any(label == "SH" for _, label in got)


def test_e0_lead_in_words_stay_outside_the_span():
    assert ("Agile principles", "KN") in _got("Understanding Agile principles.")
    assert ("automated testing", "SH") in _got("Experience in automated testing.")
    assert ("communication", "SS") in _got("Strong communication skills.")


def test_e0_job_title_swallows_a_technology_but_not_a_trait():
    assert _got("We are hiring a Backend Developer.") == set()
    assert ("Java", "TT") not in _got("Experience as a Java developer.")
    assert ("detail-oriented", "WB") in _got("We are looking for a detail-oriented developer.")


def test_e0_coordinated_verbs_share_one_span():
    assert ("Design, develop and test web applications", "SH") in _got(
        "Design, develop and test web applications.")


def test_e0_verb_whose_object_is_only_technology_names_is_not_an_action():
    got = _got("Experience in writing Python Kotlin Laravel")
    assert not any(label == "SH" for _, label in got)
    assert {("Python", "TT"), ("Kotlin", "TT"), ("Laravel", "TT")} <= got


def test_e0_same_tag_spans_never_overlap():
    for row in synthetic.generate(200, seed=3):
        ps = E0.extract(row["text"])
        for i, a in enumerate(ps):
            for b in ps[i + 1:]:
                if a.label == b.label:
                    assert a.end <= b.start or b.end <= a.start, (row["text"], a, b)


def test_e0_scores_separate_dictionary_hits_from_patterns():
    by = {p.text: p for p in E0.extract("Build web applications using React.")}
    assert by["React"].score == 1.0 and by["React"].rule.startswith("dict:")
    assert by["Build web applications"].score < 1.0


def test_tokenize_keeps_technology_punctuation_and_records_breaks():
    toks = tokenize("Node.js, C++ and (AWS).")
    assert [t.low for t in toks] == ["node.js", "c++", "and", "aws"]
    assert toks[0].breaks and toks[3].opens and toks[3].ends_clause


# ------------------------------------------------------------------ evaluation
def test_score_full_is_perfect_on_the_reference_and_counts_false_positives():
    rows = synthetic.generate(60, seed=5)
    sents, ref = synthetic.as_reference(rows)
    s = score_full(ref, ref, bootstrap=False)
    assert s["strict"]["f1"] == 1.0 and s["partial"]["f1"] == 1.0
    empty_sid = next(k for k, v in ref.items() if not v)
    hyp = dict(ref)
    hyp[empty_sid] = [make_pred(sents[empty_sid], 0, 3, "TT")]
    s2 = score_full(ref, hyp, bootstrap=False)
    assert s2["strict"]["precision"] < 1.0 and s2["strict"]["recall"] == 1.0


def test_score_full_uses_the_shared_metrics_engine():
    from gold_standard import metrics
    rows = synthetic.generate(80, seed=9)
    sents, ref = synthetic.as_reference(rows)
    hyp = {k: to_spans(E0.extract(v)) for k, v in sents.items()}
    s = score_full(ref, hyp, bootstrap=False)
    direct = metrics.micro(metrics.contribs(ref, hyp, list(ref), "strict"))
    assert s["strict"]["f1"] == direct["f1"] and s["strict"]["tp"] == direct["tp"]


def test_compare_full_reports_the_paired_tests():
    rows = synthetic.generate(60, seed=11)
    sents, ref = synthetic.as_reference(rows)
    a = {k: E0.extract(v) for k, v in sents.items()}
    out = compare_full(ref, a, ref)
    assert "paired_bootstrap_f1" in out and "mcnemar_recall_strict" in out


def test_the_posting_group_check_stands_beside_the_sentence_interval():
    """PREREG_gold_standard_size.md, section 3a: a sensitivity check, never the primary."""
    rows = synthetic.generate(60, seed=11)
    sents, ref = synthetic.as_reference(rows)
    a = {k: E0.extract(v) for k, v in sents.items()}
    groups = {k: f"g{i // 3}" for i, k in enumerate(sorted(ref))}
    plain, both = compare_full(ref, a, ref), compare_full(ref, a, ref, posting_group_of=groups)
    assert "sensitivity_by_posting_group" not in plain
    s = both.pop("sensitivity_by_posting_group")
    assert both == plain                                      # the primary result is unmoved
    assert s["unit"] == "cluster" and s["n_units"] == len(set(groups.values()))
    assert plain["paired_bootstrap_f1"]["unit"] == "sentence"
    assert s["delta"] == plain["paired_bootstrap_f1"]["delta"]
    try:
        compare_full(ref, a, ref, posting_group_of=dict(list(groups.items())[1:]))
    except KeyError:
        pass
    else:
        raise AssertionError("a sentence without a posting group was resampled anyway")


def test_score_partial_matches_the_conformance_scorer():
    from labeling.conformance import ITEMS, score
    preds = {it.item_id: E0.extract(it.sentence) for it in ITEMS}
    mine = score_partial(ITEMS, preds)
    theirs = score(preds, ITEMS)
    assert mine["passed"] == theirs["passed"]
    assert mine["expected_spans_found"] == theirs["expected_spans_found"]
    assert sum(v["found"] for v in mine["expected_found_by_tag"].values()) \
        == mine["expected_spans_found"]


def test_e0_floor_on_the_conformance_set_has_not_silently_dropped():
    """A regression guard, not a result: the lexicon was written with this set
    in view, so the number is optimistic by construction."""
    from labeling.conformance import ITEMS
    s = score_partial(ITEMS, {it.item_id: E0.extract(it.sentence) for it in ITEMS})
    assert s["expected_spans_found"] >= 120, s["expected_spans_found"]
    assert s["expected_found_by_tag"]["TT"]["found"] == s["expected_found_by_tag"]["TT"]["n"]


# ------------------------------------------------------------------- synthetic
def test_synthetic_is_seeded_marked_and_consistent():
    a, b = synthetic.generate(50, seed=1), synthetic.generate(50, seed=1)
    assert a == b and a != synthetic.generate(50, seed=2)
    for r in a:
        assert r["synthetic"] is True and r["sentence_id"].startswith("syn-")
        for s in r["spans"]:
            assert r["text"][s["start"]:s["end"]].strip() == r["text"][s["start"]:s["end"]]
            assert s["label"] in TAG_CODES
    assert {s["label"] for r in synthetic.generate(300, seed=1) for s in r["spans"]} \
        == set(TAG_CODES)


def test_synthetic_contains_nested_technology_and_long_tail_terms():
    rows = synthetic.generate(400, seed=4)
    nested = any(a["label"] == "SH" and b["label"] == "TT" and a["start"] <= b["start"]
                 and b["end"] <= a["end"] for r in rows for a in r["spans"] for b in r["spans"])
    assert nested
    known = lex.load("v1").words("technologies")
    assert any(r["text"][s["start"]:s["end"]].lower() not in known
               for r in rows for s in r["spans"] if s["label"] == "TT")


def test_synthetic_refuses_the_gold_standard_tree_and_unmarked_rows():
    rows = synthetic.generate(3, seed=0)
    for target, bad_rows in ((synthetic.REPO_ROOT / "DATA" / "gold_standard" / "x.jsonl", rows),
                             (Path(tempfile.gettempdir()) / "x.jsonl", [{"text": "a"}])):
        try:
            synthetic.write_jsonl(bad_rows, target)
        except ValueError:
            continue
        raise AssertionError(f"write_jsonl accepted {target}")
    with tempfile.TemporaryDirectory() as tmp:
        p = synthetic.write_jsonl(rows, Path(tmp) / "s.jsonl")
        assert "SYNTHETIC" in p.read_text(encoding="utf-8").splitlines()[0]
        assert synthetic.read_jsonl(p) == rows


# ---------------------------------------------------------------- D1 / D2 / D3
D1 = D1LexiconRegexPriority()
D2 = D2TaxonomyAnchoredContext(D1.lexicon)
D3 = D3Consensus(D1, D2)


def test_d1_examples_from_the_proposal():
    assert D1.classify("minimum 3 years of experience").label == EXPERIENCE
    assert D1.classify("5+ years").label == EXPERIENCE
    assert D1.classify("Bachelor degree in Computer Science").label == CREDENTIAL
    assert D1.classify("Docker").label == "TT"
    assert D1.classify("teamwork").label == "SS"
    assert D1.classify("detail-oriented").label == "WB"
    assert D1.classify("zzz qqq").label == ABSTAIN


def test_d1_priority_table_decides_when_several_rules_match():
    d = D1.classify("Develop REST APIs with Spring Boot")
    assert d.label == "SH" and d.rule == "starts:hard_verb" and len(d.fired) >= 1
    d = D1.classify("design patterns")              # a term AND a verb-led shape
    assert d.label == "KN" and d.rule == "whole:knowledge_term"
    assert "starts:hard_verb" in d.fired            # the losing rule is still recorded
    rules = [r for r, _ in D1.PRIORITY]
    assert rules.index("regex:experience") < rules.index("whole:technology")


def test_d1_case_sensitive_technology_names():
    assert D1.classify("Go").label == "TT"
    assert D1.classify("go").label == ABSTAIN


def test_d2_anchor_methods_exact_normalised_acronym_fuzzy():
    assert D2.anchor("PostgreSQL") == ("TECHNOLOGY", "exact")
    assert D2.anchor("node js") == ("TECHNOLOGY", "normalised")
    assert D2.anchor("Kubernetis") == ("TECHNOLOGY", "fuzzy")
    assert D2.anchor("GCP")[0] == "TECHNOLOGY"
    assert D2.anchor("zzzqqq") == ("NONE", "")
    assert D2.anchor("Got") == ("NONE", "")           # short names are never fuzzy-matched


def test_d2_context_decides_an_unknown_term():
    s = "Experience using Zentrix in production."
    a = s.index("Zentrix")
    assert D2.classify("Zentrix", s, a, a + 7).label == "TT"
    s = "Memahami konsep containerization."
    a = s.index("containerization")
    d = D2.classify("containerization", s, a, a + 16)
    assert d.label == "KN" and d.cue == "UNDERSTAND"
    assert D2.classify("Zentrix").label == ABSTAIN          # no sentence, no cue


def test_d2_known_technology_stays_a_technology_in_an_understanding_context():
    s = "Knowledge of MongoDB is a plus."
    a = s.index("MongoDB")
    assert D2.classify("MongoDB", s, a, a + 7).label == "TT"


def test_d3_agreement_conflict_and_abstention():
    assert D3.classify("Docker").label == "TT"
    assert D3.classify("design patterns").label == "KN"
    s = "Understanding of unit testing."            # D1 reads the span, D2 also the context
    a = s.index("unit testing")
    d = D3.classify("unit testing", s, a, a + 12)
    assert d.label == CONFLICT and d.conflict_kind == "disagree" and len(d.parts) == 2
    assert {p.label for p in d.parts} == {"SH", "KN"}
    s = "Experience using Zentrix in production."
    a = s.index("Zentrix")
    d = D3.classify("Zentrix", s, a, a + 7)
    assert d.label == CONFLICT and d.conflict_kind == "one_abstained"
    assert D3.classify("zzz qqq").label == ABSTAIN


def test_typing_models_are_deterministic_and_describe_themselves():
    for m in (D1, D2, D3):
        assert m.classify("Develop REST APIs") == m.classify("Develop REST APIs")
        assert m.manifest()["typing_version"]
    assert D2.manifest()["fuzzy_threshold"] == 0.90


def test_evaluate_typing_counts_abstention_and_conflict_separately():
    s = "Experience using Zentrix and Docker with good teamwork."
    items = [TypingItem(s, s.index(t), s.index(t) + len(t), lab)
             for t, lab in [("Zentrix", "TT"), ("Docker", "TT"), ("teamwork", "SS")]]
    r1, r3 = evaluate_typing(D1, items), evaluate_typing(D3, items)
    assert r1["abstention_rate"] == 1 / 3 and r1["conflict_rate"] == 0
    assert r3["conflict_rate"] == 1 / 3 and r3["conflict_kinds"]["one_abstained"] == 1
    assert r1["by_class"]["TT"]["recall"] == 0.5 and r1["by_class"]["TT"]["precision"] == 1.0
    assert r1["accuracy_decided"] == 1.0


# ---------------------------------------------------------------- LLM: E4 / E5
from fivetag import llm as L                                               # noqa: E402

SENT = "Build web applications using React and React."


def test_e4_takes_output_as_returned_and_counts_what_is_wrong():
    raw = json.dumps({"spans": [
        {"text": "Build web applications", "label": "SKILL_HARD"},
        {"text": "React", "label": "TT", "occurrence": 2},
        {"text": "Vue", "label": "TT"},                       # not in the sentence
        {"text": "React", "label": "FRAMEWORK"},              # bad label
        {"label": "TT"}]})                                    # missing text
    preds, st = L.parse_unverified(raw, SENT)
    assert {(p.text, p.label, p.start) for p in preds} == {
        ("Build web applications", "SH", 0), ("React", "TT", SENT.rindex("React"))}
    assert st["json_valid"] and not st["schema_ok"]
    assert (st["n_returned"], st["n_unsupported"], st["n_bad_label"], st["n_missing_field"]) \
        == (5, 1, 1, 1)


def test_e4_invalid_json_and_empty_output():
    for raw in (None, "", "I think the answer is React", '{"spans": "none"}'):
        preds, st = L.parse_unverified(raw, SENT)
        assert preds == [] and not st["schema_ok"]
    assert L.parse_unverified("```json\n{\"spans\": []}\n```", SENT)[1]["schema_ok"]
    summary = L.summarise_structure([L.parse_unverified("x", SENT)[1],
                                     L.parse_unverified('{"spans": []}', SENT)[1]])
    assert summary["json_validity"] == 0.5


def test_e5_keeps_only_verified_spans():
    raw = json.dumps({"spans": [{"text": "Build web applications", "label": "SH"},
                                {"text": "Vue", "label": "TT"}]})
    preds, st = L.parse_verified(raw, SENT, "s1", "m")
    assert [(p.text, p.label) for p in preds] == [("Build web applications", "SH")]
    assert st["rejections"]


def test_retriever_is_deterministic_never_returns_the_query_and_refuses_test_rows():
    pool = synthetic.generate(80, seed=21)
    try:
        L.Retriever(pool)                       # not marked as the training split
    except ValueError as e:
        assert "stand_in" in str(e)
    else:
        raise AssertionError("an unmarked pool was accepted without being named")
    r = L.Retriever(pool, stand_in="synthetic", min_similarity=0.0)
    assert r.manifest()["pool"] == "synthetic"
    q = next(p for p in pool if len(p["text"].split()) >= 6)
    top = r.top_k(q["text"], 4, exclude_id=q["sentence_id"])
    assert len(top) == 4 and top == r.top_k(q["text"], 4, exclude_id=q["sentence_id"])
    assert all(t["text"] != q["text"] for t in top)
    assert len(r.manifest()["pool_sha256"]) == 64
    train = [{"sentence_id": f"g{i}", "split": "train", "spans": [], "group_id": g, "text": t}
             for i, (g, t) in enumerate([("A", "Build REST APIs with Python and Django."),
                                         ("B", "Build REST APIs with Python and Flask."),
                                         ("C", "Zzz qqq www.")])]
    own = L.Retriever(train, near_copy=0.99)
    query = "Build REST APIs with Python and FastAPI."
    assert own.manifest()["pool"] == "gold training split"
    # nothing unrelated fills the places, and nothing from the sentence's own group
    assert {t["sentence_id"] for t in own.top_k(query, 3)} == {"g0", "g1"}
    assert [t["sentence_id"] for t in own.top_k(query, 3, exclude_group="A")] == ["g1"]
    assert L.Retriever(train, near_copy=0.5).top_k(query, 3) == []      # near copies left out
    assert own.top_k("Mmm nnn.", 3) == []
    try:
        L.Retriever(train + [dict(train[0], split="dev")])
    except ValueError:
        pass
    else:
        raise AssertionError("a development row was accepted into the retrieval pool")
    try:
        L.Retriever(pool + [{"sentence_id": "t", "text": "x", "spans": [], "split": "test"}])
    except ValueError:
        return
    raise AssertionError("a sealed test row was accepted into the retrieval pool")


def test_e5_messages_put_examples_before_the_sentence():
    pool = synthetic.generate(30, seed=22)
    demos = [r for r in pool if r["spans"]][:2]
    msgs = L.build_e5_messages("Experience with Docker.", demos)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert "Experience with Docker." in msgs[-1]["content"]
    answer = json.loads(msgs[2]["content"])
    assert {s["text"] for s in answer["spans"]} == {
        demos[0]["text"][s["start"]:s["end"]] for s in demos[0]["spans"]}


class _Completions:
    def __init__(self, calls):
        self.calls = calls

    def create(self, **kw):
        self.calls.append(kw)
        text = kw["messages"][-1]["content"]
        spans = [{"text": "Docker", "label": "TT"}] if "Docker" in text else []
        return {"choices": [{"message": {"content": json.dumps({"spans": spans})},
                             "finish_reason": "stop"}],
                "model": kw["model"], "usage": {"prompt_tokens": 100, "completion_tokens": 10}}


class _Client:
    def __init__(self, calls):
        self.chat = type("Chat", (), {"completions": _Completions(calls)})()


PRICE = {"usd_per_m_in": 1.0, "usd_per_m_out": 2.0}
SENTS = {"s1": "Experience with Docker.", "s2": "Our office is located in Jakarta."}


def test_run_llm_caches_caps_spending_and_stays_out_of_the_gold_tree():
    from labeling.run import BudgetError
    calls: list = []
    with tempfile.TemporaryDirectory() as tmp:
        kw = dict(condition="E4", model="fam/model", prices=PRICE, max_usd=1.0,
                  out_dir=Path(tmp), client_factory=lambda m: _Client(calls), log=lambda *_: None)
        out = L.run_llm(SENTS, **kw)
        assert [(p.text, p.label) for p in out["preds"]["s1"]] == [("Docker", "TT")]
        assert out["preds"]["s2"] == [] and out["info"]["n_calls_made"] == 2
        assert out["info"]["structure"]["json_validity"] == 1.0
        again = L.run_llm(SENTS, **kw)
        assert again["info"]["n_calls_made"] == 0 and len(calls) == 2
        try:
            L.run_llm(SENTS, **{**kw, "max_usd": 1e-9, "max_tokens": 601})
        except BudgetError:
            pass
        else:
            raise AssertionError("the spending cap did not stop the run")
        assert len(calls) == 2
    try:
        L.run_llm(SENTS, condition="E4", model="m", prices=PRICE, max_usd=1.0,
                  out_dir=L.REPO_ROOT / "DATA" / "gold_standard" / "x",
                  client_factory=lambda m: _Client(calls), log=lambda *_: None)
    except ValueError:
        return
    raise AssertionError("model output was allowed under DATA/gold_standard/")


def test_run_llm_e5_needs_a_retriever_and_sends_examples():
    calls: list = []
    pool = synthetic.generate(40, seed=23)
    with tempfile.TemporaryDirectory() as tmp:
        kw = dict(model="fam/model", prices=PRICE, max_usd=1.0, out_dir=Path(tmp),
                  client_factory=lambda m: _Client(calls), log=lambda *_: None)
        try:
            L.run_llm(SENTS, condition="E5", **kw)
        except ValueError:
            pass
        else:
            raise AssertionError("E5 ran without a retriever")
        out = L.run_llm(SENTS, condition="E5", retriever=L.Retriever(pool, stand_in="synthetic",
                                              min_similarity=0.0), k=3, **kw)
        assert len(calls[0]["messages"]) == 1 + 2 * 3 + 1
        assert out["info"]["retrieval"]["k"] == 3
        assert [(p.text, p.rule) for p in out["preds"]["s1"]] == [("Docker", "verified")]


def test_from_stored_run_reads_only_the_current_request():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "summary.json").write_text(json.dumps({"request_sha256": "new"}), encoding="utf-8")
        recs = [{"model": "m", "sentence_id": "s1", "request_sha256": "old", "ok": True,
                 "raw": json.dumps({"spans": [{"text": "Experience", "label": "SH"}]})},
                {"model": "m", "sentence_id": "s1", "request_sha256": "new", "ok": True,
                 "raw": json.dumps({"spans": [{"text": "Docker", "label": "TT"},
                                              {"text": "Vue", "label": "TT"}]})}]
        (d / "raw.jsonl").write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
        preds, info = L.from_stored_run(d, "m", SENTS)
        assert [(p.text, p.label) for p in preds["s1"]] == [("Docker", "TT")]
        assert info["n_missing"] == 1 and info["structure"]["unsupported_span_rate"] == 0.5
        verified, _ = L.from_stored_run(d, "m", SENTS, verified=True)
        assert [(p.text, p.rule) for p in verified["s1"]] == [("Docker", "verified")]


# -------------------------------------------------------------------------- E6
from fivetag import typing_d as TD                                             # noqa: E402
from fivetag.router import Route, Router, RouterConfig, TRIGGERS, summarise   # noqa: E402


class _Fixed:
    """An 'LLM' that answers from a table; raises KeyError for anything else."""
    name = "fixed"

    def __init__(self, table):
        self.table, self.asked = table, []

    def extract(self, sentence):
        self.asked.append(sentence)
        return [make_pred(sentence, sentence.index(t), sentence.index(t) + len(t), lab,
                          source="fixed") for t, lab in self.table[sentence]]

    def manifest(self):
        return {"extractor": self.name}


def test_typing_v2_short_initials_are_no_anchor_and_shared_entries_are_counted():
    d2 = TD.D2TaxonomyAnchoredContext()
    assert min(map(len, d2._acronyms)) >= TD.ACRONYM_MIN_LENGTH == 3
    for t in ("HR", "PM", "VS"):
        assert d2.anchor(t)[1] != "acronym"
    items = [TD.TypingItem("Experience with Docker.", 16, 22, "TT")]
    out = TD.evaluate_typing(TD.D3Consensus(), items)
    assert out["agreements"] == 1 == out["agreements_from_the_same_dictionary_entry"]
    assert "not independent" in TD.D3Consensus().manifest()["shared_source"]


def test_router_keeps_a_clean_dictionary_sentence_on_the_nlp_path():
    llm = _Fixed({})
    r = Router(E0, llm).route("Experience with Docker.")
    assert r.path == "nlp" and not r.escalated and llm.asked == []
    assert [(p.text, p.label) for p in r.preds] == [("Docker", "TT")]


def test_router_escalates_on_each_trigger():
    router = Router(E0, None)
    cases = {
        "c_coordination_or_complex": "Docker and Jenkins or Kubernetes.",
        "d_long_tail_term": "Experience with Zentrix.",
        "e_relation_unclear": "Docker deploy.",
    }
    for trigger, sentence in cases.items():
        r = router.route(sentence)
        assert trigger in r.triggers, (trigger, sentence, r.triggers)
        assert r.path == "nlp-fallback"            # no LLM given: recorded, not hidden

    # (a) needs an extractor whose scores are confidences: E0's are fixed per rule
    assert "a_uncertain_confidence" not in router.route("Build web applications.").triggers
    assert router.manifest()["trigger_a_is_asked"] is False

    class Trained:
        name = "trained"

        def extract(self, s):
            return [make_pred(s, 0, len(s) - 1, "SH", score=0.6)]

        def manifest(self):
            return {}
    r = Router(Trained(), None).route("Build web applications.")
    assert r.triggers == ("a_uncertain_confidence",)

    class Other:
        name = "other"

        def extract(self, s):
            return [make_pred(s, s.index("Docker"), s.index("Docker") + 6, "KN")]

        def manifest(self):
            return {}
    r = Router(E0, None, secondary=Other()).route("Experience with Docker.")
    assert "b_label_disagreement" in r.triggers


def test_router_uses_the_llm_answer_when_escalated_and_can_ablate_a_trigger():
    s = "Experience with Zentrix."
    llm = _Fixed({s: [("Zentrix", "TT")]})
    r = Router(E0, llm).route(s)
    assert r.path == "llm" and [(p.text, p.label) for p in r.preds] == [("Zentrix", "TT")]
    assert r.nlp_preds == [] and llm.asked == [s]
    off = RouterConfig(triggers=tuple(t for t in TRIGGERS if t != "d_long_tail_term"))
    assert Router(E0, llm, config=off).route(s).path == "nlp"


def test_router_v2_names_need_context_and_compounds_join_nothing():
    v2, v1 = Router(E0, None), Router(E0, None, config=RouterConfig(
        fixed_scores_are_no_confidence=False, compounds_are_one_mention=False,
        names_need_context=False, verify_llm_answer=False))
    d, c = "d_long_tail_term", "c_coordination_or_complex"
    for s in ("Our office is in Jakarta.", "Equal Opportunity Employer.", "Degree S1 required."):
        assert d in v1.route(s).triggers and d not in v2.route(s).triggers, s
    for s in ("Experience with Zentrix.", "Menggunakan Zentrix.", "Docker, Zentrix and others.",
              "Our office runs ZenTrix daily."):
        assert d in v2.route(s).triggers, (s, v2.route(s).triggers)
    s = "Work on CI/CD, UI/UX daily."
    assert c in v1.route(s).triggers and c not in v2.route(s).triggers
    assert c in v2.route("Docker and Jenkins or Kubernetes.").triggers


def test_router_v2_passes_the_llm_answer_through_the_verifier():
    s = "Experience with Zentrix and JavaScript."
    llm = _Fixed({s: [("Java", "TT"), ("Zentrix", "TT")]})
    assert [p.text for p in Router(E0, llm).route(s).preds] == ["Zentrix"]
    off = RouterConfig(verify_llm_answer=False)
    assert {p.text for p in Router(E0, llm, config=off).route(s).preds} == {"Java", "Zentrix"}


def test_router_merge_policy_union_keeps_dictionary_hits():
    s = "Experience with Docker and Zentrix."
    llm = _Fixed({s: [("Zentrix", "TT")]})
    assert {p.text for p in Router(E0, llm).route(s).preds} == {"Zentrix"}
    union = Router(E0, llm, config=RouterConfig(merge="union_dictionary")).route(s)
    assert {p.text for p in union.preds} == {"Zentrix", "Docker"}


def test_router_summary_and_manifest():
    router = Router(E0, None)
    routes = [router.route(s) for s in ("Experience with Docker.", "Experience with Zentrix.",
                                        "Build web applications.")]
    s = summarise(routes)
    assert s["n_sentences"] == 3 and s["n_escalated"] == 1 and s["llm_unavailable"] == 1
    assert s["by_trigger"]["d_long_tail_term"] == 1
    m = router.manifest()
    assert "not yet tuned" in m["thresholds_status"] and m["primary"]["extractor"] == "E0"
    assert isinstance(routes[0], Route)


# -------------------------------------------------------------------------- E3
def test_gliner_adapter_maps_labels_and_reports_a_missing_package():
    from fivetag.gliner_adapter import LABEL_PROMPTS, GlinerExtractor

    class Fake:
        def predict_entities(self, text, labels, threshold=0.5, flat_ner=False):
            assert set(labels) == set(LABEL_PROMPTS.values())
            return [{"start": 16, "end": 22, "text": "Docker", "label": LABEL_PROMPTS["TT"],
                     "score": 0.91},
                    {"start": 11, "end": 22, "text": "with Docker", "label": LABEL_PROMPTS["TT"],
                     "score": 0.40}]          # same tag, overlapping, lower score: dropped
    ex = GlinerExtractor(model=Fake())
    (p,) = ex.extract("Experience with Docker.")
    assert (p.text, p.label, p.source) == ("Docker", "TT", "E3") and abs(p.score - 0.91) < 1e-9
    assert set(LABEL_PROMPTS) == set(TAG_CODES) and ex.manifest()["labels_version"]

    class Odd:
        def predict_entities(self, *a, **k):
            return [{"span": "Docker"}]
    try:
        GlinerExtractor(model=Odd()).extract("Experience with Docker.")
    except RuntimeError:
        return
    raise AssertionError("an unexpected GLiNER entity shape went unnoticed")


# --------------------------------------------------------------------- E1 / E2
from fivetag import encoder as enc                                         # noqa: E402


def test_bio_coding_round_trips_including_a_nested_technology():
    text = "Configure Kubernetes clusters using Docker."
    spans = [{"start": 0, "end": 29, "label": "SH"}, {"start": 10, "end": 20, "label": "TT"},
             {"start": 36, "end": 42, "label": "TT"}]
    offsets = [(0, 0), (0, 9), (10, 20), (21, 29), (30, 35), (36, 42), (42, 43), (0, 0)]
    special = [1, 0, 0, 0, 0, 0, 0, 1]
    labels = enc.encode_labels(offsets, special, spans)
    sh, tt = TAG_CODES.index("SH"), TAG_CODES.index("TT")
    assert [row[sh] for row in labels] == [enc.IGNORE, enc.B, enc.I, enc.I, enc.O, enc.O, enc.O,
                                           enc.IGNORE]
    assert [row[tt] for row in labels][1:7] == [enc.O, enc.B, enc.O, enc.O, enc.B, enc.O]
    back = enc.decode_labels(text, offsets, special, labels)
    assert {(p.start, p.end, p.label) for p in back} == {(s["start"], s["end"], s["label"])
                                                         for s in spans}


def test_decode_repairs_an_i_without_a_b():
    text = "Use Docker daily."
    offsets, special = [(0, 3), (4, 10), (11, 16)], [0, 0, 0]
    tags = [[enc.O] * 5 for _ in offsets]
    tags[1][TAG_CODES.index("TT")] = enc.I
    (p,) = enc.decode_labels(text, offsets, special, tags)
    assert (p.text, p.label) == ("Docker", "TT")


def test_encoder_refuses_a_sealed_test_row_and_a_bad_span():
    for rows in ([{"sentence_id": "x", "text": "abc", "spans": [], "split": "test"}],
                 [{"sentence_id": "x", "text": "abc",
                   "spans": [{"start": 1, "end": 9, "label": "TT"}]}]):
        try:
            enc.check_rows(rows)
        except ValueError:
            continue
        raise AssertionError(f"check_rows accepted {rows}")


_TRAINED: dict = {}


def _trained():
    """One tiny training run shared by the encoder tests (a few seconds on a CPU)."""
    if not _TRAINED:
        from fivetag.tiny import tiny_encoder, tiny_tokenizer
        tr, dv = synthetic.generate(300, seed=31), synthetic.generate(100, seed=32)
        tok = tiny_tokenizer([r["text"] for r in tr + dv])
        cfg = enc.EncoderConfig(model_name="tiny-random", epochs=6, batch_size=32, lr=3e-3,
                                head_lr=3e-3, seed=0)
        tmp = Path(tempfile.mkdtemp())
        res = enc.train(tr, dv, cfg, tmp, tokenizer=tok, encoder=tiny_encoder(len(tok)),
                        log=lambda *_: None)
        _TRAINED.update(res=res, dir=tmp, dev=dv, cfg=cfg, tok=tok)
    return _TRAINED


def test_encoder_training_loop_learns_on_synthetic_sentences():
    log = _trained()["res"]["log"]
    hist = log["history"]
    assert hist[-1]["train_loss"] < hist[0]["train_loss"] * 0.5
    assert log["best_dev_strict_f1"] > 0.5, log["best_dev_strict_f1"]
    assert log["synthetic_training_data"] is True


def test_patience_stops_training_early_and_keeps_the_best_epoch():
    from fivetag.tiny import tiny_encoder, tiny_tokenizer
    tr, dv = synthetic.generate(200, seed=61), synthetic.generate(80, seed=62)
    tok = tiny_tokenizer([r["text"] for r in tr + dv])
    cfg = enc.EncoderConfig(model_name="tiny-random", epochs=60, patience=2, batch_size=32,
                            lr=3e-3, head_lr=3e-3, seed=0)
    log = enc.train(tr, dv, cfg, tokenizer=tok, encoder=tiny_encoder(len(tok)),
                    log=lambda *_: None)["log"]
    hist = [h["strict_f1"] for h in log["history"]]
    assert log["epochs_run"] == len(hist) < 60
    assert log["best_dev_strict_f1"] == max(hist)
    assert log["best_epoch"] == hist.index(max(hist)) + 1 == len(hist) - 2
    assert enc.EncoderConfig().epochs == 20 and enc.EncoderConfig().patience == 0


def test_encoder_saves_and_loads_to_the_same_predictions():
    t = _trained()
    sents, _ = synthetic.as_reference(t["dev"][:40])
    before = enc.EncoderExtractor(t["res"]["model"], t["tok"], t["cfg"]).extract_many(sents)
    loaded = enc.EncoderExtractor.load(t["dir"])
    after = loaded.extract_many(sents)
    assert {k: [(p.start, p.end, p.label) for p in v] for k, v in before.items()} \
        == {k: [(p.start, p.end, p.label) for p in v] for k, v in after.items()}
    assert isinstance(loaded, Extractor) and loaded.name == "E1"
    assert loaded.manifest()["synthetic_training_data"] is True
    for sid, ps in after.items():
        for p in ps:
            assert sents[sid][p.start:p.end] == p.text and 0.0 < p.score <= 1.0


def test_dapt_runs_and_its_checkpoint_feeds_e2():
    import torch
    from transformers import BertConfig, BertForMaskedLM
    from fivetag import dapt
    from fivetag.tiny import tiny_tokenizer
    rows = synthetic.generate(60, seed=41)
    texts = [r["text"] for r in rows]
    tok = tiny_tokenizer(texts)
    torch.manual_seed(0)
    mlm = BertForMaskedLM(BertConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=1,
                                     num_attention_heads=2, intermediate_size=64,
                                     max_position_embeddings=128))
    with tempfile.TemporaryDirectory() as tmp:
        src, banned = Path(tmp) / "s.txt", Path(tmp) / "test.txt"
        src.write_text("\n".join(texts), encoding="utf-8")
        banned.write_text(texts[0] + "\n", encoding="utf-8")
        kept, removed = dapt.load_sentences(src, banned)
        assert removed >= 1 and texts[0] not in kept
        rec = dapt.run_dapt(kept, Path(tmp) / "ckpt", model_name="tiny", epochs=2, batch_size=16,
                            lr=1e-3, tokenizer=tok, model=mlm, log=lambda *_: None)
        assert len(rec["history"]) == 2 and (Path(tmp) / "ckpt" / "dapt_log.json").is_file()
        from transformers import AutoModel, AutoTokenizer
        cfg = enc.EncoderConfig(model_name=str(Path(tmp) / "ckpt"), condition="E2", epochs=1,
                                batch_size=16, lr=1e-3)
        res = enc.train(rows[:32], rows[32:], cfg, log=lambda *_: None,
                        tokenizer=AutoTokenizer.from_pretrained(Path(tmp) / "ckpt"),
                        encoder=AutoModel.from_pretrained(Path(tmp) / "ckpt"))
        assert res["log"]["config"]["condition"] == "E2"


# ------------------------------------------------------------------- benchmark
def test_benchmark_compare_scores_every_condition_against_a_baseline():
    from fivetag.benchmark import compare, format_table
    rows = synthetic.generate(80, seed=51)
    sents, ref = synthetic.as_reference(rows)
    out = compare(ref, {"E0": {k: E0.extract(v) for k, v in sents.items()}, "perfect": ref},
                  baseline="E0")
    by = {r["condition"]: r for r in out["rows"]}
    assert by["perfect"]["strict_f1"] == 1.0 and by["E0"]["strict_f1"] < 1.0
    assert list(out["paired"]) == ["E0 vs perfect"]
    assert "condition" in format_table(out["rows"])


def test_nothing_in_fivetag_imports_legacy_or_writes_under_gold_standard():
    for path in (PROJECT_ROOT / "fivetag").glob("*.py"):
        src = path.read_text(encoding="utf-8")
        assert "from legacy" not in src and "import legacy" not in src, path.name
    assert "gold_standard" not in str(synthetic.OUT_DIR) and "gold_standard" not in str(L.RUNS_DIR)


# ----------------------------------------------------- D3 conflict routing
from fivetag import conflict_routing as CR                                 # noqa: E402


def _ev(i, text, sentence, tag="SH"):
    from types import SimpleNamespace
    a = sentence.index(text)
    return SimpleNamespace(evidence_id=f"e{i}", text=text, sentence_text=sentence, start=a,
                           end=a + len(text), tag=tag)


def _conflicts(n=6):
    s = "Understanding of unit testing."            # D1: SH (activity noun), D2: KN (context)
    return CR.find_conflicts([_ev(i, "unit testing", s) for i in range(n)]
                             + [_ev(99, "Docker", "Experience with Docker.", "TT")])


def test_conflicts_are_found_only_where_d1_and_d2_differ():
    cs = _conflicts(3)
    assert [c.evidence_id for c in cs] == ["e0", "e1", "e2"]
    assert {(c.d1, c.d2, c.kind) for c in cs} == {("SH", "KN", "disagree")}


def test_risk_rule_high_for_recommended_competencies_and_a_fixed_audit_sample():
    cs = _conflicts(6)
    comp = {"e0": ("comp-1", "kandidat_tinjauan"), "e1": ("comp-2", "eksploratif")}
    cfg = CR.RoutingConfig(audit_sample_n=2)
    CR.assign_risk(cs, comp, cfg)
    by = {c.evidence_id: c for c in cs}
    assert by["e0"].risk == CR.HIGH and by["e0"].human_review
    assert by["e1"].risk in (CR.AUDIT, CR.LOW)
    assert sum(c.risk == CR.AUDIT for c in cs) == 2
    assert sum(c.human_review for c in cs) == 3
    first = [c.risk for c in cs]
    CR.assign_risk(list(reversed(cs)), comp, cfg)             # order must not matter
    assert [c.risk for c in cs] == first
    s = CR.summarise(cs, n_evidence=60)
    assert s["n_conflicts"] == 6 and s["conflict_rate"] == 0.1 and s["n_for_human_review"] == 3


def test_llm_decides_only_low_risk_conflicts_and_unusable_answers_go_to_a_human():
    cs = _conflicts(4)
    CR.assign_risk(cs, {"e0": ("comp-1", "kandidat_tinjauan")}, CR.RoutingConfig(audit_sample_n=0))
    answers = iter(['{"label": "KN"}', '{"label": "KN"}', "I think knowledge", '{"label": "TT"}'])
    s = CR.adjudicate_with_llm(cs, lambda messages: next(answers))
    by = {c.evidence_id: c for c in cs}
    assert by["e0"].llm_label == "KN" and by["e0"].final_label == ""      # high: human decides
    assert by["e1"].final_label == "KN" and not by["e1"].human_review     # low: LLM stands
    assert by["e2"].llm_status == "unusable" and by["e2"].human_review
    assert by["e3"].human_review and "neither classifier" in " ".join(by["e3"].reasons)
    assert s["n_llm_unusable"] == 1 and s["n_decided_by_llm_alone"] == 1
    msg = json.loads(CR.build_messages(cs[0])[1]["content"])
    assert msg["candidates"] == ["KN", "SH"] and msg["phrase"] == "unit testing"


def test_a_competency_that_waits_for_the_corpus_is_high_risk():
    # d3-routing-v2: no run can reach "kandidat tinjauan" before the corpus is declared valid,
    # so v1 sent nothing to a person on the list people actually work with
    cs = _conflicts(2)
    CR.assign_risk(cs, {"e0": ("c", "eksploratif_menunggu_korpus"), "e1": ("d", "eksploratif")},
                   CR.RoutingConfig(audit_sample_n=0))
    assert {c.evidence_id: c.risk for c in cs} == {"e0": CR.HIGH, "e1": CR.LOW}


def test_an_unusable_answer_stays_with_a_person_when_risk_is_assigned_afterwards():
    cs = _conflicts(2)
    answers = iter(["no idea", '{"label": "KN"}'])
    CR.adjudicate_with_llm(cs, lambda messages: next(answers))
    for _ in range(2):                                        # also when it is assigned twice
        CR.assign_risk(cs, {}, CR.RoutingConfig(audit_sample_n=0))
    by = {c.evidence_id: c for c in cs}
    assert by["e0"].human_review and by["e0"].reasons == ["LLM answer unusable"]
    assert not by["e1"].human_review


def test_a_phrase_of_several_competencies_takes_the_highest_status():
    def comp(cid, status):
        return {"competency_id": cid, "contract": {"status": status},
                "evidence": {"evidence_ids": ["e0"]}}
    a, b = comp("a", "eksploratif_menunggu_korpus"), comp("b", "eksploratif")
    for order in ([a, b], [b, a]):
        assert CR.highest_status_of(order) == {"e0": ("a", "eksploratif_menunggu_korpus")}


def test_unusable_audit_answers_are_counted_beside_the_accuracy():
    cs = _conflicts(3)
    CR.assign_risk(cs, {}, CR.RoutingConfig(audit_sample_n=3))
    answers = iter(['{"label": "KN"}', '{"label": "KN"}', "?"])
    CR.adjudicate_with_llm(cs, lambda messages: next(answers))
    for c in cs:
        c.final_label = "KN"
    a = CR.audit_accuracy(cs)
    assert (a["n"], a["accuracy"], a["n_unusable"]) == (2, 1.0, 1)


def test_audit_accuracy_uses_only_the_audit_sample():
    cs = _conflicts(5)
    CR.assign_risk(cs, {"e0": ("comp-1", "kandidat_tinjauan")}, CR.RoutingConfig(audit_sample_n=2))
    CR.adjudicate_with_llm(cs, lambda messages: '{"label": "KN"}')
    audit = [c for c in cs if c.risk == CR.AUDIT]
    audit[0].final_label, audit[1].final_label = "KN", "SH"
    next(c for c in cs if c.risk == CR.HIGH).final_label = "SH"
    a = CR.audit_accuracy(cs)
    assert (a["n"], a["agree"], a["accuracy"]) == (2, 1, 0.5)
    with tempfile.TemporaryDirectory() as tmp:
        sheet = CR.write_worksheet(cs, Path(tmp) / "w.csv").read_text(encoding="utf-8-sig")
        assert sheet.count("unit testing") >= 3 and "FINAL" in sheet.splitlines()[0]


def test_evaluate_adjudicator_scores_all_spans_and_the_conflicts_separately():
    s1, s2 = "Understanding of unit testing.", "Experience with Docker."
    items = [TypingItem(s1, s1.index("unit testing"), s1.index("unit testing") + 12, "KN", "a"),
             TypingItem(s2, s2.index("Docker"), s2.index("Docker") + 6, "TT", "b")]
    seen = []

    def call(messages):
        payload = json.loads(messages[1]["content"])
        seen.append(payload)
        if payload["phrase"] == "Docker":
            return "not json"
        return '{"label": "KN"}' if "candidates" in payload else '{"label": "SH"}'
    r = CR.evaluate_adjudicator(items, call)
    assert r["all"] == {"a": False, "b": False} and r["conflicts"] == {"a": True}
    assert r["unusable"] == {"all": 1, "conflicts": 0}
    assert ["candidates" in p for p in seen] == [False, True, False]
    assert CR.parse_label('```json\n{"label": "tt"}\n```') == "TT"
    assert CR.parse_label('{"label": "FRAMEWORK"}') is None and CR.parse_label(None) is None


def test_acceptance_rule_is_judged_on_the_lower_bound_and_matches_its_registration():
    from gold_standard.metrics import wilson_ci

    def verdict(k, n=150):
        lo, hi = wilson_ci(k, n)
        return CR.acceptance({"n": n, "agree": k, "accuracy": k / n, "wilson95": [lo, hi]})["verdict"]
    assert verdict(130) == CR.ACCEPT and verdict(129) == CR.BORDERLINE
    assert verdict(112) == CR.BORDERLINE and verdict(111) == CR.REJECT
    assert verdict(120, 150) == CR.BORDERLINE          # 80% observed is NOT enough
    assert CR.acceptance({"n": 0, "agree": 0, "accuracy": float("nan"),
                          "wilson95": [0.0, 1.0]})["verdict"] == "no audit yet"
    doc = (PROJECT_ROOT / "docs" / "experiments" / "PREREG_d3_conflict_routing.md").read_text(
        encoding="utf-8")
    assert f"`{CR.ACCEPTANCE_VERSION}`" in doc
    for needle in ("at least **0.80**", "at least **0.667**", "**130**", "**112**"):
        assert needle in doc, needle
    cs = _conflicts(3)
    CR.assign_risk(cs, {}, CR.RoutingConfig(audit_sample_n=0))
    CR.adjudicate_with_llm(cs, lambda messages: '{"label": "KN"}')
    assert CR.apply_rejection(cs) == 3 and all(c.final_label == "" for c in cs)


def test_routing_rule_matches_its_registration():
    doc = (PROJECT_ROOT / "docs" / "experiments" / "PREREG_d3_conflict_routing.md").read_text(
        encoding="utf-8")
    assert f"`{CR.ROUTING_VERSION}`" in doc and "REGISTERED 2026-11-19" in doc
    assert f"**{CR.AUDIT_SAMPLE_N}**" in doc and f"**{CR.AUDIT_SEED}**" in doc
    for status in CR.HIGH_RISK_STATUSES:
        assert f"`{status}`" in doc
    assert CR.RoutingConfig().audit_sample_n == CR.AUDIT_SAMPLE_N


def test_capped_caller_refuses_before_it_spends_past_the_cap():
    from labeling.run import BudgetError
    calls: list = []
    call = L.capped_caller("fam/model", PRICE, max_usd=0.002, max_tokens=100,
                           client_factory=lambda m: _Client(calls))
    msgs = [{"role": "user", "content": "Experience with Docker."}]
    assert json.loads(call(msgs))["spans"] and call.n_calls == 1 and call.spent() > 0
    try:
        for _ in range(50):
            call(msgs)
    except BudgetError:
        assert call.spent() <= 0.002 and len(calls) == call.n_calls < 51
        return
    raise AssertionError("the cap did not stop the calls")


# ---------------------------------------------------------- SkillSpan rehearsal
def _skillspan_file(folder: Path, name: str, records: list[tuple[str, dict]]) -> None:
    with (folder / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
        for text, answer in records:
            fh.write(json.dumps({"messages": [
                {"role": "system", "content": "x"}, {"role": "user", "content": text},
                {"role": "assistant", "content": json.dumps(answer)}]}) + "\n")


def test_skillspan_conversion_places_spans_by_context_and_counts_what_it_drops():
    from fivetag import skillspan_rehearsal as R
    text = "Use Java daily and teach Java to juniors with unit testing skills"
    answer = {"SKILL": [{"skill_span": "teach Java to juniors", "context": "and teach Java to juniors with"},
                        {"skill_span": "teach Java", "context": "teach Java to"},      # overlaps: dropped
                        {"skill_span": "missing phrase", "context": "nowhere"}],
              "KNOWLEDGE": [{"skill_span": "Java", "context": "teach Java to"},        # the 2nd "Java"
                            {"skill_span": "Java", "context": "Use Java daily"}]}
    with tempfile.TemporaryDirectory() as tmp:
        _skillspan_file(Path(tmp), "train", [(text, answer), ("Nothing here", {"SKILL": [], "KNOWLEDGE": []})])
        with (Path(tmp) / "train.jsonl").open("a", encoding="utf-8") as fh:
            fh.write("{not json}\n")
        rows, stats = R.load_part("train", Path(tmp))
    assert stats == {"n_sentences": 2, "n_spans": 3, "n_not_found": 1, "n_bad_records": 1,
                     "n_same_tag_overlap_dropped": 1}
    got = {(text[s["start"]:s["end"]], s["start"], s["label"]) for s in rows[0]["spans"]}
    assert got == {("teach Java to juniors", text.index("teach"), "SH"),
                   ("Java", text.rindex("Java"), "KN"), ("Java", text.index("Java"), "KN")}
    assert rows[1]["spans"] == [] and "split" not in rows[0]
    enc.check_rows(rows)
    # a span is a run of whole tokens: "java" is not found inside "javascript"
    assert R._locate("javascript and java", "java", "", set()) == 15
    assert R._locate("javascript only", "java", "", set()) == -1


def test_skillspan_rehearsal_says_what_it_is_and_never_calls_itself_a_result():
    from fivetag import skillspan_rehearsal as R
    assert R.LABEL_MAP == {"SKILL": "SH", "KNOWLEDGE": "KN"}
    assert "Not a study result" in R.NOTICE
    fake = {"notice": R.NOTICE, "tiny_toy_model": True, "model_name": "tiny-random", "epochs": 1,
            "device": "cpu", "train_seconds": 6.0,
            "conversion": {"train": {"n_spans": 1, "n_not_found": 0,
                                     "n_same_tag_overlap_dropped": 0}}}
    part = {"strict": {"precision": 0.5, "recall": 0.5, "f1": 0.5, "f1_ci95": [0.4, 0.6]},
            "partial": {"f1": 0.6}, "strict_f1_by_label": {"SKILL (SH layer)": 0.5},
            "spurious_spans_in_untrained_layers": 0}
    text = R.to_text({**fake, "dev": part, "skillspan_test": part})
    assert text.startswith("REHEARSAL") and "TOY MODEL" in text and "SkillSpan test" in text


def _run_standalone() -> int:
    """Plain-python runner (the repo has no pytest). Pytest-compatible too."""
    fns = {n: f for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)}
    passed, failed = 0, []
    for name, fn in fns.items():
        try:
            fn()
            passed += 1
            print(f"  PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(fns)} passed"
          + (f", {len(failed)} FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
