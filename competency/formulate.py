"""Competency statements formulated the way SKKNI units are titled, from the market.

The researcher (2026-11-20), correcting the developer: the SKKNI units the
promotors showed are EXAMPLES OF HOW A COMPETENCY STATEMENT IS FORMULATED, not a
format to translate the market's competencies into. SKKNI is part of the
problem the study addresses: the programming standard dates from 2016, and the
study's aim is to follow what industry asks for now. The competencies come from
current postings. Where one of them IS an SKKNI unit, the SKKNI wording may be
used.

The promotors: a task title ("develop web application") is a duty; a
competency says how well it is done, which skills or standards apply, and what
outcome it achieves.

So a statement here is one line in Indonesian, shaped like an SKKNI unit title
("Menulis kode dengan prinsip sesuai guidelines dan best practices"), with an
English gloss:

    <operational verb on the competency's level> <the specific object of work>
        [<standard or method: "sesuai prinsip REST", "dengan prinsip OOP">]
        [<quality: "yang aman dan skalabel">]  [<outcome: "untuk ...">]

A bracketed part enters only when the competency's own postings ask for it
often enough (`choose_qualifiers`). No tool or product name enters a statement
(the researcher, 2026-11-20: tools are listed beside a competency).

Steps:
  1. QUALIFIERS (free): `competency.qualifiers.profile`, then the standards,
     qualities and outcome asked for in at least `min_share` of the
     competency's postings.
  2. SKKNI CANDIDATES (free): the `n_candidates` SKKNI units nearest to the
     competency by multilingual sentence embedding, over every SKKNI document
     in DATA/master_skkni (`competency.skkni`), whatever its year.
  3. WRITE (paid, capped): a model formulates the statement from these slots and
     says whether one candidate is the SAME competency (sama), overlaps it
     (sebagian) or none is (tidak).
  4. CHECK (free): refuses a statement whose verb is not on the competency's
     level, that names a tool, a number, or a standard or quality the slots did
     not give; an SKKNI code outside the candidates; an SKKNI-worded statement
     that does not begin with the SKKNI title as written. One retry.
  5. WORDING: the SKKNI title is used as written (optionally followed by one
     standard or outcome of the slots) when the competency is the SAME as an
     SKKNI unit AND the title's head verb is on the competency's level. When the
     levels differ the market's statement is kept, and the SKKNI unit is
     reported with both levels: the market asks the same work at another level
     than the standard states, which is itself a finding.
  6. CONFIRM (paid, capped, only for a 'sama'): a second model of another
     family (`CONFIRM_MODEL`), shown the competency's evidence and that one unit
     and nothing the writer decided, must also say 'sama'. Otherwise the call
     becomes 'sebagian' and the market's statement stays (`apply_confirmation`).
  7. MARK (paid, capped; the researcher's decision of 2026-11-21: mark, do not
     leave out): a focused call (`MARK_MODEL`), shown only the evidence, marks
     a competency that is not work (`bukan_pekerjaan`: a work behaviour, a
     purpose clause, employer text, a cut phrase) or a family of different
     works (`keluarga_campuran`), with a reason. One whose postings share very
     few distinct sentences is marked `kalimat_berulang` (free). Marks go into
     `flags`, beside the statement, and change no status; what is marked not
     work keeps no SKKNI link.

Since version 5 a qualifier that fits the object is written (the researcher's
decision of 2026-11-21: a statement names the standard or quality its postings
ask for); when none fits, the writer must say why (`alasan_tanpa_kualifikasi`).

"Same competency" was checked against three independent judges (EXP-032), not
against experts.

Version 6 (the root-cause trace EXP-038; every rule has a switch in
`FormulateConfig`, off = version 5):
  - CARRY-OVER (a): a refused entry is never carried without a new attempt
    (`retry_refused`; an entry this version already refused on the same input is
    not paid for twice); a carried statement must pass today's checker on today's
    evidence, else it is written again (`recheck_carried`); the marker's verdicts
    travel only to evidence with the same strict fingerprint, otherwise the
    competency is marked again (`remark_changed`) and, by option, written again
    (`rewrite_changed`); an old entry is carried to one competency at most, the
    one whose evidence is most alike (`carry_once`).
  - OBJECT (b): the written object must be the rule statement's object, a more specific
    form of it, or an object at least `frequent_object_share` of the postings name
    ("services" may not become "solusi"; a slogan may not become "sistem"); in the first
    draft one shared word (compared across English and Indonesian) was enough, since
    the review the head and the specific modifiers are read (below).
  - SKKNI (c): a 'sama' line carries the standard or outcome the market line
    uses after the title (rule 5, one); SKKNI wording replaces the market line
    only when it says every qualifier the market line uses.
  - QUALIFIERS (d, e): qualities are offered per ISO/IEC 25010 characteristic,
    pooled over its words (`pool_qualities`); standards are those that govern the
    phrase, not a neighbouring item of its list (`governed_standards`,
    `competency.qualifiers` v2); the quality most postings ask for is written, or
    the writer says why it does not fit (`top_quality_written`).
  - MARKS (f, g, h): the marker is told the share of the object the statement is
    built from, the noun label included (`mark_statement_object_share`); a light
    verb plus a bare activity noun whose verb names no specific work ("Melakukan
    pemrograman") is too general when no qualifier is written
    (`bare_activity_too_general`); review candidates on one level that keep the
    same statement are marked `pernyataan_sama` with the others' ids and ranks
    (`mark_same_statement`); the writer is shown the statements already taken by
    candidates with the same rule statement or object head
    (`tell_taken_statements`), and an answer that repeats one is asked once more
    (`retry_same_statement`). Merging the same work is done upstream (grouping).
  - After the review of the first draft of version 6 (each switch off = that draft): a
    stored reason for writing no qualifier counts only for the offer it answered
    (`reason_answers_offer`; the offer the writer saw is stored as
    `kualifikasi_ditawarkan`); the marker's verdicts are judged again when what the
    marker is told changed, not only the evidence (`remark_changed_input`; what it was
    told is stored with its verdicts, `tanda.masukan`); the marker is told both the
    share of the statement's object and that of the most shared verb-led object; the
    written object keeps the head and the specific modifiers of an allowed object, read
    on the Indonesian line, the English line standing in only for words the word map
    cannot read (`object_head_rule`); a light verb is read through to the work it
    names, and a line that opens with the light verb the postings use on the level uses
    their verb (`light_verb_reading`); the prompts are built from the switches
    (`writer_system`, `mark_system`), so an ablation with `--off` sends version 5's
    prompts, and a run records their hashes (`run_settings`); a link dropped by a 'not
    work' mark is held (`skkni_ditahan`) and comes back when a new verdict says it is
    work; a budget stop keeps what was carried; quality words that describe people are
    not read (`quality_not_of_people`); an offered quality written on its artefact is
    not an added standard (`quality_word_not_a_standard`, case 36); SKKNI wording that
    cannot say all the market line uses (a quality, or a second standard) is not asked
    for again: the market line is kept.

Why a re-run pays only for what changed: the carry-over fingerprint is computed
with today's code on BOTH runs' evidence (`carried_entries`), so a version change
alone changes no fingerprint; statements of version 5 are carried
(`CARRY_VERSIONS`), re-checked free with today's checker, and keep the version
that wrote them in `versi_penulisan`. What goes back to the writer is what was
refused, what fails a check, or (by option) what has changed evidence; the
`--recheck-only` mode lists it, free, before anything is paid.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields, replace
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

from .qualifiers import (QUALIFIERS_VERSION, QUALITY_TERMS, NAMED_STANDARDS, QualifierConfig,
                         profile, restates)
from .statement import (INDONESIAN_VERBS, LEVELS, LIGHT_VERBS, NOMINALS, VERB_INFO, VERBS,
                        base_verb, is_fragment, read_phrase)
from .structure import GENERIC_NOUNS

FORMULATE_VERSION = "formulate-v6"
# Versions whose statements may be carried over: they write the same kind of line (a verb
# on the level, the object, the qualifiers the postings ask for). A carried statement is
# checked again with today's checker on today's evidence (EXP-038), so what a later
# version refuses is written again and nothing else is paid for twice.
CARRY_VERSIONS = ("formulate-v5", "formulate-v6")
# the second, independent decision a 'sama' needs before SKKNI wording is used:
# another model family than the writer (GPT) and than the reference judges (Claude)
CONFIRM_MODEL = "qwen/qwen3.8-flash"
BLOOM_CODE = {level: f"C{i}" for i, level in enumerate(LEVELS, 1)}
RELATIONS = ("sama", "sebagian", "tidak")
NO_LEVEL_VERBS_ID = ("melakukan", "melaksanakan")
NO_LEVEL_VERBS_EN = ("perform", "carry")
# The promotors' examples (SKKNI J.620100, 2016): how a statement is formulated.
STYLE_EXAMPLES = (
    "Menggunakan struktur data",
    "Mengimplementasikan user interface",
    "Melakukan instalasi software tools pemrograman",
    "Menulis kode dengan prinsip sesuai guidelines dan best practices",
    "Mengimplementasikan pemrograman terstruktur",
    "Menggunakan library atau komponen pre-existing",
    "Membuat dokumen kode program",
)
# objects too general to name a competency by themselves
GENERIC_OBJECTS = {
    "application", "applications", "software", "solution", "solutions", "system", "systems",
    "feature", "features", "product", "products", "service", "services", "project", "projects",
    "process", "processes", "tool", "tools", "platform", "platforms", "development", "work",
    "aplikasi", "solusi", "sistem", "fitur", "produk", "layanan", "proyek", "proses", "pekerjaan"}
# Widened on 2026-11-21 after the researcher's review of draft 8 ("Menerapkan perubahan",
# "Menjaga standar", "Menerapkan teknologi"... "too broad"): every general noun the
# competency builder knows (structure.GENERIC_NOUNS), and changes, standards, relationships.
GENERIC_OBJECTS |= set(GENERIC_NOUNS) | {
    "change", "changes", "standard", "standards", "relationship", "relationships",
    "app", "apps", "website", "websites",
    "perubahan", "standar", "hubungan", "tugas",
    # the researcher, 2026-11-28: "Membangun capabilities" too general; "Mengimplementasikan
    # arsitektur" maybe too general: a bare architecture is a category, as an application is
    "capability", "capabilities", "kapabilitas", "architecture", "architectures", "arsitektur"}
# Two kinds of general noun (the researcher on draft 8, 2026-11-21, and her question
# "what if a too-general competency has a high weight?"):
# EMPTY nouns name no work at all: a statement on one is always too general, whatever
# quality is attached ("Menerapkan solusi tangguh").
EMPTY_OBJECTS = {
    "solution", "solutions", "solusi", "work", "pekerjaan", "task", "tasks", "tugas",
    "things", "value", "impact", "results", "initiatives", "change", "changes", "perubahan",
    "standard", "standards", "standar", "relationship", "relationships", "hubungan",
    "technology", "technologies", "teknologi", "operation", "operations", "experience",
    # the researcher, 2026-11-28: "Membangun capabilities" is too general
    "capability", "capabilities", "kapabilitas",
    "experiences", "environment", "environments", "support", "functionality",
    "development", "pengembangan",
    # Indonesian (a written statement is read head first: "solusi yang skalabel")
    "hal", "nilai", "dampak", "hasil", "inisiatif", "operasi", "pengalaman", "lingkungan",
    "dukungan", "fungsionalitas"}
# CATEGORY nouns name a kind of artefact: too general when bare ("Mengembangkan
# aplikasi", "Mengembangkan fitur baru", the promotors' "develop web application"),
# not when a specific modifier ("proses QA", "masalah di lingkungan produksi") or a
# quality, standard or outcome says which or how well ("layanan ... sesuai prinsip REST").
CATEGORY_OBJECTS = (GENERIC_OBJECTS - EMPTY_OBJECTS) | {
    "quality", "kualitas", "perangkat", "komponen", "component", "components", "alat", "situs",
    "masalah", "platform"}
# verbs that name specific work themselves: "debug issues", "monitor systems", "test
# applications" are competencies even with a category object (not with an empty one)
SPECIFIC_VERBS = {"debug", "troubleshoot", "monitor", "test", "deploy", "configure", "install",
                  "secure", "migrate", "integrate", "automate", "optimize", "optimise", "refactor",
                  "menguji", "memantau", "mengonfigurasi", "menginstal", "mengamankan",
                  "memigrasikan", "mengintegrasikan", "mengotomatisasi", "mengoptimalkan"}
# modifiers that do not make a category specific
# Area words (web, mobile, desktop) are NOT plain since 2026-11-22: the researcher decided that
# a general duty is made specific by its area ("if the tools suggest mobile or web, they should
# be rewritten or grouped into develop mobile application or develop web application"), so
# "Mengembangkan aplikasi web" is a competency of its area, no longer "too general". This
# replaces the developer's earlier reading of the promotors' example (EXP-037).
PLAIN_MODIFIERS = {"new", "existing", "various", "multiple", "different", "custom", "complex",
                   "online", "digital", "modern", "innovative",
                   "enterprise", "enterprise-grade", "the", "our", "their", "a", "an", "and", "or",
                   "baru", "berbagai", "yang", "dan", "atau", "lunak", "inovatif", "end-to-end"}
# modifiers that do not name a domain for an EMPTY noun either: "solusi teknis" says no
# more than "solusi"; "solusi penyimpanan data" names the domain and is not too general
VAGUE_MODIFIERS = PLAIN_MODIFIERS | {
    "technical", "teknis", "business", "bisnis", "creative", "kreatif", "strategic",
    "strategis", "effective", "efektif", "high-quality", "berkualitas", "robust", "best",
    "terbaik", "right", "tepat", "appropriate", "good", "baik", "great", "key", "utama",
    "important", "penting", "relevant", "relevan", "efficient", "practical", "praktis",
    "optimal", "integrated", "terintegrasi", "comprehensive", "komprehensif", "seamless",
    "advanced", "canggih", "high", "tinggi", "smart", "cerdas",
    # how new a thing is names no domain ("emerging technologies", "teknologi terbaru")
    "emerging", "latest", "newest", "current", "cutting-edge", "next-generation",
    "terbaru", "terkini", "mutakhir"}


def bare_activity(text: str) -> str | None:
    """The activity noun of a statement that is a verb saying only "do it" plus a bare
    noun made from a verb, when that noun's verb does not name specific work itself:
    "Melakukan pemrograman", "Perform programming", "Melakukan pengembangan" (EXP-038,
    case 40: the most demanded competency was written "Melakukan pemrograman" and
    carried no mark). Not "Melakukan code review" (the noun has its object), not
    "Melakukan debugging" (debugging names specific work, SPECIFIC_VERBS), not a
    statement with a qualifier clause. None otherwise."""
    words = [w.strip(",.;:()") for w in work_part(text).split()]
    words = [w for w in words if w]
    if len(words) >= 2 and words[0].lower() == "carry" and words[1].lower() == "out":
        words = ["perform"] + words[2:]
    if len(words) != 2 or words[0].lower() not in LIGHT_VERBS:
        return None
    row = NOMINALS.get(words[1].lower())
    if not row or row["verb"] in SPECIFIC_VERBS:
        return None
    return words[1].lower()


# Area words: specific only when the competency's own rule statement names the area (from
# its phrases or from its tools); a writer cannot escape the mark with an area the
# evidence does not give (review of the tool-area rule, EXP-041)
AREA_MODIFIERS = {"web", "mobile", "desktop", "seluler"}
_AREA_ID_EN = {"seluler": "mobile"}


# ---- the researcher on draft 10 (2026-11-23, EXP-047): three more readings of "too general"
# Verbs that say only that one TAKES PART in work: they name no work of their own and no
# cognitive process ("Kata kerja 'mendukung' juga belum jelas level kognitifnya"; the verb
# table had placed "support" on C3 by the developer's own choice). A statement built on
# one is a general duty whatever its object and qualifiers ("Mendukung implementasi",
# "Support testing").
from .statement import PARTICIPATION_VERBS                            # noqa: E402
# Verbs that say only that something is USED: with an object of one word they name no work
# ("Menerapkan AI", "Apply expertise"); with a fuller object they do ("Apply security best
# practices"), and "menerapkan" stays the verb of level C3 in a written statement.
APPLICATION_VERBS = {"apply", "use", "utilize", "utilise", "leverage", "adopt",
                     "menerapkan", "menggunakan", "memanfaatkan"}
# Placeholder nouns stand for any artefact or field at all: no modifier makes them name
# what is made ("solusi AI/ML", "solusi data", "teknologi AI"); they are EMPTY nouns for
# which the domain reading of EXP-045 does not hold. The other empty nouns are relational
# and are named by their modifier ("test results", "coding standards", "test-driven
# development").
PLACEHOLDER_OBJECTS = {"capability", "capabilities", "kapabilitas",
                       "solution", "solutions", "solusi", "things", "hal", "work", "pekerjaan",
                       "initiatives", "inisiatif", "value", "nilai", "impact", "dampak",
                       "technology", "technologies", "teknologi"}
# A kind of work product named alone, with a verb that names no specific work, says
# neither which nor of what ("Merancang tests", "Menulis tests", "Write scripts",
# "Review reports"); with its kind it is specific ("unit tests", "automation scripts").
BARE_KIND_OBJECTS = {"test", "tests", "tes", "script", "scripts", "skrip",
                     "report", "reports", "laporan",
                     # the researcher, 2026-11-28: "Merancang eksperimen" maybe too general
                     "experiment", "experiments", "eksperimen"}


def _verb_too_general(verb: str, obj_words: Sequence[str], participation: bool,
                      application: bool) -> str | None:
    if participation and verb in PARTICIPATION_VERBS:
        return (f"terlalu_umum: kata kerjanya hanya menyatakan ikut serta ('{verb}'): tidak "
                f"menyebut pekerjaan yang dilakukan maupun tingkat kognitifnya")
    if application and verb in APPLICATION_VERBS and len(obj_words) == 1:
        return (f"terlalu_umum: kata kerja pemakaian dengan objek satu kata ('{obj_words[0]}'): "
                f"tidak menyebut apa yang dikerjakan")
    return None


def _too_general_written(statement: str, used: Sequence, bare: bool = True,
                         rule_text: str = "", participation: bool = True,
                         placeholder: bool = True, bare_kind: bool = True) -> str | None:
    """The mark on a written Indonesian statement, read head first: "aplikasi web" is
    an application; "antarmuka pengguna yang responsif" is not a general noun at all.
    An EMPTY noun is too general unless a modifier names its domain ("solusi
    penyimpanan data"); a quality never rescues it ("solusi yang skalabel dan andal").
    A light verb plus a bare activity noun (`bare_activity`) is too general unless a
    qualifier says how well or to which standard (`bare`, EXP-038)."""
    noun = bare_activity(statement) if bare else None
    if noun and not used and work_part(statement) == statement:
        return (f"terlalu_umum: kegiatan tanpa objek ('{noun}') dan tanpa standar, mutu, "
                f"atau hasil")
    r = read_phrase(work_part(statement))
    obj_text = r.obj
    if not r.verbs and r.how == "none":
        # a verb the table does not know ("Memberikan dukungan teknis"): a written
        # statement opens with its verb, so the words after it are the object
        obj_text = " ".join(work_part(statement).split()[1:])
    obj = [w.lower().strip(",.;:()") for w in (obj_text or "").split()]
    obj = [w for w in obj if w]
    opener = (statement.split() or [""])[0].lower().strip(",.;:()")
    # a written statement keeps "menerapkan" as its C3 verb: only participation is read here
    general_verb = _verb_too_general(opener, obj, participation, False)
    if general_verb:
        return general_verb
    if participation and opener in LIGHT_VERBS:
        # (2026-12-02) "Melakukan dukungan pengelolaan insiden": the participation verb said as
        # a noun behind a light verb is still 'mendukung' (not "Memberikan dukungan teknis",
        # where the support is the service itself)
        # ... when a noun of an activity stands with it: "dukungan pengelolaan insiden" takes
        # part in someone's work; "dukungan teknis", "dukungan produksi" are support as a
        # service, read by the object rules below (the second adversarial check)
        ws = [w.lower().strip(",.;:()") for w in work_part(statement).split()]
        part = next((i for i, w in enumerate(ws)
                     if (NOMINALS.get(w) or {}).get("verb") in PARTICIPATION_VERBS), None)
        if part is not None and any(
                ws[j] in NOMINALS and (NOMINALS[ws[j]].get("verb") not in PARTICIPATION_VERBS)
                for j in (part - 1, part + 1) if 0 < j < len(ws)):
            return _verb_too_general(NOMINALS[ws[part]]["verb"], obj, participation, False)
    if not obj:
        return None                     # the verb or its activity noun names the work
    head, mods = obj[0], obj[1:]
    if (bare_kind and len(obj) == 1 and head in BARE_KIND_OBJECTS and not used
            and work_part(statement) == statement
            and not any(v in SPECIFIC_VERBS for v in r.verbs)):
        return f"terlalu_umum: objeknya hanya jenis hasil kerja ('{head}'), tanpa menyebut yang mana"
    if head in CATEGORY_OBJECTS:
        if any(v in SPECIFIC_VERBS for v in r.verbs):
            return None
        grounded = {_AREA_ID_EN.get(w, w) for w in re.findall(r"[a-z]+", rule_text.lower())}
        specific = [m for m in mods if m not in PLAIN_MODIFIERS and m not in GENERIC_OBJECTS
                    and (m not in AREA_MODIFIERS or _AREA_ID_EN.get(m, m) in grounded)]
        low = statement.lower()
        qualified = bool(used) or work_part(statement) != statement or any(
            re.search(rf"(?<![\w-]){re.escape(q)}(?![\w-])", low) for q in _QUALITY_ID)
        if specific or qualified:
            return None
    elif head in EMPTY_OBJECTS:
        if not (placeholder and head in PLACEHOLDER_OBJECTS) and any(
                m not in VAGUE_MODIFIERS and m not in GENERIC_OBJECTS and m not in _QUALITY_ID
                for m in mods):
            return None
    else:
        return None
    return f"terlalu_umum: objeknya umum ('{' '.join(obj)}')"


def general_switches(cfg: FormulateConfig) -> dict:
    """The readings of the 'terlalu_umum' mark as the configuration sets them. One place, so
    that a statement is read in the same way before it is written, after it is written, and
    when it is carried over from an earlier run (until 2026-12-17 the last two passed `bare`
    only, so a switch that was off stayed on there)."""
    return {"bare": cfg.bare_activity_too_general,
            "domain": cfg.domain_names_an_empty_object,
            "participation": cfg.participation_verb_names_no_work,
            "application": cfg.application_verb_needs_an_object,
            "placeholder": cfg.placeholder_noun_is_always_general,
            "bare_kind": cfg.bare_kind_of_product_is_general}


def too_general(c: dict, chosen: Sequence[dict] = (), used: Sequence | None = None,
                statement: str | None = None, bare: bool = True,
                domain: bool = True, participation: bool = True, application: bool = True,
                placeholder: bool = True, bare_kind: bool = True) -> str | None:
    """The 'terlalu_umum' mark (see EMPTY_OBJECTS and CATEGORY_OBJECTS). With a written
    `statement`, the mark is read on it (the writer may have named the work more
    precisely than the rule statement did); otherwise on the rule statement's object.
    `used` are the qualifiers the written statement uses; before it is written,
    `chosen` (those it may use) stands in for them. `bare` (EXP-038): a light verb plus
    a bare activity noun is too general when nothing says how well (False = v5).
    `domain` (EXP-045): on the rule statement too, an EMPTY noun with a modifier that
    names its domain ("data solutions", "test-driven development") is not too general,
    as the written statement has been read since EXP-037 (False: the rule statement's
    empty noun is too general whatever stands before it, as up to run v12).
    The readings of 2026-11-23 (EXP-047; each False gives the reading of run v13):
    `participation`: a verb that only says one takes part (support, mendukung) names no
    work and no cognitive level; `application`: a verb that only says something is used,
    with a one-word object ("Apply AI"); `placeholder`: no modifier names what a
    placeholder noun stands for ("solusi AI/ML"); `bare_kind`: a kind of work product
    named alone ("tests", "scripts", "reports") with a verb that names no specific work."""
    if statement:
        return _too_general_written(statement, used or [], bare=bare,
                                    rule_text=c["statement"].get("text") or "",
                                    participation=participation, placeholder=placeholder,
                                    bare_kind=bare_kind)
    verb = (c["statement"].get("verb") or "").lower()
    obj_all = [w.lower().strip(",.;:") for w in (c["statement"].get("object") or "").split()]
    general_verb = _verb_too_general(verb, obj_all, participation, application)
    if general_verb:
        return general_verb         # before the tool area: an area does not name the work
    if c["statement"].get("area_from_tools"):
        return None                 # its area, read from its tools, names the work
    if (bare_kind and len(obj_all) == 1 and obj_all[0] in BARE_KIND_OBJECTS
            and verb not in SPECIFIC_VERBS and not (used if used is not None else chosen)):
        return (f"terlalu_umum: objeknya hanya jenis hasil kerja ('{obj_all[0]}'), tanpa "
                f"menyebut yang mana")
    noun = bare_activity(c["statement"].get("text") or "") if bare else None
    if noun and not (used if used is not None else chosen):
        return (f"terlalu_umum: kegiatan tanpa objek ('{noun}') dan "
                + ("pernyataan" if used is not None else "lowongan")
                + " tidak menyebut standar, mutu, atau hasil")
    obj_words = [w.lower().strip(",.;:") for w in (c["statement"].get("object") or "").split()]
    if not obj_words or obj_words[-1] not in GENERIC_OBJECTS:
        return None
    head, mods = obj_words[-1], obj_words[:-1]
    if head in CATEGORY_OBJECTS and (c["statement"].get("verb") or "").lower() in SPECIFIC_VERBS:
        return None
    if head in CATEGORY_OBJECTS:
        specific = [m for m in mods if m not in PLAIN_MODIFIERS and m not in GENERIC_OBJECTS]
        qualities = [m for m in mods if m in QUALITY_TERMS or m in _QUALITY_ID]
        qualified = bool(used) if used is not None else bool(chosen)
        if (specific and len(specific) > len(qualities)) or qualities or qualified:
            return None
    elif domain and not (placeholder and head in PLACEHOLDER_OBJECTS) and any(
            m not in VAGUE_MODIFIERS and m not in GENERIC_OBJECTS
            and m not in QUALITY_TERMS and m not in _QUALITY_ID for m in mods):
        return None                 # the modifier names the domain of the empty noun
    return ("terlalu_umum: objeknya umum ('" + " ".join(obj_words) + "')"
            + ("" if (used if used is not None else chosen)
               else " dan lowongan tidak menyebut standar, mutu, atau hasil"))


# Indonesian quality words, for the check that a statement adds no quality the slots lack
_QUALITY_ID = {"aman": "security", "andal": "reliability", "efisien": "performance efficiency",
               "skalabel": "performance efficiency", "responsif": "portability",
               "stabil": "reliability", "cepat": "performance efficiency",
               "mudah dipelihara": "maintainability", "mudah digunakan": "usability",
               "akurat": "functional suitability", "lintas platform": "portability",
               "tangguh": "reliability", "berkinerja tinggi": "performance efficiency",
               # (EXP-047) the Indonesian forms of the other quality words of
               # `QUALITY_TERMS`: without them a statement that wrote the offered quality
               # in Indonesian was refused as not saying it ("sistem terdistribusi
               # berskala besar", "antarmuka yang intuitif"), and the same statement with
               # the English word was accepted ("secara large-scale")
               "berskala besar": "performance efficiency", "skala besar": "performance efficiency",
               "berlatensi rendah": "performance efficiency",
               "latensi rendah": "performance efficiency",
               "teroptimasi": "performance efficiency",
               "ketersediaan tinggi": "reliability", "berketersediaan tinggi": "reliability",
               "toleran terhadap kesalahan": "reliability", "toleran kesalahan": "reliability",
               "bebas bug": "reliability",
               "bersih": "maintainability", "mudah dibaca": "maintainability",
               "dapat digunakan ulang": "maintainability",
               "dapat digunakan kembali": "maintainability",
               "dapat diuji": "maintainability", "dapat diperluas": "maintainability",
               "terdokumentasi dengan baik": "maintainability", "rapi": "maintainability",
               "intuitif": "usability", "mudah diakses": "usability", "aksesibel": "usability",
               "ramah pengguna": "usability",
               "portabel": "portability",
               "kompatibel": "compatibility", "interoperabel": "compatibility"}
# English quality words -> the Indonesian a statement uses; and ordinary words
# that must not stay English in an Indonesian statement (the first sample mixed
# them: "Memelihara data pipelines yang scalable", EXP-032)
GLOSSARY = {
    "scalable": "skalabel", "scalability": "skalabilitas", "reliable": "andal",
    "reliability": "keandalan", "secure": "aman", "security": "keamanan",
    "maintainable": "mudah dipelihara", "maintainability": "kemudahan pemeliharaan",
    "responsive": "responsif", "efficient": "efisien", "robust": "tangguh", "fast": "cepat",
    "high-performance": "berkinerja tinggi", "cross-platform": "lintas platform",
    "user-friendly": "mudah digunakan", "accessible": "mudah diakses", "modular": "modular",
    "reusable": "dapat digunakan ulang", "clean": "bersih", "stable": "stabil",
    "requirements": "kebutuhan", "issues": "masalah", "production": "lingkungan produksi",
    "code": "kode", "database": "basis data", "databases": "basis data",
    "data pipelines": "pipeline data", "automated testing": "pengujian otomatis",
    "performance": "kinerja", "applications": "aplikasi", "web applications": "aplikasi web",
    "mobile applications": "aplikasi mobile", "features": "fitur", "systems": "sistem",
    "solutions": "solusi", "processes": "proses", "data quality": "kualitas data",
    "business requirements": "kebutuhan bisnis", "documentation": "dokumentasi",
    "test plans": "rencana pengujian", "test plan": "rencana pengujian",
    "production issues": "masalah di lingkungan produksi", "monitoring tools": "alat pemantauan",
    "design documents": "dokumen desain", "accessible": "aksesibel (memenuhi aksesibilitas)",
    "accessibility": "aksesibilitas", "programming": "pemrograman", "development": "pengembangan",
    "maintenance": "pemeliharaan",
    "deliver": "menerapkan (C3) atau menghasilkan (C6), setingkat kompetensinya; bukan 'penyampaian'",
    "debugging issues": "debugging", "write code": "menulis kode",
    "prototypes": "purwarupa", "releases": "rilis", "documents": "dokumen",
    "trunk-based development": "trunk-based development", "query": "kueri", "queries": "kueri"}
_MUST_TRANSLATE = {"scalable", "reliable", "secure", "maintainable", "responsive", "efficient",
                   "robust", "accessible", "requirements", "issues", "production", "code",
                   "databases", "pipelines", "performance", "applications", "features",
                   "systems", "solutions", "processes", "scalability", "reliability",
                   "automation", "documentation", "tools", "testing", "support",
                   "programming", "development", "maintenance", "plans", "documents",
                   "designs", "prototypes", "releases", "query", "queries"}
# Indonesian verbs the glossary gives for a posting verb that has no Indonesian verb of its
# own ("deliver"): the checker counts them as that verb
_RENDERS = {"menerapkan": ("deliver",), "menghasilkan": ("deliver",)}
_ENGLISH_ALLOWED_AFTER = {"code review", "source code", "unit test", "best practices",
                          "user interface", "trunk-based development", "trunk based development",
                          "test-driven development", "test driven development"}

# a class of terms of art that stay as the field writes them: "infrastructure as code",
# "policy as code", "configuration as code" (EXP-047: "Memelihara Infrastructure as Code"
# was refused for the English word 'code')
_ENGLISH_KEPT_RX = re.compile(r"(?<![\w-])[a-z][a-z-]* as code(?![\w-])")

# ------------------------------------------------------- the object written (EXP-038, b)
# One form for an object word in either language, so that a written Indonesian object can
# be compared with the (mostly English) objects of the evidence: English plural and -ing
# forms are reduced, English nouns and the activity nouns of both languages are put in
# their Indonesian form. General software vocabulary (the glossary's single words and
# the nouns the general-noun lists name), not one corpus's content; a starting value.
OBJECT_WORDS_ID = {
    **{en: idn.split(" (")[0].split()[0] for en, idn in GLOSSARY.items()
       if " " not in en and not idn.startswith(("menerapkan", "mudah", "dapat", "lingkungan"))
       and en not in QUALITY_TERMS},
    "application": "aplikasi", "app": "aplikasi", "system": "sistem", "solution": "solusi",
    "feature": "fitur", "process": "proses", "code": "kode", "coding": "kode",
    "database": "basis", "document": "dokumen", "documentation": "dokumentasi",
    "pendokumentasian": "dokumentasi", "issue": "masalah", "problem": "masalah",
    "requirement": "kebutuhan", "need": "kebutuhan", "service": "layanan", "software": "perangkat",
    "hardware": "perangkat", "device": "perangkat", "infrastructure": "infrastruktur",
    "relationship": "hubungan", "product": "produk", "project": "proyek", "report": "laporan",
    "interface": "antarmuka", "user": "pengguna", "design": "desain", "perancangan": "desain",
    "plan": "rencana", "perencanaan": "rencana", "architecture": "arsitektur",
    "network": "jaringan", "security": "keamanan", "pengamanan": "keamanan",
    "performance": "kinerja", "quality": "kualitas", "reliability": "keandalan",
    "scalability": "skalabilitas", "component": "komponen", "framework": "kerangka",
    "change": "perubahan", "standard": "standar", "task": "tugas", "work": "pekerjaan",
    "tool": "alat", "website": "situs", "site": "situs", "page": "halaman", "script": "skrip",
    "practice": "praktik", "business": "bisnis", "object": "objek", "case": "kasus",
    "operation": "operasi", "prototype": "purwarupa", "query": "kueri",
    "integration": "integrasi", "pengintegrasian": "integrasi", "migration": "migrasi",
    "monitor": "pemantauan", "monitoring": "pemantauan", "test": "uji", "testing": "uji",
    "pengujian": "uji", "maintenance": "pemeliharaan",
    # code, coding and programming are one object here: "konvensi pemrograman" renders "coding
    # conventions", "Menulis kode" renders "programming" (the review of EXP-038)
    "program": "kode", "programming": "kode", "pemrograman": "kode", "pengodean": "kode",
    "develop": "pengembangan",
    "development": "pengembangan", "analysis": "analisis", "algorithm": "algoritma",
    "release": "rilis", "environment": "lingkungan", "experience": "pengalaman",
    "customer": "pelanggan", "client": "klien", "team": "tim", "configuration": "konfigurasi",
    "installation": "instalasi", "optimization": "optimasi", "optimisation": "optimasi",
    "pengoptimalan": "optimasi", "optimalisasi": "optimasi", "automation": "otomatisasi",
    "deployment": "deployment", "review": "review", "peninjauan": "review",
    "penelaahan": "review", "content": "konten", "model": "model", "data": "data",
    "technical": "teknis",
    # (the review of EXP-038) a code base, and activity nouns and their verbs that the
    # nominal table gives in one language only: the English verb or noun is put in the form
    # of the Indonesian activity noun
    "base": "basis", "implementation": "implementasi", "implement": "implementasi",
    "administration": "administrasi", "administer": "administrasi",
    "management": "pengelolaan", "manage": "pengelolaan", "evaluation": "evaluasi",
    "evaluate": "evaluasi", "assessment": "penilaian", "assess": "penilaian",
    "validation": "validasi", "validate": "validasi", "verification": "verifikasi",
    "verify": "verifikasi", "integrate": "integrasi", "migrate": "migrasi", "install": "instalasi",
    "configure": "konfigurasi", "automate": "otomatisasi", "optimize": "optimasi",
    "optimise": "optimasi", "maintain": "pemeliharaan", "perawatan": "pemeliharaan",
    "analyze": "analisis", "analyse": "analisis", "support": "dukungan", "operate": "operasi",
    "training": "pelatihan", "train": "pelatihan", "research": "riset",
    "engineering": "rekayasa", "engineer": "rekayasa", "deploy": "deployment",
    "creation": "pembuatan",
    # (the review of EXP-038: measured on run v9, 28 of the 34 refusals the first head rule
    # added were fair renderings, most of them of words this map lacked) general nouns and
    # their usual Indonesian forms, and Indonesian variants of one form
    "technology": "teknologi", "result": "hasil", "strategy": "strategi",
    "initiative": "inisiatif", "idea": "ide", "impact": "dampak", "pattern": "pola",
    "way": "cara", "kerja": "pekerjaan", "production": "produksi", "automated": "otomatisasi",
    "automatic": "otomatisasi", "otomatis": "otomatisasi", "otomasi": "otomatisasi",
    "automasi": "otomatisasi", "module": "modul", "structure": "struktur",
    "specification": "spesifikasi", "persyaratan": "kebutuhan", "scenario": "skenario",
    "schema": "skema", "table": "tabel", "version": "versi", "repository": "repositori",
    "container": "kontainer", "incident": "insiden", "method": "metode",
    "principle": "prinsip", "guideline": "pedoman", "policy": "kebijakan",
    "procedure": "prosedur", "logic": "logika", "visualization": "visualisasi",
    "visualisation": "visualisasi", "dasbor": "dashboard", "authentication": "autentikasi",
    "otentikasi": "autentikasi", "microservice": "layanan", "alur": "pipeline",
    "manajemen": "pengelolaan", "penelitian": "riset", "mutu": "kualitas",
    "error": "kesalahan", "galat": "kesalahan", "scope": "lingkup", "workflow": "proses",
    "dataset": "data", "source": "sumber", "capability": "kapabilitas",
    "functionality": "fungsionalitas", "value": "nilai", "thing": "hal",
}
_OBJ_DETERMINERS = {"the", "a", "an", "its", "their", "our", "your", "setiap", "every", "each",
                    "all", "semua", "seluruh", "berbagai", "various", "other", "lain", "new",
                    "baru", "existing", "multiple", "beberapa",
                    # pronouns and particles a misread phrase leaves in its object ("way you
                    # test", "try out ideas"; the review of EXP-038)
                    "you", "we", "us", "they", "them", "it", "kami", "kita", "anda", "mereka",
                    "out", "up"}
# words that grade an object without saying which one it is ("impactful features",
# "emerging tools"): not required of a written object (the review of EXP-038).
# General English and Indonesian; a starting value.
_GRADING = {"impactful", "emerging", "latest", "meaningful", "cutting-edge", "state-of-the-art",
            "wide", "broad", "berdampak", "terkini", "terbaru", "mutakhir", "luas"}
_WHOLE_HYPHENATED = frozenset(w for w in set(QUALITY_TERMS) | PLAIN_MODIFIERS | VAGUE_MODIFIERS
                              | _GRADING if "-" in w)
_OBJ_JOINERS = {"and", "or", "&", "/", "dan", "atau", "serta", ","}
_OBJ_PREPOSITIONS = {"of", "for", "to", "in", "on", "at", "untuk", "pada", "di", "dalam", "dengan",
                     "with", "from", "dari", "ke", "secara", "as", "sebagai", "by", "oleh", "into",
                     "terhadap", "melalui", "via"}


def _singular(w: str) -> str:
    if len(w) > 4 and re.search(r"(?:ch|sh|x|ss)es$", w):
        return w[:-2]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def object_word(word: str) -> str:
    """The one form a word of an object is compared in (see OBJECT_WORDS_ID)."""
    w = word.lower().strip(" ,.;:()[]\"'")
    if not w:
        return ""
    s = _singular(w)
    t = OBJECT_WORDS_ID.get(w) or OBJECT_WORDS_ID.get(s)
    if t is None and NOMINALS.get(w, {}).get("lang") == "en":
        v = NOMINALS[w]["verb"]                       # "scripting" -> script
        t = OBJECT_WORDS_ID.get(v, v)
    if t is None and len(s) > 5 and s.endswith("ing") and base_verb(s):
        v = base_verb(s)                              # "managing" -> manage (not "manag")
        t = OBJECT_WORDS_ID.get(v, v)
    if t is None and len(s) > 5 and s.endswith("ing"):
        stem = s[:-3]                                 # "reporting" -> report
        stem = stem[:-1] if len(stem) > 2 and stem[-1] == stem[-2] else stem
        t = OBJECT_WORDS_ID.get(stem, stem)
    return _singular(t if t is not None else s)


# (the review of EXP-038) words written as one that name two ("UI" for user interface,
# "codebase"), and compounds written three ways ("back-end", "back end", "backend"), so that
# a written object is compared with the evidence's object word for word. General software
# vocabulary; a starting value.
_EXPAND = {"ui": "user interface", "uis": "user interfaces", "ux": "user experience",
           "db": "database", "dbs": "databases", "codebase": "code base",
           "codebases": "code bases"}
_COMPOUNDS = ((re.compile(r"\b(back|front)[\s-]+end(s?)\b", re.I), r"\1end\2"),
              (re.compile(r"\bfull[\s-]+stack\b", re.I), "fullstack"),
              (re.compile(r"\breal[\s-]+time\b", re.I), "realtime"),
              (re.compile(r"\be[\s-]+commerce\b", re.I), "ecommerce"),
              (re.compile(r"\bweb[\s-]+site(s?)\b", re.I), r"website\1"),
              (re.compile(r"\bopen[\s-]+source\b", re.I), "opensource"))


def _object_tokens(text: str) -> list[str]:
    for rx, rep in _COMPOUNDS:
        text = rx.sub(rep, text)
    out: list[str] = []
    for tok in text.replace(",", " , ").split():
        tok = tok.strip(" .;:()[]\"'")
        # a hyphenated quality, plain or grading word stays one word, so it is read as what
        # it is ("user-friendly dashboards", "enterprise-grade platforms"), not as 'user' +
        # 'friendly' (the review of EXP-038)
        for x in ([tok] if tok.lower() in _WHOLE_HYPHENATED else tok.split("-")):
            x = x.strip(" .;:()[]\"'")
            if x:
                out.extend(_EXPAND.get(x.lower(), x).split())
    return out


def _content_words(words: Sequence[str]) -> list[str]:
    """Without determiners, joiners, prepositions and (when anything else is left)
    quality words: "scalable and secure infrastructure" -> infrastructure."""
    ws = [w for w in words if w.lower() not in _OBJ_DETERMINERS | _OBJ_JOINERS | _OBJ_PREPOSITIONS]
    return [w for w in ws if w.lower() not in QUALITY_TERMS and w.lower() not in _QUALITY_ID] or ws


def object_words(text: str) -> set[str]:
    """Every content word of an object of the evidence, in its comparison form."""
    return {object_word(w) for w in _content_words(_object_tokens(text))} - {""}


def object_head(text: str, language: str | None = None) -> str:
    """The head noun of an object in its comparison form: the last content word in
    English ("technical documentation"), the first in Indonesian ("dokumentasi
    teknis"), so the two compare equal. '' for no object."""
    words = [w for w in _content_words(_object_tokens(text or "")) if w not in _OBJ_JOINERS]
    if not words:
        return ""
    return object_word(words[0] if language == "id" else words[-1])


def _verb_end(ws: Sequence[str]) -> int:
    """Where the words after a written line's opening verb (and a verb coordinated with
    it, "Merancang dan mengembangkan ...") start."""
    i = 2 if len(ws) > 1 and ws[0].lower() == "carry" and ws[1].lower() == "out" else 1
    while i + 1 < len(ws) and ws[i].lower() in _OBJ_JOINERS and base_verb(ws[i + 1]):
        i += 2
    return i


def _written_object_part(line: str) -> list[str]:
    """The words a written statement line names its work on: what follows its verb (and
    a verb coordinated with it), up to its qualifier clause or the first preposition."""
    ws = _object_tokens(work_part(line))
    rest: list[str] = []
    for w in ws[_verb_end(ws):]:
        if w.lower() in _OBJ_PREPOSITIONS and rest and w.lower() != "of":
            break
        rest.append(w)
    return _content_words(rest) if rest else []


def written_object_words(line: str) -> tuple[set[str], set[str]]:
    """(object words, activity nouns) of a written statement line, either language, in
    their comparison form. "Melakukan pemantauan sistem" -> ({sistem}, {pemantauan})."""
    objs, acts = set(), set()
    for w in _written_object_part(line):
        (acts if w.lower() in NOMINALS else objs).add(object_word(w))
    return objs - {""}, acts - {""}


def allowed_object_words(prof: dict, min_share: float) -> tuple[set[str], dict[str, int]]:
    """The words a written object may take: every word of the rule statement's object
    (so a more specific form of it is fine), and every word of the competency's objects
    that at least `min_share` of its postings name. Returns (words, postings per word)."""
    allowed = object_words((prof.get("statement_object") or {}).get("text") or "")
    postings: dict[str, int] = defaultdict(int)
    for o in prof.get("objects", []):
        for w in object_words(o["text"]):
            postings[w] += o.get("n_postings") or 0
    n = max(1, prof.get("n_postings") or 0)
    return allowed | {w for w, k in postings.items() if k / n >= min_share}, dict(postings)


# The comparison forms of activity nouns ("pengujian", "testing" -> uji), and of the verbs
# they are made from: a written verb names that activity ("Mengembangkan web" names
# 'pengembangan'). From the nominal table of competency.statement.
ACTIVITY_FORMS = frozenset(object_word(n) for n in NOMINALS)
VERB_ACTIVITY: dict[str, set[str]] = defaultdict(set)
for _n, _row in NOMINALS.items():
    VERB_ACTIVITY[_row["verb"]].add(object_word(_n))
# modifiers that do not make an object more specific (a "web application" is an
# application) or only grade it ("impactful features"), in comparison form: they are not
# required of a written object
_PLAIN_FORMS = frozenset(object_word(w) for w in PLAIN_MODIFIERS | VAGUE_MODIFIERS | GENERIC_OBJECTS
                         | _GRADING)
# modifiers proper (no general nouns among them): a word of a written object that the map
# knows, that is none of these and that the allowed object does not have, stands in the
# place of that object (`_keeps`)
_MODIFIER_FORMS = frozenset(object_word(w) for w in PLAIN_MODIFIERS | VAGUE_MODIFIERS | _GRADING)
# general nouns ('issues', 'systems', 'solutions'), in comparison form
_GENERAL_FORMS = frozenset(object_word(w) for w in GENERIC_OBJECTS)
# the Indonesian forms the word map knows: a written Indonesian object made only of these is
# judged on the Indonesian line alone
_KNOWN_ID = frozenset(set(OBJECT_WORDS_ID.values())
                      | {object_word(n) for n, r in NOMINALS.items() if r["lang"] == "id"}
                      | {object_word(w) for w in GENERIC_OBJECTS | EMPTY_OBJECTS | CATEGORY_OBJECTS
                         | VAGUE_MODIFIERS | PLAIN_MODIFIERS})


def _verb_only(word: str) -> bool:
    """A word of an object that the verb table reads as a verb and the word map has no noun
    for: the activity a misread phrase left in its object ("create wireframes", "managing
    releases", "Write test cases"), not part of the object; the verb checks judge it (the
    review of EXP-038). A modifier the map has a noun for stays ("test cases")."""
    w = word.lower().strip(" ,.;:()[]\"'")
    if not w or w in OBJECT_WORDS_ID or _singular(w) in OBJECT_WORDS_ID or w in NOMINALS:
        return False
    return bool(VERBS.get(w) or base_verb(w))


# Indonesian words among the map's keys (activity nouns and variants of one form): with the
# map's Indonesian forms they tell that an object of the evidence is written in Indonesian
_ID_KEYS = frozenset({
    "pendokumentasian", "perancangan", "perencanaan", "pengamanan", "pengintegrasian",
    "pengujian", "pemrograman", "pengodean", "peninjauan", "penelaahan", "pengoptimalan",
    "optimalisasi", "perawatan", "kerja", "otomatis", "otomasi", "automasi", "persyaratan",
    "dasbor", "otentikasi", "alur", "manajemen", "penelitian", "mutu", "galat"})
# (a form only an Indonesian key gives, such as 'pipeline' for 'alur', is English too)
_ID_FORMS = frozenset({v for k, v in OBJECT_WORDS_ID.items() if k not in _ID_KEYS}
                      - set(OBJECT_WORDS_ID))


def _written_in_indonesian(word: str) -> bool:
    """A word only Indonesian writes: an Indonesian activity noun ('pengujian'), an
    Indonesian key of the map, or a form the map gives as Indonesian ('antarmuka')."""
    w = word.lower().strip(" ,.;:()[]\"'")
    return (NOMINALS.get(w, {}).get("lang") == "id" or w in _ID_KEYS or w in _ID_FORMS)


def object_language(text: str) -> str:
    """The language of an object of the evidence, whose language is not stored: Indonesian
    when one of its words is one only Indonesian writes ("antarmuka pelanggan"), else
    English ("customer experiences"). Read the other way round, an English object has its
    first word as head and lets any line that names customers keep 'customer experiences'
    (the review of EXP-038)."""
    return "id" if any(_written_in_indonesian(w) for w in _object_tokens(text or "")) else "en"


def object_parts(text: str, language: str | None = None) -> list[tuple[str, frozenset]]:
    """(head, specific modifiers) of each coordinated part of an object, in comparison form
    ("APIs and backend services" -> (api, {}), (layanan, {backend})). The head is the last
    content word before a preposition in English ("documentation of APIs"), the first in
    Indonesian ("dokumentasi API"); an object of unknown language is read in the language
    its words tell (`object_language`). Plain, vague, general and grading modifiers are
    not specific ("web applications", "impactful features"), nor a verb a misread phrase
    left in its object (`_verb_only`)."""
    language = language if language in ("en", "id") else object_language(text)
    groups, cur = [], []
    for t in _object_tokens(text or "") + [","]:
        if t.lower() in _OBJ_JOINERS:
            if cur:
                groups.append(cur)
            cur = []
        else:
            cur.append(t)
    out: list[tuple[str, frozenset]] = []
    for g in groups:
        pre: list[str] = []
        for w in g:
            if w.lower() in _OBJ_PREPOSITIONS and pre:
                break
            pre.append(w)
        words = [(w, object_word(w)) for w in _content_words(g)]
        forms = [f for _, f in words if f]
        before = [f for f in (object_word(w) for w in _content_words(pre)) if f] or forms
        if not forms:
            continue
        h = before[-1] if language == "en" else forms[0]
        out.append((h, frozenset(f for w, f in words if f and f != h and f not in _PLAIN_FORMS
                                 and not _verb_only(w))))
    return out


def verb_forms(line: str, light: bool = True) -> set[str]:
    """The activities a written line's verbs name, in comparison form."""
    out: set[str] = set()
    for v in statement_verbs(line, light):
        out |= VERB_ACTIVITY.get(v, set()) | {object_word(v)}
    return out


@dataclass(frozen=True)
class LineReading:
    """What a written statement line names, in comparison forms (`_read_line`)."""
    objs: frozenset             # the object words of its object part
    acts: frozenset             # the activity nouns of its object part
    verbs: frozenset            # the activities its verbs name
    every: frozenset            # every content word after its verb, clauses included
    first: str                  # its object's first word that is neither activity nor modifier


def _read_line(line: str, light: bool = True) -> LineReading:
    part = _written_object_part(line)
    objs, acts = written_object_words(line)
    ws = _object_tokens(line)
    every = {object_word(w) for w in _content_words(ws[_verb_end(ws):])} - {""}
    first = next((f for f in (object_word(w) for w in part if w.lower() not in NOMINALS)
                  if f and f not in _MODIFIER_FORMS), "")
    return LineReading(frozenset(objs), frozenset(acts), frozenset(verb_forms(line, light)),
                       frozenset(every | objs | acts), first)


def _keeps(part: tuple[str, frozenset], idn: LineReading, en: LineReading | None = None) -> bool:
    """Does a written statement keep this object (the review of EXP-038)? Read on the
    Indonesian line `idn`, the one readers see:
      - the HEAD is written as an object of its object part (or, when the head is an
        activity, as that activity's noun or verb): "Melakukan pengujian sistem" does not
        keep 'test cases';
      - every specific MODIFIER is written somewhere on the line, a relative clause
        included ("fitur yang melayani pelanggan" keeps 'customer-facing features').
    The English line `en` stands in for a word only where the Indonesian one cannot be
    read: a word the map has no Indonesian form for ('backend', 'facing'), or, when the
    Indonesian object has a word the map does not know ("persyaratan bisnis", "ruang
    kelas"), the head; never when the Indonesian object opens with a word the map knows as
    another object ("solusi perbankan" for 'banking services', whatever the English says)."""
    head, mods = part
    activity = head in ACTIVITY_FORMS
    unknown = bool(idn.objs - _KNOWN_ID)          # the Indonesian object has a word the map lacks
    if head in idn.objs or (activity and head in (idn.acts | idn.verbs)):
        head_ok = True
    elif head in _GENERAL_FORMS and mods and idn.objs <= (mods | _MODIFIER_FORMS):
        # a general head ('issues', 'systems') may go when the written object is the specific
        # part of the object itself: "troubleshooting jaringan" keeps 'network issues';
        # "antarmuka pelanggan" does not keep 'customer experiences'
        head_ok = True
    elif en is None:
        head_ok = False
    else:
        in_en = head in en.objs or (activity and head in (en.acts | en.verbs))
        # Indonesian puts its head first: a known word there is the object the line names
        in_place = bool(idn.first) and idn.first in _KNOWN_ID and idn.first not in mods
        head_ok = in_en and (head not in _KNOWN_ID or unknown) and not in_place
    if not head_ok:
        return False
    said_id = idn.every | idn.acts | idn.verbs
    said_en = (en.every | en.acts | en.verbs) if en is not None else frozenset()
    return all(m in said_id or (m in said_en and (m not in _KNOWN_ID or unknown)) for m in mods)


def object_problem(pid: str, pen: str, prof: dict, min_share: float,
                   head_rule: bool = True, light: bool = True) -> str | None:
    """Check (b) of EXP-038: the object a statement writes must be the rule statement's
    object, a more specific form of it, or an object at least `min_share` of the
    competency's postings name; the writer may not swap in a minority object ("services"
    -> "solusi") or a respectable object for a company slogan read as the object (->
    "sistem"). With `head_rule` (the review of EXP-038) it is decided on the Indonesian
    line, the one readers see: the written object keeps the head and every specific
    modifier of one allowed object (`object_parts`, `_keeps`); the English line stands in
    only for words the word map cannot read. Without it (the first draft of version 6) a
    word shared on either line is enough. Not applied when the rule object names a tool
    (the statement must then name the area the tool points to) or when the line writes no
    object beyond its activity noun."""
    so = prof.get("statement_object") or {}
    rule_obj = (so.get("text") or "").strip()
    if not rule_obj:
        return None
    low = rule_obj.lower()
    if any(len(t["text"]) >= 2 and re.search(r"(?<![\w.])" + re.escape(t["text"].lower())
                                             + r"(?![\w])", low) for t in prof.get("tools", [])):
        return None
    n = max(1, prof.get("n_postings") or 0)
    if head_rule:
        idn = _read_line(pid, light)
        if not idn.objs:
            return None
        en = _read_line(pen, light) if pen else None
        parts = object_parts(rule_obj, so.get("language"))
        for o in prof.get("objects", []):
            if (o.get("n_postings") or 0) / n >= min_share:
                parts += object_parts(o["text"])
        if any(_keeps(p, idn, en) for p in parts):
            return None
    else:
        oi, ai = written_object_words(pid)
        oe, ae = written_object_words(pen)
        if not (oi or oe):
            return None
        allowed, _ = allowed_object_words(prof, min_share)
        if (oi | oe | ai | ae) & allowed:
            return None
    frequent = [o["text"] for o in prof.get("objects", [])
                if (o.get("n_postings") or 0) / n >= min_share and o["text"].lower() != low]
    written = " ".join(_written_object_part(pid)) or " ".join(_written_object_part(pen))
    return (f"the object written ('{written}') is not the competency's object "
            f"('{rule_obj}'), a more specific form of it, or an object at least {min_share:.0%} "
            f"of its postings name" + (f" ({'; '.join(frequent[:4])})" if frequent else "")
            + ": keep the competency's object, do not swap in another")


_STANDARD_RX = [(name, re.compile(rx, re.I if not name.startswith(("SOLID", "OWASP", "MVC", "REST"))
                                  else 0)) for name, rx in NAMED_STANDARDS]
# the Indonesian forms a statement may give a named standard; used both to see that
# a standard listed as used is written, and to refuse one the slots did not give
_STANDARD_ID_RX = {name: re.compile(rx, re.I) for name, rx in {
    "best practices": r"praktik terbaik",
    "coding standards": r"standar (?:pengodean|penulisan kode|kode|koding)|konvensi (?:penulisan )?kode",
    "design patterns": r"pola (?:desain|perancangan)",
    "clean code": r"kode (?:yang )?bersih",
    "object-oriented principles": r"berorientasi objek|\bPBO\b",
    "test-driven development (TDD)": r"berbasis pengujian",
    "accessibility standards (WCAG)": r"standar aksesibilitas",
    "code review": r"(?:peninjauan|tinjauan|penelaahan) kode",
    "unit tests": r"pengujian unit",
    "security standards": r"standar keamanan",
    "industry standards": r"standar industri",
    "SDLC": r"siklus hidup pengembangan",
    "documentation standards": r"standar dokumentasi",
    "company standards": r"standar (?:perusahaan|organisasi|internal|tim)",
}.items()}


# named standards that are a quality word on an object: written with an offered quality
# they are that quality ("kode yang bersih"), not the standard
_STANDARD_AS_QUALITY = {"clean code": "clean"}


def _names_standard(name: str, text: str) -> bool:
    rx = dict(_STANDARD_RX).get(name)
    id_rx = _STANDARD_ID_RX.get(name)
    return bool((rx is not None and rx.search(text)) or (id_rx is not None and id_rx.search(text)))


def _says(q: dict, text: str) -> bool:
    """Does a statement actually write qualifier q, in English or in Indonesian?"""
    low = text.lower()

    def has(word: str) -> bool:
        return bool(word) and bool(re.search(rf"(?<![\w-]){re.escape(word.lower())}(?![\w-])", low))
    if q["kind"] == "quality":
        char = q.get("iso25010")
        english = {q["text"]} | {w for w, c in QUALITY_TERMS.items() if c == char}
        words = english | {w for w, c in _QUALITY_ID.items() if c == char}
        # any word of the characteristic writes it, in its Indonesian form too: 'bersih'
        # (clean) writes maintainability offered as 'maintainable' (the review of EXP-038)
        words |= {GLOSSARY[w.lower()].split(" (")[0] for w in english if GLOSSARY.get(w.lower())}
        return any(has(w) for w in words)
    if q["kind"] == "standard":
        name = q["text"].replace("following: ", "")
        return _names_standard(q["text"], text) or has(name)
    if q["kind"] == "outcome":
        return has("untuk") or has("guna") or has("agar")
    return True


@dataclass(frozen=True)
class FormulateConfig:
    min_share: float = 0.05           # a standard or quality enters when this share of postings asks
    min_postings: int = 3
    max_standards: int = 2
    max_qualities: int = 2
    outcome_min_postings: int = 5
    outcome_min_share: float = 0.02
    n_candidates: int = 8             # the same 8 nearest units the reference judges saw (EXP-032)
    max_tokens: int = 700
    # the second model reasons before it answers; 1,200 tokens cut 4 of 14 answers off (EXP-032)
    confirm_max_tokens: int = 4000
    # marked "kalimat_berulang" when the postings share this few distinct sentences
    # (distinct / postings): one employer's text, not a skill. On e0_pool_all_v8 the 10
    # review candidates at or below 0.3 were all employer text ("Apply today",
    # "Support their families", "Create inclusive space") (EXP-034)
    repeated_sentence_ratio: float = 0.3
    repeated_sentence_min_postings: int = 5
    # --- version 6 (EXP-038); each switch off gives the version-5 behaviour ---
    # (d) a quality enters by its ISO/IEC 25010 characteristic, its words pooled
    pool_qualities: bool = True
    # (d) a standard counts only when it governs the phrase (competency.qualifiers v2)
    governed_standards: bool = True
    # (b) the written object must be the rule object, a more specific form of it, or an
    # object at least this share of the postings name
    check_object: bool = True
    frequent_object_share: float = 0.2
    # (c) a 'sama' line carries the standard or outcome the market line uses; SKKNI
    # wording replaces the market line only when it says every qualifier it uses
    skkni_keeps_qualifiers: bool = True
    # (e) the quality most postings ask for is written, or the writer says why not
    top_quality_written: bool = True
    # (f) the marker is told the share of the object the statement is built from
    mark_statement_object_share: bool = True
    # (g) a light verb plus a bare activity noun is too general when nothing says how well
    bare_activity_too_general: bool = True
    # (h) review candidates on one level with the same written statement are marked, and
    # the writer is shown the statements already taken (same rule statement or the same
    # head noun of the rule object, either language)
    mark_same_statement: bool = True
    tell_taken_statements: bool = True
    same_statement_statuses: tuple = ("eksploratif_menunggu_korpus", "kandidat_tinjauan",
                                      "siap_ditelaah_formal")
    max_taken_statements: int = 6
    # (h) an answer that repeats a statement another candidate on the level already has is
    # asked once more, shown that statement (the first answer is kept if the second fails)
    retry_same_statement: bool = True
    # (a) carry-over
    retry_refused: bool = True          # a refused entry is written again, never carried
    recheck_carried: bool = True        # a carried statement must pass today's checker
    remark_changed: bool = True         # marks judged on other evidence are judged again
    rewrite_changed: bool = False       # by option: also write again when evidence changed
    carry_once: bool = True             # an old entry is carried to one competency at most
    # --- the review of the first draft of version 6 (each switch off = that draft) ---
    # (a, d) a stored reason for writing no qualifier counts only for the offer it answered
    reason_answers_offer: bool = True
    # (a, f) marks are judged again when what the marker is told changed, not only the evidence
    remark_changed_input: bool = True
    # (b) the written object keeps the head and the specific modifiers of an allowed object,
    # decided on the Indonesian line (off: one shared word on either line)
    object_head_rule: bool = True
    # a light verb is read through to the work it names ("Melakukan debugging" is debug);
    # off: version 5's reading (the light verb itself)
    light_verb_reading: bool = True
    # (d) a quality word that describes people ("high-performing team") is not read
    quality_not_of_people: bool = True
    # a quality counts only when it is said of the phrase itself, not of a later item of
    # its sentence (competency.qualifiers v3, EXP-043); off = version 2 of the reader
    attached_qualities: bool = True
    # ... and only when it is said of the competency's own object (qualifiers-v4, EXP-043);
    # False = qualifiers-v3
    own_object_qualities: bool = True
    # A quality enters a statement when at least one posting in ten of the competency
    # asks it of its object (the researcher left the share to the developer, 2026-11-23).
    # A statement says what the market asks of the competency; in the checks of EXP-043
    # and EXP-044 two reviewers questioned qualities written from 6% to 8% of the postings
    # ("aplikasi mobile lintas platform" narrowed a competency to a subtype) and none
    # written from 12% up. The quality must still be said of the competency's own object:
    # this bar is about a minority, not about fit. 0.0 = the general `min_share` (5%).
    quality_min_share: float = 0.10
    # (e, EXP-038 case 36) an offered quality written on its artefact ("kode yang bersih") is
    # that quality, not the standard 'clean code' nobody offered; off: refused (version 5)
    quality_word_not_a_standard: bool = True
    # (EXP-045) the rule statement's empty noun is read like the written one: a modifier
    # that names its domain makes it specific ("data solutions"); off: as up to run v12
    domain_names_an_empty_object: bool = True
    # (EXP-047, the researcher on draft 10) the too-general readings of 2026-11-23; each off
    # gives the reading of run v13
    participation_verb_names_no_work: bool = True
    application_verb_needs_an_object: bool = True
    placeholder_noun_is_always_general: bool = True
    bare_kind_of_product_is_general: bool = True
    # (EXP-043 and EXP-044) a clause that states a standard ("sesuai ...", "berdasarkan
    # ...", "according to ...") is refused when the statement uses no standard of the
    # slots: "Mengembangkan aplikasi sesuai kebutuhan bisnis dan teknis" and "Menguji
    # aplikasi enterprise sesuai kebutuhan" were accepted with no qualifier registered,
    # because the clause names none of the listed standards. Off: accepted (as before)
    standard_clause_needs_a_standard: bool = True
    # (EXP-049, the blind check of 2026-12-02) when the rule statement names the work, the
    # written statement keeps it: a verb that only says one takes part (`PARTICIPATION_VERBS`:
    # support, mendukung, ...) is neither offered to the writer as a main verb nor accepted,
    # even when most postings write it. In run v16 the writer had turned "Perform incident
    # management" back into "Mendukung pengelolaan insiden", which the too-general reading then
    # listed with the general duties although two reviewers called it a competency.
    # Off: as run v16
    writer_keeps_the_rule_s_work: bool = True
    version: str = FORMULATE_VERSION


# the switches that decide only what is carried over or marked, not what the writer is told or
# what the checker accepts (`writer_rules`)
_NOT_WRITER_FIELDS = frozenset({
    "retry_refused", "recheck_carried", "remark_changed", "rewrite_changed", "carry_once",
    "reason_answers_offer", "remark_changed_input", "mark_statement_object_share",
    "bare_activity_too_general", "mark_same_statement", "same_statement_statuses",
    "repeated_sentence_ratio", "repeated_sentence_min_postings", "confirm_max_tokens", "version",
    # (2026-11-27) the readings of "too general" only set a mark; they do not decide whether
    # a written statement is accepted, so they are no rule of the writer either
    "domain_names_an_empty_object", "participation_verb_names_no_work",
    "application_verb_needs_an_object", "placeholder_noun_is_always_general",
    "bare_kind_of_product_is_general"})
# the version-5 reading of the qualifiers (to know which offer a version-5 writer saw)
_V5_OFFER = {"pool_qualities": False, "governed_standards": False, "quality_not_of_people": False,
             "attached_qualities": False, "own_object_qualities": False,
             "quality_min_share": 0.0}


# ------------------------------------------------------------------ the slots
def qualifier_config(cfg: FormulateConfig | None = None) -> QualifierConfig:
    """The qualifier reading the formulation's switches ask for."""
    cfg = cfg or FormulateConfig()
    return QualifierConfig(governed_standards_only=cfg.governed_standards,
                           quality_not_of_people=cfg.quality_not_of_people,
                           attached_qualities_only=cfg.attached_qualities,
                           quality_of_own_object=cfg.own_object_qualities)


def qualifier_profile(c: dict, rows: Sequence[dict], cfg: FormulateConfig | None = None) -> dict:
    """`competency.qualifiers.profile` with the formulation's switches for governed
    standards and for quality words that describe people."""
    return profile(c, rows, qualifier_config(cfg))


def offer_keys(chosen: Sequence[dict]) -> list[list[str]]:
    """What a writer was offered, in keys that stay the same from one profile to another
    (ids do not): [kind, text], a quality by its ISO/IEC 25010 characteristic."""
    return [[q["kind"], (q.get("iso25010") or q["text"]) if q["kind"] == "quality" else q["text"]]
            for q in chosen]


def version5_offer(c: dict, rows: Sequence[dict], cfg: FormulateConfig | None = None) -> list:
    """The offer a version-5 writer saw for this evidence (`offer_keys`)."""
    v5 = replace(cfg or FormulateConfig(), **_V5_OFFER)
    return offer_keys(choose_qualifiers(qualifier_profile(c, rows, v5), v5))


def choose_qualifiers(prof: dict, cfg: FormulateConfig | None = None) -> list[dict]:
    """The standards, qualities and outcome a statement may carry, each with its
    profile id and postings. Named standards come before a generic "following
    ..." phrase; a quality without a characteristic ("high-quality") is too
    vague to say how well; one word per quality characteristic."""
    cfg = cfg or FormulateConfig()
    out: list[dict] = []
    std = [s for s in prof["standards"]
           if s["share"] >= cfg.min_share and s["n_postings"] >= cfg.min_postings]
    std.sort(key=lambda s: (s["text"].startswith("following: "), -s["n_postings"], s["text"]))
    for s in std[:cfg.max_standards]:
        out.append({**s, "kind": "standard", "text": s["text"].replace("following: ", "")})
    seen: set[str] = set()
    q_bar = max(cfg.min_share, cfg.quality_min_share)
    if cfg.pool_qualities and "quality_characteristics" in prof:
        # (d, EXP-038 case 28) the share is read per characteristic: "reliable" 17,
        # "high availability" 14 and "robust" 6 postings ask for reliability in up to 37;
        # its most frequent word is offered, with the pooled postings
        for q in prof["quality_characteristics"]:
            char = q.get("iso25010", "general")
            if (char == "general" or q["share"] < q_bar
                    or q["n_postings"] < cfg.min_postings):
                continue
            out.append({**q, "kind": "quality"})
            seen.add(char)
            if len(seen) >= cfg.max_qualities:
                break
        quality_rows = []
    else:
        quality_rows = prof["qualities"]
    for q in sorted(quality_rows, key=lambda q: (-q["n_postings"], q["text"])):
        char = q.get("iso25010", "general")
        if (char == "general" or char in seen or q["share"] < q_bar
                or q["n_postings"] < cfg.min_postings):
            continue
        seen.add(char)
        out.append({**q, "kind": "quality"})
        if len(seen) >= cfg.max_qualities:
            break
    for r in prof["outcomes"]:
        if r["n_postings"] >= cfg.outcome_min_postings and r["share"] >= cfg.outcome_min_share:
            out.append({**r, "kind": "outcome"})
            break
    return out


def allowed_verbs(level: str | None) -> tuple[list[str], list[str]]:
    """Indonesian and English verbs of the verb table ON the level (for a
    competency without a level: the verbs that only say "do it")."""
    if level not in LEVELS:
        return list(NO_LEVEL_VERBS_ID), ["perform", "carry out"]
    idn = sorted(v for v, r in VERB_INFO.items() if r["lang"] == "id" and r["level"] == level
                 and r["basis"] in ("ID", "NOM") and v not in ("melakukan", "melaksanakan"))
    en = sorted(v for v, r in VERB_INFO.items() if r["lang"] == "en" and r["level"] == level
                and r["basis"] in ("AK", "LIST", "DEV"))
    return idn, en


# ------------------------------------------------------------- SKKNI candidates
def unit_text(u: dict) -> str:
    parts = [u["title"], u.get("title_en") or "", (u.get("description") or "")[:400],
             "; ".join(e["title"] for e in u.get("elements", []))]
    return ". ".join(p for p in parts if p)


class SkkniIndex:
    """Every SKKNI unit, embedded once, to find the nearest units of a competency."""

    def __init__(self, units: Sequence[dict], embed: Callable | None = None):
        import numpy as np
        self.units = list(units)
        self._embed = embed or _default_embed
        vec = np.asarray(self._embed([unit_text(u) for u in self.units]), dtype=np.float32)
        self.vec = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)

    def nearest(self, text: str, k: int) -> list[tuple[dict, float]]:
        import numpy as np
        q = np.asarray(self._embed([text]), dtype=np.float32)[0]
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        sims = self.vec @ q
        order = np.argsort(-sims)[:k]
        return [(self.units[int(i)], round(float(sims[int(i)]), 4)) for i in order]


def _default_embed(texts):
    from .mapping import shared_embedder
    return shared_embedder().encode(list(texts), batch_size=64, show_progress_bar=False,
                                    normalize_embeddings=True)


def competency_text(prof: dict) -> str:
    objects = "; ".join(o["text"] for o in prof["objects"][:4])
    phrases = "; ".join(prof["example_phrases"][:6])
    return f"{prof['statement']}. {objects}. {phrases}"


def candidate_rows(cands: Sequence[tuple[dict, float]]) -> list[dict]:
    return [{"kode": u["code"], "judul": u["title"], "judul_en": u.get("title_en", ""),
             "tahun": u.get("decree_year", ""), "deskripsi": (u.get("description") or "")[:300],
             "elemen": [e["title"] for e in u.get("elements", [])][:6], "kemiripan": sim}
            for u, sim in cands]


# --------------------------------------------------------------------- writing
# One definition of 'sama' for the writer (rule 4) and for the confirmation, so
# the two cannot drift apart. It is the reference judges' definition (EXP-032).
SAME_RULE = (
    "'sama' HANYA jika satu unit adalah kompetensi "
    "yang SAMA: pekerjaan yang sama pada objek yang sama dengan cakupan yang sama, sehingga ahli "
    "akan memetakannya satu-satu (kata, rincian, dan tingkat boleh berbeda). 'sebagian' jika "
    "tumpang tindih tetapi objek atau cakupannya berbeda, atau yang satu hanya bagian dari yang "
    "lain (memelihara basis data vs. menyelesaikan masalah kinerja basis data; mengembangkan "
    "aplikasi web vs. aplikasi IoT). 'tidak' jika tidak ada yang tumpang tindih berarti. Unit dari "
    "bidang lain (game, multimedia, IoT, pertolongan pertama) jarang 'sama' untuk pekerjaan "
    "perangkat lunak umum. Bersikaplah ketat terhadap 'sama'.")

def writer_system(cfg: "FormulateConfig | None" = None) -> str:
    """The writer's prompt. A rule of version 6 enters only with its switch, so that an
    ablation sends what version 5 sent: with every switch off this is version 5's prompt,
    word for word (the review of EXP-038; a test holds it by its hash)."""
    cfg = cfg or FormulateConfig()
    top = ("Mutu (jenis quality) dengan n_lowongan terbesar WAJIB ditulis pada artefaknya; standar "
           "yang lebih jarang tidak menggantikannya. Jika yang paling sering tidak cocok, atau tidak "
           "ada yang cocok, tulis alasannya di 'alasan_tanpa_kualifikasi'. "
           if cfg.top_quality_written else
           "Jika tidak ada yang cocok, tulis alasannya di 'alasan_tanpa_kualifikasi'. ")
    monitored = "" if cfg.check_object else ": yang dipantau adalah sistem"
    rule_1g = (
        "1g. OBJEK: tulis objek 'pernyataan_aturan_en' (atau bentuk yang lebih spesifik darinya), "
        "atau objek yang disebut sedikitnya seperlima lowongan ('objek_kerja'). JANGAN "
        "menggantinya dengan objek lain yang lebih jarang ('services' tidak boleh menjadi "
        "'solusi'), juga bila objek aturan tidak menyebut pekerjaan: pemeriksa lain akan "
        "menandainya.\n" if cfg.check_object else "")
    rule_1h = (
        "1h. PEMBEDA: 'pernyataan_terpakai' (jika ada) berisi pernyataan yang sudah dipakai "
        "kompetensi lain pada tingkat yang sama dengan pernyataan aturan atau objek yang sama. "
        "JANGAN menulis pernyataan yang sama dengan salah satunya: sebutkan apa yang membedakan "
        "kompetensi ini, yaitu objeknya yang lebih spesifik atau bidang yang ditunjukkan alatnya "
        "('alat_kompetensi'), misalnya 'aplikasi backend' atau 'aplikasi berbasis LLM', TANPA "
        "menyebut nama alat.\n" if cfg.tell_taken_statements else "")
    rule_5 = ("jika 'pernyataan' memakai standar atau hasil dari 'kualifikasi', tambahkan SATU (yang "
              "paling sering di antara yang dipakai)" if cfg.skkni_keeps_qualifiers else
              "jika 'kualifikasi' berisi standar atau hasil yang cocok, tambahkan SATU (yang paling "
              "sering)")
    return (
        "Anda merumuskan SATU pernyataan kompetensi untuk kurikulum SMK Rekayasa Perangkat Lunak "
        "dari bukti lowongan kerja, dengan GAYA PERUMUSAN judul unit SKKNI (contoh diberikan). "
        "Kompetensinya berasal dari lowongan, bukan dari SKKNI. Aturan:\n"
        "1. pernyataan (Bahasa Indonesia): satu baris pendek seperti judul unit SKKNI: kata kerja "
        "operasional + objek kerja yang spesifik + standar/metode, mutu, atau hasil dari "
        "'kualifikasi'. Jika 'kualifikasi' berisi yang cocok dengan objek pernyataan, MASUKKAN yang "
        "paling sering (paling banyak dua): itulah 'seberapa baik' dan 'standar apa' yang diminta "
        "lowongan. " + top + "Jangan menambah standar, mutu, hasil, angka, atau ambang yang tidak "
        "ada di 'kualifikasi'.\n"
        + _SYSTEM_1A_TO_1C
        + "1d. BACA FRASA DENGAN BENAR: 'monitoring tools' adalah alat pemantauan (kata benda), "
        "bukan 'memantau alat'" + monitored + "; 'test plans' adalah rencana pengujian yang "
        "disusun; 'deliver solutions' adalah menerapkan solusi (C3) atau menghasilkan solusi (C6), "
        "setingkat kompetensinya, bukan 'penyampaian'.\n"
        + _SYSTEM_1E_TO_1F + rule_1g + rule_1h + _SYSTEM_2_TO_4
        + "5. Jika 'sama': pernyataan_skkni = judul unit SKKNI itu PERSIS seperti tertulis; "
        + rule_5 + " yang tersambung wajar ('Melakukan code review sesuai best practices', "
        "'Melaksanakan pengujian unit program dalam alur CI/CD'). JANGAN menambahkan mutu "
        "('yang ...') pada judul SKKNI. pernyataan_skkni_en = terjemahan Inggrisnya.\n"
        "Jawab HANYA dengan JSON: {\"pernyataan\":\"\",\"statement_en\":\"\","
        "\"kualifikasi_dipakai\":[],\"alasan_tanpa_kualifikasi\":\"\","
        "\"skkni\":{\"kode\":null,\"hubungan\":\"tidak\",\"alasan\":\"\"},"
        "\"pernyataan_skkni\":null,\"pernyataan_skkni_en\":null}")


_SYSTEM_1A_TO_1C = (
    "1a. KATA KERJA: pakai kata kerja yang DIPAKAI LOWONGAN ('kata_kerja_utama', yang paling "
    "sering), dalam bentuk Indonesianya, atau 'Melakukan'/'Melaksanakan' + kata benda kegiatannya "
    "('Melakukan debugging', 'Melaksanakan pengujian unit'). JANGAN menggantinya dengan kata kerja "
    "lain yang kebetulan setingkat (debug tidak boleh menjadi 'menganalisis'; monitor tidak boleh "
    "menjadi 'mengevaluasi'). Jika lowongan menyebut kegiatan itu sebagai kata benda "
    "('programming', 'pemrograman', 'testing'), tulis 'Melakukan pemrograman' / 'Perform "
    "programming'. Dokumen dibuat atau disusun, bukan 'dilakukan'.\n"
    "1b. BAHASA: kata umum dalam bahasa Indonesia baku (lihat 'glosarium'); hanya istilah teknis "
    "yang lazim dalam SKKNI boleh tetap Inggris: API, user interface, code review, debugging, unit "
    "test, library, framework, source code, best practices, guidelines, REST, CI/CD, DevOps, "
    "deployment.\n"
    "1c. MUTU menerangkan ARTEFAK (aplikasi, sistem, kode, API, pipeline, basis data), bukan "
    "kebutuhan, kinerja, masalah, atau standar: 'Mengembangkan aplikasi web yang aman', bukan "
    "'kebutuhan bisnis yang skalabel'. Jika mutu tidak dapat diletakkan pada artefak pernyataan "
    "itu, jangan dipakai. Standar ditulis 'sesuai prinsip REST', 'sesuai best practices'; hasil "
    "ditulis 'untuk meningkatkan kinerja'.\n")
_SYSTEM_1E_TO_1F = (
    "1e. TANPA TINGKAT ('tidak dinyatakan'): 'Melakukan'/'Melaksanakan' + kata benda KEGIATAN "
    "(penyusunan, pembuatan, pengujian, pemantauan, pendokumentasian): 'Melakukan penyusunan "
    "rencana pengujian', bukan 'Melakukan test plans' atau 'Melakukan dokumen desain'.\n"
    "1f. JANGAN menambah objek atau konteks yang tidak ada di bukti ('aplikasi', 'perangkat "
    "lunak', 'pada pemrograman', 'masalah', 'teknis'); jika objek di bukti umum, biarkan umum.\n")
_SYSTEM_2_TO_4 = (
    "2. JANGAN menyebut nama alat, produk, bahasa pemrograman, atau framework (Python, React, AWS, "
    "Laravel, dll.); alat dicatat terpisah.\n"
    "3. statement_en: terjemahan Inggris yang setia dari 'pernyataan', dalam bentuk perintah "
    "('Develop ...', 'Perform ...'). kualifikasi_dipakai: id "
    "kualifikasi yang benar-benar tertulis dalam pernyataan; kosong jika tidak ada.\n"
    "4. skkni: bandingkan dengan 'kandidat_skkni'. " + SAME_RULE + "\n")
SYSTEM = writer_system()            # the default prompt (every rule of version 6 on)


def main_verbs(prof: dict, n: int = 3) -> list[str]:
    """The verbs the competency's postings use most, on its level."""
    level = prof.get("level")
    return [v["text"] for v in prof["verbs"] if VERBS.get(v["text"]) == level][:n]


def keeps_the_rule_s_work(prof: dict, cfg: "FormulateConfig | None" = None) -> bool:
    """Does the written statement have to keep the work its rule statement names
    (`FormulateConfig.writer_keeps_the_rule_s_work`)? Yes when the switch is on and the
    rule statement is one whose participation verb gave way to the work its postings name
    (`statement.Statement.gave_way_from`, deterministic-v2.3): only there does the rule
    statement carry the participation rule's evidence (a verb that names specific work in at
    least half of the postings, or a named activity on the part's level). Elsewhere the
    writer may still use "support", and the too-general reading lists the item with the
    general duties (the adversarial check of 2026-12-02: "Maintain compliance", 3 of 11
    postings "maintain", must not be lifted out of the general duties by a minority verb)."""
    cfg = cfg or FormulateConfig()
    return bool(cfg.writer_keeps_the_rule_s_work and prof.get("gave_way_from")
                and _first_word(prof.get("statement") or "") not in PARTICIPATION_VERBS)


def rule_verbs(prof: dict) -> list[str]:
    """The verbs the checker reads in the rule statement itself ("manage" in "Perform incident
    management", "integrate" in "Integrate systems"). Its light verb is NOT one of them: with
    "perform" in the list the checker's light-verb exemption would accept any activity noun
    behind "Melakukan" ("Melakukan koordinasi migrasi data"; the second adversarial check of
    2026-12-03). "Melakukan pengelolaan insiden" is read as 'manage' through its noun."""
    out: list[str] = []
    for v in statement_verbs(prof.get("statement") or "", True):
        if v not in out and v not in LIGHT_VERBS:
            out.append(v)
    return out


def writer_verbs(prof: dict, cfg: "FormulateConfig | None" = None, n: int = 3) -> list[str]:
    """The verbs the writer is given as the postings' main verbs and held to by the checker.
    Where the rule statement's participation verb gave way (`keeps_the_rule_s_work`): the
    rule statement's own verbs first (`rule_verbs`), then `main_verbs` without the verbs that
    only say one takes part. Nothing is refilled from beyond `main_verbs`, and the list is
    a function of what the input fingerprint already holds (the rule statement and the main
    verbs), so the fingerprint is unchanged: a stored statement that passes today's checker
    is carried, one that fails it ("Mendukung ...") is written again (`recheck_carried`).
    Elsewhere: `main_verbs`, unchanged."""
    main = main_verbs(prof, n)
    if not keeps_the_rule_s_work(prof, cfg):
        return main
    out = rule_verbs(prof)
    for v in main:
        if v not in PARTICIPATION_VERBS and v not in out:
            out.append(v)
    return out


def build_messages(prof: dict, chosen: Sequence[dict], cands: Sequence[tuple[dict, float]],
                   problems: Sequence[str] = (), taken: Sequence[dict] = (),
                   cfg: "FormulateConfig | None" = None) -> list[dict]:
    """The writer's prompt (`writer_system(cfg)`). `taken` (EXP-038, h): statements already
    written for other competencies on the same level with the same rule statement or
    object; the writer must name what tells this one apart, and is shown its tools only
    to name their area."""
    idn, en = allowed_verbs(prof.get("level"))
    level = (f"{prof['code']} {prof['level']}" if prof.get("level")
             else "tidak dinyatakan (lowongan tidak memakai kata kerja)")
    payload = {
        "contoh_gaya_skkni": list(STYLE_EXAMPLES),
        "tingkat_kognitif": level,
        # a verb of the rule statement itself need not be among the postings' verbs; its
        # light verb ("perform") is shown to the writer, though the checker is not held to it
        "kata_kerja_utama": [{"verb": v, "n": next((x["n_postings"] for x in prof["verbs"]
                                                      if x["text"] == v), None)}
                             for v in (([_first_word(prof["statement"])]
                                        if keeps_the_rule_s_work(prof, cfg)
                                        and _first_word(prof["statement"]) in LIGHT_VERBS else [])
                                       + writer_verbs(prof, cfg))],
        "kata_kerja_id": idn, "kata_kerja_en": en,
        "kompetensi": {
            "pernyataan_aturan_en": prof["statement"], "n_lowongan": prof["n_postings"],
            "kata_kerja_lowongan": [{"verb": v["text"], "n": v["n_postings"]} for v in prof["verbs"][:6]],
            "objek_kerja": [{"teks": o["text"], "n": o["n_postings"]} for o in prof["objects"][:4]],
            "contoh_frasa": prof["example_phrases"][:8]},
        "kualifikasi": [{"id": q["id"], "jenis": q["kind"], "teks": q["text"],
                         "n_lowongan": q["n_postings"]} for q in chosen],
        "kandidat_skkni": candidate_rows(cands),
        "glosarium": GLOSSARY,
    }
    if taken:
        payload["pernyataan_terpakai"] = [
            {"pernyataan": t["pernyataan"], "pernyataan_aturan": t.get("pernyataan_aturan", ""),
             "objek_kerja": list(t.get("objek_kerja", []))[:3]} for t in taken]
        payload["alat_kompetensi"] = [t["text"] for t in prof.get("tools", [])[:6]]
    user = json.dumps(payload, ensure_ascii=False)
    if problems:
        user += ("\n\nJAWABAN SEBELUMNYA DITOLAK karena:\n- " + "\n- ".join(problems)
                 + "\nPerbaiki dan jawab ulang dengan JSON lengkap.")
    return [{"role": "system", "content": SYSTEM if cfg is None else writer_system(cfg)},
            {"role": "user", "content": user}]


# ------------------------------------------------------------------- checking
# A statement's qualifier clause ("sesuai prinsip REST", "according to REST principles",
# "yang aman") is not part of its work: the verb and its level are read from what comes
# before it. Without the cut, "Perform API testing according to REST principles" read as
# 'perform' (C3) instead of testing (C5) (EXP-032).
_QUALIFIER_START = re.compile(
    r"\s+(?:sesuai|dalam|untuk|dengan|yang|berdasarkan|menggunakan|secara|according\s+to|"
    r"following|in\s+line\s+with|in\s+accordance\s+with|with|to|that|for|using)\s+", re.I)


# a clause that states what the work conforms to
_STANDARD_CLAUSE = re.compile(
    r"\b(?:sesuai(?:\s+dengan)?|berdasarkan|mengikuti|according\s+to|following|"
    r"in\s+line\s+with|in\s+accordance\s+with|based\s+on)\s+\S+(?:\s+\S+){0,3}", re.I)


def work_part(text: str) -> str:
    m = _QUALIFIER_START.search(text)
    return text[:m.start()] if m else text


def statement_verbs(text: str, light: bool = True) -> tuple[str, ...]:
    """The verbs a written statement names its work with. A verb that only says "do it"
    (melakukan, melaksanakan, perform) never stands for the work when one follows it:
    "Melakukan debugging masalah" is debug, "Perform test cases" is test (the writer's
    prescribed form, rule 1a), whichever way the phrase reader takes the light verb
    (the reading rules of `competency.statement` v2 read it as a verb with an object).
    `light=False` (`FormulateConfig.light_verb_reading` off): version 5's reading, the
    verbs the phrase reader gives."""
    wp = work_part(text)
    r = read_phrase(wp)
    verbs = tuple(r.verbs) if r.how != "none" else ()
    if light and verbs and all(v in LIGHT_VERBS for v in verbs):
        words = wp.split()
        if len(words) > 1:
            r2 = read_phrase(" ".join(words[1:]))
            inner = tuple(v for v in r2.verbs if v not in LIGHT_VERBS) if r2.how != "none" else ()
            if inner:
                return inner
    return verbs


def levels_of(text: str, light: bool = True) -> list[str]:
    return [VERBS[v] for v in statement_verbs(text, light) if v in VERBS]


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w/+#.\- ]", " ", text.lower()).split())


def same_key(text: str) -> str:
    """Two statements are the same when this is (case and punctuation at the end aside)."""
    return _norm(text).rstrip(" .")


def sentence_case(text: str) -> str:
    """One casing for every statement, as in the promotors' examples ("Menggunakan
    struktur data"): first letter capital, other words lower case, except
    acronyms and mixed-case terms (API, SQL, CI/CD, IoT, DevOps)."""
    words = text.split()
    out = []
    for i, w in enumerate(words):
        core = w.strip("()[],.;:")
        keep = (any(ch.isdigit() for ch in core) or "/" in core
                or (len(core) >= 2 and core.isupper())
                or any(ch.isupper() for ch in core[1:]))
        out.append(w if keep else w.lower())
    return _capital(" ".join(out))


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _first_word(text: str) -> str:
    w = text.strip().split()
    return w[0].lower().strip(",.") if w else ""


def check(raw: str | None, prof: dict, chosen: Sequence[dict],
          cands: Sequence[tuple[dict, float]],
          cfg: "FormulateConfig | None" = None) -> tuple[dict | None, list[str]]:
    """(answer, problems). An answer with any problem is not accepted. A slip in the
    SKKNI fields is not a problem: it is asked about once (`_skkni_slips`)."""
    cfg = cfg or FormulateConfig()
    try:
        a = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip()))
    except (TypeError, ValueError):
        return None, ["the answer is not JSON"]
    if not isinstance(a, dict):
        return None, ["the answer is not a JSON object"]
    problems: list[str] = []
    level = prof.get("level")
    pid, pen = str(a.get("pernyataan") or "").strip(), str(a.get("statement_en") or "").strip()
    if not pid or not pen:
        problems.append("pernyataan and statement_en are both required")
    a["pernyataan"], a["statement_en"] = _capital(pid), _capital(pen)
    if a.get("pernyataan_skkni"):
        a["pernyataan_skkni"] = _capital(str(a["pernyataan_skkni"]).strip())
    low = " " + pid.lower() + " "
    for kept in _ENGLISH_ALLOWED_AFTER:
        low = low.replace(" " + kept + " ", " ")
    low = _ENGLISH_KEPT_RX.sub(" ", low)
    mixed = sorted(w for w in _MUST_TRANSLATE if re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", low))
    if mixed:
        problems.append(f"pernyataan mixes English words that have an Indonesian form: {mixed} "
                        f"(see the glossary)")
    light = cfg.light_verb_reading
    if level:
        if pid and level not in levels_of(pid, light):
            problems.append(f"pernyataan '{pid}' does not open with a verb on the level '{level}' "
                            f"(read: {levels_of(pid, light) or 'no verb'})")
        if pen and level not in levels_of(pen, light):
            problems.append(f"statement_en '{pen}' does not open with a verb on the level '{level}'")
    else:
        if pid and _first_word(pid) not in NO_LEVEL_VERBS_ID:
            problems.append(f"the postings state no level: pernyataan must open with "
                            f"{' or '.join(NO_LEVEL_VERBS_ID)}")
        if pen and _first_word(pen) not in NO_LEVEL_VERBS_EN:
            problems.append("the postings state no level: statement_en must open with 'Perform'")
    used = [str(x) for x in a.get("kualifikasi_dipakai") or []]
    chosen_ids = {q["id"] for q in chosen}
    if set(used) - chosen_ids:
        problems.append(f"kualifikasi_dipakai names ids that were not given: {sorted(set(used) - chosen_ids)}")
    # how well / which standard: a fitting qualifier is written, or the writer says why
    # none fits (the writer left one out in 8 of 19 held-out cases, EXP-032; the
    # researcher's decision of 2026-11-21)
    reason = str(a.get("alasan_tanpa_kualifikasi") or "").strip()
    if chosen and not used and not reason:
        problems.append("'kualifikasi' offers a standard, quality or outcome but none is used: "
                        "write the most frequent one that fits the object, or give "
                        "'alasan_tanpa_kualifikasi'")
    elif cfg.top_quality_written and used and not reason:
        # (e) EXP-038 case 42: offered 'best practices' (182 postings) and 'clean' (556), the
        # writer wrote only the rarer standard. The quality most postings ask for is
        # written, or the writer says why it does not fit the object.
        quals = [q for q in chosen if q["kind"] == "quality"]
        if quals:
            top = max(quals, key=lambda q: q["n_postings"])
            if top["id"] not in set(used):
                problems.append(
                    f"'kualifikasi' offers the quality {top['id']} ('{top['text']}', "
                    f"{top['n_postings']} lowongan), the one most postings ask for, but it is not "
                    f"written: put it on the artefact ('... yang <mutu>'), or say in "
                    f"'alasan_tanpa_kualifikasi' why it does not fit")
    # a quality is not a standard: "sesuai prinsip efisien" is refused, "kueri yang efisien"
    # is meant (a v5 dry run)
    qual_words = sorted(set(_QUALITY_ID) | {w for w, c in QUALITY_TERMS.items() if c != "general"},
                        key=len, reverse=True)
    as_standard = re.compile(r"\b(?:sesuai|according\s+to|following)\s+(?:(?:prinsip|principles?\s+of"
                             r"|the)\s+)?(?:" + "|".join(map(re.escape, qual_words)) + r")\b", re.I)
    # (the Indonesian line only: "following secure coding practices" is a fair English gloss)
    if as_standard.search(pid):
        problems.append("pernyataan writes a quality as if it were a standard ('sesuai ... "
                        "<quality>'): put the quality on the artefact ('... yang <mutu>')")
    # a qualifier listed as used must be written: the line, or the SKKNI wording, says it
    # (a dry run of v5 listed 'efficient' for "Memelihara query basis data")
    said = pid + " " + str(a.get("pernyataan_skkni") or "")
    for q in chosen:
        if q["id"] in set(used) and not _says(q, said):
            problems.append(f"kualifikasi_dipakai lists {q['id']} ('{q['text']}') but the "
                            f"pernyataan does not say it")
    # Slips in the SKKNI fields do not cost the statement: the link is set to the
    # cautious reading and a note is kept. The writer named the nearest unit
    # beside 'tidak', or claimed an overlap without a unit, in 8 of 53 answers (EXP-032).
    sk = dict(a.get("skkni") or {}) if isinstance(a.get("skkni"), dict) else {}
    code, rel = sk.get("kode"), sk.get("hubungan")
    by_code = {u["code"]: u for u, _ in cands}
    notes, slips = [], []
    if rel not in RELATIONS:
        notes.append(f"hubungan {rel!r} tidak dikenal: dibaca 'tidak'")
        slips.append(f"skkni.hubungan must be one of {RELATIONS}")
        rel, code = "tidak", None
    elif rel == "tidak" and code:
        notes.append(f"kode {code} dibuang: hubungan 'tidak'")
        slips.append("skkni.kode must be null when hubungan is 'tidak'")
        code = None
    elif rel in ("sama", "sebagian") and code not in by_code:
        notes.append(f"hubungan '{rel}' tanpa kode kandidat ({code!r}): dibaca 'tidak'")
        slips.append(f"skkni.kode {code!r} is not one of the candidates: give the code of the "
                     f"candidate meant, or hubungan 'tidak'")
        rel, code = "tidak", None
    sk.update(kode=code, hubungan=rel)
    if notes:
        sk["catatan"] = notes
    a["skkni"] = sk
    sk_text = str(a.get("pernyataan_skkni") or "").strip()
    title = by_code[code]["title"] if code in by_code else ""
    if rel == "sama" and code in by_code:
        if not sk_text:
            problems.append("hubungan 'sama' needs pernyataan_skkni (the SKKNI title as written)")
        elif not _norm(sk_text).startswith(_norm(title)):
            problems.append(f"pernyataan_skkni must begin with the SKKNI title as written: '{title}'")
        else:
            tail = _norm(sk_text)[len(_norm(title)):].strip()
            if tail and not re.match(r"^(sesuai|dalam|dengan|untuk)\b", tail):
                problems.append("after the SKKNI title only a standard or outcome may follow "
                                "('sesuai ...', 'dalam ...', 'dengan ...', 'untuk ...')")
            if tail and (any(re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", tail)
                             for w in list(_QUALITY_ID) + [w for w, c in QUALITY_TERMS.items()
                                                           if c != "general"])
                         or re.search(r"\byang\b", tail)):
                problems.append("no quality may be appended to an SKKNI title ('yang ...')")
            used_q = [q for q in chosen if q["id"] in set(used)]
            std_used = [q for q in used_q if q["kind"] in ("standard", "outcome")]
            # a retry can mend the SKKNI line only when it could say all the market line uses:
            # one standard or outcome at most and no quality (rule 5). Otherwise the market
            # line is kept (`decide_wording`) and a second paid call would change nothing (the
            # review of EXP-038)
            mendable = len(std_used) <= 1 and not any(q["kind"] == "quality" for q in used_q)
            if cfg.skkni_keeps_qualifiers and mendable:
                # (c) EXP-038 cases 41 and 44: the SKKNI line dropped 'sesuai best practices'
                # (342 postings) that the market line wrote; another carried two after the title
                if std_used and not _says(std_used[0], tail):
                    slips.append(f"pernyataan_skkni drops {std_used[0]['id']} "
                                 f"('{std_used[0]['text']}'), which the pernyataan uses: write it "
                                 f"after the SKKNI title (rule 5)")
                if sum(1 for q in chosen if q["kind"] in ("standard", "outcome")
                       and _says(q, tail)) > 1:
                    slips.append("after the SKKNI title only ONE standard or outcome may follow "
                                 "(rule 5)")
        if not str(a.get("pernyataan_skkni_en") or "").strip():
            problems.append("hubungan 'sama' needs pernyataan_skkni_en (the SKKNI title in English)")
    if slips:
        a["_skkni_slips"] = slips          # formulate_one asks once more before it settles
    main = writer_verbs(prof, cfg)
    if keeps_the_rule_s_work(prof, cfg) and pid and pen:
        # the opening word and the verbs the checker reads in the line ("Melakukan dukungan
        # ..." is 'mendukung' through its noun)
        read = [_first_word(pid), _first_word(pen)] + list(statement_verbs(pid, light)) + \
            list(statement_verbs(pen, light))
        took_part = [w for w in read if w in PARTICIPATION_VERBS]
        if took_part:
            problems.append(f"the rule statement names the work ('{prof['statement']}'): do not "
                            f"open with a verb that only says one takes part ('{took_part[0]}'); "
                            f"name the work itself")
    if level and main and pid and pen:
        verbs_written = set(statement_verbs(pid, light)) | set(statement_verbs(pen, light))
        verbs_written |= {en for v in list(verbs_written) for en in _RENDERS.get(v, ())}
        if light and LIGHT_VERBS & set(main) and (_first_word(pid) in LIGHT_VERBS
                                                  or _first_word(pen) in LIGHT_VERBS):
            # the postings themselves use the light verb on this level: a line that opens with
            # it uses their verb, whatever the reader takes from the words after it
            # ("Perform operating system administration tasks" is not 'operate'; the review
            # of EXP-038)
            verbs_written |= LIGHT_VERBS & set(main)
        if not verbs_written & set(main):
            problems.append(f"the statement does not use a verb the postings use for this work "
                            f"on its level (most used: {main}); do not swap in another verb")
    texts = {"pernyataan": pid, "statement_en": pen, "pernyataan_skkni": sk_text}
    # numbers allowed are those written in the evidence TEXT (a version, "24/7"),
    # never a count of postings
    evidence = " ".join(
        [prof["statement"]] + list(prof["example_phrases"]) + list(prof["example_sentences"])
        + [x["text"] for key in ("verbs", "objects", "qualities", "standards", "outcomes", "tools")
           for x in prof.get(key, [])] + [u["title"] for u, _ in cands])
    numbers_ok = set(re.findall(r"\d+(?:[.,]\d+)?", evidence))
    chosen_chars = {q.get("iso25010") for q in chosen if q["kind"] == "quality"}
    chosen_std = {q["text"] for q in chosen if q["kind"] == "standard"}
    for name, text in texts.items():
        if not text:
            continue
        allowed_tool_text = _norm(title) if name == "pernyataan_skkni" else ""
        for t in prof["tools"]:
            tt = t["text"]
            if len(tt) < 2 or (allowed_tool_text and _norm(tt) in allowed_tool_text):
                continue
            flags = re.I if len(tt) >= 4 else 0
            if re.search(rf"(?<![\w.]){re.escape(tt)}(?![\w])", text, flags):
                problems.append(f"{name} names the tool '{tt}'")
        for num in re.findall(r"\d+(?:[.,]\d+)?", text):
            if num not in numbers_ok:
                problems.append(f"{name} states the number {num}, which the evidence does not hold")
        body = text[len(title):] if name == "pernyataan_skkni" and title else text
        for word, char in QUALITY_TERMS.items():
            if char != "general" and char not in chosen_chars and re.search(
                    rf"(?<![\w-]){re.escape(word)}(?![\w-])", body, re.I):
                problems.append(f"{name} adds the quality '{word}', which the slots did not give")
        for word, char in _QUALITY_ID.items():
            if char not in chosen_chars and re.search(rf"(?<![\w-]){re.escape(word)}(?![\w-])",
                                                      body, re.I):
                problems.append(f"{name} adds the quality '{word}', which the slots did not give")
        for sname, rx in _STANDARD_RX:
            # naming the work itself ("code review" for "Review code") adds no standard;
            # "kode yang bersih" is the quality 'clean' when that quality was offered
            # (EXP-038 case 36), not the standard 'clean code'
            as_quality = (QUALITY_TERMS.get(_STANDARD_AS_QUALITY.get(sname, ""))
                          if cfg.quality_word_not_a_standard else None)
            if sname not in chosen_std and _names_standard(sname, body) \
                    and not rx.search(prof["statement"]) and not restates(sname, prof["statement"]) \
                    and not (as_quality and as_quality in chosen_chars):
                problems.append(f"{name} adds the standard '{sname}', which the slots did not give")
    if cfg.standard_clause_needs_a_standard and not _STANDARD_CLAUSE.search(prof["statement"]) \
            and not any(q["kind"] == "standard" and q["id"] in set(used) for q in chosen):
        for name, text in (("pernyataan", pid), ("statement_en", pen)):
            m = _STANDARD_CLAUSE.search(text or "")
            if m:
                problems.append(f"{name} adds the standard clause '{m.group(0)}', although it "
                                f"uses no standard of the slots")
    if cfg.check_object and pid and pen:
        p = object_problem(pid, pen, prof, cfg.frequent_object_share,
                           head_rule=cfg.object_head_rule, light=light)
        if p:
            problems.append(p)
    if problems:
        problems += slips                  # a retry should mend the SKKNI fields too
    return (a if not problems else None), sorted(set(problems), key=problems.index)


# --------------------------------------------------------------------- wording
def skkni_drops(w: dict, used: Sequence[dict]) -> list[dict]:
    """The qualifiers the market line uses that an SKKNI wording does not say (EXP-038 (c):
    "Melakukan code review" dropped 'sesuai best practices', 342 postings; "Merancang
    basis data" dropped 'yang efisien', and a quality may not follow an SKKNI title)."""
    if not str(w.get("sumber_rumusan") or "").startswith("SKKNI"):
        return []
    return [q for q in used if not _says(q, w["pernyataan"])]


def skkni_extra(w: dict, used: Sequence[dict]) -> list[dict]:
    """The standards and outcomes an SKKNI wording says after its title beyond the ONE rule 5
    allows (the review of EXP-038, finding 6: a market line that uses two of them cannot be
    said by an SKKNI wording, so the market line is kept, with no second call)."""
    if not str(w.get("sumber_rumusan") or "").startswith("SKKNI"):
        return []
    title = ((w.get("skkni") or {}).get("judul") or "").strip()
    text = w["pernyataan"]
    tail = text[len(title):] if title and _norm(text).startswith(_norm(title)) else text
    return [q for q in used if q["kind"] in ("standard", "outcome") and _says(q, tail)][1:]


def keep_market_line(w: dict, dropped: Sequence[dict], extra: Sequence[dict] = ()) -> dict:
    """The market's statement instead of an SKKNI wording that drops what it says (or says
    more after its title than rule 5 allows); the SKKNI unit stays beside it as a link,
    with a note."""
    w = dict(w)
    code = (w.get("skkni") or {}).get("kode")
    w["pernyataan"] = w["pernyataan_pasar"]
    w["statement_en"] = w.pop("statement_en_pasar", w["statement_en"])
    w["sumber_rumusan"] = "pasar"
    why = ([("tidak menyebut " + ", ".join(f"'{q['text']}'" for q in dropped)
             + " yang ditulis pernyataan pasar")] if dropped else []) + \
          ([("lebih dari satu standar atau hasil setelah judul (aturan 5): "
             + ", ".join(f"'{q['text']}'" for q in extra))] if extra else [])
    w["catatan_skkni"] = list(w.get("catatan_skkni", [])) + [
        f"rumusan SKKNI {code} tidak dipakai: " + "; ".join(why)]
    return w


def decide_wording(a: dict, prof: dict, cands: Sequence[tuple[dict, float]],
                   used: Sequence[dict] | None = None, light: bool = True) -> dict:
    """The wording of an accepted answer: the SKKNI title for the same competency on the
    same level, else the market's statement. With `used` (the qualifiers the market line
    writes; EXP-038 (c)), SKKNI wording is used only when it says all of them. `light`:
    the title's level is read through a light verb ("Melakukan Code Review" is review),
    as for a written statement (`statement_verbs`)."""
    by_code = {u["code"]: (u, s) for u, s in cands}
    sk = a.get("skkni") or {}
    code, rel = sk.get("kode"), sk.get("hubungan")
    level = prof.get("level")
    market = sentence_case(a["pernyataan"])
    out = {"pernyataan_pasar": market, "statement_en": a["statement_en"],
           "skkni": None, "pernyataan": market, "sumber_rumusan": "pasar"}
    if code in by_code and rel in ("sama", "sebagian"):
        u, sim = by_code[code]
        title_levels = levels_of(u["title"], light)
        # the HEAD verb of the title carries its level ("Mengidentifikasi dan Menyelesaikan
        # ..." is on C1, whatever the second verb): EXP-032 found coordinated titles let through
        title_level = title_levels[0] if title_levels else None
        agrees = (level is None and title_level is None) or (level is not None and title_level == level)
        out["skkni"] = {"kode": code, "judul": u["title"], "judul_en": u.get("title_en", ""),
                        "tahun": u.get("decree_year", ""), "dokumen": u.get("source", ""),
                        "hubungan": rel, "alasan": sk.get("alasan", ""), "kemiripan": sim,
                        "tingkat_judul": title_level,
                        "kode_tingkat_judul": BLOOM_CODE.get(title_level) if title_level else None,
                        "tingkat_sama": bool(agrees)}
        if rel == "sama" and agrees:
            # the SKKNI wording as written; the market's qualifiers are shown beside it
            sk_text = str(a.get("pernyataan_skkni") or "").strip()
            tail = sk_text[len(u["title"].strip()):].strip() if _norm(sk_text).startswith(
                _norm(u["title"])) else ""
            out["pernyataan"] = sentence_case(u["title"].strip() + (" " + tail if tail else ""))
            out["statement_en"] = sentence_case(str(a.get("pernyataan_skkni_en") or "").strip()
                                                or u.get("title_en") or a["statement_en"])
            out["statement_en_pasar"] = a["statement_en"]
            out["sumber_rumusan"] = f"SKKNI {code}" + (" + pasar" if tail else "")
            dropped = skkni_drops(out, used) if used is not None else []
            extra = skkni_extra(out, used) if used is not None else []
            if dropped or extra:
                out = keep_market_line(out, dropped, extra)
    return out


# ---------------------------------------------------------------- confirmation
CONFIRM_SYSTEM = (
    "Anda menilai apakah sebuah kompetensi yang dibaca dari lowongan kerja SAMA dengan SATU unit "
    "SKKNI. " + SAME_RULE + " Nilai cakupan unit dari deskripsi dan elemennya, bukan dari "
    "kemiripan kata judulnya saja.\n"
    "Jawab HANYA dengan JSON: {\"hubungan\":\"sama|sebagian|tidak\",\"alasan\":\"satu kalimat\"}")


def confirm_messages(prof: dict, unit: dict) -> list[dict]:
    """The competency's evidence and ONE unit; nothing of what the writer decided or wrote."""
    payload = {
        "kompetensi": {
            "tingkat_kognitif": (f"{prof['code']} {prof['level']}" if prof.get("level")
                                 else "tidak dinyatakan"),
            "pernyataan_aturan_en": prof["statement"], "n_lowongan": prof["n_postings"],
            "kata_kerja_lowongan": [{"verb": v["text"], "n": v["n_postings"]} for v in prof["verbs"][:6]],
            "objek_kerja": [{"teks": o["text"], "n": o["n_postings"]} for o in prof["objects"][:4]],
            "contoh_frasa": prof["example_phrases"][:8]},
        "unit_skkni": {k: v for k, v in candidate_rows([(unit, 0.0)])[0].items() if k != "kemiripan"},
    }
    return [{"role": "system", "content": CONFIRM_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def confirm_same(prof: dict, unit: dict, confirm: Callable[[list[dict]], str | None],
                 attempts: int = 2) -> dict:
    """The second decision on a 'sama'; asked again once when the answer cannot be
    read (cut off by the token allowance, say). An unreadable answer is not a
    confirmation."""
    problem = ""
    for n in range(1, attempts + 1):
        raw = confirm(confirm_messages(prof, unit))
        try:
            a = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip()))
        except (TypeError, ValueError):
            problem = "the answer is not JSON"
            continue
        rel = a.get("hubungan") if isinstance(a, dict) else None
        if rel not in RELATIONS:
            problem = f"hubungan {rel!r} is not one of {RELATIONS}"
            continue
        return {"hubungan": rel, "alasan": str(a.get("alasan") or "")[:400], "percobaan": n}
    return {"hubungan": None, "alasan": "", "masalah": problem, "percobaan": attempts}


def apply_confirmation(w: dict, conf: dict | None) -> dict:
    """SKKNI wording only when two independent decisions say 'sama'.

    The writer alone was wrong in 4 of its 10 'sama' calls on the development
    sample (EXP-032), and a wrong 'sama' replaces the market's own wording with
    a standard's title. A missed 'sama' costs nothing: the market's wording
    stays. So a 'sama' that is not confirmed (the second decision differs, is
    unreadable, or was not asked) becomes 'sebagian' and keeps the market's
    statement; both decisions are kept for audit."""
    sk = w.get("skkni")
    if not sk or sk.get("hubungan") != "sama":
        return w
    w = dict(w)
    sk = {**sk, "konfirmasi": conf, "dikonfirmasi": bool(conf and conf.get("hubungan") == "sama")}
    w["skkni"] = sk
    if sk["dikonfirmasi"]:
        return w
    sk["hubungan_penulis"] = "sama"
    sk["hubungan"] = "sebagian"
    if w["sumber_rumusan"].startswith("SKKNI"):
        w["pernyataan"] = w["pernyataan_pasar"]
        w["statement_en"] = w.pop("statement_en_pasar", w["statement_en"])
        w["sumber_rumusan"] = "pasar"
    return w


# ----------------------------------------------------------------------- marks
# The researcher's decision of 2026-11-21: competencies that are not work, or that
# mix different works, are MARKED, not left out. A focused call of its own (in a
# v5 dry run the writer, asked to mark as a sixth task, missed "support
# decision-making" although its prompt named that very example).
MARK_MODEL = "qwen/qwen3.8-flash"
MARK_SYSTEM = (
    "Anda memeriksa satu kelompok frasa yang dibaca dari lowongan kerja bidang perangkat lunak, "
    "sebelum kelompok itu dijadikan kompetensi kurikulum SMK Rekayasa Perangkat Lunak. Nilai dari "
    "bukti saja, menurut sebagian besar frasa dan lowongannya.\n"
    "bukan_pekerjaan = true jika bukti TIDAK menyebut pekerjaan perangkat lunak yang dapat "
    "diajarkan dan diamati, yaitu jika frasanya terutama: perilaku atau sikap kerja (bekerja "
    "mandiri, cepat belajar, proaktif); tujuan atau manfaat dari pekerjaan lain tanpa menyebut "
    "pekerjaannya (mendukung pengambilan keputusan, meningkatkan kepuasan pelanggan); uraian, "
    "slogan, atau budaya perusahaan (membangun produk kelas dunia, menciptakan ruang yang "
    "inklusif); tunjangan atau ajakan melamar; pengembangan diri atau karier; tugas di luar "
    "perangkat lunak (rekrutmen, penjualan, administrasi kantor); atau frasa terpotong yang "
    "kehilangan objeknya (menulis unit, mendukung bagian).\n"
    "keluarga_campuran = true jika frasanya menyebut pekerjaan yang BERBEDA-BEDA, bukan satu "
    "pekerjaan dengan variasi kata, sehingga objek kerja yang paling sering hanya mencakup "
    "sebagian kecil lowongan (lihat 'porsi_objek_utama' dan 'n' pada 'objek_kerja').\n"
    "Jawab HANYA dengan JSON: {\"bukan_pekerjaan\":false,\"keluarga_campuran\":false,"
    "\"alasan\":\"satu kalimat\"}")
# (EXP-038 (f) and its review) added to MARK_SYSTEM, before its last line, only when the marker
# is told the statement's own object beside the most shared verb-led object
MARK_SYSTEM_STATEMENT_OBJECT = (
    "'objek_pernyataan' adalah objek yang menjadi dasar pernyataan, termasuk kegiatan yang "
    "disebut sebagai kata benda seperti 'pemrograman', dengan porsi lowongannya "
    "('porsi_objek_pernyataan'); 'porsi_frasa_kata_benda' (jika ada) adalah porsi frasa yang "
    "menyebut pekerjaan dengan kata benda kegiatan itu, bukan dengan kata kerja dan objeknya. "
    "Porsi objek pernyataan yang besar tidak menjadikannya satu pekerjaan jika frasa lainnya "
    "menyebut pekerjaan yang berbeda-beda.\n")


def mark_system(payload: dict | None = None) -> str:
    """The marker's prompt for this payload: version 5's, with the statement's object
    explained when the payload tells it (`mark_payload`)."""
    if not payload or "objek_pernyataan" not in payload:
        return MARK_SYSTEM
    head, _, last = MARK_SYSTEM.rpartition("Jawab HANYA dengan JSON")
    return head + MARK_SYSTEM_STATEMENT_OBJECT + "Jawab HANYA dengan JSON" + last


def top_object_share(prof: dict) -> float:
    """The share of postings behind the most shared verb-led object (version 5's
    'porsi_objek_utama')."""
    return (round(prof["objects"][0]["n_postings"] / max(1, prof["n_postings"]), 2)
            if prof["objects"] else 0.0)


def main_object_share(prof: dict, cfg: "FormulateConfig | None" = None) -> float:
    """The share of postings behind the object the statement is built from (the noun
    label included; EXP-038 case 24: the marker was told 14% for 'kode' where the
    statement rests on 'pemrograman' in 82%). Version 5 (switch off, or the object not
    found): the share of the most shared verb-led object."""
    cfg = cfg or FormulateConfig()
    so = prof.get("statement_object") or {}
    if cfg.mark_statement_object_share and so.get("share") is not None:
        return round(float(so["share"]), 2)
    return top_object_share(prof)


def mark_payload(prof: dict, cfg: "FormulateConfig | None" = None) -> dict:
    """What the marker is told: the competency's evidence only, nothing the writer wrote or
    decided. With `mark_statement_object_share` (EXP-038 (f)) it is also told the object the
    statement is built from and its share, BESIDE the share of the most shared verb-led
    object (the review of EXP-038: a replacement made a family held together only by its
    verb look like one work; case 43, 0.04 -> 0.35), and, for a noun label, how many units
    name the work with the noun. When the statement's object is that most shared object
    nothing is added: the payload is version 5's."""
    cfg = cfg or FormulateConfig()
    objects = [{"teks": o["text"], "n": o["n_postings"]} for o in prof["objects"][:6]]
    payload = {
        "pernyataan_aturan_en": prof["statement"], "n_lowongan": prof["n_postings"],
        "kata_kerja_lowongan": [{"verb": v["text"], "n": v["n_postings"]} for v in prof["verbs"][:6]],
        "objek_kerja": objects,
        "porsi_objek_utama": top_object_share(prof),
    }
    so = prof.get("statement_object") or {}
    if cfg.mark_statement_object_share and so.get("share") is not None:
        top = prof["objects"][0]["text"].lower() if prof["objects"] else None
        if so.get("source") == "noun label":
            # the noun the statement is built from is an object of the evidence too
            payload["objek_kerja"] = [{"teks": so["text"], "n": so["n_postings"]}] + [
                o for o in objects if o["teks"].lower() != so["text"].lower()][:5]
        if not (so.get("source") == "knowledge object" and so["text"].lower() == top):
            payload["objek_pernyataan"] = {"teks": so["text"], "n": so["n_postings"]}
            payload["porsi_objek_pernyataan"] = round(float(so["share"]), 2)
            if so.get("share_of_units_named_by_a_noun") is not None:
                payload["porsi_frasa_kata_benda"] = round(float(so["share_of_units_named_by_a_noun"]), 2)
    payload["contoh_frasa"] = prof["example_phrases"][:10]
    payload["contoh_kalimat"] = [s[:240] for s in prof.get("example_sentences", [])[:5]]
    return payload


def mark_messages(prof: dict, cfg: "FormulateConfig | None" = None) -> list[dict]:
    """The competency's evidence only: nothing the writer wrote or decided."""
    payload = mark_payload(prof, cfg)
    return [{"role": "system", "content": mark_system(payload)},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def mark_input_fingerprint(prof: dict, cfg: "FormulateConfig | None" = None) -> str:
    """What the marker is told, without its counts (which move with every new posting) and
    without the sample sentences (drawn again by every run): its prompt, the rule
    statement, the verbs, the objects in the order shown, the statement's object, and the
    example phrases. A verdict is judged again when this changed (the review of EXP-038:
    23 verdicts of run v9 were judged on version 5's object share and kept)."""
    import hashlib
    p = mark_payload(prof, cfg)
    key = {"system": mark_system(p), "statement": p["pernyataan_aturan_en"],
           "verbs": [v["verb"] for v in p["kata_kerja_lowongan"]],
           "objects": [o["teks"] for o in p["objek_kerja"]],
           "statement_object": (p.get("objek_pernyataan") or {}).get("teks"),
           "phrases": p["contoh_frasa"]}
    return hashlib.sha1(json.dumps(key, ensure_ascii=False, sort_keys=True).encode("utf-8")
                        ).hexdigest()[:16]


def mark_family(prof: dict, mark: Callable[[list[dict]], str | None], attempts: int = 2,
                cfg: "FormulateConfig | None" = None) -> dict:
    """The marks of one competency; asked again once when the answer cannot be read.
    An unreadable answer marks nothing, and says so."""
    problem = ""
    for n in range(1, attempts + 1):
        raw = mark(mark_messages(prof, cfg))
        try:
            a = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip()))
        except (TypeError, ValueError):
            problem = "the answer is not JSON"
            continue
        if not (isinstance(a, dict) and isinstance(a.get("bukan_pekerjaan"), bool)
                and isinstance(a.get("keluarga_campuran"), bool)):
            problem = "bukan_pekerjaan and keluarga_campuran must be true or false"
            continue
        # 'masukan': what the marker was told (`mark_input_fingerprint`), so that a later run
        # knows whether a verdict was judged on what it would tell the marker today
        return {"bukan_pekerjaan": a["bukan_pekerjaan"], "keluarga_campuran": a["keluarga_campuran"],
                "alasan": str(a.get("alasan") or "").strip()[:300], "percobaan": n,
                "masukan": mark_input_fingerprint(prof, cfg)}
    return {"bukan_pekerjaan": False, "keluarga_campuran": False, "alasan": "",
            "masalah": problem, "percobaan": attempts, "masukan": mark_input_fingerprint(prof, cfg)}


def mark_flags(marks: dict | None) -> list[str]:
    if not marks:
        return []
    reason = marks.get("alasan") or "ditandai pemeriksa"
    return ([f"bukan_pekerjaan: {reason}"] if marks.get("bukan_pekerjaan") else []) + \
           ([f"keluarga_campuran: {reason}"] if marks.get("keluarga_campuran") else [])


def input_fingerprint(prof: dict, chosen: Sequence[dict], strict: bool = True) -> str:
    """What the writer and the SKKNI search read of a competency (its rule statement,
    level, qualifiers offered, top objects, main verbs, example phrases). Two
    competencies with the same fingerprint get the same prompt, so a statement written
    for one may be carried over to the other (`--carry-from`, EXP-035).
    strict=False keeps only what the statement is made of (rule statement, level,
    qualifiers offered): the supporting evidence may differ."""
    import hashlib
    key = {"statement": prof["statement"], "level": prof.get("level"),
           "qualifiers": sorted(q["text"] for q in chosen)}
    if strict:
        key.update(objects=sorted(o["text"] for o in prof["objects"][:4]),
                   verbs=sorted(main_verbs(prof)), phrases=sorted(prof["example_phrases"][:8]))
    blob = json.dumps(key, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:16]


def marks_judged_here(entry: dict) -> bool:
    """Were an entry's marker verdicts judged on the evidence of the competency it is
    stored for (whatever the marker was told)? Yes when it was written or marked again
    there, or carried there from evidence with the same strict fingerprint; no when it came
    over with changed supporting evidence (EXP-038: 162 of run v9's 393 carried entries:
    'bukti_lain')."""
    if entry.get("tanda_asal"):
        return entry["tanda_asal"] in ("bukti_ini", "masukan_lain")
    cf = entry.get("carried_from") or {}
    return not cf or bool(cf.get("exact"))


def marks_own(entry: dict) -> bool:
    """Were an entry's marker verdicts judged on the evidence of the competency it is
    stored for, and on what the marker is told today? Not when they came over with changed
    supporting evidence (`marks_judged_here`), nor when the marker would be told something
    else today ('masukan_lain', the review of EXP-038)."""
    return marks_judged_here(entry) and entry.get("tanda_asal") != "masukan_lain"


def _written_by(entry: dict) -> str | None:
    return entry.get("versi_penulisan") or entry.get("version")


def carried_entries(run_dir: Path, cfg: FormulateConfig) -> tuple[dict, dict]:
    """For every competency another run formulated with a version of CARRY_VERSIONS:
    (strict fingerprint -> entry, loose fingerprint -> [(entry, evidence words)]). The
    fingerprints of both runs are computed with today's code; each entry carries
    `_judged_here` (see `marks_judged_here`) and, when it was written before these were
    stored, the offer its writer saw (`_offer`) and what its marker was told
    (`_tanda_masukan`), both computed with version 5's reading on the evidence it was
    stored for."""
    from .qualifiers import load_run
    store = json.loads((Path(run_dir) / "formulated.json").read_text(encoding="utf-8"))
    comps, rows = load_run(Path(run_dir))
    by_id = {c["competency_id"]: c for c in comps}
    exact: dict[str, dict] = {}
    loose: dict[str, list] = {}
    for cid, entry in store["statements"].items():
        if entry.get("version") not in CARRY_VERSIONS or cid not in by_id \
                or entry.get("skipped") or is_fragment(by_id[cid]["statement"]["text"]):
            continue
        entry = {**entry, "_judged_here": marks_judged_here(entry)}
        prof = qualifier_profile(by_id[cid], rows[cid], cfg)
        if entry.get("kualifikasi_ditawarkan") is None and _written_by(entry) == "formulate-v5":
            entry["_offer"] = version5_offer(by_id[cid], rows[cid], cfg)
        if entry.get("tanda") and not entry["tanda"].get("masukan"):
            entry["_tanda_masukan"] = mark_input_fingerprint(
                prof, replace(cfg, mark_statement_object_share=False))
        chosen = choose_qualifiers(prof, cfg)
        exact[input_fingerprint(prof, chosen)] = entry
        loose.setdefault(input_fingerprint(prof, chosen, strict=False), []).append(
            (entry, _evidence_words(prof)))
    return exact, loose


def match_carried(comps: Sequence[dict], profs: dict[str, dict], exact: dict, loose: dict,
                  level: str, cfg: FormulateConfig
                  ) -> tuple[dict[str, tuple[dict, bool]], dict[str, list[str]]]:
    """Which stored entry each competency takes over: the one with the same strict
    fingerprint, else (`level` 'statement') one with the same loose fingerprint whose
    evidence is most alike (EXP-035). With `carry_once` (EXP-038 (a, h)) an old entry goes
    to ONE competency at most, the most alike (an exact match before a loose one, then
    `comps` order): run v9 had carried one v8 statement ("... masalah basis data") to four
    families that share only the rule statement "Troubleshoot issues". Returns (competency
    id -> (entry, exact), competency id -> why its match went to another competency).
    `profs`: the competencies' profiles by id."""
    exact_hits: list[tuple[str, dict]] = []
    options: list[tuple[float, int, str, dict]] = []
    for pos, c in enumerate(comps):
        cid = c["competency_id"]
        if is_fragment(c["statement"]["text"]) or cid not in profs:
            continue
        prof = profs[cid]
        qual = choose_qualifiers(prof, cfg)
        hit = exact.get(input_fingerprint(prof, qual))
        if hit is not None:
            exact_hits.append((cid, hit))
        elif level == "statement":
            words = _evidence_words(prof)
            for entry, ewords in loose.get(input_fingerprint(prof, qual, strict=False), []):
                options.append((len(ewords & words) / max(1, len(ewords | words)), pos, cid, entry))
    out: dict[str, tuple[dict, bool]] = {}
    lost: dict[str, list[str]] = defaultdict(list)
    owner: dict[str, str] = {}

    def take(cid: str, entry: dict, is_exact: bool) -> None:
        key = entry["competency_id"]
        if cfg.carry_once and key in owner:
            lost[cid].append(f"carried to {owner[key]} instead: the entry of {key} is carried "
                             f"to one competency only")
            return
        owner[key] = cid
        out[cid] = (entry, is_exact)
    for cid, entry in exact_hits:
        take(cid, entry, True)
    for _, _, cid, entry in sorted(options, key=lambda t: (-t[0], t[1])):
        if cid not in out:
            take(cid, entry, False)
    return out, {k: v for k, v in lost.items() if k not in out}


def _matched_used(entry: dict, chosen: Sequence[dict]) -> tuple[list[dict], list[dict]]:
    """The qualifiers a stored statement uses, matched to today's offer: a standard or an
    outcome by its text, a quality by its ISO characteristic. (matched, no longer offered)"""
    matched, missing = [], []
    for u in entry.get("kualifikasi") or []:
        if u.get("kind") == "quality":
            hit = next((q for q in chosen if q["kind"] == "quality"
                        and q.get("iso25010") == u.get("iso25010")), None)
        else:
            hit = next((q for q in chosen if q["kind"] == u.get("kind")
                        and q["text"] == u.get("text")), None)
        if hit is not None:
            matched.append(hit)
        else:
            missing.append(u)
    return matched, missing


def eligible_qualifiers(prof: dict, cfg: FormulateConfig) -> list[dict]:
    """Every standard, quality and outcome the postings ask for often enough: the
    thresholds of `choose_qualifiers` without its cap per kind. A stored statement is
    checked against these, so it is not written again only because the two the writer
    would be offered today are another two (qualities pooled by characteristic re-rank
    them)."""
    return choose_qualifiers(prof, replace(cfg, max_standards=99, max_qualities=99))


def stored_offer(old: dict, c: dict, rows: Sequence[dict], cfg: FormulateConfig) -> list | None:
    """The offer the writer of a stored entry saw (`offer_keys`): stored with it since the
    review of EXP-038; for an entry of version 5, version 5's offer on the evidence it was
    stored for (`carried_entries` computes it there; here `rows` are taken to be that
    evidence). None when it cannot be known."""
    if old.get("kualifikasi_ditawarkan") is not None:
        return old["kualifikasi_ditawarkan"]
    if old.get("_offer") is not None:
        return old["_offer"]
    if _written_by(old) == "formulate-v5":
        return version5_offer(c, rows, cfg)
    return None


def recheck(entry: dict, prof: dict, chosen: Sequence[dict], cfg: FormulateConfig,
            offered: Sequence | None = None) -> list[str]:
    """Today's checker on a stored statement (its market line), on today's evidence and
    the qualifiers its postings ask for today (`eligible_qualifiers`). No problem: it may
    be carried over (EXP-038 (a)). `offered`: the offer its writer saw (`stored_offer`).
    With `reason_answers_offer` (the review of EXP-038) its reason for writing no qualifier
    stands only when today's offer (`chosen`, what the writer would see) adds nothing to
    that offer: "no qualifier was given", written about an empty offer, says nothing
    about the reliability its postings ask for today (29 entries of run v9)."""
    offer = eligible_qualifiers(prof, cfg)
    used, missing = _matched_used(entry, offer)
    reason = entry.get("alasan_tanpa_kualifikasi") or ""
    notes: list[str] = []
    if reason and cfg.reason_answers_offer and offered is not None:
        before = {tuple(k) for k in offered}
        gained = [k for k in offer_keys(chosen) if tuple(k) not in before]
        if gained:
            reason = ""
            notes.append("the reason for writing no qualifier answered another offer: today's "
                         "offer adds " + ", ".join(f"'{k[1]}'" for k in gained))
    answer = {"pernyataan": entry.get("pernyataan_pasar") or entry.get("pernyataan") or "",
              "statement_en": entry.get("statement_en_pasar") or entry.get("statement_en") or "",
              "kualifikasi_dipakai": [q["id"] for q in used],
              "alasan_tanpa_kualifikasi": reason,
              "skkni": {"kode": None, "hubungan": "tidak"}, "pernyataan_skkni": None}
    _, problems = check(json.dumps(answer, ensure_ascii=False), prof, offer, [], cfg)
    out = [f"uses '{u.get('text')}', which is no longer offered" for u in missing] + problems
    return notes + out if out else []


def drop_link_if_not_work(w: dict, marks: dict | None) -> dict:
    """What is marked not work has no unit of work: no SKKNI link, no SKKNI wording. The
    link is held (`skkni_ditahan`) so that a later verdict that it is work brings it back
    (`restore_link`; the review of EXP-038)."""
    if not (marks and marks.get("bukan_pekerjaan") and w.get("skkni")):
        return w
    w = dict(w)
    w["catatan_skkni"] = list(w.get("catatan_skkni", [])) + [
        f"ditandai bukan pekerjaan: tautan {w['skkni']['kode']} "
        f"({w['skkni']['hubungan']}) tidak dipakai"]
    w["skkni_ditahan"] = w["skkni"]
    w["skkni"] = None
    if str(w.get("sumber_rumusan") or "").startswith("SKKNI"):
        w["pernyataan"] = w["pernyataan_pasar"]
        w["statement_en"] = w.pop("statement_en_pasar", w["statement_en"])
        w["sumber_rumusan"] = "pasar"
    return w


_DROPPED_NOTE = re.compile(r"ditandai bukan pekerjaan: tautan (\S+) \((sama|sebagian)\) tidak dipakai")


def held_link(w: dict, light: bool = True) -> dict | None:
    """The SKKNI link a 'not work' mark took away: the one held since the review of EXP-038,
    or, for an older entry, the one its note names, read back from its SKKNI candidates
    (`dipulihkan_dari_catatan`: the unit's year and document are not known then)."""
    if w.get("skkni_ditahan"):
        return dict(w["skkni_ditahan"])
    for note in reversed(w.get("catatan_skkni") or []):
        m = _DROPPED_NOTE.search(note)
        if not m:
            continue
        cand = next((k for k in w.get("kandidat_skkni") or [] if k.get("kode") == m.group(1)), None)
        if cand is None:
            return None
        title_levels = levels_of(cand.get("judul") or "", light)
        title_level = title_levels[0] if title_levels else None
        level = w.get("level")
        return {"kode": cand["kode"], "judul": cand.get("judul", ""), "judul_en": "", "tahun": "",
                "dokumen": "", "hubungan": m.group(2), "alasan": "",
                "kemiripan": cand.get("kemiripan"), "tingkat_judul": title_level,
                "kode_tingkat_judul": BLOOM_CODE.get(title_level) if title_level else None,
                "tingkat_sama": bool((level is None and title_level is None)
                                     or (level is not None and title_level == level)),
                "dipulihkan_dari_catatan": True}
    return None


def restore_link(w: dict, marks: dict | None, light: bool = True) -> dict:
    """A link a 'not work' mark took away comes back when a new verdict says the competency
    is work (the review of EXP-038: 15 of run v9's links were dropped by verdicts judged on
    run v8's evidence). A 'sama' was never confirmed (the confirmation is not asked for what
    is marked not work), so it comes back as 'sebagian' and the market's statement stays
    (`apply_confirmation`)."""
    if not marks or marks.get("bukan_pekerjaan") or w.get("skkni"):
        return w
    link = held_link(w, light)
    if not link:
        return w
    w = dict(w)
    w.pop("skkni_ditahan", None)
    w["skkni"] = link
    w["catatan_skkni"] = list(w.get("catatan_skkni", [])) + [
        f"tautan {link['kode']} dipulihkan: ditandai ulang sebagai pekerjaan"
        + (" ('sama' belum dikonfirmasi: dibaca 'sebagian')" if link["hubungan"] == "sama" else "")]
    return apply_confirmation(w, None) if link["hubungan"] == "sama" else w


def marker_input_changed(old: dict, prof: dict, cfg: FormulateConfig) -> bool:
    """Would the marker be told something else today than when it judged this entry's
    verdicts (`mark_input_fingerprint`)? An entry of version 5 was judged on version 5's
    payload (`carried_entries` computes it on the evidence the entry was stored for;
    otherwise it is computed on `prof`)."""
    t = old.get("tanda") or {}
    if not t:
        return False
    stored = t.get("masukan") or old.get("_tanda_masukan") or mark_input_fingerprint(
        prof, replace(cfg, mark_statement_object_share=False))
    return stored != mark_input_fingerprint(prof, cfg)


# What one run noted on an entry for that run only: not carried to the next.
_RUN_FIELDS = ("dikirim_ulang", "perlu_ditandai_ulang", "penulisan_tertunda")


def carry_entry(old: dict, c: dict, prof: dict, chosen: Sequence[dict], rows: Sequence[dict],
                cfg: FormulateConfig, carried_from: dict | None, own_marks: bool,
                marks_origin: str | None = None, offered: Sequence | None = None) -> dict:
    """A stored entry made ready for competency `c`, free of charge: its qualifiers matched
    to today's offer; an SKKNI wording that drops one of them replaced by the market line
    (c); the free marks read again on today's evidence (EXP-038 case 31: a 'kalimat
    berulang' counted on run v8's 38 postings travelled to 97 postings with 61 distinct
    sentences); the marker's verdicts flagged when judged on other evidence ('bukti_lain')
    or on another input ('masukan_lain', `marks_origin`). `offered`: the offer its writer
    saw, kept as `kualifikasi_ditawarkan`."""
    r = json.loads(json.dumps({k: v for k, v in old.items()
                               if not k.startswith("_") and k not in _RUN_FIELDS},
                              ensure_ascii=False))
    r.update(competency_id=c["competency_id"], n_postings=c["n_postings"],
             pernyataan_aturan=c["statement"]["text"],
             level=(c.get("cognitive") or {}).get("level"), code=(c.get("cognitive") or {}).get("code"))
    if carried_from is not None:
        r["carried_from"] = carried_from
    r["versi_penulisan"] = old.get("versi_penulisan") or old.get("version")
    r["version"] = FORMULATE_VERSION
    if offered is not None:
        r["kualifikasi_ditawarkan"] = [list(k) for k in offered]
    used: list[dict] = []
    if r.get("accepted"):
        used, _ = _matched_used(old, eligible_qualifiers(prof, cfg))
        r["kualifikasi"] = [{k: q.get(k) for k in ("id", "kind", "text", "n_postings", "share",
                                                    "iso25010") if k in q} for q in used]
        r["kualifikasi_tersedia"] = [q["id"] for q in chosen]
        dropped = skkni_drops(r, used) if cfg.skkni_keeps_qualifiers else []
        extra = skkni_extra(r, used) if cfg.skkni_keeps_qualifiers else []
        if dropped or extra:
            r = keep_market_line(r, dropped, extra)
            r["perbaikan_gratis"] = list(r.get("perbaikan_gratis", [])) + ["rumusan pasar dipakai"]
    if r.get("tanda"):
        r["tanda_asal"] = marks_origin or ("bukti_ini" if own_marks else "bukti_lain")
    general = too_general(c, chosen, used=[q["id"] for q in used] if r.get("accepted") else None,
                          statement=r.get("pernyataan") if r.get("accepted") else None,
                          **general_switches(cfg))
    repeated = repeated_sentences(rows, cfg)
    r["flags"] = (([general] if general else []) + ([repeated] if repeated else [])
                  + mark_flags(r.get("tanda")))
    return r


def remark(r: dict, prof: dict, mark: Callable[[list[dict]], str | None],
           cfg: FormulateConfig) -> dict:
    """The marker asked again on today's evidence; its verdicts replace the carried ones.
    A link an earlier 'not work' verdict took away comes back when this one says it is
    work (`restore_link`)."""
    marks = mark_family(prof, mark, cfg=cfg)
    r = dict(r)
    r["tanda"], r["tanda_asal"] = marks, "bukti_ini"
    r["flags"] = [f for f in r.get("flags", [])
                  if not f.startswith(("bukan_pekerjaan", "keluarga_campuran"))] + mark_flags(marks)
    return restore_link(drop_link_if_not_work(r, marks), marks, cfg.light_verb_reading)


@lru_cache(maxsize=16)
def writer_rules(cfg: FormulateConfig) -> str:
    """What decides whether a written statement is accepted: the version, the writer's
    prompt, the settings the writer and the checker read, and the word lists of the
    checker and of the qualifier reading. An entry refused under the same rules on the same
    input is not paid for again; one refused under other rules (a word list corrected, say)
    is (the review of EXP-038: keyed on the version alone, a refusal caused by a starting
    value would never be retried)."""
    import hashlib
    from . import qualifiers as Q
    key = {"version": FORMULATE_VERSION, "prompt": writer_system(cfg),
           "settings": {k: v for k, v in asdict(cfg).items() if k not in _NOT_WRITER_FIELDS},
           "words": [OBJECT_WORDS_ID, GLOSSARY, _QUALITY_ID, sorted(_MUST_TRANSLATE),
                     sorted(_ENGLISH_ALLOWED_AFTER), _ENGLISH_KEPT_RX.pattern,
                     _RENDERS, _EXPAND,
                     [rx.pattern for rx, _ in _COMPOUNDS],
                     {k: v.pattern for k, v in _STANDARD_ID_RX.items()}, _STANDARD_AS_QUALITY,
                     NAMED_STANDARDS, QUALITY_TERMS, Q.GOVERNING.pattern,
                     Q.LIST_SEPARATOR.pattern, Q.FINITE_GOVERNING.pattern,
                     sorted(Q.ITEM_OPENERS), sorted(Q.PEOPLE_WORDS),
                     sorted(GENERIC_OBJECTS), sorted(PLAIN_MODIFIERS), sorted(VAGUE_MODIFIERS),
                     sorted(_GRADING), sorted(_OBJ_DETERMINERS), sorted(_OBJ_PREPOSITIONS),
                     sorted(_ID_KEYS),
                     sorted(VERBS.items()), sorted((k, v["verb"]) for k, v in NOMINALS.items()),
                     sorted(LIGHT_VERBS),
                     # (2026-12-02) the checker refuses a participation verb where the rule
                     # statement's gave way (`writer_keeps_the_rule_s_work`)
                     sorted(PARTICIPATION_VERBS)]}
    return hashlib.sha1(json.dumps(key, ensure_ascii=False, sort_keys=True, default=list)
                        .encode("utf-8")).hexdigest()[:16]


def plan_carry(old: dict, is_exact: bool, c: dict, prof: dict, chosen: Sequence[dict],
               rows: Sequence[dict], cfg: FormulateConfig,
               carried_from: dict | None) -> tuple[str, list[str], dict]:
    """What a re-run does with a stored entry for competency `c` (EXP-038 (a)):
      'write'  send it to the writer: it was refused (`retry_refused`; unless it was refused
               under the same rules on this very input, `writer_rules`, which would pay
               twice for the same answer), or its supporting evidence changed
               (`rewrite_changed`), or today's checker refuses the stored statement on
               today's evidence and today's offer (`recheck_carried`, `recheck`);
      'mark'   carry the statement, ask the marker again: its verdicts were judged on other
               evidence (`remark_changed`), or the marker would be told something else
               today (`remark_changed_input`, `marker_input_changed`);
      'carry'  carry it as it is.
    The entry is returned in every case with the free fixes made (`carry_entry`)."""
    own = bool(old.get("_judged_here", marks_judged_here(old))) and is_exact
    # judged on this evidence, but on another input to the marker: stored so by an earlier
    # recheck or run that could not ask the marker again, or found so now
    input_changed = (own and cfg.remark_changed_input and bool(old.get("tanda"))
                     and (old.get("tanda_asal") == "masukan_lain"
                          or marker_input_changed(old, prof, cfg)))
    origin = "bukti_lain" if not own else "masukan_lain" if input_changed else "bukti_ini"
    offered = stored_offer(old, c, rows, cfg)
    r = carry_entry(old, c, prof, chosen, rows, cfg, carried_from, own, marks_origin=origin,
                    offered=offered)
    tried_here = is_exact and old.get("aturan_penulis") == writer_rules(cfg)
    if not old.get("accepted") and cfg.retry_refused and not tried_here:
        return "write", ["refused before: " + "; ".join(old.get("problems", [])[:1])], r
    if not is_exact and cfg.rewrite_changed:
        return "write", ["supporting evidence changed"], r
    if cfg.recheck_carried and old.get("accepted"):
        problems = recheck(old, prof, chosen, cfg, offered=offered)
        if problems:
            return "write", ["recheck: " + p for p in problems], r
    if not own and r.get("tanda") is not None and cfg.remark_changed:
        return "mark", ["marks judged on other evidence"], r
    if input_changed:
        return "mark", ["marks judged on another input to the marker"], r
    if not own and r.get("tanda") is None and cfg.remark_changed and old.get("accepted"):
        return "mark", ["no marks judged on this evidence"], r
    return "carry", [], r


# The kinds of problem a check or a carry-over decision names, for the run report.
_PROBLEM_KINDS = (
    ("refused before", "ditolak sebelumnya"),
    ("supporting evidence changed", "bukti pendukung berubah"),
    ("carried to", "satu entri lama untuk beberapa kompetensi (a)"),
    ("already the statement of another", "pernyataan sama dengan kandidat lain (h)"),
    ("answered another offer", "alasan untuk tawaran lain (d)"),
    ("the object written", "objek diganti (b)"),
    ("most postings ask for", "mutu tersering tidak ditulis (e)"),
    ("pernyataan_skkni drops", "judul SKKNI tanpa kualifikasi (c)"),
    ("ONE standard or outcome", "lebih dari satu kualifikasi setelah judul SKKNI (c)"),
    ("no longer offered", "kualifikasi tidak ditawarkan lagi (d)"),
    ("adds the standard", "menambah standar"),
    ("adds the quality", "menambah mutu"),
    ("does not say it", "kualifikasi tercatat tetapi tidak ditulis"),
    ("none is used", "tanpa kualifikasi dan tanpa alasan"),
    ("as if it were a standard", "mutu ditulis sebagai standar"),
    ("only says one takes part", "kata kerja ikut serta"),
    ("does not open with a verb", "kata kerja di luar tingkat"),
    ("state no level", "kata kerja di luar tingkat"),
    ("does not use a verb", "kata kerja lain dari lowongan"),
    ("mixes English", "kata Inggris"),
    ("names the tool", "menyebut alat"),
    ("states the number", "menyebut angka"),
    ("not JSON", "jawaban tidak terbaca"),
    ("not a JSON object", "jawaban tidak terbaca"),
    ("SKKNI title", "judul SKKNI"),
    ("pernyataan_skkni", "judul SKKNI"),
    ("skkni.", "isian SKKNI"),
)


def status_matches(c: dict, status: str | None) -> bool:
    """Is competency `c` of the status asked for? "kandidat_tinjauan" (the default of
    `--status`) means the working list below formal review: review candidates and, since
    contract-v3, the competencies that wait only for the corpus to be declared valid."""
    have = c["contract"]["status"]
    if status is None:
        return True
    if status == "kandidat_tinjauan":
        return have in ("kandidat_tinjauan", "eksploratif_menunggu_korpus")
    return have == status


def problem_kind(problem: str) -> str:
    for needle, kind in _PROBLEM_KINDS:
        if needle in problem:
            return kind
    return "lain"


# ------------------------------------------------------- one statement per competency (h)
SAME_FLAG = "pernyataan_sama"


def rule_object_head(c: dict) -> str:
    """The head noun of a competency's rule object, comparable across the languages."""
    st = c.get("statement") or {}
    return object_head(st.get("object") or "", st.get("language"))


def _taken_item(cid: str, o: dict, e: dict) -> dict:
    return {"competency_id": cid, "pernyataan": e.get("pernyataan") or "",
            "pernyataan_aturan": o["statement"]["text"],
            "objek_kerja": [k["text"] for k in
                            (o.get("evidence") or {}).get("knowledge_objects") or []][:3],
            "n_postings": o.get("n_postings", 0)}


def level_statements(c: dict, statements: dict, by_id: dict,
                     cfg: FormulateConfig) -> dict[str, dict]:
    """The written statements of the OTHER review candidates on `c`'s level, by their
    normalised text (EXP-038 (h)): an answer that repeats one is asked again. Empty when
    `c` is not a review candidate itself: the rule is about review candidates (the review
    of EXP-038: with --status '' an exploratory competency got the retry)."""
    if (c.get("contract") or {}).get("status") not in cfg.same_statement_statuses:
        return {}
    code = (c.get("cognitive") or {}).get("code")
    out: dict[str, dict] = {}
    for cid, e in statements.items():
        o = by_id.get(cid)
        if cid == c["competency_id"] or o is None or not e.get("accepted") or not e.get("pernyataan"):
            continue
        if (o.get("cognitive") or {}).get("code") != code \
                or o["contract"]["status"] not in cfg.same_statement_statuses:
            continue
        out.setdefault(same_key(e["pernyataan"]), _taken_item(cid, o, e))
    return out


def taken_statements(c: dict, statements: dict, by_id: dict,
                     cfg: FormulateConfig) -> list[dict]:
    """Statements already written for OTHER review candidates on the same level whose rule
    statement is the same as `c`'s, or whose rule object has the same head noun, compared
    across English and Indonesian ("applications", "apps", "aplikasi") (EXP-038 (h)): the
    writer is shown them and must name what tells this competency apart."""
    rule = same_key(c["statement"]["text"])
    head = rule_object_head(c)
    out = []
    for item in level_statements(c, statements, by_id, cfg).values():
        o = by_id[item["competency_id"]]
        if same_key(o["statement"]["text"]) == rule or (head and rule_object_head(o) == head):
            out.append(item)
    out.sort(key=lambda t: (-t["n_postings"], t["competency_id"]))
    return out[:cfg.max_taken_statements]


def priority_ranks(comps: Sequence[dict]) -> dict[str, int]:
    """Each competency's rank in the published profile's order (competency.delta)."""
    try:
        from .delta import priority_order
        return {c["competency_id"]: i for i, c in enumerate(priority_order(comps), 1)}
    except (ImportError, KeyError, TypeError):
        return {}


def shown_statement(c: dict, entry: dict | None) -> str:
    """The statement a reader sees: the accepted formulation, else the rule statement
    (as `competency.profile` and the dashboard show it)."""
    if entry and entry.get("accepted") and entry.get("pernyataan"):
        return entry["pernyataan"]
    return c["statement"]["text"]


def same_statement_groups(comps: Sequence[dict], statements: dict,
                          cfg: FormulateConfig | None = None) -> list[dict]:
    """Review candidates on one level whose shown statements are the same, word for word
    (case and punctuation aside); most demanded group first, each ordered by the
    profile's rank. Pure: nothing is changed."""
    cfg = cfg or FormulateConfig()
    rank = priority_ranks(comps)
    by_id = {c["competency_id"]: c for c in comps}
    groups: dict[tuple, list[str]] = defaultdict(list)
    for c in comps:
        if c["contract"]["status"] not in cfg.same_statement_statuses:
            continue
        text = shown_statement(c, statements.get(c["competency_id"]))
        groups[((c.get("cognitive") or {}).get("code") or "none", same_key(text))].append(
            c["competency_id"])
    out = []
    for (code, _), ids in groups.items():
        if len(ids) < 2:
            continue
        ids.sort(key=lambda i: (rank.get(i, 10 ** 9), -by_id[i]["n_postings"], i))
        out.append({"level": code,
                    "pernyataan": shown_statement(by_id[ids[0]], statements.get(ids[0])),
                    "competencies": [{"competency_id": i, "rank": rank.get(i),
                                      "n_postings": by_id[i]["n_postings"],
                                      "pernyataan_aturan": by_id[i]["statement"]["text"],
                                      "ditulis": bool((statements.get(i) or {}).get("accepted"))}
                                     for i in ids]})
    out.sort(key=lambda g: (-sum(x["n_postings"] for x in g["competencies"]), g["pernyataan"]))
    return out


def same_statement_marks(statements: dict, comps: Sequence[dict],
                         cfg: FormulateConfig | None = None) -> dict:
    """The researcher's rule (2026-11-22): no two review candidates on one level keep the
    same statement. Free and run-level: every such candidate that has an entry is marked
    'pernyataan_sama' with the profile ranks and ids of the others ("sama dengan #12"),
    until they are merged upstream (same work) or rewritten to name what tells them apart.
    A candidate without an entry shows its rule statement and is compared by it, but has
    nothing to hold the mark (the report counts it). Entries are changed in place (old
    marks cleared first); returns the report."""
    cfg = cfg or FormulateConfig()
    for e in statements.values():
        if e.get("flags"):
            e["flags"] = [f for f in e["flags"] if not f.startswith(SAME_FLAG)]
        e.pop("sama_dengan", None)
    if not cfg.mark_same_statement:
        return {"switch": "off"}
    groups = same_statement_groups(comps, statements, cfg)
    for g in groups:
        for x in g["competencies"]:
            e = statements.get(x["competency_id"])
            if e is None:
                continue
            others = [{k: o[k] for k in ("competency_id", "rank", "n_postings")}
                      for o in g["competencies"] if o["competency_id"] != x["competency_id"]]
            e["sama_dengan"] = others
            e["flags"] = list(e.get("flags") or []) + [
                f"{SAME_FLAG}: sama dengan " + ", ".join(
                    (f"#{o['rank']} " if o["rank"] else "") + f"({o['competency_id']})"
                    for o in others)]
    members = [x for g in groups for x in g["competencies"]]
    return {"rule": "review candidates on one level with the same statement (the written one, "
                    "else the rule statement)",
            "n_statements": len(groups), "n_candidates": len(members),
            "n_without_a_written_statement": sum(1 for x in members if not x["ditulis"]),
            "n_without_an_entry": sum(1 for x in members if x["competency_id"] not in statements),
            "groups": groups}


def offer_effects(profs: Sequence[dict], cfg: FormulateConfig | None = None) -> dict:
    """What the qualifier reading of version 6 did to the offer (EXP-038 (d)), over the
    profiles given: standards that only a neighbouring list item named (left out), and
    quality characteristics that reach the thresholds only when their words are pooled."""
    cfg = cfg or FormulateConfig()
    n_std = n_pairs = n_pooled = n_comp_pooled = n_other = n_other_pairs = 0
    for p in profs:
        other = p.get("qualities_of_another_object") or {}
        n_other += bool(other)
        n_other_pairs += sum(other.values())
        ng = p.get("standards_not_governed") or {}
        n_std += bool(ng)
        n_pairs += sum(ng.values())
        n = max(1, p.get("n_postings") or 0)
        pooled_here = 0
        for q in p.get("quality_characteristics") or []:
            if q.get("iso25010", "general") == "general":
                continue
            top = max((w["n_postings"] for w in q.get("words") or []), default=0)
            if (q["n_postings"] >= cfg.min_postings and q["share"] >= cfg.min_share
                    and not (top >= cfg.min_postings and top / n >= cfg.min_share)):
                pooled_here += 1
        n_pooled += pooled_here
        n_comp_pooled += bool(pooled_here)
    return {"n_profiles": len(profs),
            "competencies_with_a_standard_named_only_by_a_list_neighbour": n_std,
            "standard_posting_pairs_left_out_as_list_neighbours": n_pairs,
            "quality_characteristics_over_the_threshold_only_when_pooled": n_pooled,
            "competencies_offered_such_a_quality": n_comp_pooled,
            "competencies_with_a_quality_said_of_another_object": n_other,
            "quality_posting_pairs_left_out_as_of_another_object": n_other_pairs}


def formulate_report(statements: dict, comps: Sequence[dict],
                     cfg: FormulateConfig | None = None) -> dict:
    """What the formulation holds for the run report and the dashboard: statements written,
    refused and carried, where the wording comes from, and every mark with its count."""
    cfg = cfg or FormulateConfig()
    cands = [c for c in comps if c["contract"]["status"] in cfg.same_statement_statuses]
    vals = [statements[c["competency_id"]] for c in cands if c["competency_id"] in statements]
    marks = Counter(f.partition(":")[0].strip() for v in vals for f in v.get("flags", []))
    carried = [v for v in vals if v.get("carried_from")]
    same = same_statement_groups(comps, statements, cfg)
    return {
        "version": FORMULATE_VERSION,
        "n_review_candidates": len(cands), "n_entries": len(vals),
        "n_without_entry": len(cands) - len(vals),
        "n_accepted": sum(1 for v in vals if v.get("accepted")),
        "n_refused": sum(1 for v in vals if not v.get("accepted") and not v.get("skipped")),
        "n_fragments": sum(1 for v in vals if v.get("skipped")),
        "wording": dict(Counter(("SKKNI" if str(v.get("sumber_rumusan") or "").startswith("SKKNI")
                                 else "pasar") for v in vals if v.get("accepted"))),
        "marks": dict(sorted(marks.items())),
        "terlalu_umum_bare_activity": sum(
            1 for v in vals for f in v.get("flags", [])
            if f.startswith("terlalu_umum: kegiatan tanpa objek")),
        "carried": {"n": len(carried),
                    "exact": sum(1 for v in carried if v["carried_from"].get("exact")),
                    "supporting_evidence_changed": sum(
                        1 for v in carried if not v["carried_from"].get("exact")),
                    "marks_judged_on_other_evidence": sum(
                        1 for v in vals if v.get("tanda") and not marks_judged_here(v)),
                    # judged on this evidence, but the marker would be told something else
                    # today (the review of EXP-038)
                    "marks_judged_on_another_marker_input": sum(
                        1 for v in vals if v.get("tanda") and v.get("tanda_asal") == "masukan_lain"),
                    # one old entry carried to several competencies (before `carry_once`)
                    "entries_sharing_one_old_entry": sum(
                        k for k in Counter((v["carried_from"].get("run"),
                                            v["carried_from"].get("competency_id"))
                                           for v in carried).values() if k > 1)},
        "skkni_wording_replaced_by_market_line": sum(
            1 for v in vals if "rumusan pasar dipakai" in v.get("perbaikan_gratis", [])
            or any(n.startswith("rumusan SKKNI") and "tidak dipakai" in n
                   for n in v.get("catatan_skkni", []))),
        # SKKNI links a 'not work' verdict took away, and those a later verdict brought back
        "skkni_links_held_by_a_not_work_mark": sum(
            1 for v in vals if not v.get("skkni") and held_link(v) is not None),
        "skkni_links_restored": sum(
            1 for v in vals if any("dipulihkan" in n for n in v.get("catatan_skkni", []))),
        "waiting_for_the_writer": sum(1 for v in vals if v.get("penulisan_tertunda")),
        "same_statement": {"n_statements": len(same),
                           "n_candidates": sum(len(g["competencies"]) for g in same),
                           "n_marked": sum(1 for v in vals if v.get("sama_dengan"))},
    }


def recheck_store(store: dict, comps: Sequence[dict], rows: dict,
                  cfg: FormulateConfig | None = None) -> dict:
    """Free (EXP-038): today's carry-over rules applied to a run's own statements, with no
    call. What is free is done in place (the free marks read again; an SKKNI wording that
    drops a qualifier the market line writes replaced by the market line; the
    same-statement mark). What a paid run would send to the writer or to the marker is
    listed on the entry (`dikirim_ulang`, `perlu_ditandai_ulang`) and counted, not done."""
    cfg = cfg or FormulateConfig()
    by_id = {c["competency_id"]: c for c in comps}
    to_writer: Counter = Counter()
    to_writer_by_entry: Counter = Counter()
    by_rule: Counter = Counter()
    to_marker: Counter = Counter()
    n_marker = n_carry = n_links = 0
    profs = []
    for cid in list(store["statements"]):
        e = store["statements"][cid]
        c = by_id.get(cid)
        if c is None or e.get("skipped"):
            continue
        prof = qualifier_profile(c, rows.get(cid, []), cfg)
        profs.append(prof)
        chosen = choose_qualifiers(prof, cfg)
        # (the run-specific notes of an earlier recheck are dropped by `carry_entry`)
        action, reasons, r = plan_carry(e, True, c, prof, chosen, rows.get(cid, []), cfg, None)
        if action == "write":
            r["dikirim_ulang"] = reasons
            kinds = [problem_kind(x) for x in reasons]
            to_writer.update(set(kinds))
            to_writer_by_entry[kinds[0]] += 1
            rules = {_RULE_OF_KIND.get(k, "checks of version 5, read with today's reader")
                     for k in kinds}
            by_rule.update(rules)
            if rules == {"checks of version 5, read with today's reader"}:
                by_rule["only checks of version 5"] += 1
        elif action == "mark":
            r["perlu_ditandai_ulang"] = reasons
            n_marker += 1
            to_marker[reasons[0]] += 1
            # a link an earlier 'not work' verdict took away, which a new verdict may restore
            n_links += bool(not r.get("skkni") and held_link(r, cfg.light_verb_reading))
        else:
            n_carry += 1
        store["statements"][cid] = r
    same = same_statement_marks(store["statements"], comps, cfg)
    return {"sent_to_writer": sum(to_writer_by_entry.values()),
            "sent_to_writer_by_first_reason": dict(to_writer_by_entry.most_common()),
            "sent_to_writer_by_reason": dict(to_writer.most_common()),
            "sent_to_writer_by_rule": dict(by_rule.most_common()),
            "sent_to_marker": n_marker, "sent_to_marker_by_reason": dict(to_marker.most_common()),
            "sent_to_marker_with_a_held_skkni_link": n_links,
            "kept": n_carry, "same_statement": same,
            "offer": offer_effects(profs, cfg),
            "report": formulate_report(store["statements"], comps, cfg)}


# Which rule of version 6 a kind of problem belongs to (for the report).
_RULE_OF_KIND = {
    "ditolak sebelumnya": "(a) refused before",
    "satu entri lama untuk beberapa kompetensi (a)": "(a) one old entry, several competencies",
    "objek diganti (b)": "(b) object swapped",
    "judul SKKNI tanpa kualifikasi (c)": "(c) SKKNI wording drops a qualifier",
    "lebih dari satu kualifikasi setelah judul SKKNI (c)": "(c) SKKNI wording drops a qualifier",
    "kualifikasi tidak ditawarkan lagi (d)": "(d) the offer changed",
    "alasan untuk tawaran lain (d)": "(d) the offer changed",
    "menambah standar": "(d) the offer changed",
    "menambah mutu": "(d) the offer changed",
    "tanpa kualifikasi dan tanpa alasan": "(d) the offer changed",
    "kualifikasi tercatat tetapi tidak ditulis": "(d) the offer changed",
    "mutu tersering tidak ditulis (e)": "(e) top quality not written",
    "pernyataan sama dengan kandidat lain (h)": "(h) same statement",
    "kata kerja ikut serta": "(EXP-049) the written statement keeps the rule statement's work",
}


def _evidence_words(prof: dict) -> set[str]:
    return {x.lower() for x in prof["example_phrases"][:8]} | \
           {o["text"].lower() for o in prof["objects"][:4]} | set(main_verbs(prof))


def repeated_sentences(rows: Sequence[dict], cfg: FormulateConfig) -> str | None:
    """A mark when the competency's postings share very few distinct sentences:
    the evidence is then one employer's text repeated (a company description, a
    benefit, a call to apply), not a skill many employers ask for."""
    posts = {r.get("posting_id") for r in rows}
    sentences = {_norm(r.get("sentence_text") or "") for r in rows}
    if len(posts) < cfg.repeated_sentence_min_postings:
        return None
    if len(sentences) / len(posts) > cfg.repeated_sentence_ratio:
        return None
    return (f"kalimat_berulang: {len(posts)} lowongan memakai hanya {len(sentences)} kalimat "
            f"berbeda (kemungkinan teks pemberi kerja, bukan keterampilan)")


def formulate_one(c: dict, rows: Sequence[dict], index: SkkniIndex,
                  call: Callable[[list[dict]], str | None], cfg: FormulateConfig | None = None,
                  confirm: Callable[[list[dict]], str | None] | None = None,
                  mark: Callable[[list[dict]], str | None] | None = None,
                  taken: Sequence[dict] = (),
                  level_taken: dict[str, dict] | None = None,
                  known_marks: dict | None = None, known_marks_origin: str | None = None) -> dict:
    """One competency: mark it with `mark` (a second model), write, check (one
    retry), decide the wording, and confirm a 'sama' with `confirm`. Without
    `confirm` no 'sama' is confirmed, so no SKKNI wording is used; without `mark`
    nothing is marked but the free 'kalimat_berulang'. `taken`: statements already
    written for competencies with the same rule statement or object head on this
    level (`taken_statements`), shown to the writer, which must not repeat them.
    `level_taken`: every statement already written on this level (`level_statements`);
    an answer that repeats one is asked once more (`retry_same_statement`).
    `known_marks`: verdicts already judged on this evidence (a rewrite under
    --rewrite-same): used as they are, and the marker is not asked again."""
    cfg = cfg or FormulateConfig()
    if is_fragment(c["statement"]["text"]):
        # a phrase cut before its object names no work: nothing to formulate, no call
        return {"competency_id": c["competency_id"], "version": FORMULATE_VERSION,
                "accepted": False, "skipped": True,
                "level": c["cognitive"].get("level"), "code": c["cognitive"].get("code"),
                "n_postings": c["n_postings"], "pernyataan_aturan": c["statement"]["text"],
                "problems": ["fragment: the phrases were cut before their object (extraction error)"],
                "flags": ["fragmen"], "attempts": []}
    prof = qualifier_profile(c, rows, cfg)
    chosen = choose_qualifiers(prof, cfg)
    cands = index.nearest(competency_text(prof), cfg.n_candidates)
    flags = []
    general = too_general(c, chosen, **general_switches(cfg))
    if general:
        flags.append(general)
    repeated = repeated_sentences(rows, cfg)
    if repeated:
        flags.append(repeated)
    if known_marks is not None:
        marks, origin = known_marks, known_marks_origin or "bukti_ini"
    else:
        marks, origin = (mark_family(prof, mark, cfg=cfg) if mark else None), "bukti_ini"
    flags += mark_flags(marks)
    shown = list(taken) if cfg.tell_taken_statements else []
    # what the writer is offered (stable keys) and the rules it is held to: a later run reads
    # them to know whether a stored reason or refusal still answers its own offer and rules
    stamp = {"kualifikasi_ditawarkan": offer_keys(chosen), "aturan_penulis": writer_rules(cfg)}
    attempts, problems, reserve = [], [], None
    for i in range(2):
        raw = call(build_messages(prof, chosen, cands, problems, shown, cfg))
        a, problems = check(raw, prof, chosen, cands, cfg)
        slips = a.pop("_skkni_slips", []) if a is not None else []
        same = ((level_taken or {}).get(same_key(a["pernyataan"]))
                if a is not None and cfg.retry_same_statement else None)
        if a is not None and (slips or same) and i == 0:
            # a good statement with a slip in its SKKNI fields, or one that repeats the
            # statement of another candidate on this level (EXP-038 (h)): ask once more,
            # and keep this one (its link read cautiously) in case the second is worse
            reserve, problems = a, list(slips)
            if same:
                problems.append(
                    f"the statement '{a['pernyataan']}' is already the statement of another "
                    f"review candidate on this level ({same['competency_id']}): name what tells "
                    f"this competency apart, its more specific object or the area its tools "
                    f"point to ('alat_kompetensi'), never a tool name")
                if all(t["competency_id"] != same["competency_id"] for t in shown):
                    shown = shown + [same]
            attempts.append({"problems": problems, "disimpan": True,
                             **({"sama_dengan": same["competency_id"]} if same else {})})
            continue
        attempts.append({"problems": problems})
        if a is None and reserve is not None:
            a = reserve
            attempts[-1]["dipakai_jawaban"] = 1
        if a is not None:
            used_items = [q for q in chosen if q["id"] in set(a.get("kualifikasi_dipakai") or [])]
            w = decide_wording(a, prof, cands,
                               used=used_items if cfg.skkni_keeps_qualifiers else None,
                               light=cfg.light_verb_reading)
            if a["skkni"].get("catatan"):
                w["catatan_skkni"] = list(a["skkni"]["catatan"]) + list(w.get("catatan_skkni", []))
            # what is not work has no unit of work: no link, and no confirmation call
            w = drop_link_if_not_work(w, marks)
            if w["skkni"] and w["skkni"]["hubungan"] == "sama":
                unit = next(u for u, _ in cands if u["code"] == w["skkni"]["kode"])
                w = apply_confirmation(w, confirm_same(prof, unit, confirm) if confirm else None)
            # the too-general mark, read again now that the statement says which
            # qualifiers it uses
            general = too_general(c, chosen, used=a.get("kualifikasi_dipakai") or [],
                                  statement=w["pernyataan"], **general_switches(cfg))
            flags = ([general] if general else []) + [f for f in flags
                                                      if not f.startswith("terlalu_umum")]
            return {"competency_id": c["competency_id"], "version": FORMULATE_VERSION,
                    "accepted": True,
                    "level": prof.get("level"), "code": prof.get("code"),
                    "n_postings": prof["n_postings"], "pernyataan_aturan": prof["statement"],
                    **w, "tanda": marks, **({"tanda_asal": origin} if marks else {}),
                    "alasan_tanpa_kualifikasi": str(a.get("alasan_tanpa_kualifikasi") or "").strip(),
                    "kualifikasi": [{k: q.get(k) for k in ("id", "kind", "text", "n_postings",
                                                            "share", "iso25010") if k in q}
                                    for q in chosen if q["id"] in set(a.get("kualifikasi_dipakai") or [])],
                    "kualifikasi_tersedia": [q["id"] for q in chosen], **stamp,
                    "kandidat_skkni": [{"kode": u["code"], "judul": u["title"], "kemiripan": s}
                                       for u, s in cands],
                    "flags": flags, "attempts": attempts}
    return {"competency_id": c["competency_id"], "version": FORMULATE_VERSION,
            "accepted": False, "level": prof.get("level"),
            "code": prof.get("code"), "n_postings": prof["n_postings"],
            "pernyataan_aturan": prof["statement"], "problems": problems, "flags": flags,
            "tanda": marks, **({"tanda_asal": origin} if marks else {}), **stamp,
            "attempts": attempts}


def pick_sample(comps: Sequence[dict], n: int, seed: int, status: str | None) -> list[dict]:
    """A sample spread over the cognitive levels, most demanded first within a
    level, with a seeded shuffle among equals."""
    pool = [c for c in comps if status_matches(c, status)
            and not is_fragment(c["statement"]["text"])]
    by_level: dict[str, list[dict]] = {}
    for c in pool:
        by_level.setdefault(c["cognitive"].get("code") or "none", []).append(c)
    rng = random.Random(seed)
    for v in by_level.values():
        rng.shuffle(v)
        v.sort(key=lambda c: -c["n_postings"] // 50)       # coarse: frequent first, then random
    out, keys = [], sorted(by_level)
    while len(out) < n and any(by_level.values()):
        for k in keys:
            if by_level[k] and len(out) < n:
                out.append(by_level[k].pop(0))
    return out


def _print_entry(r: dict) -> None:
    s = r.get("skkni") or {}
    t = r.get("tanda") or {}
    print(f"{'OK ' if r['accepted'] else 'REJ'} {r.get('code') or '--':4s} "
          f"{(r.get('pernyataan') or '; '.join(r.get('problems', [])))[:90]}"
          + (f"  [{s.get('hubungan')} {s.get('kode')}"
             + ("" if "dikonfirmasi" not in s else
                " confirmed" if s["dikonfirmasi"] else
                f" NOT confirmed: second model {(s.get('konfirmasi') or {}).get('hubungan')}")
             + "]" if s else "")
          + (" {NOT WORK}" if t.get("bukan_pekerjaan") else "")
          + (" {MIXED}" if t.get("keluarga_campuran") else "")
          + (f" {{mark unreadable: {t['masalah']}}}" if t.get("masalah") else ""))


def run_settings(cfg: FormulateConfig) -> dict:
    """What a run records about the rules it ran under (the review of EXP-038): the versions
    and settings of the formulation and of the qualifier reading, the hashes of the prompts
    as the switches built them (an ablation with --off sends other prompts, and this says
    which), and the writer's rules (`writer_rules`)."""
    import hashlib

    def sha(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return {"formulate_version": FORMULATE_VERSION, "settings": asdict(cfg),
            "qualifiers_version": QUALIFIERS_VERSION,
            "qualifier_settings": asdict(qualifier_config(cfg)),
            "prompts": {"writer_sha256": sha(writer_system(cfg)),
                        "marker_sha256": sha(MARK_SYSTEM),
                        "marker_with_statement_object_sha256": (
                            sha(mark_system({"objek_pernyataan": {}}))
                            if cfg.mark_statement_object_share else None),
                        "confirm_sha256": sha(CONFIRM_SYSTEM)},
            "writer_rules": writer_rules(cfg)}


def main(argv=None) -> int:
    import argparse
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--max-usd", type=float, default=None,
                    help="hard cap of the writer's spending (required unless --recheck-only)")
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--sample", type=int, default=None, help="a sample spread over levels")
    ap.add_argument("--all", action="store_true", help="every competency of --status")
    ap.add_argument("--status", default="kandidat_tinjauan",
                    help="'' for every status; the default also takes the competencies that "
                         "wait only for a valid corpus (contract-v3)")
    ap.add_argument("--seed", type=int, default=20261120)
    ap.add_argument("--out", default="formulated")
    ap.add_argument("--confirm-model", default=CONFIRM_MODEL,
                    help="the second model that must agree before SKKNI wording is used")
    ap.add_argument("--confirm-max-usd", type=float, default=0.10)
    ap.add_argument("--mark-model", default=MARK_MODEL,
                    help="the model that marks competencies that are not work or mix works")
    ap.add_argument("--mark-max-usd", type=float, default=0.30)
    ap.add_argument("--skip-existing", action="store_true",
                    help="leave out competencies the output file already holds (no second payment)")
    ap.add_argument("--carry-from", default=None,
                    help="another run's directory: a competency whose formulation input is the "
                         "same as one formulated there takes that entry over, with no call")
    ap.add_argument("--carry-level", choices=["exact", "statement"], default="exact",
                    help="'statement': also carry over when only the supporting evidence "
                         "differs (same rule statement, level and qualifiers offered); its "
                         "marks are then judged again")
    # version 6 (EXP-038): the carry-over rules and their switches back to version 5
    ap.add_argument("--rewrite-changed", action="store_true",
                    help="also write again a statement whose supporting evidence changed")
    ap.add_argument("--carry-refused", action="store_true",
                    help="version 5: carry a refused entry over instead of writing it again")
    ap.add_argument("--keep-carried-marks", action="store_true",
                    help="version 5: keep marks judged on other evidence instead of asking again")
    ap.add_argument("--no-recheck", action="store_true",
                    help="version 5: carry a statement without checking it again")
    ap.add_argument("--rewrite-same", action="store_true",
                    help="write again the review candidates marked 'pernyataan_sama', shown "
                         "the statements they share, to name what tells them apart (paid)")
    ap.add_argument("--carry-several", action="store_true",
                    help="version 5: one old entry may be carried to several competencies")
    ap.add_argument("--recheck-only", action="store_true",
                    help="free: check the stored statements again, read the free marks and the "
                         "same-statement mark again, and list what a paid run would send to the "
                         "writer or the marker; no call. Written to --recheck-out")
    ap.add_argument("--recheck-out", default=None,
                    help="name of the file --recheck-only writes (default '<out>_recheck'; "
                         "give the --out name to change the run's statements in place)")
    switches = sorted(f.name for f in fields(FormulateConfig) if f.default is True)
    ap.add_argument("--off", nargs="*", default=[], choices=switches, metavar="SWITCH",
                    help="ablation: switch these rules of version 6 off (the behaviour before "
                         "the rule: version 5's, or for the repairs of the review the first "
                         "draft of version 6; the prompts follow the switches): "
                         + ", ".join(switches))
    args = ap.parse_args(argv)
    from .qualifiers import load_run
    run_dir = Path(args.run)
    comps, rows = load_run(run_dir)
    by_id = {c["competency_id"]: c for c in comps}
    cfg = FormulateConfig(retry_refused=not args.carry_refused,
                          recheck_carried=not args.no_recheck,
                          remark_changed=not args.keep_carried_marks,
                          rewrite_changed=args.rewrite_changed,
                          carry_once=not args.carry_several)
    cfg = replace(cfg, **{name: False for name in args.off})
    out_path = run_dir / f"{args.out}.json"
    store = (json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file()
             else {"statements": {}})
    if args.recheck_only:
        rep = recheck_store(store, comps, rows, cfg)
        old = store.get("info") or {}
        this_call = {"version": FORMULATE_VERSION, "mode": "recheck-only (no call)",
                     "read_from": out_path.name,
                     **{k: v for k, v in rep.items() if k not in ("report",)}}
        store["info"] = {**old, **run_settings(cfg),
                         "this_call": this_call, "report": rep["report"],
                         "calls": list(old.get("calls", [])) + [
                             {k: v for k, v in this_call.items() if k != "same_statement"}]}
        name = args.recheck_out or f"{args.out}_recheck"
        dest = run_dir / f"{name}.json"
        dest.write_text(json.dumps(store, indent=1, ensure_ascii=False), encoding="utf-8")
        write_csv(list(store["statements"].values()), run_dir / f"{name}.csv")
        print(json.dumps({k: v for k, v in this_call.items() if k != "same_statement"},
                         ensure_ascii=False), f"-> {dest}")
        return 0
    if args.max_usd is None:
        ap.error("--max-usd is required for a run that calls the writer")
    from fivetag.llm import capped_caller
    from labeling.run import DEFAULT_MODELS, BudgetError
    from .endtoend import STATEMENT_MODEL
    from .skkni import load_units
    status = args.status or None
    if args.ids:
        chosen = [by_id[i] for i in args.ids]
    elif args.all:
        chosen = [c for c in comps if status_matches(c, status)]
    else:
        chosen = pick_sample(comps, args.sample or 20, args.seed, status)
    units = load_units()
    index = SkkniIndex(units)
    if args.skip_existing:
        before = len(chosen)
        chosen = [c for c in chosen if c["competency_id"] not in store["statements"]]
        print(f"skipping {before - len(chosen)} competencies already in {out_path.name}")
    call = capped_caller(STATEMENT_MODEL, DEFAULT_MODELS[STATEMENT_MODEL], args.max_usd,
                         max_tokens=cfg.max_tokens, log_path=run_dir / f"{args.out}_llm_log.jsonl")
    # room for hidden reasoning before the short JSON answer
    confirm = capped_caller(args.confirm_model, DEFAULT_MODELS[args.confirm_model],
                            args.confirm_max_usd, max_tokens=cfg.confirm_max_tokens,
                            log_path=run_dir / f"{args.out}_confirm_log.jsonl")
    marker = capped_caller(args.mark_model, DEFAULT_MODELS[args.mark_model],
                           args.mark_max_usd, max_tokens=cfg.confirm_max_tokens,
                           log_path=run_dir / f"{args.out}_mark_log.jsonl")
    exact, loose = carried_entries(Path(args.carry_from), cfg) if args.carry_from else ({}, {})
    n_done = n_carried = n_carried_loose = n_remarked = 0
    to_writer: Counter = Counter()          # why a stored entry went back to the writer
    refusals: Counter = Counter()           # what the checker refused, attempt by attempt
    stopped = False
    # the most important first: when two write the same statement, the later one is asked
    # to name what tells it apart (EXP-038 (h))
    rank = priority_ranks(comps)
    chosen = sorted(chosen, key=lambda c: (rank.get(c["competency_id"], 10 ** 9),
                                           -c["n_postings"], c["competency_id"]))
    profs = {c["competency_id"]: qualifier_profile(c, rows[c["competency_id"]], cfg)
             for c in chosen if not is_fragment(c["statement"]["text"])}
    matches, lost = (match_carried(chosen, profs, exact, loose, args.carry_level, cfg)
                     if args.carry_from else ({}, {}))

    def write(c: dict, taken: Sequence[dict], known: dict | None = None) -> dict:
        cid = c["competency_id"]
        r = formulate_one(c, rows[cid], index, call, cfg, confirm=confirm, mark=marker,
                          taken=taken,
                          level_taken=(level_statements(c, store["statements"], by_id, cfg)
                                       if cfg.retry_same_statement else None),
                          known_marks=(known or {}).get("tanda"),
                          known_marks_origin=(known or {}).get("tanda_asal"))
        if not r.get("skipped"):
            r["masukan"] = input_fingerprint(profs[cid], choose_qualifiers(profs[cid], cfg))
        for att in r.get("attempts", []):
            refusals.update({problem_kind(p) for p in att.get("problems", [])})
        return r

    n_waiting = n_unwritten = 0
    for c in chosen:
        cid = c["competency_id"]
        resent: list[str] = list(lost.get(cid, []))
        if resent:
            to_writer[problem_kind(resent[0])] += 1
        fallback = None
        if cid in matches:
            old_entry, is_exact = matches[cid]
            prof = profs[cid]
            action, reasons, r = plan_carry(
                old_entry, is_exact, c, prof, choose_qualifiers(prof, cfg), rows[cid], cfg,
                {"run": Path(args.carry_from).name,
                 "competency_id": old_entry["competency_id"], "exact": is_exact})
            if action == "write":
                resent = reasons
                to_writer[problem_kind(reasons[0])] += 1
                # the carried entry stays until the writer has answered: a budget stop keeps
                # it, marked as waiting (the review of EXP-038)
                fallback = {**r, "dikirim_ulang": reasons}
            else:
                if action == "mark":
                    try:
                        r = remark(r, prof, marker, cfg)
                        n_remarked += 1
                    except BudgetError as exc:
                        print(f"marker stopped: {exc}; marks left as carried")
                store["statements"][cid] = r
                n_carried += 1
                n_carried_loose += 0 if is_exact else 1
                continue
        if stopped:
            # the writer's budget is spent: what was carried is kept, the rest waits; the free
            # carries of the competencies after this one still go on
            if fallback is not None:
                store["statements"][cid] = {**fallback, "penulisan_tertunda": "anggaran habis"}
                n_waiting += 1
            else:
                n_unwritten += 1
            continue
        taken = (taken_statements(c, store["statements"], by_id, cfg)
                 if cfg.tell_taken_statements else [])
        try:
            r = write(c, taken)
        except BudgetError as exc:
            print(f"stopped: {exc}; what was carried is kept, nothing more is written")
            stopped = True
            if fallback is not None:
                store["statements"][cid] = {**fallback, "penulisan_tertunda": "anggaran habis"}
                n_waiting += 1
            else:
                n_unwritten += 1
            continue
        if resent:
            r["dikirim_ulang"] = resent
        store["statements"][cid] = r
        n_done += 1
        _print_entry(r)
    # the researcher's rule (2026-11-22): one statement per competency on a level
    same = same_statement_marks(store["statements"], comps, cfg)
    n_rewritten_same = 0
    if args.rewrite_same and not stopped and same.get("groups"):
        chosen_ids = {c["competency_id"] for c in chosen}
        for g in same["groups"]:
            # the best ranked keeps its statement; the others are asked to name what tells
            # them apart, shown the statements of the group (and their own related ones)
            for x in g["competencies"][1:]:
                cid = x["competency_id"]
                if cid not in chosen_ids or cid not in store["statements"]:
                    continue
                c = by_id[cid]
                shown = [_taken_item(o["competency_id"], by_id[o["competency_id"]],
                                     store["statements"][o["competency_id"]])
                         for o in g["competencies"] if o["competency_id"] != cid
                         and (store["statements"].get(o["competency_id"]) or {}).get("accepted")]
                shown += [t for t in taken_statements(c, store["statements"], by_id, cfg)
                          if t["competency_id"] not in {s["competency_id"] for s in shown}]
                # its verdicts were judged on this evidence already: the marker is not asked
                # again for a rewrite (the review of EXP-038)
                stored = store["statements"][cid]
                try:
                    r = write(c, shown[:cfg.max_taken_statements],
                              known=stored if stored.get("tanda") is not None else None)
                except BudgetError as exc:
                    print(f"stopped: {exc}")
                    break
                if r.get("accepted"):
                    r["dikirim_ulang"] = ["pernyataan_sama"]
                    before = store["statements"][cid].get("pernyataan") or ""
                    store["statements"][cid] = r
                    n_rewritten_same += same_key(r["pernyataan"]) != same_key(before)
                _print_entry(r)
        same = same_statement_marks(store["statements"], comps, cfg)
    vals = list(store["statements"].values())
    this_call = {"version": FORMULATE_VERSION, "n": n_done, "n_carried": n_carried,
                 "n_carried_supporting_evidence_changed": n_carried_loose,
                 "carried_from": Path(args.carry_from).name if args.carry_from else None,
                 "n_sent_back_to_writer": dict(to_writer.most_common()),
                 "n_marked_again": n_remarked,
                 "n_rewritten_same_statement": n_rewritten_same,
                 # a budget stop: carried entries kept while they wait for the writer, and
                 # competencies left without an entry
                 "stopped_by_budget": stopped, "n_waiting_for_the_writer": n_waiting,
                 "n_left_unwritten": n_unwritten,
                 # attempt by attempt; 'pernyataan sama dengan kandidat lain (h)' counts the
                 # answers asked again because they repeated another candidate's statement
                 "refusals_by_kind": dict(refusals.most_common()),
                 "offer": offer_effects(list(profs.values()), cfg),
                 "same_statement": {k: same.get(k) for k in ("n_statements", "n_candidates")},
                 "spent_usd_estimate": round(call.spent(), 6), "n_calls": call.n_calls,
                 "confirm_spent_usd_estimate": round(confirm.spent(), 6),
                 "confirm_n_calls": confirm.n_calls,
                 "mark_spent_usd_estimate": round(marker.spent(), 6), "mark_n_calls": marker.n_calls}
    old = store.get("info") or {}
    # earlier notes on the file (its samples) are kept; every run into it is listed
    store["info"] = {**old, **run_settings(cfg),
                     "model": STATEMENT_MODEL, "confirm_model": args.confirm_model,
                     "mark_model": args.mark_model,
                     "n_skkni_units": len(units),
                     "skkni_documents": sorted({u.get("source", "") for u in units}),
                     "n_statements": len(vals), "n_accepted": sum(v["accepted"] for v in vals),
                     "report": formulate_report(store["statements"], comps, cfg),
                     "same_statement": same,
                     "this_call": this_call, "calls": list(old.get("calls", [])) + [this_call]}
    out_path.write_text(json.dumps(store, indent=1, ensure_ascii=False), encoding="utf-8")
    write_csv(vals, run_dir / f"{args.out}.csv")
    print(json.dumps(store["info"]["this_call"]), f"-> {out_path}")
    return 0


def write_csv(vals: Sequence[dict], path: Path) -> None:
    """The statements as a table for Excel, most demanded first."""
    import csv
    with Path(path).open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["competency_id", "level", "n_postings", "pernyataan", "statement_en",
                    "sumber_rumusan", "skkni_kode", "skkni_judul", "skkni_tahun", "hubungan",
                    "dikonfirmasi", "tingkat_judul_skkni", "kualifikasi", "flags",
                    "pernyataan_aturan"])
        for v in sorted(vals, key=lambda v: -v["n_postings"]):
            s = v.get("skkni") or {}
            w.writerow([v["competency_id"], v.get("code") or "", v["n_postings"],
                        v.get("pernyataan") or "", v.get("statement_en") or "",
                        v.get("sumber_rumusan") or "DITOLAK", s.get("kode") or "",
                        s.get("judul") or "", s.get("tahun") or "", s.get("hubungan") or "",
                        "" if "dikonfirmasi" not in s else ("ya" if s["dikonfirmasi"] else "tidak"),
                        s.get("kode_tingkat_judul") or "",
                        "; ".join(f"{q['text']} ({q.get('n_postings')})" for q in v.get("kualifikasi", [])),
                        "; ".join(v.get("flags", [])), v.get("pernyataan_aturan") or ""])


if __name__ == "__main__":
    raise SystemExit(main())
