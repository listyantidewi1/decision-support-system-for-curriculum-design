"""The configuration registry: every version, prompt, dictionary and threshold in one place.

The approved proposal requires it (§3.3.3): "Seluruh konfigurasi, versi model,
prompt, kamus, dan ambang didokumentasikan dalam registri konfigurasi agar
setiap hasil dapat direproduksi dan setiap klaim keterbaikan dapat diaudit."

The registry is GENERATED from the code, never typed by hand, so it cannot
drift from what actually runs:

    python -m governance.config_registry          # rewrite docs/CONFIG_REGISTRY.md
    python -m governance.config_registry --check  # fail if the document is out of date

`tests/test_config_registry.py` runs the check, so changing a threshold without
regenerating the registry fails the suite.

Every entry carries a status, and the status is the point:

  registered      fixed in a registration document before data existed; changing
                  it is a new version of that rule
  decided         a decision of the researcher, recorded with its date
  by design       part of a definition (a version name, a seed, a hash)
  starting value  NOT yet agreed. It must be fixed, with the promotor or the
                  experts, before any confirmatory result or released profile
                  depends on it
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOC = REPO_ROOT / "docs" / "CONFIG_REGISTRY.md"
JSON_OUT = REPO_ROOT / "docs" / "config_registry.json"
REGISTERED, DECIDED, DESIGN, STARTING = "registered", "decided", "by design", "starting value"


def _row(area, name, value, status, where, note=""):
    return {"area": area, "name": name, "value": value if isinstance(value, str) else json.dumps(
        value, ensure_ascii=False, sort_keys=True), "status": status, "where": where, "note": note}


def collect() -> list[dict]:
    rows: list[dict] = []
    add = lambda *a, **k: rows.append(_row(*a, **k))                      # noqa: E731

    # ---- gold standard
    import gold_standard as GS
    from gold_standard import gate, iaa
    area = "Gold standard"
    add(area, "annotation guideline", GS.GUIDELINE_CODE, DECIDED, "gold_standard/__init__.py",
        "validated by three validators, 2026-11-18")
    add(area, "sample sizes (pilot / main / practice)", [GS.PILOT_N, GS.MAIN_N, GS.PRACTICE_N],
        REGISTERED, "docs/experiments/PREREG_gold_standard_size.md")
    add(area, "sampling seed", GS.SEED, DESIGN, "gold_standard/__init__.py")
    add(area, "pilot gate version", gate.RULE_VERSION, REGISTERED,
        "docs/experiments/PREREG_pilot_gate.md")
    add(area, "pilot gate: go at / stop below", [gate.GO_AT, gate.STOP_BELOW], REGISTERED,
        "docs/experiments/PREREG_pilot_gate.md")
    add(area, "pilot gate: minimum complete share", gate.MIN_COMPLETE_SHARE, REGISTERED,
        "docs/experiments/PREREG_pilot_gate.md")
    add(area, "train / dev / test split", "720 / 240 / 240, group-aware", REGISTERED,
        "docs/experiments/split_spec_v1.md")
    from gold_standard import seal as _seal
    add(area, "test opening rule", _seal.OPENING_RULE, REGISTERED,
        "docs/experiments/PREREG_test_opening.md",
        "registered 2026-12-16 with the researcher's approval, before any main annotation: the "
        "sealed test is opened once, for the selected configuration and the comparators "
        "declared beforehand; anything else is reported as not confirmatory")
    add(area, "test scoring rule", "strict span-F1, sealed denominator", REGISTERED,
        "docs/experiments/PREREG_test_scoring_rule.md")
    add(area, "bootstrap iterations / seed", [iaa.BOOTSTRAP_ITERS, iaa.BOOTSTRAP_SEED], DESIGN,
        "gold_standard/iaa.py")
    from gold_standard import spans
    add(area, "span-end rule (page, IAA, model-span verifier)", spans.TRIM_VERSION, DESIGN,
        "gold_standard/spans.py", "guideline rule 6.7; brackets and quotes added after the "
        "researcher's practice annotation, 2026-12-03 (EXP-053), before any real annotation")
    add(area, "interval level of every agreement figure", iaa.CI_CONFIDENCE, DESIGN,
        "gold_standard/iaa.py", "two-sided percentile bootstrap, resampling sentences")

    # enlargement order (enlargement-v2)
    from gold_standard import enlargement as EN
    from gold_standard import split as SP
    E = EN.DEFAULT
    prereg_en = "docs/experiments/PREREG_gold_enlargement_order.md"
    add(area, "enlargement rule version", EN.RULE_VERSION, REGISTERED, prereg_en,
        "narrows ENLARGE_R1 and the density rule of PREREG_gold_standard_size.md §4")
    add(area, "enlargement: test support a tag needs / lowest curable support",
        [E.min_test_support, E.lowest_curable_support], REGISTERED, prereg_en,
        "a tag projected at 60 to 119 is curable by the one doubling of the test part")
    add(area, "enlargement: early trigger only below this adjudicated pilot density",
        E.pilot_density_below, REGISTERED, prereg_en, "and only with a curable tag")
    add(area, "enlargement: total and test part before / after",
        [E.base_total, E.enlarged_total, E.base_test, E.enlarged_test], REGISTERED, prereg_en,
        "at most one enlargement")
    add(area, "enlargement: rule the splitter records (switch)", SP.ENLARGEMENT_RULE, REGISTERED,
        prereg_en, "v1 gives back ENLARGE_R1/ENLARGE_R2 of 2026-11-16")
    add(area, "enlargement: frozen registry entries (content SHA-256, first 16)",
        {k: v["content_sha256"][:16] for k, v in EN.registered_rules().items()
         if k.startswith("ENLARGE_V2")}, DESIGN,
        "gold_standard/split_registry.json", "written once on 2026-12-03, never rewritten")

    # Gate 2, the main sample's reliability (main-gate-v1)
    M = gate.MAIN_DEFAULT
    prereg_g2 = "docs/experiments/PREREG_gate2_reliability.md"
    add(area, "main gate version", gate.MAIN_RULE_VERSION, REGISTERED, prereg_g2)
    add(area, "main gate: lower / upper line as registered",
        [gate.MAIN_REGISTERED_LOWER, gate.MAIN_REGISTERED_UPPER], REGISTERED, prereg_g2,
        "may rise after the pilot's calibration, never fall")
    add(area, "main gate: lines in force", [M.lower_line, M.upper_line], REGISTERED, prereg_g2,
        f"{len(M.raises)} raise(s) recorded")
    add(area, "main gate: read on", f"lower bound of the {M.confidence:.0%} interval, "
        f"{M.bootstrap_resamples} resamples of {M.resample_unit}s", REGISTERED, prereg_g2)
    add(area, "main gate: deciding measures", [m for m, _ in gate.MAIN_MEASURES], REGISTERED,
        prereg_g2, "Fleiss kappa, Krippendorff alpha and span F1 printed beside, never deciding")
    add(area, "main gate: share judged by all three before reading", M.min_complete_share,
        REGISTERED, prereg_g2, "guideline §10.7")
    add(area, "main gate: monitoring batch (sentences)", M.batch_size, REGISTERED, prereg_g2,
        "a batch figure warns and never decides")
    add(area, "main gate: batch warning below (observed)", M.batch_warning, REGISTERED, prereg_g2,
        "follows the lower line unless set")
    add(area, "main gate: re-annotations allowed (weakest batch)", M.max_reannotations,
        REGISTERED, prereg_g2, "weakest = lowest observed value on a measure below the upper "
        "line; tie -> earlier batch")
    add(area, "main gate: per-tag reliability-limited flag",
        "observed token-level kappa of the tag below the upper line", REGISTERED, prereg_g2,
        "a tag nobody used (no kappa) is listed too")
    add(area, "main gate: an undefined lower bound reads as", M.undefined_reads_as, STARTING,
        "gold_standard/gate.py", "the registration names no verdict for it; NOT MET keeps "
        "Gerbang 2 from being met on a figure that does not exist")

    # ---- labelling
    import labeling
    from labeling import prompts
    from labeling.consensus import ConsensusConfig
    from labeling.run import DEFAULT_MODELS
    from labeling.verify import VerifyPolicy
    area = "LLM labelling"
    add(area, "labelling version", labeling.LABELING_VERSION, DESIGN, "labeling/__init__.py")
    from labeling import batch as _batch
    add(area, "batch service version (a switch, off by default)", _batch.BATCH_VERSION, DECIDED,
        "labeling/batch.py", "OpenRouter's batch service at about half the price, wanted by the "
        "researcher on 2026-12-16; not for the statement writer, whose calls depend on each "
        "other")
    add(area, "default prompt", prompts.DEFAULT_PROMPT_VERSION, DECIDED, "labeling/prompts.py",
        "v0 kept after EXP-006; the final prompt is chosen on the gold dev split")
    for v in prompts.PROMPT_VERSIONS:
        add(area, f"prompt {v} (SHA-256)", prompts.prompt_sha256(v), DESIGN, "labeling/prompts.py")
    add(area, "ensemble models and list prices (USD per million tokens)", DEFAULT_MODELS,
        STARTING, "labeling/run.py", "final models are registered before the test is opened")
    c = {f.name: f.default for f in dataclasses.fields(ConsensusConfig)
         if f.default is not dataclasses.MISSING}
    add(area, "span alignment threshold (IoU, unit)", [c["iou_threshold"], c["iou_unit"]], DESIGN,
        "labeling/consensus.py")
    add(area, "majority rule", "ceil(2n/3) of the configured models", DESIGN,
        "labeling/consensus.py")
    add(area, "accept two-of-three automatically", c["accept_majority"], DECIDED,
        "labeling/consensus.py", "off until checked on gold (2026-11-18)")
    add(area, "verifier policy",
        {f.name: f.default for f in dataclasses.fields(VerifyPolicy)}, DECIDED,
        "labeling/verify.py", "cross-label overlap allowed per guideline 6.9. Since labelling "
        "0.2.0 (2026-12-17, EXP-083) a span must be whole words, and an answer that lost every "
        "span is not counted as a valid empty answer")
    add(area, "span alignment: same label first", c["same_label_first"], DESIGN,
        "labeling/align.py", "overlapping spans of one tag are paired before spans of "
        "different tags (2026-12-17, EXP-083; False = 0.1)")

    # ---- extraction and typing
    import fivetag
    from fivetag import conflict_routing as CR
    from fivetag import e0_rules, gliner_adapter, lexicon, router, typing_d
    from fivetag.encoder import EncoderConfig
    area = "Extraction and typing"
    add(area, "fivetag version", fivetag.FIVETAG_VERSION, DESIGN, "fivetag/__init__.py")
    for v in ("v1", "v2", "v3", "v4", "v5"):
        if (lexicon.LEXICON_ROOT / v).is_dir():
            add(area, f"lexicon {v} (SHA-256)", lexicon.lexicon_sha256(lexicon.LEXICON_ROOT / v),
                DESIGN, f"fivetag/lexicons/{v}/")
    add(area, "default lexicon of fivetag (the project's dictionary)", lexicon.DEFAULT_VERSION,
        DECIDED, "fivetag/lexicon.py",
        "v5 by the researcher's decisions of 2026-12-11 (EXP-068): E0, D1, D2 and the router "
        "load it by default; it was v1 until then, and earlier numbers that name no version "
        "were made with v1 (load it by name to reproduce them)")
    import competency
    add(area, "lexicon of the competency chain", competency.CHAIN_LEXICON, DECIDED,
        "competency/__init__.py",
        "the same value as fivetag's default, read by the extractor of a run, the O*NET "
        "classes, the ESCO parent groups and the future weight's category links; runs up to "
        "e0_pool_all_v19 read v2 and v3")
    add(area, "E0 rules version", e0_rules.RULES_VERSION, DESIGN, "fivetag/e0_rules.py")
    add(area, "E0 rules v2: quality words a listed object may open with",
        f"{len(e0_rules.QUALITY_MODIFIERS)} words", STARTING, "fivetag/e0_rules.py",
        "the developer's list, its most frequent words taken from the words that ended the cut "
        "phrases of run e0_pool_all_v8 (EXP-035)")
    add(area, "E0 rules v3: the rules that follow the guideline where v2 departed from it",
        {f.name: f.default for f in dataclasses.fields(e0_rules.RulesConfig)}, DESIGN,
        "fivetag/e0_rules.py", "one switch per rule; all off gives e0-rules-v2 exactly "
        "(root-cause trace EXP-038; repairs EXP-040)")
    add(area, "E0 rules v3: rule-level word lists (SHA-256)", e0_rules.RULE_LISTS_SHA256, DESIGN,
        "fivetag/e0_rules.py", "the lists themselves are the developer's and are starting values")
    add(area, "E0 rules v3: words an object needs before a purpose clause / longest self-development object",
        [e0_rules.MIN_OBJECT_WORDS_BEFORE_PURPOSE, e0_rules.MAX_SELF_DEV_OBJECT], STARTING,
        "fivetag/e0_rules.py")
    add(area, "E0 rule scores (dictionary / activity / head / verb / suffix)",
        [e0_rules.SCORE_DICT, e0_rules.SCORE_ACTIVITY, e0_rules.SCORE_HEAD, e0_rules.SCORE_VERB,
         e0_rules.SCORE_SUFFIX], STARTING, "fivetag/e0_rules.py",
        "fixed confidences, not probabilities; the router reads them")
    e = {f.name: f.default for f in dataclasses.fields(EncoderConfig)}
    add(area, "E1/E2 encoder defaults", e, STARTING, "fivetag/encoder.py",
        "20 epochs after EXP-015; the epoch count for the real gold is chosen on dev")
    from fivetag import neighbours as _nb, warmup as _wu
    add(area, "E1 with neighbours: k, weight, temperature",
        [_nb.NeighbourConfig().k, _nb.NeighbourConfig().weight, _nb.NeighbourConfig().temperature],
        STARTING, "fivetag/neighbours.py", f"{_nb.NEIGHBOURS_VERSION}; to be chosen on dev")
    add(area, "warm-up data: shared words that leave a unit out", _wu.SHARED_WORDS,
        STARTING, "fivetag/warmup.py", f"{_wu.WARMUP_VERSION}; {_wu.SOURCE}")
    add(area, "E3 GLiNER model / threshold / labels",
        [gliner_adapter.DEFAULT_MODEL, 0.5, gliner_adapter.LABELS_VERSION], STARTING,
        "fivetag/gliner_adapter.py")
    add(area, "typing version", typing_d.TYPING_VERSION, DESIGN, "fivetag/typing_d.py")
    add(area, "D2 fuzzy threshold / minimum length / cue window",
        [typing_d.FUZZY_THRESHOLD, typing_d.FUZZY_MIN_LENGTH, typing_d.CUE_WINDOW], STARTING,
        "fivetag/typing_d.py", "the proposal calls for a frozen threshold: freeze it on dev")
    add(area, "D1/D2: shortest acronym built from the initials of a dictionary term",
        typing_d.ACRONYM_MIN_LENGTH, STARTING, "fivetag/typing_d.py",
        "typing-v2 (2026-12-17, EXP-083): agreements of D1 and D2 that rest on the same "
        "dictionary entry are counted apart; they are not independent evidence")
    import inspect
    from fivetag import llm as _llm
    rt = {k: p.default for k, p in inspect.signature(_llm.Retriever.__init__).parameters.items()
          if p.default is not inspect.Parameter.empty}
    add(area, "E5 example search", {"version": _llm.RETRIEVER_VERSION,
                                    **{k: v for k, v in rt.items() if k != "ngram"}}, STARTING,
        "fivetag/llm.py", "examples come from rows marked 'train' only, unless a stand-in pool "
        "is named; a least similarity, no near copy of the sentence, none of its own posting "
        "group (2026-12-17, EXP-083). The two similarity values are the developer's")
    r = {f.name: f.default for f in dataclasses.fields(router.RouterConfig)}
    add(area, "E6 router readings (one switch each; all False = router-v1)", {k: r[k] for k in (
        "fixed_scores_are_no_confidence", "compounds_are_one_mention", "names_need_context",
        "verify_llm_answer")}, STARTING, "fivetag/router.py", "2026-12-17, EXP-083")
    add(area, "E6 router thresholds", {k: r[k] for k in (
        "uncertain_low", "uncertain_high", "disagreement_iou", "complex_min_conjunctions",
        "merge")}, STARTING, "fivetag/router.py", "to be tuned on the dev split")
    add(area, "E6 router version", router.ROUTER_VERSION, DESIGN, "fivetag/router.py")
    add(area, "D1/D2 conflict routing version", CR.ROUTING_VERSION, REGISTERED,
        "docs/experiments/PREREG_d3_conflict_routing.md")
    add(area, "conflict routing: high-risk statuses", list(CR.HIGH_RISK_STATUSES), REGISTERED,
        "docs/experiments/PREREG_d3_conflict_routing.md")
    add(area, "conflict routing: audit sample size / seed", [CR.AUDIT_SAMPLE_N, CR.AUDIT_SEED],
        REGISTERED, "docs/experiments/PREREG_d3_conflict_routing.md")
    add(area, "adjudicator acceptance: accept at / borderline at (lower bound)",
        [CR.ACCEPT_LOWER_BOUND, CR.BORDERLINE_LOWER_BOUND], REGISTERED,
        "docs/experiments/PREREG_d3_conflict_routing.md", "agreed by the promotor, 2026-11-19")
    add(area, "adjudicator model", "not registered (provisional: qwen/qwen3.8-flash)", STARTING,
        "docs/experiments/EXPERIMENT_LOG.md", "EXP-020; confirm on pilot gold")

    # ---- competency
    import competency
    from competency import coverage, delta, endtoend, mapping, profile, statement, temporal
    from competency.contract import ContractConfig
    from competency.grouping import GroupingConfig
    area = "Competency layers"
    add(area, "competency version", competency.COMPETENCY_VERSION, DESIGN, "competency/__init__.py")
    add(area, "roles of the five tags",
        "competencies are built from SH only; TT attached by shared sentence; SS and WB "
        "attached by shared postings, with share and lift",
        DECIDED, "competency/__init__.py", "the researcher, 2026-11-19")
    add(area, "what a competency is",
        "an operational verb (placed on the taxonomy by the verb table) plus the knowledge it "
        "acts on; the statement names no tool", DECIDED, "competency/structure.py",
        "the researcher, 2026-11-20")
    from competency import structure, termmap
    s = {f.name: f.default for f in dataclasses.fields(structure.StructureConfig)}
    add(area, "how the knowledge of a competency is read from its phrases",
        {k: v for k, v in s.items() if k != "version"}, STARTING, "competency/structure.py",
        "the shared head of the objects; a word-order rule, no part-of-speech tagger")
    add(area, "KNOWLEDGE-tagged terms asked for in the same postings",
        "listed beside a competency as other knowledge, with share and lift", STARTING,
        "competency/__init__.py", "the developer's reading; shown, never part of the statement")
    add(area, "cognitive level of a competency",
        "read from the verbs the postings use (C1-C6); never from a default verb supplied by "
        "the method; phrases without a verb form a competency with no level",
        DECIDED, "competency/structure.py",
        "the researcher's correction, 2026-11-20; a test holds it")
    m = {f.name: f.default for f in dataclasses.fields(termmap.TermMapConfig)}
    add(area, "cluster map of knowledge and technology",
        {k: v for k, v in m.items() if k != "version"}, STARTING, "competency/termmap.py",
        "the number of clusters is a setting, not a discovery")
    add(area, "cluster map version", termmap.TERMMAP_VERSION, DESIGN, "competency/termmap.py")
    add(area, "role of the KKNI level",
        "information for the reader only; never part of the status or the order",
        DECIDED, "competency/contract.py", "the researcher, 2026-11-19; a test holds it")
    add(area, "grounding check for generator statements",
        "the generator's own evidence filter, not the lexical share", STARTING,
        "competency/contract.py", "the developer's choice; see EXP-026")
    g = {f.name: f.default for f in dataclasses.fields(GroupingConfig)}
    from competency import grouping as _grouping, qualifiers as _qualifiers
    from competency import structure as _line_join
    add(area, "grouping version", _grouping.GROUPING_VERSION, DESIGN, "competency/grouping.py",
        "v2: catch-all families are detected and split by the work they name; families that "
        "are the same work (other tools, other language) are merged (the researcher, 2026-11-22)")
    add(area, "grouping version with the steady first stage (a switch, off by default)",
        _grouping.GROUPING_VERSION_STEADY, DESIGN, "competency/grouping.py",
        "v2.4 with `steady_first_stage` on: no family is cut by a count; each frequent phrase "
        "the density clustering leaves over starts as a family of its own (EXP-073, after the "
        "stability check EXP-072). Built at the researcher's word of 2026-12-12; whether a run "
        "uses it is her decision, because it changes the demand figures")
    add(area, "grouping version with the steady first stage and both work rules",
        _grouping.GROUPING_VERSION_WORK, DESIGN, "competency/grouping.py",
        "v2.5 with `attach_rare_by_work` (a hard-skill phrase in no family joins the family "
        "whose main work it names) and `verbs_of_one_process_are_one_word` (verbs of one "
        "cognitive process count as one word in the same-work merge) on; each is a switch of "
        "its own and a partial combination is named by its switches (EXP-075). Built at the "
        "researcher's word of 2026-12-13")
    add(area, "line join version (a switch, off by default)", _line_join.LINE_JOIN_VERSION,
        DESIGN, "competency/structure.py",
        "`rare_phrase_joins_its_line` (EXP-077), the stricter form of `attach_rare_by_work`: "
        "a hard-skill phrase in no family joins the line whose verb and object it writes, "
        "counts on that line only, and a join that would change a statement is undone. Its "
        "pass mark was written before the trial run; whether a run uses it is her decision")
    add(area, "grouping: switches added after v2.4 (defaults)",
        {name: g[name] for name in _grouping.LATER_SWITCHES}, DESIGN, "competency/grouping.py",
        "a run records the ones it used in report.json (grouping.later_switches); a "
        "stability rerun reads them from there")
    add(area, "grouping v2: word lists of the work reader (SHA-256)",
        _grouping.word_lists_sha256()[:16], STARTING, "competency/grouping.py",
        "general nouns, vague words, quality words, verbs that name specific work, "
        "Indonesian-English heads: the developer's lists")
    add(area, "qualifier reader version", _qualifiers.QUALIFIERS_VERSION, DESIGN,
        "competency/qualifiers.py", "v2: a standard counts only when it governs the phrase, "
        "not as a neighbouring list item; qualities pooled by ISO/IEC 25010 characteristic. "
        "v3: a quality counts only in the phrase or its own list item. v4: and only when "
        "said of the competency's own object (EXP-043)")
    add(area, "qualifier reader settings",
        {f.name: f.default for f in dataclasses.fields(_qualifiers.QualifierConfig)
         if f.name != "version"}, STARTING, "competency/qualifiers.py")
    add(area, "rule statement method", statement.RULE_METHOD, DESIGN, "competency/statement.py")
    add(area, "phrase reader settings",
        {f.name: f.default for f in dataclasses.fields(statement.ReadingConfig)}, STARTING,
        "competency/statement.py", "the switches of the structure repair (EXP-040)")
    add(area, "grouping settings", g, STARTING, "competency/grouping.py",
        "cohesion floor carried over from the pre-approval clusterer")
    add(area, "verb table", statement.VERB_TABLE_VERSION, STARTING,
        "competency/verbs/bloom_verbs_v2.tsv",
        f"{len(statement.VERB_INFO)} verbs with their sources in competency/verbs/SOURCES.md; "
        "no expert review yet")
    add(area, "verb table hash (sha256)", statement.verb_table_sha256(), DESIGN,
        "competency/verbs/bloom_verbs_v2.tsv")
    add(area, "nouns made from a verb", statement.NOMINALS_VERSION, STARTING,
        "competency/verbs/deverbal_nouns_v1.tsv",
        f"{len(statement.NOMINALS)} nouns ('development' = develop); the developer's list, "
        "unreviewed. A phrase that names its work with one of them takes the verb's level "
        "(the researcher's correction, 2026-11-20)")
    add(area, "verbs that only say 'do it'", sorted(statement.LIGHT_VERBS), STARTING,
        "competency/statement.py", "in 'perform code reviews' the work is the noun's verb")
    from competency import smoothing
    from governance import zoning
    z = {f.name: f.default for f in dataclasses.fields(zoning.ZoningConfig)}
    add(area, "sentence filter: duty and requirement sentences only",
        {k: v for k, v in z.items() if k != "version"}, STARTING, "governance/zoning.py",
        "weak labels from section headers plus a classifier; not validated against people; "
        "the cut-off 0.5 was set from the developer's reading of 64 sentences (EXP-030); "
        "zoning-v3 (2026-12-17, EXP-083): a 'label: value' line heads no section "
        "(value_line_heads_a_section; --zoning-v2 reproduces the runs up to v20)")
    add(area, "sentence filter version", zoning.ZONING_VERSION, DESIGN, "governance/zoning.py")
    add(area, "sentence filter v2: content rules for employer and admin text without a header",
        [r.name for r in zoning.CONTENT_RULES], STARTING, "governance/zoning.py",
        "linguistic patterns, English and Indonesian; a stated duty or requirement of the "
        "candidate spares a sentence; precision read by the developer's agents on samples, not "
        "validated against people (EXP-040)")
    add(area, "intervals, pooled level mix, rank ranges", smoothing.SMOOTHING_VERSION, DESIGN,
        "competency/smoothing.py",
        f"{smoothing.BOOTSTRAP_ROUNDS} bootstrap rounds, seed {smoothing.BOOTSTRAP_SEED}; the "
        "strength of the pooling is estimated from the data")
    from competency import formulate, qualifiers, skkni
    add(area, "SKKNI parser", skkni.PARSER_VERSION, DESIGN, "competency/skkni.py",
        "every SKKNI PDF in DATA/master_skkni, whatever its year")
    add(area, "how a competency statement is formulated",
        "like an SKKNI unit title: an operational verb on the competency's level, the specific "
        "object of work, and the standard, quality and outcome its postings ask for; no tool "
        "names. The competencies come from the postings, not from SKKNI",
        DECIDED, "competency/formulate.py",
        "the promotors' definition and the researcher's correction, 2026-11-20")
    add(area, "SKKNI wording in a statement",
        "used when a competency IS an SKKNI unit; only when the SKKNI title's verb is on the "
        "competency's level (otherwise both levels are shown)", STARTING,
        "competency/formulate.py",
        "the researcher: 'you might use the SKKNI wordings'; the level condition is the developer's")
    add(area, "a 'same as SKKNI' decision needs a second model",
        "the writer's 'sama' stands only when a second model, shown the competency and that one "
        "unit and nothing the writer decided, also says 'sama'; otherwise it becomes 'sebagian' "
        "and the market's statement is kept", STARTING, "competency/formulate.py",
        "the developer's rule: the writer alone was wrong in 4 of its 10 'sama' calls on the "
        "development sample (EXP-032)")
    add(area, "second model for the 'same as SKKNI' decision", formulate.CONFIRM_MODEL, STARTING,
        "competency/formulate.py", "another family than the writer (GPT) and than the reference "
        "judges (Claude); one definition of 'sama' is shared by both prompts")
    add(area, "a statement names the standard or quality its postings ask for",
        "a qualifier that fits the object is written (the most frequent, at most two); when "
        "none fits, the writer must say why", DECIDED, "competency/formulate.py",
        "the researcher, 2026-11-21 (the writer had left one out in 8 of 19 held-out cases, EXP-032)")
    add(area, "competencies that are not work, or mix different works, are marked",
        "marked, not left out; a mark changes no status", DECIDED, "competency/formulate.py",
        "the researcher, 2026-11-21")
    add(area, "what counts as 'not work' and as a 'mixed family'",
        "a focused second model's judgement (MARK_SYSTEM: work behaviour, purpose clause, "
        "employer text, benefit, call to apply, self-development, non-software task, cut phrase; "
        "a family whose most frequent object covers only a small part of its postings)", STARTING,
        "competency/formulate.py", "the developer's wording of the reviewers' categories (EXP-032)")
    add(area, "model that marks", formulate.MARK_MODEL, STARTING, "competency/formulate.py",
        "a focused call, shown only the evidence; in a dry run the writer, asked to mark as a "
        "sixth task, missed a case its own prompt named (EXP-034)")
    add(area, "'kalimat berulang' mark (one employer's text)",
        {"distinct sentences per posting at most": formulate.FormulateConfig.repeated_sentence_ratio,
         "with at least postings": formulate.FormulateConfig.repeated_sentence_min_postings},
        STARTING, "competency/formulate.py",
        "on e0_pool_all_v8 the 10 review candidates at or below 0.3 were all employer text (EXP-034)")
    add(area, "statements too general to be a competency are marked, hidden and listed",
        "marked 'terlalu umum', kept out of the default public list, listed as general duties "
        "for the experts to elaborate; never dropped", DECIDED, 
        "dashboard_v3/common.py", "the researcher, 2026-11-21 (draft 8: 'too broad'; "
        "'kompetensi yang penting tidak boleh dibuang')")
    import hashlib
    _tg = {"empty nouns": sorted(formulate.EMPTY_OBJECTS),
           "category nouns": sorted(formulate.CATEGORY_OBJECTS),
           "verbs naming specific work": sorted(formulate.SPECIFIC_VERBS),
           "plain modifiers": sorted(formulate.PLAIN_MODIFIERS),
           "vague modifiers": sorted(formulate.VAGUE_MODIFIERS)}
    add(area, "what counts as 'terlalu umum' (word lists)",
        {**{k: len(v) for k, v in _tg.items()},
         "sha256": hashlib.sha256(json.dumps(_tg, sort_keys=True).encode()).hexdigest()[:16]},
        STARTING, "competency/formulate.py",
        "the developer's lists, revised four times on 2026-11-21; read on the written Indonesian "
        "statement head first (EXP-037)")
    fc = {f.name: f.default for f in dataclasses.fields(formulate.FormulateConfig)}
    add(area, "when a standard, quality or outcome enters a statement",
        {k: v for k, v in fc.items() if k != "version"}, STARTING, "competency/formulate.py")
    add(area, "statement formulation version", formulate.FORMULATE_VERSION, DESIGN,
        "competency/formulate.py")
    add(area, "statement writer model", endtoend.STATEMENT_MODEL, STARTING,
        "competency/formulate.py", "checked by the module's own checker; EXP-032")
    add(area, "quality words and their ISO/IEC 25010 characteristic",
        f"{len(qualifiers.QUALITY_TERMS)} words", STARTING, "competency/qualifiers.py",
        "the developer's mapping; check the standard before citing")
    add(area, "named practices and standards read from postings",
        [n for n, _ in qualifiers.NAMED_STANDARDS], STARTING, "competency/qualifiers.py")
    from competency import structure as _structure
    add(area, "families that give the same statement on the same level are merged",
        f"only through a statement that names specific work; {len(_structure.GENERIC_NOUNS)} "
        "general nouns ('solutions', 'applications', 'issues') link nothing", STARTING,
        "competency/structure.py", "the developer's rule (EXP-033)")
    add(area, "a statement cut before its object is held back",
        "'statement_is_a_fragment' blocks the status kandidat tinjauan and is not formulated",
        STARTING, "competency/statement.py", "the developer's rule (EXP-033)")
    add(area, "one competency per cognitive level of a group",
        "a group (family) is split by the level of its verbs; each level is a competency with "
        "its own statement and its own number of postings", DECIDED, "competency/structure.py",
        "the researcher, 2026-11-20")
    add(area, "grounding measure", statement.GROUNDING_VERSION, DESIGN, "competency/statement.py")
    add(area, "technologies an LLM statement may name",
        statement.MAX_TECHNOLOGIES_IN_STATEMENT, STARTING, "competency/statement.py",
        "the short LLM writer of EXP-019 only; out of step with the decision that a "
        "statement names no tool, and superseded by the earlier generator")
    k = {f.name: f.default for f in dataclasses.fields(ContractConfig)}
    add(area, "contract: minimum postings / minimum grounding",
        [k["min_postings"], k["min_grounding"]], STARTING, "competency/contract.py",
        "to be agreed with the promotor before any release")
    add(area, "contract version", k["version"], DESIGN, "competency/contract.py",
        "v2: a general duty is held back from the review candidates; v3: 'kandidat "
        "tinjauan' needs a valid corpus; v4 (2026-12-16, the researcher; EXP-080): no matching "
        "okupasi no longer holds a competency back from the working list, it blocks the "
        "formal step only (Tabel 3.8)")
    add(area, "an okupasi match is needed for the working list",
        k["okupasi_needed_for_the_working_list"], DECIDED, "competency/contract.py",
        "True gives contract-v3 back")
    add(area, "'kandidat tinjauan' needs a valid corpus (Tabel 3.8 of the proposal)",
        {"candidate_needs_a_valid_corpus": k["candidate_needs_a_valid_corpus"]}, DECIDED,
        "competency/contract.py",
        "the researcher, 2026-12-03, after the audit of EXP-051: until she declares the "
        "corpus valid, a competency nothing blocks is 'eksploratif' with the sub-label "
        "'memenuhi syarat lain, menunggu korpus valid' (status eksploratif_menunggu_korpus)")
    from competency import strata as _strata
    add(area, "demand per country group beside the pooled figure", _strata.STRATA_VERSION,
        DECIDED, "competency/strata.py",
        "the researcher, 2026-12-03: separate Indonesian figures (share of the group's own "
        "postings, 95% Wilson interval); no minimum of Indonesian evidence is set and no "
        "status depends on it")
    add(area, "a community-defined okupasi counts as mapped and is labelled as such",
        {"community_okupasi_counts": True}, DECIDED, "dashboard_v3/common.py",
        "the researcher, 2026-12-03 (\"Yes, but label them as such\"): shown as 'resmi' or "
        "'komunitas' beside each okupasi")
    add(area, "a general duty no tool places is held back from the review candidates",
        {"hold_back_general_duties": k["hold_back_general_duties"]}, DECIDED,
        "competency/contract.py",
        "the researcher, 2026-11-23 (\"move them out\"): listed as a general duty for the "
        "experts, never dropped; a general object of which the postings state a quality "
        "stays a competency (her second answer of that day)")
    add(area, "share of its postings from which a quality enters a statement",
        formulate.FormulateConfig().quality_min_share, STARTING, "competency/formulate.py",
        "the researcher left the value to the developer, 2026-11-23; two reviewers "
        "questioned qualities written from 6% to 8% and none from 12% up (EXP-043, EXP-044)")
    add(area, "KKNI step", mapping.KKNI_STEP_VERSION, STARTING, "competency/mapping.py",
        "confident on 1 of 445 statements (EXP-024); needs another method")
    v = {f.name: f.default for f in dataclasses.fields(coverage.CoverageConfig)}
    add(area, "coverage thresholds (partial / covered)", [v["partial_at"], v["covered_at"]],
        STARTING, "competency/coverage.py", "not calibrated against expert judgement")
    add(area, "coverage audit version", v["version"], DESIGN, "competency/coverage.py",
        "coverage-v2 lets a second official reference stand beside SKKNI; with its two "
        "switches at their defaults every figure is the one coverage-v1 gave (a test holds it)")
    add(area, "coverage audit: text compared and unit of matching (defaults, as for SKKNI)",
        {"text_source": v["text_source"], "match_on": v["match_on"],
         "capability_rule": v["capability_rule"],
         "update_input_from": v["update_input_from"]}, STARTING,
        "competency/coverage.py",
        "'rule' = the rule statement and its five most frequent phrases; 'element' = the "
        "whole text of a reference unit. The SKKNI audit of a run uses these, so SKKNI is "
        "audited as in coverage-v1: any uncovered competency of the working list (today all "
        "'eksploratif_menunggu_korpus') is proposed as 'masukan pembaruan'. The CP audit "
        "does not do that (see below); whether SKKNI should follow is open for the researcher")
    # ---- the second official reference: Spektrum Keahlian with the national CP (2026-12-03)
    from competency import reference as _reference
    from competency import reference_coverage as _refcov
    _ref, _ref_problems = _reference.read()
    _ref_ok = _ref is not None and _ref.verified
    _ref_note = ("checked by the researcher against the PDF" if _ref_ok else
                 "keyed by the developer's agent from the PDF text, NOT yet checked by the "
                 "researcher: every row carries verified: false, an engineering run may use it "
                 "only when asked by name, and a profile for release refuses it; see "
                 "DATA/spektrum_keahlian/reference_v1/SOURCES.md")
    _ref_hash = _reference.reference_sha256()
    add(area, "official reference Spektrum Keahlian + Capaian Pembelajaran: version",
        _reference.REFERENCE_VERSION, DESIGN, "competency/reference.py",
        "the decree on the Spektrum is a table of names (it places a competency); the unit of "
        "comparison is the CP element. A newer CP edition is a new reference version")
    add(area, "official reference Spektrum/CP: editions",
        {} if _ref is None else {k: f"{s.get('number')} ({s.get('date')})"
                                 for k, s in _ref.sources.items()},
        DESIGN if _ref_ok else STARTING, "DATA/spektrum_keahlian/reference_v1/SOURCES.md",
        "the decree numbers and dates as the documents print them; " + _ref_note)
    add(area, "official reference Spektrum/CP: index file (SHA-256)",
        _ref_hash[_reference.INDEX_FILE], DESIGN if _ref_ok else STARTING,
        "DATA/spektrum_keahlian/reference_v1/spektrum_ti.json",
        "bidang Teknologi Informasi of Kepmen 244/M/2024, Lampiran I; " + _ref_note)
    add(area, "official reference Spektrum/CP: units file (SHA-256)",
        _ref_hash[_reference.UNITS_FILE], DESIGN if _ref_ok else STARTING,
        "DATA/spektrum_keahlian/reference_v1/cp_units.json",
        "one unit per CP element of the three subjects the researcher named; " + _ref_note)
    add(area, "official reference Spektrum/CP: entries checked by a person",
        {"verified": bool(_ref_ok),
         "unchecked_entries": None if _ref is None else len(_ref.unverified_rows),
         "problems": len(_ref_problems)}, DESIGN, "competency/reference.py",
        "the loader fails closed: a structural problem or an unchecked entry stops it; "
        "allow_unverified is the engineering path and labels its output "
        f"'{_reference.UNVERIFIED_LABEL}'")
    rc = {f.name: f.default for f in dataclasses.fields(_refcov.ReferenceCoverageConfig)}
    add(area, "coverage against Spektrum/CP: version", rc["version"], DESIGN,
        "competency/reference_coverage.py",
        "a side file beside a finished run (coverage_spektrum_cp.json), carried into the "
        "profile; no status of the contract and no order reads it; KKNI plays no part")
    add(area, "coverage against Spektrum/CP: scope",
        {"konsentrasi_scope": list(rc["konsentrasi_scope"]),
         "include_programme_basics": rc["include_programme_basics"]}, STARTING,
        "competency/reference_coverage.py",
        "Rekayasa Perangkat Lunak and Pengembangan Gim (proposal 1.4) with the Fase E subject "
        "of their programme; the other konsentrasi of Teknologi Informasi are in the index "
        "only. The developer's recommended default: the researcher has not yet decided it")
    add(area, "coverage against Spektrum/CP: text compared and unit of matching",
        {k: rc[k] for k in ("text_source", "match_on", "segment_rule", "use_element_title",
                            "use_element_description")}, STARTING,
        "competency/reference_coverage.py",
        "the accepted Indonesian statement where a competency has one, else the coverage-v1 "
        "text; the best part of an element's outcome, cut at sentences and semicolons "
        "(segments-v1) and, by segments-v2, before every further clause a verb opens. The "
        "element's title is an ablation only since reference-coverage-v2 (an independent "
        "review found it carried 53 of the 66 'tercakup jelas' of the first rehearsal). On "
        "run e0_pool_all_v17 the proposed statuses change strongly with each of these "
        "switches, so none of them is settled before experts have scored a sample")
    from competency.statement import VERB_TABLE_VERSION as _verbs
    add(area, "coverage against Spektrum/CP: 'tercakup jelas' and placement only on a part "
              "that states a capability",
        {"capability_rule": rc["capability_rule"], "rule": coverage.CAPABILITY_RULE,
         "verb_table": _verbs}, STARTING, "competency/coverage.py",
        "capability-part-v2: a part states a capability when it holds a verb of the verb "
        "table with its object; only a part of the outcome can. A title or a verbless part "
        "gives at most 'tercakup sebagian' and places nothing, and the reference view counts "
        "the competencies near an element only through such a part apart. The developer's "
        "repair after the review of 2026-12-03; the researcher has not decided it")
    add(area, "coverage against Spektrum/CP: uncovered competencies proposed as 'masukan "
              "pembaruan'",
        {"update_input_from": rc["update_input_from"]}, STARTING, "competency/coverage.py",
        "only a competency at 'kandidat tinjauan' or higher (evidence the contract calls "
        "strong, Tabel 3.8); an uncovered competency below that is 'belum tercakup', and "
        "whether it is input for revising the national CP is the expert's judgement (sheet "
        "C-2, item M5). The developer's repair after the review of 2026-12-03; until the "
        "researcher declares the corpus valid no competency is proposed as 'masukan "
        "pembaruan' of the CP")
    add(area, "coverage against Spektrum/CP thresholds (partial / covered)",
        [rc["partial_at"], rc["covered_at"]], STARTING, "competency/reference_coverage.py",
        "the same starting values as for SKKNI; not calibrated against expert judgement")
    add(area, "coverage against Spektrum/CP: reference view and delta against the national CP",
        {"reference_view": rc["reference_view"],
         "delta_against_reference": rc["delta_against_reference"]}, STARTING,
        "competency/reference_coverage.py",
        "per CP element: who reaches it, with postings pooled and per country group; an "
        "element nothing reaches is 'tidak terlihat pada lowongan', never obsolete. The delta "
        "against the national CP is OFF: the proposal ties a delta to the curriculum document "
        "analysed, so turning it on is the researcher's and the promotors' decision")
    t = {f.name: f.default for f in dataclasses.fields(temporal.TemporalConfig)}
    add(area, "time analysis settings", {x: t[x] for x in t if x not in (
        "thresholds_status", "version")}, STARTING, "competency/temporal.py",
        "the proposal requires expert validation of these. temporal-v3 (2026-12-17, EXP-083): "
        "sample standard deviation, no volatility from one window, only checked rows as prior")
    add(area, "time analysis version", temporal.TemporalConfig.version, DESIGN,
        "competency/temporal.py")
    add(area, "time analysis v2: the prior of the persistence weight and the direction cut",
        {"prior": "per item with its source, kept inside 0..1; not listed = no prior part",
         "parts stored": ["prevalence", "trend", "prior"],
         "direction_cut": t["direction_cut"]}, STARTING, "competency/temporal.py",
        "a run that passes no prior is numerically temporal-v1; the cut was a number inside "
        "the code until v2; the formula awaits expert validation (proposal 3.3.4). For a "
        "competency the three-part weight with the future relevance as its prior is computed "
        "after the run (competency.future) and REPORTED beside the weight of the run; no "
        "order reads it")
    # ---- future relevance from an external report, and the second order (2026-12-03)
    from competency import future as _future
    fu = {f.name: f.default for f in dataclasses.fields(_future.FutureConfig)}
    hashes = _future.reference_sha256()
    add(area, "future relevance version", fu["version"], STARTING, "competency/future.py",
        "member skills rebuilt from a run's evidence, matched to a versioned reference file, "
        "aggregated to the competency; a side file, no status depends on it")
    add(area, "future relevance: external prior file (SHA-256)",
        hashes[_future.PRIOR_FILE.name], STARTING, "competency/future/external_prior_v2.tsv",
        "the Future of Jobs Report 2027, Figure 3.6, net increase as printed (2026-12-17, EXP-082); "
        "no row checked by the researcher yet; see competency/future/SOURCES.md")
    add(area, "future relevance: concordance file (SHA-256)",
        hashes[_future.CONCORDANCE_FILE.name], STARTING, "competency/future/concordance_v2.tsv",
        "DRAFT: every link unreviewed; a link is a judgement the report did not make")
    add(area, "future relevance: match to the 2025 edition (SHA-256)",
        hashes[_future.EDITION_FILE.name], STARTING, "competency/future/edition_match_v1.tsv",
        "the developer's reading of old and new names, unchecked; a label and a sensitivity "
        "check (editions_must_agree, off), never a lift of its own")
    add(area, "future relevance: which parts of a competency are its member skills",
        list(fu["member_scopes"]), STARTING, "competency/future.py",
        "its own phrases and knowledge objects, and the tools and knowledge terms of the same "
        "sentence (the sentence rule of 2026-11-22); soft skills and terms that only share a "
        "posting are not members")
    add(area, "future relevance: aggregation and member floor",
        {k: fu[k] for k in ("aggregation", "min_member_share", "min_member_postings",
                            "mean_honours_floor", "floor_level")}, STARTING,
        "competency/future.py",
        "the proposal names the maximum and the prevalence-weighted mean and leaves the choice "
        "to development; both are stored. The mean is over ALL member skills (an unlisted "
        "member adds nothing); the mean over the listed members only is stored under its own "
        "name. The floor is the developer's: a share AND a number of postings, because the "
        "share alone is one or two postings in a small competency; under the mean a member "
        "below the floor adds nothing either (mean_honours_floor)")
    add(area, "future relevance: sources that may order", list(fu["sources_in_order"]), STARTING,
        "competency/future.py",
        "other reports are shown with their name and order nothing; a row without a published "
        "source is a suggestion and never orders")
    add(area, "future relevance: raise-only, matching and draft switches",
        {k: fu[k] for k in ("allow_lowering", "editions_must_agree", "use_category_links",
                            "use_embedding",
                            "match_compound_terms_inside", "checked_rows_only",
                            "lexicon_version")}, STARTING,
        "competency/future.py",
        "a declining row is a label; not listed = no value, never 0.5; embedding matching is "
        "not built; a term of two or more runs of letters or digits ('ci/cd') is found inside "
        "a key like a phrase of two words, a term of one run only as an exact key; "
        "checked_rows_only is ON: a row nobody compared with its report gives no lift, so the "
        "draft file lifts nothing, and an exercise on unchecked rows is written under another "
        "file name that no profile reads")
    add(area, "future relevance: rule for the score of a checked row", _future.FIGURE_RULE,
        STARTING, "competency/future.py",
        "the report's published figure in percent divided by 100; which figure is used is the "
        "researcher's decision; no row uses it yet")
    pr = {f.name: f.default for f in dataclasses.fields(delta.PriorityConfig)}
    add(area, "second order (priority-v2) version", pr["version"], STARTING,
        "competency/delta.py",
        "beside the first order, which stays the default: status, then demand combined with "
        "the future relevance, then postings. It holds two of the four components of proposal "
        "3.6.5 (and inside one run those two are one quantity); the grounding score and the "
        "ranking per class are open and belong to the class-aware ranking item")
    add(area, "second order (priority-v2): share of the future relevance and switches",
        {k: v for k, v in pr.items() if k != "version"}, STARTING, "competency/delta.py",
        "use_future off is the ablation 'tanpa future weight' (the demand order); the corpus "
        "trend enters only with use_trend on and adequate time data; the prior never enters "
        "one order twice (a test holds it)")
    # ---- the classes of Tabel 1.2 and the score per class of 3.6.5 (2026-12-04): side files
    # beside a run; the default order (status, then the persistence weight) is unchanged
    from competency import classes as _cls
    from competency import priority as _pri
    from competency import ranking_ablation as _rabl
    kc = {f.name: f.default for f in dataclasses.fields(_cls.ClassConfig)}
    add(area, "classes version", kc["version"], STARTING, "competency/classes.py",
        "four classes (teknis inti, proses rekayasa, pendukung, sinyal lain); a class is a label "
        "that changes no status and orders nothing by itself; in the pipeline behind --classes, "
        "off by default")
    _src = [t.source for t in _cls.load_terms()]
    _n_dev = sum(1 for s in _src if s == "DEV")
    _n_rend = sum(1 for s in _src if s.startswith("DEV:"))
    add(area, "classes: process term list (SHA-256, first 16)",
        _cls.file_sha256(_cls.TERMS_DIR / kc["terms_file"])[:16], STARTING,
        "competency/classes/process_terms_v1.tsv",
        f"DRAFT, unreviewed: of {len(_src)} rows, {len(_src) - _n_dev - _n_rend} quote the "
        f"proposal (2.7) or the national CP word for word (pages in "
        f"competency/classes/SOURCES.md), {_n_rend} are the developer's renderings and {_n_dev} "
        f"the developer's own readings; classes.json goes stale when this file changes")
    add(area, "classes: facets on / off", {"on": list(kc["facets_on"]),
                                           "off": list(kc["facets_off"])}, STARTING,
        "competency/classes.py",
        "the narrow process class of the 2026-12-02 design; testing, deployment and maintenance "
        "stay teknis inti (proposal 2.7 lists them among the technical competencies); every "
        "switch's effect is in classes.json")
    add(area, "classes: process share / mixed band from / verb window",
        [kc["min_share"], kc["mixed_band_low"], kc["verb_window"]], STARTING,
        "competency/classes.py", "share of a competency's postings naming an active term")
    add(area, "classes: single words never a term", f"{len(kc['ambiguous_words'])} words",
        DESIGN, "competency/classes.py",
        "'process', 'standard', 'project' and the like alone say nothing about the class; the "
        "loader refuses them as rows")
    add(area, "classes: general duty rule / supporting terms (tags, min postings, top n)",
        [kc["general_duty_rule"], list(kc["support_tags"]), kc["support_min_postings"],
         kc["support_top_n"]], STARTING, "competency/classes.py",
        "a general duty held back for that alone is sinyal lain; supporting skills are terms, "
        "never statements")
    kp = {f.name: f.default for f in dataclasses.fields(_pri.ClassPriorityConfig)}
    add(area, "priority per class version", kp["version"], STARTING, "competency/priority.py",
        "seven components of proposal 3.6.5, per class and status, beside the default order "
        "(delta.priority_order(order='class-priority-v1')); KKNI, tools and the class never "
        "enter; never tuned on C-4 answers (draft pre-registration in docs/experiments/drafts/)")
    add(area, "priority per class: form / adjust share / weights",
        [kp["form"], kp["adjust_share"], {c: round(w, 4) for c, w in kp["weights"]}], STARTING,
        "competency/priority.py",
        "demand_product = prevalence percentile x ((1-a) + a x weighted mean of the others); at "
        "a = 1.0 the plain product, in which the other components weigh as much as demand (not "
        "led by demand); form and a are one decision; both forms and model_only / with_experts "
        "are stored")
    add(area, "priority per class: country group / source basis / quality basis",
        [kp["country_group"], kp["source_basis"], kp["quality_basis"]], STARTING,
        "competency/priority.py",
        "prevalence is the share of the Indonesian postings (her decision of 2026-12-03 to give "
        "Indonesian figures apart); no minimum")
    add(area, "priority per class: grounding / coherence / future / expert acceptance bases",
        {"grounding": kp["grounding_basis"], "coherence": kp["coherence_basis"],
         "future": kp["future_basis"], "future_zero_sources": list(kp["future_zero_sources"]),
         "expert": kp["expert_basis"]}, STARTING, "competency/priority.py",
        "a future lift from no source, the hand-set Expert_consensus row or a model's suggestion "
        "counts 0, labelled saran_model (proposal 3.6.5); expert acceptance only in with_experts, "
        "no C-1 loader built")
    add(area, "priority per class: missing demand / tie rule",
        {"missing_demand": kp["missing_demand"], "neutral_demand": kp["neutral_demand"],
         "tie_break": list(kp["tie_break"])}, STARTING, "competency/priority.py",
        "a competency without its own prevalence in a cell that has it is unscored and placed "
        "after the scored ones of its status (never ranked on the others alone, never read as "
        "0); order: status, scored before unscored, score, postings, id")
    add(area, "priority per class: cells and constant components",
        {"classes_ranked": list(kp["classes_ranked"]), "drop_constant": kp["drop_constant_components"],
         "cell_by_okupasi": kp["cell_by_okupasi"], "okupasi_top_n": kp["okupasi_top_n"]},
        STARTING, "competency/priority.py",
        "percentiles inside class x status; a component the same for the whole cell is left out "
        "and named; a missing one is left out of that competency's score and flagged")
    ka = {f.name: f.default for f in dataclasses.fields(_rabl.AblationConfig)}
    add(area, "ranking ablation version", ka["version"], DESIGN, "competency/ranking_ablation.py",
        "leave one component out per class; inert components reported as inert, never as "
        "stable; NDCG@K and P@K only against a reference, which a synthetic file can never be "
        "beside a run")
    add(area, "ranking ablation: K / NDCG gain / P@K cut / reference format",
        [list(ka["ks"]), ka["gain"], ka["precision_cut"], _rabl.REFERENCE_FORMAT], STARTING,
        "competency/ranking_ablation.py", "K 10 and 20 as on sheet C-4; relevance 0-3")
    add(area, "ranking ablation: sensitivity variants",
        {"adjust_shares": list(ka["adjust_shares"]),
         "prevalence_weights": list(ka["prevalence_weights"]),
         "duplicate_rho": ka["duplicate_rho"]}, STARTING, "competency/ranking_ablation.py")
    add(area, "delta rule version", delta.DELTA_VERSION, DESIGN, "competency/delta.py",
        "'mengurangi penekanan' capped at eksploratif by the proposal")
    add(area, "profile: same-competency overlap (Jaccard)", profile.MATCH_JACCARD, STARTING,
        "competency/profile.py", "an identical statement pairs only when it is unique in both "
        "lists and a phrase is shared (since 2026-11-21, EXP-036 review)")
    from competency import robustness
    add(area, "robustness checks version", robustness.ROBUSTNESS_VERSION, DESIGN,
        "competency/robustness.py", "pairing by phrases and by evidence sentences; time check "
        "with the run's denominators and a no-change null (EXP-036)")
    from competency import stability as _stab
    add(area, "stability check version", _stab.STABILITY_VERSION, DESIGN,
        "competency/stability.py", "leave a small random part of the evidence out, rerun the "
        "chain, compare the grouping and the list with the base run; a leave-out of nothing "
        "must give the base run back (EXP-072). Sets no pass mark and no study fact")
    add(area, "stability check: what is left out (kind, share, seed)",
        {"kind": _stab.StabilityConfig.kind, "share": _stab.StabilityConfig.share,
         "seed": _stab.StabilityConfig.seed}, STARTING, "competency/stability.py",
        "0.002 is the size of the change between runs v19 and v20 (EXP-070); the minimum "
        "stability is the researcher's to register in advance (proposal, Tabel 3.14)")
    add(area, "stability check: top-K sizes", list(_stab.TOP_KS), STARTING,
        "competency/stability.py")
    from competency import stability_gate as _sgate
    prereg_ms = "docs/experiments/PREREG_minimum_stability.md"
    _ms = _sgate.MinimumStability()
    add(area, "minimum stability: rule", _sgate.RULE_ID, REGISTERED, prereg_ms,
        "registered 2026-12-13 with the researcher's approval, before any confirmatory run; "
        "the gate reports MET / NOT MET / NOT READY and never sets the study fact "
        "`stability_validated` (that stays a person's act)")
    add(area, "minimum stability: what is left out (kind, share, draws)",
        {"kind": _ms.kind, "share": _ms.share, "seeds": list(_ms.seeds)}, REGISTERED, prereg_ms)
    add(area, "minimum stability: list sizes judged (top K)", list(_ms.ks), REGISTERED,
        prereg_ms, "the top 10 is reported and not judged")
    add(area, "minimum stability: lines (mean Jaccard at each K, lowest single draw)",
        [_ms.min_mean_jaccard, _ms.min_draw_jaccard], REGISTERED, prereg_ms,
        "from Hennig (2007) as given in the documentation of fpc::clusterboot; never lowered "
        "after a run")
    from competency import outside as _outside
    add(area, "outside-the-list report version", _outside.OUTSIDE_VERSION, DESIGN,
        "competency/outside.py", "where every hard-skill unit and posting of a finished run "
        "ended up and why; side files beside the run that nothing in the chain reads "
        "(EXP-076, the researcher's request of 2026-12-13)")
    from dashboard_v3 import quadrant_view as _quad
    add(area, "demand and coverage map: version, distance called 'dekat garis'",
        [_quad.QUADRANT_VERSION, _quad.NEAR], STARTING, "dashboard_v3/quadrant_view.py",
        "a draft page for the operator (2026-12-18); the vertical line is the coverage audit's "
        "own `partial_at`, the horizontal line the median of what is drawn")
    add(area, "end-to-end models (extraction / statements)",
        [endtoend.EXTRACTION_MODEL, endtoend.STATEMENT_MODEL], STARTING, "competency/endtoend.py",
        "rehearsal choices, not registered")

    # ---- the expert review package (item "dacum" of the 2026-12-02 design; 2026-12-03)
    from competency import dacum as _dacum
    from competency import review_forms as _forms
    from competency import review_package as _package
    from competency import themes as _themes
    from governance import leak_check as _leak
    area = "Rating of written statements (a draft study)"
    from competency import statement_rating as _rating
    rc = dataclasses.asdict(_rating.RatingConfig())
    add(area, "rating form version", _rating.RATING_VERSION + " (not registered)", STARTING,
        "competency/statement_rating.py",
        "docs/experiments/drafts/DRAFT_PREREG_statement_rating.md; without a registration "
        "only a rehearsal can be built")
    add(area, "rating: proposed design", {a: list(b) if isinstance(b, tuple) else b
                                          for a, b in rc.items()}, STARTING,
        "competency/statement_rating.py", "every value is the researcher's to decide")
    area = "Expert review package"
    add(area, "review instrument", f"{_forms.INSTRUMENT['code']} v{_forms.INSTRUMENT['version']}",
        DECIDED, "competency/review_forms.py",
        "package C, validated by three experts with Aiken's V, no revision asked (2026-11-18); "
        "the .docx is local only")
    add(area, "review forms version", _forms.FORMS_VERSION, DESIGN, "competency/review_forms.py",
        "C-1 to C-4 item codes, texts, scales and options copied from the v3.0 .docx; a test "
        "compares them with the file when it is present")
    add(area, "review forms: wording of C-1 to C-4 (SHA-256)", _forms.forms_sha256()[:16], DESIGN,
        "competency/review_forms.py", "changes when any word of the copied forms changes")
    dc = {f.name: f.default for f in dataclasses.fields(_dacum.DacumConfig)}
    add(area, "DACUM chart version", _dacum.DACUM_VERSION, DESIGN, "competency/dacum.py",
        "okupasi -> duty area (one family = one work) -> task (one competency per cognitive "
        "level, the written statement verbatim) -> task evidence -> K, S, A -> status; KKNI "
        "printed, never orders. v2: general duties are only those HELD BACK for being too "
        "general (a working task marked too general is a task, never listed twice; its id is "
        "kept for the local key); a tool term is found in its surface forms")
    add(area, "DACUM chart: tool-term surface forms (letters left after stripping)",
        _dacum.MIN_FORM_LETTERS, DESIGN, "competency/dacum.py",
        "a tool term is also found without leading/trailing punctuation when this many letters "
        "remain ('.NET' -> 'NET', as the upstream text writes it; 'C#' never 'C') and as each "
        "part of 'X (Y)'")
    add(area, "DACUM chart settings",
        {**{k: v for k, v in dc.items() if k != "version"},
         "statuses": "WORKING_STATUSES" if dc["statuses"] == _dacum.WORKING_STATUSES
         else dc["statuses"]}, STARTING, "competency/dacum.py",
        "duty_level 'family' (no okupasi level), statuses None (every competency) and "
        "include_general_duties off are the plainer layouts; a family under several okupasi "
        "sits under the one with most postings")
    tc = {f.name: f.default for f in dataclasses.fields(_themes.ThemeAuditConfig)}
    add(area, "theme audit version", _themes.THEME_AUDIT_VERSION, DESIGN, "competency/themes.py",
        "supported as work / supported by the corpus, lost in the chain (v2) / only a tool or "
        "knowledge / weak or scattered / not detected; only the last two are 'tidak "
        "direkomendasikan dari korpus ini'; a theme no hard-skill phrase names is never "
        "supported as work. v2 also credits a unit to every working competency that holds it, "
        "records the checksum of every input, and refuses to run without employer groups")
    add(area, "theme audit: marker-theme list v1 (SHA-256; rehearsal list)",
        _themes.theme_list_sha256()[:16], STARTING, "competency/themes/marker_themes_v1.tsv",
        "REHEARSAL: the developer's nine old probes (pipeline_scientific_audits.THEME_PROBES) "
        "with Indonesian terms the developer added; not the study's list. The real list is a "
        "new file whose sources the researcher names, registered before the run it audits")
    add(area, "theme audit: bars",
        {k: tc[k] for k in ("min_postings", "min_share_of_postings", "min_employer_groups",
                            "min_employer_group_coverage")},
        STARTING, "competency/themes.py",
        "a stage supports a theme from max(min_postings, share x run postings) postings (at "
        "least one) AND this many employer/template groups; the groups must cover this share "
        "of the run's postings, else the audit refuses")
    add(area, "theme audit: switches",
        {"read_written_statements": tc["read_written_statements"],
         "mention_source": tc["mention_source"], "statuses": "WORKING_STATUSES",
         "chain_loss_verdict": tc["chain_loss_verdict"],
         "require_employer_groups": tc["require_employer_groups"]},
        STARTING, "competency/themes.py",
        "mention_source 'evidence' (only sentences that hold a phrase), chain_loss_verdict off "
        "(the v1 cascade) and require_employer_groups off are the ablations; the review "
        "package refuses an audit made without employer groups")
    add(area, "leak check version", _leak.LEAK_CHECK_VERSION, DESIGN, "governance/leak_check.py",
        "one pattern for tracked files (the hygiene test imports it) and for files sent to "
        "people; masks ids, internal codes, links, e-mail, phone numbers and employer names; "
        "fails closed when the employer list cannot be read or covers too few of the postings "
        "shown. v2: short links, domains with a path or of three parts with common endings, "
        "and phone numbers written 62... without '+'")
    add(area, "leak check: patterns and limits",
        {"posting_id": _leak.ID_PATTERN.pattern, "internal_id": _leak.INTERNAL_ID_PATTERN.pattern,
         "url": _leak.URL_PATTERN.pattern, "email": _leak.EMAIL_PATTERN.pattern,
         "phone": _leak.PHONE_PATTERN.pattern,
         "min_phone_digits": _leak.MIN_PHONE_DIGITS,
         "min_phone_digits_62": _leak.MIN_PHONE_DIGITS_62,
         "min_name_letters": _leak.MIN_NAME_LETTERS},
        DESIGN, "governance/leak_check.py",
        "a company name equal to, or a whole-word part of, a technology the postings ask for or "
        "a platform name is masked only in its own posting's sentences")
    add(area, "leak check: link endings, short-link hosts and technology hosts",
        {"bare_endings": list(_leak.BARE_ENDINGS), "link_endings": list(_leak.LINK_ENDINGS),
         "short_link_hosts": list(_leak.SHORT_LINK_HOSTS),
         "tech_hosts": sorted(_leak.TECH_HOSTS)}, DESIGN, "governance/leak_check.py",
        "a bare two-part domain with a link ending ('rekaan.org' without a path) is not "
        "masked, because 'ASP.NET' and 'Socket.IO' have that shape; a technology host is "
        "never a link")
    add(area, "leak check: employer names must cover the postings shown",
        _leak.MIN_EMPLOYER_COVERAGE, STARTING, "governance/leak_check.py",
        "below this share (or with no name at all) nothing is written: a raw folder that "
        "reads fine but holds other postings would mask nothing")
    pc = {f.name: f.default for f in dataclasses.fields(_package.ReviewPackageConfig)}
    add(area, "review package version", _package.REVIEW_PACKAGE_VERSION, DESIGN,
        "competency/review_package.py",
        "freeze once (manifest with checksums of run files and read-only inputs, local key), "
        "then, once, two workbooks per reviewer as the instrument's steps: C-3 (step 2) and "
        "the C-1/C-2/C-4 package (step 3, handed out after C-3 is returned); a package from "
        "an engineering run or before the corpus is declared valid is a GLADI package and its "
        "release code must begin with 'GLADI'. v2: C-3 in a seeded random order with its own "
        "codes; duty areas coded A-...; the theme audit must be current")
    add(area, "review package: selection",
        {k: pc[k] for k in ("seed", "c3_other_families_n", "c1_sample_n", "c4_k", "n_sentences",
                            "n_members_c3")}, STARTING, "competency/review_package.py",
        "C-3: every family of the working list plus a seeded sample of the others, shuffled "
        "with the seed; C-1/C-2: a seeded sample spread over okupasi and cognitive level; C-4: "
        "top K per okupasi in the first priority order. The numbers of items are the "
        "researcher's to set")
    add(area, "review package: C-3 shows the system's group status",
        pc["show_system_status_c3"], STARTING, "competency/review_package.py",
        "off: the reviewers judge the families blind, as the validated layout has no such column")
    add(area, "review package: name of a family on C-3", pc["c3_name"], STARTING,
        "competency/review_package.py",
        "'grouping_label' (the grouping's own label, the same rule for every family; G3 judges "
        "it) or 'main_work'; never the DACUM duty name, which only families on the chart have")
    add(area, "review package: verbatim posting sentences may leave the computer",
        pc["allow_verbatim_sentences"], STARTING, "competency/review_package.py",
        "OFF until the researcher allows it; off, a card shows the posting's platform, country "
        "and month and its phrase under the phrase rule; on, the sentences (and so their "
        "phrases) are shown, masked")
    add(area, "review package: phrases of a single employer group may leave the computer",
        {"allow_unique_phrases": pc["allow_unique_phrases"],
         "min_phrase_groups": pc["min_phrase_groups"]}, STARTING, "competency/review_package.py",
        "an extracted phrase is a verbatim span of a posting: by default only phrases seen in "
        "at least min_phrase_groups employer/template groups go out (C-1 bukti, C-3, Bagan "
        "DACUM); allow_unique_phrases is the researcher's permission, recorded in the manifest")
    add(area, "review package: system coverage status -> C-2 box", _package.COVERAGE_BOX,
        STARTING, "competency/review_package.py",
        "'masukan_pembaruan' is ticked 'Belum tercakup' with the note 'berpotensi menjadi "
        "masukan pembaruan'; 'Tidak dapat dipetakan' only when nothing was compared")

    # ---- acquisition
    roster = json.loads((REPO_ROOT / "acquisition" / "configs" / "monthly_roster.json").read_text(
        encoding="utf-8"))
    area = "Corpus collection"
    add(area, "monthly roster version", roster["roster_version"], DESIGN,
        "acquisition/configs/monthly_roster.json")
    add(area, "limits for detail-fetch platforms", roster["limits"], DECIDED,
        "docs/corpus/ACQUISITION_CADENCE.md", "standing constraints; not to be raised")
    add(area, "sources and cadence (days)",
        {s["key"]: s["cadence_days"] for s in roster["sources"] if s.get("enabled", True)},
        DECIDED, "docs/corpus/SOURCE_AUDIT.md", "each source has a recorded Kn decision")

    # ---- the time window held back from all development (holdback-v1)
    from governance import holdback as HB
    H = HB.DEFAULT
    area = "Temporal hold-back"
    prereg_hb = "docs/experiments/PREREG_temporal_holdback.md"
    add(area, "hold-back version", HB.HOLDBACK_VERSION, REGISTERED, prereg_hb)
    add(area, "held-back window (posting date)", [H.window_start, H.window_end], REGISTERED,
        prereg_hb, "the dates do not move once a posting dated inside it is collected")
    add(area, "development windows end", H.development_end, REGISTERED, prereg_hb)
    add(area, "comparison window", [H.comparison_start, H.comparison_end], REGISTERED, prereg_hb)
    add(area, "opened once, in", H.opening_month, REGISTERED, prereg_hb,
        "needs the selection receipt; a second opening is refused")
    add(area, "top-K at the opening", list(H.top_k), REGISTERED, prereg_hb,
        "competency/robustness.py window; robustness TOP_KS (25, 50, 100) unchanged")
    add(area, "exploratory below (postings in the window, all groups)", H.min_postings_in_window,
        REGISTERED, prereg_hb)
    add(area, "pass mark between windows / minimum for the Indonesian figure",
        [H.stability_pass_mark, H.indonesian_minimum], REGISTERED, prereg_hb, "none, both")
    add(area, "undated posting first collected on or after the window start", HB.HELD_BACK,
        REGISTERED, prereg_hb)
    add(area, "guard on by default", H.guard_enabled, REGISTERED, prereg_hb,
        "pool builder and every competency read of pool text; counts in the run report")
    add(area, "undated posting with no collection date", H.undated_without_collection_date,
        STARTING, "governance/holdback.py", "the developer's reading: cannot be shown to be old")
    add(area, "which reading of the posting date counts", H.date_basis, STARTING,
        "governance/holdback.py", "either the date as written or its UTC date in the window")
    add(area, "postings dated after the window withheld until the opening",
        H.drop_after_window, STARTING, "governance/holdback.py",
        "they are in no development window (§2)")

    from competency import trend_check as TCK
    add(area, "trend against the simplest guess: rule", TCK.RULE_ID, REGISTERED, prereg_hb,
        "second reading of the one opening; registered 2026-12-17")
    add(area, "trend check: windows needed, draws, seed, confidence",
        [TCK.DEFAULT.min_windows, TCK.DEFAULT.resamples, TCK.DEFAULT.seed, TCK.DEFAULT.confidence],
        REGISTERED, prereg_hb)

    # ---- sources taken out by a recorded Kn decision (source-exclusions-v1, 2026-12-11)
    from governance import GOVERNANCE_VERSION
    from governance import source_exclusions as SXR
    area = "Eligibility rules (Tabel 3.9)"
    from governance import rules as _rules
    tab = _rules.load_rules(_rules.DEFAULT_RULES)
    add(area, "eligibility rules version", tab["config_version"], DECIDED,
        f"governance/configs/{_rules.DEFAULT_RULES}",
        "v1.1 (2026-12-16, the researcher; EXP-080): a weak title ('Business Developer', "
        "'Quality Assurance' of another trade) is decided by its description, and letters of "
        "every script count when descriptions are compared. Used from the next rebuild of the "
        "ladder and the pool; the pilot sample is not drawn again. v1.2 (2026-12-17, EXP-083, "
        "'fix all the open findings'): a title that offers training is decided by its "
        "description, and duplicates are searched among all unique records")
    add(area, "duplicates (Tabel 3.9)", {k: v for k, v in tab["duplication"].items()
                                         if not k.startswith("note")}, STARTING,
        f"governance/configs/{_rules.DEFAULT_RULES}",
        "a pair found by MinHash is confirmed by its exact Jaccard similarity; of a set of "
        "copies the one that passes the other rules is kept")
    add(area, "a title that is weak on its own", tab["domain"]["weak_title_patterns"], STARTING,
        f"governance/configs/{_rules.DEFAULT_RULES}")
    area = "Source exclusions"
    sx = SXR.summary()
    add(area, "source-exclusion register version", SXR.VERSION, DESIGN,
        "governance/configs/source_exclusions.json",
        "one switch: collection refused, out of N_eligible, out of the main draw")
    add(area, "governance (ladder) version", GOVERNANCE_VERSION, DESIGN, "governance/__init__.py")
    add(area, "sources excluded (agreed decisions)",
        {s: e["decision"] for s, e in sx["applied"].items()}, DECIDED,
        "docs/corpus/SOURCE_AUDIT.md",
        "drafts that exclude nothing: " + (", ".join(
            f"{s} ({d})" for s, d in sx["drafts_not_applied"].items()) or "none"))

    # ---- the corpus profile behind the data explorer, and the warning signs (2026-12-10)
    from governance import corpus_profile as CPR
    from governance import warning_signs as WSG
    area = "Corpus profile and warning signs"
    add(area, "corpus profile version", CPR.PROFILE_VERSION, DESIGN, "governance/corpus_profile.py",
        "one row per collected posting, no text; titles of guard-withheld postings blanked")
    add(area, "corpus targets beside the counts (indonesia / asean / oecd)", CPR.TARGETS, DECIDED,
        "governance/corpus_profile.py", "the approved proposal, 3.4.1; they decide nothing here")
    add(area, "warning-signs version", WSG.VERSION, STARTING, "governance/warning_signs.py",
        "flags only: nothing in the ladder, the pool or the competency chain reads them")
    add(area, "warning signs switched on", list(WSG.DEFAULT.on()), STARTING,
        "governance/warning_signs.py", "the researcher's request of 2026-12-09; one switch each")
    add(area, "chat sign: words between an application word and the app", WSG.DEFAULT.chat_window_words,
        STARTING, "governance/warning_signs.py", "the developer's reading of the probe")
    add(area, "employer placeholders (count of whole values)", len(WSG.EMPLOYER_PLACEHOLDERS), STARTING,
        "governance/warning_signs.py", "plus '<recruiter> client(s)'; from the probe of 2026-12-09")
    from governance import genuineness_check as GCK
    add(area, "manual genuineness check version", GCK.VERSION, REGISTERED, GCK.REGISTRATION,
        "written 2026-12-10 before any draw; approved by the researcher the same day")
    add(area, "genuineness check: random part per stratum / flagged part / per sign",
        [GCK.RANDOM_PART, GCK.FLAGGED_PART, GCK.PER_SIGN], REGISTERED, GCK.REGISTRATION)
    add(area, "genuineness check: seed", GCK.SEED, REGISTERED, GCK.REGISTRATION)
    add(area, "genuineness check: answers", list(GCK.ANSWERS), REGISTERED, GCK.REGISTRATION,
        "precision of a sign = share 'meragukan' or 'tidak asli'; no pass mark")
    return rows


def to_markdown(rows: list[dict]) -> str:
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    out = ["# Configuration registry", "",
           "Generated by `python -m governance.config_registry` from the code. Do not edit by "
           "hand: change the code or the registration, then regenerate. A test fails when this "
           "document and the code disagree.", "",
           "| Status | Meaning | Entries |", "|---|---|---|",
           f"| registered | fixed in a registration document before data existed | {counts.get(REGISTERED, 0)} |",
           f"| decided | a recorded decision of the researcher | {counts.get(DECIDED, 0)} |",
           f"| by design | part of a definition: a version, a seed, a hash | {counts.get(DESIGN, 0)} |",
           f"| **starting value** | **not yet agreed; must be fixed before any confirmatory result or released profile depends on it** | **{counts.get(STARTING, 0)}** |",
           ""]
    area = None
    for r in rows:
        if r["area"] != area:
            area = r["area"]
            out += ["", f"## {area}", "", "| Setting | Value | Status | Where | Note |",
                    "|---|---|---|---|---|"]
        value = r["value"].replace("|", "\\|")
        status = f"**{r['status']}**" if r["status"] == STARTING else r["status"]
        out.append(f"| {r['name']} | `{value}` | {status} | `{r['where']}` | {r['note']} |")
    out += ["", "## Still to be fixed", "",
            "Every entry marked **starting value**, in one list:", ""]
    out += [f"- {r['area']}: {r['name']}" for r in rows if r["status"] == STARTING]
    return "\n".join(out) + "\n"


def write() -> list[dict]:
    rows = collect()
    DOC.write_text(to_markdown(rows), encoding="utf-8", newline="\n")
    JSON_OUT.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                        newline="\n")
    return rows


def check() -> bool:
    """True when the committed registry is what the code generates now."""
    if not DOC.is_file():
        return False
    return DOC.read_text(encoding="utf-8").replace("\r\n", "\n") == to_markdown(collect())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        ok = check()
        print("registry is up to date" if ok else
              "registry is OUT OF DATE: run python -m governance.config_registry")
        raise SystemExit(0 if ok else 1)
    rows = write()
    n = sum(1 for r in rows if r["status"] == STARTING)
    print(f"{len(rows)} entries, {n} still starting values -> {DOC}")


if __name__ == "__main__":
    main()
