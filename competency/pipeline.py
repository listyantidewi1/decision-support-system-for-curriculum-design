"""The competency chain as one command: evidence -> groups -> statements ->
KKNI and okupasi -> status, written as an evidence package.

    # P1-style run (rules only, no LLM, free) on a sample of the sentence pool
    python -m competency.pipeline e0 --n-sentences 20000 --tag e0_pool20k

    # the same, Indonesian sentences only
    python -m competency.pipeline e0 --n-sentences 20000 --indonesian-only --tag e0_id

    # from the spans a stored multi-LLM run accepted
    python -m competency.pipeline ensemble --run-dir DATA/labeling/runs/pilot_100_<id> --split pilot_100

Output, under DATA/competency/runs/<tag>/ (local only; it quotes corpus
sentences):

    evidence.parquet    the typed evidence table every count is made from
    competencies.json   every competency with its statement, status, blockers,
                        KKNI, okupasi and its evidence package
    competencies.csv    the same, one line each, to read in a spreadsheet
    groups.json         every group, including those that did not become a
                        competency, with its status
    technology_profile.csv, work_behaviour_profile.csv
    report.json         counts at every step, versions, the denominators

    Until the gold standard and the model comparison exist, a run of this
    command is an ENGINEERING RUN: it shows the chain works on real text. The
    evidence comes from an extractor whose accuracy has not been measured, so
    the competencies it prints are not findings.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Mapping, Sequence

from . import CHAIN_LEXICON, COMPETENCY_VERSION, VALID, WORKING_STATUSES
from .contract import ContractConfig, StudyFacts, decide
from .evidence import Evidence, by_tag, canonical_key, denominators, from_ensemble_run, from_extractor, profile
from .grouping import GroupingConfig, group_evidence
from .statement import (GROUNDING_VERSION, RULE_METHOD, VERB_TABLE_VERSION, VERBS,
                        deterministic_statement, is_fragment, llm_statement,
                        unchecked_llm_statement)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "DATA" / "competency" / "runs"
GS_DIR = REPO_ROOT / "DATA" / "gold_standard"
ENGINEERING_NOTICE = ("ENGINEERING RUN: the chain works on real text. The evidence comes from "
                      "an extractor whose accuracy has not been measured against the gold "
                      "standard, so these competencies are not findings.")


def _participation_report(competencies: Sequence[dict]) -> dict:
    """What `statement.ReadingConfig.participation_verb_gives_way` and its two guards of
    deterministic-v2.3 did in a run (read from the statements, so it is the run's own count).
    The v2.4 reading of a participation verb as a light verb acts on phrases, before any
    statement: its count is in the structure report (`rules_that_acted`)."""
    from .statement import PARTICIPATION_VERBS, READING
    st = [c["statement"] for c in competencies if c["statement"].get("method") == RULE_METHOD]
    gave = [s for s in st if s.get("gave_way_from")]
    notes = [" ".join(s.get("notes", [])) for s in st]
    return {
        "switches": {"participation_verb_gives_way": READING.participation_verb_gives_way,
                     "light_verb_needs_a_named_object": READING.light_verb_needs_a_named_object,
                     "light_verb_never_sets_the_level": READING.light_verb_never_sets_the_level,
                     "participation_verb_reads_as_light":
                         READING.participation_verb_reads_as_light,
                     "kind_adjective_names_the_object": READING.kind_adjective_names_the_object},
        "n_rewritten_to_a_verb_that_names_the_work": sum(
            1 for s in gave if s.get("verb_source") == "evidence"),
        "n_rewritten_with_a_light_verb": sum(1 for s in gave if s.get("verb_source") == "light verb"),
        "n_kept_on_a_participation_verb": sum(1 for s in st if s.get("verb") in PARTICIPATION_VERBS),
        "n_light_verb_declined_no_named_object": sum(
            1 for n in notes if "names no object of the activity" in n),
        "n_light_verb_declined_no_level": sum(
            1 for n in notes if "the light verb never sets one" in n),
        "n_light_verb_declined_activity_on_another_level": sum(
            1 for n in notes if "is on another level" in n and "kept: the activity" in n)}


def run(evidence: Sequence[Evidence], sentences: Mapping[str, Mapping], out_dir: Path, *,
        evidence_source: str, grouping_cfg: GroupingConfig | None = None,
        contract_cfg: ContractConfig | None = None, facts: StudyFacts | None = None,
        clusterer: Callable | None = None, mapping: bool = True,
        llm_call: Callable | None = None, statements_for: Sequence[str] = (VALID,),
        posting_group: dict[str, str] | None = None,
        posting_month: Mapping[str, int] | None = None, temporal_cfg=None,
        use_persistence: bool = True, coverage: bool = True,
        curriculum_units: Sequence[dict] | None = None, curriculum_name: str = "kurikulum",
        curriculum_kkni_level: int | None = None, check_statements: bool = True,
        pipeline_name: str = "", embedder=None, v2_generator: dict | None = None,
        prefilter: dict | None = None, holdback: dict | None = None,
        classes: bool = False, log=print) -> dict:
    # classes (classes-v1, OFF by default): when on, the class of every competency is written
    # beside the run as classes.json (competency.classes) and its counts enter report.json
    # under "classes". It changes no status and no order; off, nothing is added
    out_dir = Path(out_dir).resolve()
    if GS_DIR.resolve() in out_dir.parents:
        raise ValueError("competency output must not be written under DATA/gold_standard/")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    den = denominators(sentences)
    contract_cfg = contract_cfg or ContractConfig()
    log(f"{len(evidence)} evidence units from {den['n_sentences']} sentences, "
        f"{den['n_postings']} postings")
    clusters_by_id: dict = {}
    groups, grouping_report = group_evidence(evidence, den["n_postings"], grouping_cfg, clusterer,
                                             posting_group, keep_clusters=clusters_by_id)
    from . import structure as ST
    structure_report = ST.annotate(groups, evidence, posting_group=posting_group)
    # One competency per cognitive level of each group (the group is the family).
    variants, split_report = ST.split_by_level(groups, evidence, den["n_postings"], grouping_cfg,
                                               posting_group)
    # families that give the same statement on the same level are one family
    groups, same_statement_report = ST.merge_same_statement(
        groups, variants, evidence, den["n_postings"], grouping_cfg, posting_group)
    if same_statement_report["n_families_merged_away"]:
        log(f"merged {same_statement_report['n_families_merged_away']} families that gave the "
            f"same statement on the same level")
        structure_report = ST.annotate(groups, evidence, posting_group=posting_group)
        variants, split_report = ST.split_by_level(groups, evidence, den["n_postings"],
                                                   grouping_cfg, posting_group)
    line_join_report = None
    if grouping_cfg is not None and grouping_cfg.rare_phrase_joins_its_line:
        # (EXP-077, a switch, off by default) a phrase in no family joins the line whose
        # verb and object it writes; no statement changes, only the counts behind it
        groups, variants, split_report, line_join_report = ST.join_rare_to_lines(
            groups, variants, evidence, den["n_postings"], grouping_cfg, posting_group)
        line_join_report.pop("joined_evidence_ids")
        log(f"{line_join_report['n_units_joined']} units in no family joined "
            f"{line_join_report['n_lines_that_grew']} lines by their verb and object")
        structure_report = ST.annotate(groups, evidence, posting_group=posting_group)
    split_report["rare_phrase_joins_its_line"] = line_join_report
    split_report["same_statement_merge"] = {k: v for k, v in same_statement_report.items()
                                            if k != "links"}
    split_report["same_statement_links"] = same_statement_report["links"][:50]
    # The earlier LLM generator writes ONE description per family: it blends the
    # levels on purpose, so it describes the family and is not a competency of
    # one level. Descriptions already paid for are taken over, not bought again.
    v2_statements, v2_info = {}, None
    if v2_generator:
        from . import v2_generator as V2
        from .statement import Statement
        import dataclasses
        by_group = {g.group_id: g for g in groups}
        names = {f.name for f in dataclasses.fields(Statement)}
        reused = skipped = 0
        old_info: dict = {}
        if v2_generator.get("reuse_from"):
            src = Path(v2_generator["reuse_from"])
            if (src / "family_descriptions.json").is_file():
                rows = [(k, r["statement"], r["v2"], r["evidence_ids"]) for k, r in json.loads(
                    (src / "family_descriptions.json").read_text(encoding="utf-8")).items()]
            else:                            # runs made before families existed
                rows = [(c["evidence"]["group_id"], c["statement"], c["v2"],
                         c["evidence"]["evidence_ids"])
                        for c in json.loads((src / "competencies.json").read_text(encoding="utf-8"))
                        if c["statement"].get("method") == "v2-generator"]
            for gid, st_dict, extras, evidence_ids in rows:
                g = by_group.get(gid)
                # only for a family made of exactly the same evidence
                if g is None or sorted(g.evidence_ids) != sorted(evidence_ids):
                    skipped += 1
                    continue
                v2_statements[gid] = (Statement(**{k: v for k, v in st_dict.items() if k in names}),
                                      extras)
                reused += 1
            old_info = json.loads((src / "report.json").read_text(encoding="utf-8")).get(
                "v2_generator") or {}
            log(f"family descriptions reused from {src.name}: {reused} (not reused: {skipped})")
        new_info: dict = {}
        if v2_generator.get("max_groups"):
            soft = [r["text"] for r in profile(evidence, "SS", den["n_postings"], top=30)]
            produced = (v2_generator.get("generate") or V2.generate)(
                groups, clusters_by_id, max_groups=v2_generator["max_groups"],
                max_usd=v2_generator["max_usd"], soft_skills=soft, log=log,
                only=v2_generator.get("only"), skip=set(v2_statements))
            v2_statements.update(produced["statements"])
            new_info = produced["info"]
        v2_info = {**{k: v for k, v in old_info.items() if k in ("model", "generator_version",
                                                                 "bridge_version")},
                   **new_info,
                   "reused_from_run": (Path(v2_generator["reuse_from"]).name
                                       if v2_generator.get("reuse_from") else None),
                   "n_reused": reused, "n_not_reused_because_the_group_changed": skipped,
                   "n_new": len(new_info and produced["statements"] or {}),
                   "new_calls": new_info.get("n_groups_sent", 0),
                   "n_statements": len(v2_statements)}
    den["n_posting_groups"] = (len({posting_group.get(r.get("posting_id") or s.split("#")[0],
                                                      r.get("posting_id") or s.split("#")[0])
                                    for s, r in sentences.items()})
                               if posting_group else None)
    log(f"{len(groups)} groups: {grouping_report['status_distribution']}")

    family_of = {g.group_id: g for g in groups}
    competencies = []
    for g in variants:
        if g.status not in statements_for:
            continue
        extras = None
        if llm_call and not check_statements:
            st = unchecked_llm_statement(g, llm_call)      # ablation: no deterministic verifier
        elif llm_call:
            st = llm_statement(g, llm_call, contract_cfg.min_grounding)
        else:
            st = deterministic_statement(g)
        statement = st.to_dict()     # a rule statement already writes its tools' area
        competencies.append({
            "competency_id": "comp-" + g.group_id, "statement": statement,
            "stream": g.stream, "group_status": g.status,
            "n_postings": g.n_postings, "share_of_postings": g.share_of_postings,
            "n_posting_groups": g.n_posting_groups,
            "n_evidence": g.n_evidence, "kkni": None, "okupasi": None, "v2": extras,
            "cognitive": g.cognitive,
            "family": {"id": g.family_id, "label": family_of[g.family_id].label,
                       "n_postings": family_of[g.family_id].n_postings},
            "evidence": {"group_id": g.group_id, "label": g.label, "members": g.members,
                         "technologies": g.technologies,
                         "knowledge_context": g.knowledge_context,
                         "soft_skills": g.soft_skills, "work_behaviours": g.work_behaviours,
                         "knowledge": g.knowledge,
                         "verbs": g.verbs, "knowledge_objects": g.knowledge_objects,
                         "tag_counts": g.tag_counts, "cohesion": g.cohesion,
                         "evidence_ids": g.evidence_ids, "samples": g.samples}})
    # ---- how sure the counts are (competency.smoothing)
    from . import smoothing as SM
    posting_of = {e.evidence_id: e.posting_id for e in evidence}
    all_postings = sorted({(r.get("posting_id") or s.split("#")[0]) for s, r in sentences.items()})
    item_postings = {c["competency_id"]: {posting_of[i] for i in c["evidence"]["evidence_ids"]}
                     for c in competencies}
    family_postings = {g.group_id: {posting_of[i] for i in g.evidence_ids} for g in groups}
    comp_ranks = SM.bootstrap_ranks(item_postings, all_postings)
    family_ranks = SM.bootstrap_ranks(family_postings, all_postings)
    level_counts: dict[str, dict[str, int]] = {}
    for c in competencies:
        level_counts.setdefault(c["family"]["id"], {})[c["cognitive"]["code"] or "none"] = \
            c["n_postings"]
    mix = SM.pool_level_mix(level_counts)
    for c in competencies:
        c["demand"] = {**SM.demand(c["n_postings"], den["n_postings"]),
                       **comp_ranks.get(c["competency_id"], {})}
        c["family"].update(family_ranks.get(c["family"]["id"], {}))
        c["family"]["demand"] = SM.demand(c["family"]["n_postings"], den["n_postings"])
        share = mix["shares"].get(c["family"]["id"], {}).get(c["cognitive"]["code"] or "none")
        c["cognitive"]["share_among_family_levels"] = share
    smoothing_report = {"version": SM.SMOOTHING_VERSION, "bootstrap_rounds": SM.BOOTSTRAP_ROUNDS,
                        "bootstrap_seed": SM.BOOTSTRAP_SEED,
                        "level_mix_prior_strength_in_postings": mix["strength"],
                        "level_mix_of_all_families": mix["mix"]}
    # every competency names its relatives: the other levels of the same family
    relatives: dict[str, list[dict]] = {}
    for c in competencies:
        relatives.setdefault(c["family"]["id"], []).append(
            {"competency_id": c["competency_id"], "code": c["cognitive"]["code"],
             "level": c["cognitive"]["level"], "statement": c["statement"]["text"],
             "n_postings": c["n_postings"]})
    for c in competencies:
        fam = c["family"]
        fam["competencies"] = relatives[fam["id"]]
        described = v2_statements.get(fam["id"])
        fam["description"] = None if described is None else {
            "text": described[0].text, "method": "v2-generator",
            "rationale": (described[1] or {}).get("rationale"),
            "tools_named": (described[1] or {}).get("tools_named_in_statement", []),
            "note": "written by the earlier LLM generator for the whole family; it blends "
                    "the levels and is not a competency of one level"}
    mapping_report: dict = {"run": bool(mapping and competencies)}
    if mapping and competencies:
        from .mapping import map_kkni, map_okupasi
        mapping_report["kkni"] = map_kkni(competencies)
        mapping_report["okupasi"] = map_okupasi(competencies)
    for c in competencies:
        # The earlier design, kept: the LLM proposes a KKNI level from cognitive
        # complexity; the embedding step overrides it only when it is confident.
        llm_level = (c.get("v2") or {}).get("kkni_level")
        if llm_level and c.get("kkni") is not None:
            k = c["kkni"]
            k["nearest_descriptor_level"] = k.get("level")
            if not k.get("confident"):
                k["level"], k["source"] = int(llm_level), "llm_suggested"
            k["llm_level"] = int(llm_level)
        elif llm_level:
            c["kkni"] = {"level": int(llm_level), "source": "llm_suggested", "confident": False,
                         "llm_level": int(llm_level)}
    # A general duty is read on the rule statement together with the standards, qualities
    # and outcome its own postings offer: "Build systems" asked for as scalable systems is
    # a competency (the researcher, 2026-11-23), "Develop solutions" is not.
    from .formulate import FormulateConfig, choose_qualifiers, qualifier_profile, too_general
    f_cfg = FormulateConfig()
    ev_rows = {e.evidence_id: {"text": e.text, "posting_id": e.posting_id,
                               "sentence_text": e.sentence_text, "start": e.start, "end": e.end}
               for e in evidence if e.tag == "SH"}
    for c in competencies:
        rows = [ev_rows[i] for i in c["evidence"]["evidence_ids"] if i in ev_rows]
        offered = choose_qualifiers(qualifier_profile(c, rows, f_cfg), f_cfg)
        c["general_duty"] = {"mark": too_general(c, chosen=offered),
                             "n_qualifiers_offered": len(offered)}
    for c in competencies:
        mapped = None if c["okupasi"] is None else bool(c["okupasi"])
        c["contract"] = decide(group_status=c["group_status"], n_postings=c["n_postings"],
                               grounding=c["statement"]["grounding"], okupasi_mapped=mapped,
                               cfg=contract_cfg, facts=facts,
                               # a v2 statement reached here only by passing the generator's
                               # own evidence filter; the ones it dropped are in the report
                               grounding_passed=True if c.get("v2") else None,
                               fragment=is_fragment(c["statement"]["text"]),
                               names_work=c["statement"].get("names_work", True),
                               too_general=bool(c["general_duty"]["mark"]))
    # two review candidates on one level must not carry the same rule statement: each is
    # told apart by its own object or by the area its tools point to, never by a tool name
    # (the researcher, 2026-11-22; structure.distinguish_same_statements)
    split_report["same_statement_distinguished"] = ST.distinguish_same_statements(competencies)
    # ---- time analysis of each competency inside this run's own postings
    temporal_report: dict = {"run": False}
    if posting_month and competencies:
        from . import temporal as T
        by_evidence = {e.evidence_id: e.posting_id for e in evidence}
        run_postings = {(r.get("posting_id") or s.split("#")[0]) for s, r in sentences.items()}
        months = {p: m for p, m in posting_month.items() if p in run_postings}
        items = {c["competency_id"]: {by_evidence[i] for i in c["evidence"]["evidence_ids"]}
                 for c in competencies}
        t = T.analyse(items, months, temporal_cfg)
        rows = {r["item"]: r for r in t["items"]}
        # (temporal-v3) the abstraction ladder, on the tools listed beside each competency
        tool_postings: dict[str, set] = {}
        for e in evidence:
            if e.tag == "TT":
                tool_postings.setdefault(canonical_key(e.text, "TT"), set()).add(e.posting_id)
        ladder = T.ladder_technologies(competencies, tool_postings, months,
                                       lambda s: canonical_key(s, "TT"), cfg=temporal_cfg)
        for c in competencies:
            r = rows.get(c["competency_id"])
            # (temporal-v2) the three parts of the weight are stored beside it. No prior is
            # passed here: the prior part is the same constant for every competency, and the
            # future relevance is computed apart (competency.future), so that the external
            # prior enters one order once
            c["temporal"] = None if r is None else {
                k: r[k] for k in ("shares", "current_share", "relative_slope", "direction",
                                  "trend", "q_value", "volatility", "cv", "persistence_weight",
                                  "persistence_parts")}
        temporal_report = {"run": True, **{k: t[k] for k in (
            "adequacy", "adequacy_reason", "trend_test_note", "windows", "n_items_analysed",
            "n_items_too_rare", "trend_counts", "volatility_counts", "top_n_turnover")},
            # the settings this run's time analysis used, and what it used as prior
            "version": t["config"]["version"], "config": t["config"], "prior": t["prior"],
            "rank_stability": T.rank_stability([r["shares"] for r in t["items"]]),
            "rank_stability_of_families": T.rank_stability(
                [r["shares"] for r in T.analyse(family_postings, months, temporal_cfg)["items"]]),
            "abstraction_ladder_of_technologies": ladder,
            "persistence_module_used_for_order": use_persistence}

    # ---- how alike each competency's own phrases are (its family's figure is of stage 1)
    cohesion_report: dict = {"run": False}
    if mapping and competencies:
        from .grouping import own_cohesion
        from .mapping import shared_embedder
        _emb = embedder or shared_embedder()
        cohesion_report = {"run": True, **own_cohesion(
            competencies, lambda t: _emb.encode(t, normalize_embeddings=True,
                                                convert_to_numpy=True, show_progress_bar=False))}

    # ---- coverage against the official references, and against a curriculum
    coverage_report: dict = {"run": False}
    if coverage and mapping and competencies:
        from . import coverage as CV
        from .mapping import shared_embedder
        emb = embedder or shared_embedder()
        coverage_report = {"run": True,
                           "SKKNI": CV.audit(competencies, CV.load_skkni_units(), "SKKNI",
                                             embedder=emb, official=True)}
        if curriculum_units is not None:
            from . import delta as DL
            coverage_report[curriculum_name] = CV.audit(
                competencies, curriculum_units, curriculum_name, embedder=emb, official=False)
            coverage_report["delta"] = DL.apply(competencies, curriculum_name,
                                                curriculum_kkni_level)
    from .delta import priority_order
    if use_persistence:
        competencies = priority_order(competencies)
    else:
        competencies.sort(key=lambda c: (-c["n_postings"], c["competency_id"]))

    status_counts: dict[str, int] = {}
    for c in competencies:
        status_counts[c["contract"]["status"]] = status_counts.get(c["contract"]["status"], 0) + 1
    report = {
        "notice": ENGINEERING_NOTICE, "competency_version": COMPETENCY_VERSION,
        "evidence_source": evidence_source, "denominators": den,
        "n_evidence": len(evidence), "n_evidence_by_tag": by_tag(evidence),
        "grouping": grouping_report,
        "n_competencies": len(competencies), "status_distribution": status_counts,
        "statement_method": ("v2 generator for the most frequent groups, rule statements for "
                             "the rest" if v2_generator else
                             "llm with deterministic fallback" if llm_call else RULE_METHOD),
        "v2_generator": v2_info, "structure": structure_report, "levels": split_report,
        "zone_filter": prefilter, "smoothing": smoothing_report,
        # holdback-v1 (PREREG_temporal_holdback.md §8): how many postings the guard
        # withheld from this run's sentences, or why no count exists
        "holdback": holdback or {"note": "no count: the sentences were not read through "
                                         "governance.holdback.read_pool"},
        "n_families": len(groups),
        "n_families_described_by_the_generator": len(
            {c["family"]["id"] for c in competencies if c["family"]["description"]}),
        "cognitive": {
            "n_with_a_level_read_from_the_postings": sum(
                1 for c in competencies if (c["cognitive"] or {}).get("level")),
            "n_without": sum(1 for c in competencies if not (c["cognitive"] or {}).get("level")),
            "by_level": dict(Counter((c["cognitive"] or {}).get("code") or "none"
                                     for c in competencies)),
            "n_rule_statements_whose_verb_is_on_another_level": sum(
                1 for c in competencies
                if c["statement"]["method"] == RULE_METHOD
                and (c["cognitive"] or {}).get("level")
                and VERBS.get(c["statement"]["verb"]) != c["cognitive"]["level"])},
        "n_statements_with_default_verb": sum(
            1 for c in competencies if c["statement"]["verb_source"] == "default"),
        # (deterministic-v2.2/2.3) what the rule on verbs that only say one takes part did
        "participation_verbs": _participation_report(competencies),
        "verb_table_version": VERB_TABLE_VERSION, "grounding_version": GROUNDING_VERSION,
        "contract": {"min_postings": contract_cfg.min_postings,
                     "min_grounding": contract_cfg.min_grounding,
                     "thresholds_status": contract_cfg.thresholds_status,
                     "version": contract_cfg.version,
                     "general_duties": {
                         "rule": "a general duty no tool places, of which the postings state "
                                 "no standard, quality or outcome, is held back and listed "
                                 "as a general duty",
                         "switch": "hold_back_general_duties",
                         "on": contract_cfg.hold_back_general_duties,
                         "n_too_general": sum(1 for c in competencies
                                              if c["general_duty"]["mark"]),
                         "n_held_back_for_this_alone": sum(
                             1 for c in competencies
                             if c["contract"]["blockers"] == ["statement_too_general"]),
                         "n_postings_of_the_largest_held_back": max(
                             (c["n_postings"] for c in competencies
                              if c["contract"]["blockers"] == ["statement_too_general"]),
                             default=0)}},
        "mapping": mapping_report, "cohesion_of_competencies": cohesion_report,
        "temporal": temporal_report, "coverage": coverage_report,
        "pipeline": pipeline_name, "statements_checked": check_statements,
        "n_llm_statements_rejected": sum(
            1 for c in competencies
            if any(n.startswith("LLM statement rejected") for n in c["statement"]["notes"])),
        "seconds": time.perf_counter() - t0,
        "not_built_yet": ["education-level distribution"],
    }

    def dump(name, obj):
        (out_dir / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str),
                                    encoding="utf-8")
    import pandas as pd
    pd.DataFrame([e.to_dict() for e in evidence]).to_parquet(out_dir / "evidence.parquet",
                                                             index=False)
    dump("competencies.json", competencies)
    dump("family_descriptions.json", {
        gid: {"statement": st.to_dict(), "v2": extras,
              "evidence_ids": sorted(family_of[gid].evidence_ids)}
        for gid, (st, extras) in v2_statements.items() if gid in family_of})
    dump("groups.json", [g.to_dict() for g in groups])
    dump("report.json", report)
    with (out_dir / "competencies.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["competency_id", "statement", "language", "cognitive_level", "family",
                    "postings_of_family", "share_of_family_postings", "levels_in_family",
                    "status", "blockers",
                    "n_postings", "n_employer_or_template_groups", "share_of_postings",
                    "grounding", "kkni_level", "kkni_confident", "okupasi_top",
                    "object_support", "verbs", "knowledge_acted_on", "technologies", "knowledge",
                    "soft_skills", "work_behaviours", "group_status", "stream"])
        for c in competencies:
            ok = (c["okupasi"] or [{}])[0].get("occupation_en", "") if c["okupasi"] else ""
            w.writerow([c["competency_id"], c["statement"]["text"], c["statement"]["language"],
                        " ".join(filter(None, [c["cognitive"]["code"], c["cognitive"]["level"]]))
                        or "not stated by the postings",
                        c["family"]["id"], c["family"]["n_postings"],
                        c["cognitive"]["share_of_family_postings"],
                        "; ".join(f"{r['code'] or 'none'} {r['n_postings']}"
                                  for r in c["family"]["competencies"]),
                        c["contract"]["status"],
                        " | ".join(c["contract"]["blockers"]), c["n_postings"],
                        c["n_posting_groups"],
                        f"{c['share_of_postings']:.4f}", f"{c['statement']['grounding']:.2f}",
                        (c["kkni"] or {}).get("level") or "",
                        "yes" if (c["kkni"] or {}).get("confident") else "no", ok,
                        (f"{c['evidence']['knowledge_objects'][0]['share']:.2f}"
                         if c["statement"].get("object_source") == "knowledge"
                         and c["evidence"]["knowledge_objects"] else ""),
                        ", ".join(f"{t['verb']} ({t['n_postings']})"
                                  for t in c["evidence"]["verbs"]),
                        ", ".join(f"{t['text']} ({t['n_postings']})"
                                  for t in c["evidence"]["knowledge_objects"]),
                        ", ".join(f"{t['text']} ({t['n_postings']})"
                                  for t in c["evidence"]["technologies"]),
                        ", ".join(f"{t['text']} ({t['share']:.0%})"
                                  for t in c["evidence"]["knowledge"]),
                        ", ".join(f"{t['text']} ({t['share']:.0%})"
                                  for t in c["evidence"]["soft_skills"]),
                        ", ".join(f"{t['text']} ({t['share']:.0%})"
                                  for t in c["evidence"]["work_behaviours"]),
                        c["group_status"], c["stream"]])
    for name, tag in (("technology_profile.csv", "TT"), ("work_behaviour_profile.csv", "WB")):
        with (out_dir / name).open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["text", "n_postings", "share_of_postings"])
            for r in profile(evidence, tag, den["n_postings"], top=200):
                w.writerow([r["text"], r["n_postings"], f"{r['share_of_postings']:.4f}"])
    # the cluster map of knowledge terms and technologies: a view for the
    # reader. A failure here must not lose a finished (possibly paid) run.
    try:
        from . import termmap as TM
        tm = TM.from_evidence(evidence, den["n_postings"])
        tm["source_run"], tm["evidence_source"] = out_dir.name, evidence_source
        dump("term_map.json", tm)
        report["term_map"] = {"version": tm["version"], "n_terms": tm["n_terms"],
                              "n_clusters": len(tm["clusters"])}
    except Exception as exc:                                    # noqa: BLE001
        log(f"TERM MAP NOT WRITTEN: {type(exc).__name__}: {exc}")
        report["term_map"] = {"error": f"{type(exc).__name__}: {exc}"}
    if classes:
        # the class of every competency (classes-v1), read from the files just written. A
        # failure here must not lose a finished (possibly paid) run
        try:
            from . import classes as K
            cls_out = K.write(out_dir)
            report["classes"] = {"version": cls_out["version"], "file": K.FILE_NAME,
                                 "rule": cls_out["rule"],
                                 "all": cls_out["summary"]["all"],
                                 "working_list": cls_out["summary"]["working_list"]}
        except Exception as exc:                                # noqa: BLE001
            log(f"CLASSES NOT WRITTEN: {type(exc).__name__}: {exc}")
            report["classes"] = {"error": f"{type(exc).__name__}: {exc}"}
    dump("report.json", report)
    report["out_dir"] = str(out_dir)
    return report


def zone_filter(evidence: Sequence[Evidence], gs_dir: Path = GS_DIR, log=print,
                as_v2: bool = False) -> tuple[list[Evidence], dict]:
    """Drops evidence from sentences that are not a duty or a requirement
    (company description, benefits, legal and application text). The filter is
    fitted on the whole sentence pool every time, so a sample run and a full run
    judge a sentence alike. See `governance.zoning` for what it can and cannot
    claim. `as_v2` gives the filter of the runs up to v20 back: a "Job Type: Full-time"
    line opens a section, and a list merged with an employer tail is dropped whole (the
    rule that keeps the evidence before the tail was written for zoning-v2 and was not
    called here until 2026-12-17)."""
    from collections import Counter as _Counter
    from governance import holdback as HB
    from governance import zoning as Z
    # the filter is FITTED on pool text, so it reads through the hold-back guard too
    hb: dict = {}
    pool = HB.read_pool(["sentence_id", "posting_id", "sent_index", "sentence_text"],
                        gs_dir=gs_dir, where="competency.pipeline.zone_filter", report=hb)
    res = Z.fit(pool["posting_id"].tolist(), pool["sent_index"].tolist(),
                pool["sentence_text"].tolist(),
                Z.ZoningConfig(value_line_heads_a_section=True, cut_at_trigger=False,
                               version="zoning-v2") if as_v2 else None)
    kept, by_rule = Z.filter_evidence(res, pool["sentence_id"].tolist(), evidence)
    before, after = _Counter(e.tag for e in evidence), _Counter(e.tag for e in kept)
    report = {**res["report"], **by_rule, "evidence_before": dict(before), "evidence_after": dict(after),
              "evidence_dropped_share": {t: round(1 - after[t] / before[t], 4) for t in before},
              "holdback": hb}
    log(f"zone filter: {len(evidence) - len(kept)} of {len(evidence)} evidence units dropped "
        f"(sentences that are not a duty or a requirement)")
    return kept, report


def _v2_options(args) -> dict | None:
    if args.statements != "v2":
        return None
    out: dict = {"reuse_from": args.reuse_v2_from}
    if args.max_usd > 0:                       # no cap given = no new call
        out.update(max_groups=args.v2_max_groups, max_usd=args.max_usd)
    if args.v2_families_from:
        comps = json.loads((Path(args.v2_families_from) / "competencies.json").read_text(
            encoding="utf-8"))
        out["only"] = {(c.get("family") or {}).get("id") or c["evidence"]["group_id"]
                       for c in comps if c["contract"]["status"] in WORKING_STATUSES}
    return out


def pool_sentences(n: int | None, seed: int = 7, indonesian_only: bool = False,
                   gs_dir: Path = GS_DIR, stratum: str | None = None,
                   holdback_report: dict | None = None,
                   window: str | None = None) -> dict[str, dict]:
    """`n` WHOLE POSTINGS' worth of sentences would be the right unit for
    shares; a sentence sample is used here only to exercise the chain. Postings
    are sampled, and all their pool sentences taken, until n is reached.

    The pool is read through the hold-back guard (holdback-v1): postings of the
    held-back window are dropped and counted into `holdback_report`. `window` is
    for the single opening only ('held_back' or 'comparison')."""
    from governance import holdback as HB
    df = HB.read_pool(["sentence_id", "posting_id", "sentence_text", "country_iso",
                       "is_indonesian_sentence", "stratum"], gs_dir=gs_dir,
                      where="competency.pipeline.pool_sentences", window=window,
                      report=holdback_report)
    if indonesian_only:
        df = df[df["is_indonesian_sentence"]]
    if stratum:
        df = df[df["stratum"] == stratum]
    if n is None:                                   # the whole pool (or the whole stratum)
        return {r.sentence_id: {"text": r.sentence_text, "posting_id": r.posting_id,
                                "country_iso": r.country_iso}
                for r in df.itertuples(index=False)}
    postings = df["posting_id"].drop_duplicates().sample(frac=1.0, random_state=seed)
    sizes = df.groupby("posting_id").size()
    keep, total = [], 0
    for pid in postings:
        keep.append(pid)
        total += int(sizes[pid])
        if total >= n:
            break
    sub = df[df["posting_id"].isin(set(keep))]
    return {r.sentence_id: {"text": r.sentence_text, "posting_id": r.posting_id,
                            "country_iso": r.country_iso}
            for r in sub.itertuples(index=False)}


def to_text(report: dict, competencies: list[dict], top: int = 15) -> str:
    lines = [report["notice"], "",
             f"evidence: {report['n_evidence']} units {report['n_evidence_by_tag']} from "
             f"{report['denominators']['n_postings']} postings",
             f"groups: {report['grouping']['n_groups']}  {report['grouping']['status_distribution']}",
             f"competencies: {report['n_competencies']}  {report['status_distribution']}", ""]
    for c in competencies[:top]:
        lines.append(f"  [{c['contract']['status']:<17}] {c['n_postings']:>4} postings "
                     f"({c['n_posting_groups']:>3} employers/templates)  "
                     f"{c['statement']['text'][:95]}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e0 = sub.add_parser("e0", help="rule extractor on a sample of the sentence pool (free)")
    e0.add_argument("--n-sentences", type=int, default=20000)
    e0.add_argument("--all", action="store_true", help="every posting of the pool, not a sample")
    e0.add_argument("--stratum", default=None, help="indonesia | asean | oecd")
    e0.add_argument("--core-min-postings", type=int, default=None,
                    help="two-stage grouping: cluster phrases seen in at least this many "
                         "postings, attach the rest (default 1 for a sample, 3 with --all)")
    e0.add_argument("--attach-threshold", type=float, default=GroupingConfig.attach_threshold)
    e0.add_argument("--indonesian-only", action="store_true")
    e0.add_argument("--zoning-v2", action="store_true",
                    help="the sentence filter of the runs up to v20 (reproduces them)")
    e0.add_argument("--no-zone-filter", action="store_true",
                    help="keep evidence from company, benefit and legal sentences (ablation)")
    e0.add_argument("--merge-threshold", type=float, default=None,
                    help="merge families whose centres are at least this close "
                         "(default 0.90 with --all, no merging for a sample)")
    e0.add_argument("--no-merge", action="store_true")
    e0.add_argument("--steady-first-stage", action="store_true",
                    help="grouping-v2.5 (EXP-073): no family is cut by a count; each frequent "
                         "phrase the density clustering leaves over starts as a family of its "
                         "own. Off = the first stage of the runs up to v20")
    e0.add_argument("--attach-rare-by-work", action="store_true",
                    help="EXP-075: a hard-skill phrase that is in no family joins the family "
                         "of the work it names (same level; the family's modifier or verb)")
    e0.add_argument("--verbs-of-one-process", action="store_true",
                    help="EXP-075: verbs of one cognitive process on one level count as one "
                         "word where the same-work merge asks for a verb in common")
    e0.add_argument("--rare-joins-its-line", action="store_true",
                    help="EXP-077: a hard-skill phrase that is in no family joins the line "
                         "whose verb and object it writes (the stricter form of "
                         "--attach-rare-by-work; never both)")
    e0.add_argument("--lexicon", default=CHAIN_LEXICON,
                    help="dictionary version of the rule extractor (default: the chain's)")
    e0.add_argument("--allow-unverified-reference", action="store_true",
                    help="ENGINEERING: also compute the coverage against Spektrum/CP while "
                         "the reference has rows nobody has compared with the PDF (labelled)")
    e0.add_argument("--seed", type=int, default=7)
    e0.add_argument("--holdback-window", choices=["held_back", "comparison"], default=None,
                    help="ONLY for the single opening of the held-back window "
                         "(PREREG_temporal_holdback.md): run on the held-back window "
                         "(refused before the logged opening) or on the comparison window")
    en = sub.add_parser("ensemble", help="spans accepted by a stored multi-LLM run")
    en.add_argument("--run-dir", required=True)
    en.add_argument("--split", required=True)
    en.add_argument("--accept-majority", action="store_true")
    for p in (e0, en):
        p.add_argument("--statements", choices=["rules", "v2"], default="rules",
                       help="v2 = the earlier LLM generator (costs credit; needs --max-usd)")
        p.add_argument("--v2-max-groups", type=int, default=20)
        p.add_argument("--reuse-v2-from", default=None,
                       help="run folder whose generator statements are taken over (no new call)")
        p.add_argument("--v2-families-from", default=None,
                       help="run folder: new descriptions only for families that have a "
                            "'kandidat tinjauan' competency there")
        p.add_argument("--max-usd", type=float, default=0.0)
        p.add_argument("--tag", required=True)
        p.add_argument("--no-mapping", action="store_true")
        p.add_argument("--min-postings", type=int, default=ContractConfig.min_postings)
        p.add_argument("--classes", action="store_true",
                       help="also write the class of every competency (classes.json) and the "
                            "priority score per class (class_priority.json); OFF by default, "
                            "changes no status and no order")
    args = ap.parse_args(argv)

    holdback_report: dict = {}
    if args.cmd == "e0":
        from fivetag.e0_rules import RULES_VERSION, E0Rules
        sentences = pool_sentences(None if args.all else args.n_sentences, args.seed,
                                   args.indonesian_only, stratum=args.stratum,
                                   holdback_report=holdback_report,
                                   window=args.holdback_window)
        extractor = E0Rules(version=args.lexicon)
        evidence = from_extractor(extractor, sentences)
        prefilter = None
        if not args.no_zone_filter:
            evidence, prefilter = zone_filter(evidence, as_v2=args.zoning_v2)
        core = args.core_min_postings or (3 if args.all else 1)
        merge = None if args.no_merge else (args.merge_threshold or (0.90 if args.all else None))
        grouping_cfg = GroupingConfig(core_min_postings=core,
                                      attach_threshold=args.attach_threshold,
                                      merge_threshold=merge,
                                      steady_first_stage=args.steady_first_stage,
                                      attach_rare_by_work=args.attach_rare_by_work,
                                      verbs_of_one_process_are_one_word=args.verbs_of_one_process,
                                      rare_phrase_joins_its_line=args.rare_joins_its_line)
        # "all postings collected so far", not "whole corpus": the study's corpus is still
        # being collected; a run on today's pool is a rehearsal (the researcher, 2026-11-22)
        source = (f"E0 rules ({RULES_VERSION}), lexicon {args.lexicon}, "
                  + ("all postings collected so far" if args.all
                     else f"pool sample seed {args.seed}")
                  + ("" if args.no_zone_filter else ", duty and requirement sentences only")
                  + (f", stratum {args.stratum}" if args.stratum else ""))
    else:
        from governance import holdback as HB
        df = HB.read_pool(["sentence_id", "sentence_text", "posting_id"],
                          file=f"{args.split}.parquet",
                          where=f"competency.pipeline ensemble, sample {args.split}",
                          report=holdback_report)
        sentences = {r.sentence_id: {"text": r.sentence_text, "posting_id": r.posting_id}
                     for r in df.itertuples(index=False)}
        evidence = from_ensemble_run(Path(args.run_dir), sentences, args.accept_majority)
        source = f"multi-LLM run {Path(args.run_dir).name}, split {args.split}"
        grouping_cfg, prefilter = None, None
    posting_group = None
    groups_path = GS_DIR / "leakage_groups.parquet"
    if groups_path.is_file():
        import pandas as pd
        lg = pd.read_parquet(groups_path, columns=["posting_id", "group_id"])
        wanted = {r["posting_id"] for r in sentences.values()}
        lg = lg[lg["posting_id"].isin(wanted)]
        posting_group = dict(zip(lg["posting_id"].astype(str), lg["group_id"].astype(str)))
    from .temporal import posting_months
    report = run(evidence, sentences, RUNS_DIR / args.tag, evidence_source=source,
                 contract_cfg=ContractConfig(min_postings=args.min_postings),
                 grouping_cfg=grouping_cfg,
                 mapping=not args.no_mapping, posting_group=posting_group,
                 v2_generator=_v2_options(args), prefilter=prefilter,
                 holdback=holdback_report or None, classes=args.classes,
                 posting_month=posting_months(), pipeline_name="P1" if args.cmd == "e0" else "")
    competencies = json.loads((Path(report["out_dir"]) / "competencies.json").read_text("utf-8"))
    if args.cmd == "e0":
        # demand per country group beside the pooled figure (the researcher, 2026-12-03)
        from . import strata
        by = strata.write(Path(report["out_dir"]))
        print(f"per country group: {by['denominators']}; review list: "
              f"{by['summary']['candidates_with_no_indonesian_posting']} without an Indonesian "
              f"posting, {by['summary']['candidates_with_fewer_than_5_indonesian_postings']} "
              f"with fewer than 5")
        # future relevance from the external report, as a side file too (future-v1): it
        # changes no status and not this run's order
        from . import future
        fut = future.write(Path(report["out_dir"]))
        work = fut["summary"]["working_list"]
        print(f"future relevance ({fut['version']}, "
              f"{'DRAFT reference: unchecked rows give no lift' if fut['reference_is_a_draft'] else 'reference'}): "
              f"{work['n_with_a_lift']} of {work['n']} competencies of the working list are "
              f"listed by a source that may order")
        # coverage against the second official reference (Spektrum Keahlian with the
        # national Capaian Pembelajaran), as a side file too. It needs a reference folder;
        # one with unchecked rows is used only when the run asks for it by name. It
        # decides and orders nothing, and it never stops a finished run
        from . import reference_coverage
        reference_coverage.after_run(Path(report["out_dir"]),
                                     allow_unverified=args.allow_unverified_reference)
    if args.classes and (Path(report["out_dir"]) / "classes.json").is_file():
        # the priority score per class (class-priority-v1), after the demand per country
        # group and the future relevance it reads: a side file beside the default order
        from . import priority
        pri = priority.write(Path(report["out_dir"]))
        print(f"priority per class ({pri['version']}, starting values): "
              f"{pri['summary']['n_working_list_by_class']} on the working list")
    print()
    print(to_text(report, competencies))
    print(f"\n-> {report['out_dir']}")


if __name__ == "__main__":
    main()
