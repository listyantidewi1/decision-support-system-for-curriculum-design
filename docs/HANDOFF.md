# Handover — where the project stands and how to continue

Written for whoever picks this work up next: a person, or an AI assistant with
no memory of the earlier sessions. Read this, then `CLAUDE.md` (the rules and
traps of the repository), then `TODO.md` if it is present (the researcher's own
task list; it is local and not in git).

Last updated: **2026-11-22**. Update the date and the "state" tables whenever a
piece of work lands.

## 1. What this is

Doctoral research by Listyanti Dewi Astuti (Pendidikan Kejuruan, Universitas
Negeri Malang): online job postings are analysed with NLP and LLMs to inform the
software-engineering (RPL) curriculum of Indonesian vocational schools (SMK).

- The approved proposal: `docs/proposal/PDF/proposal_coworking/Proposal_Disertasi_04102026_4D_final.docx` (approved 2026-10-04).
- The only in-repo specification: `docs/IMPLEMENTATION_PLAN.md`.
- The annotation guideline: `docs/proposal/PDF/proposal_coworking/instruments/B_Paket_Design_Korpus_dan_Anotasi_v3.0.docx` (code AG-RPL-LIMA-v3.0). Five tags: SH hard skill, SS soft skill, KN knowledge, TT tool/technology, WB work behaviour.
- The researcher is not a software developer. Write to her in plain language,
  lead with the outcome, and say what is measured and what is not.

## 2. The one thing everything waits for

**The experts' gold standard does not exist yet.** Three experts must annotate
100 pilot sentences, then (after a go/no-go decision registered in advance)
1,200 sentences. Until then no number in this repository is a finding of the
study. Every run so far is DEVELOPMENT, REHEARSAL or ENGINEERING; see
`docs/experiments/EXPERIMENT_LOG.md`.

What the researcher is doing now (as of 2026-11-19): practice run of the
annotation page; recruiting the three annotators; opening the Fly.io and
Streamlit Community Cloud accounts so the page can go online.

## 3. State of each part

| Part | Where | State |
|---|---|---|
| Corpus collection | `acquisition/` | Running monthly. One command: `python -m acquisition.monthly status` / `run` (preview) / `run --go` (collects). Next Indonesian round due 2026-12-06. **Never run `--go` as a side effect.** |
| Corpus governance, ladder | `governance/`, `preprocess_jobs_pipeline.py` | In use. Indonesia: 5,718 eligible postings against a floor of 10,000. |
| Sentence pool, samples | `gold_standard/pool.py`, `sample.py` | Pool 662,248 sentences. `pilot_100` and `practice_10` drawn. `main_1200` NOT drawn (wait for the December round). |
| Annotation page + collector | `gold_standard/app.py`, `annotation_server/` | Works locally; runs from Windows Task Scheduler (`run_annotation_stack.ps1`). Not yet online. Hosting files are ready (`fly.toml`, `annotation_server/Dockerfile`). |
| After annotation | `gold_standard/after_annotation.py`, `gate.py`, `calibration.py`, `adjudicate.py`, `materialise.py` | Built and rehearsed. Runbook: `docs/RUNBOOK_after_annotation.md`. |
| Splits and sealed test | `gold_standard/split.py`, `seal.py` | Built, heavily tested. Not run on real data (no main sample yet). |
| Multi-LLM labelling | `labeling/` | Built. Prompt v0 is the default. Ensemble already run on `pilot_100` and stored blind. `labeling.versus_gold` compares it with the gold when that exists. |
| Extraction models E0–E6, D1–D3 | `fivetag/` | All built; see `fivetag/README.md`. E1 training rehearsed on Kaggle. Router thresholds untuned. |
| D1/D2 conflicts | `fivetag/conflict_routing.py` | Risk rule and acceptance rule registered (`docs/experiments/PREREG_d3_conflict_routing.md`). Adjudicator model not registered; Qwen 3.8 Flash is provisional. |
| Competency layers | `competency/` | Built. **Competencies are built from hard skills only; tools, knowledge, soft skills and work behaviours are attached to each one** (researcher's decision, 2026-11-19). Two statement writers: rules (free) and the earlier LLM generator through `competency/v2_generator.py` (EXP-026). Whole-corpus runs: EXP-027 to EXP-030. Current: `e0_pool_all_v9` (EXP-035: extractor rules v2, a comma inside a list of qualities or verbs no longer cuts the phrase; fragments held back 97 -> 40; "Write code" 579 -> 1,178 postings), with 533 SKKNI-style statements (version 5: 393 carried over from v8 at no cost, 175 written; the 38 least demanded still show their rule statement); draft profile `2026-0-draf9` (EXP-037). **The root-cause trace (EXP-038) found that most bad statements start upstream (grouping, extractor, sentence filter); repairs are under way.** See `competency/README.md`. |
| Time analysis | `competency/temporal.py` | Built; run once on the whole pool (experiment log, EXP-023). Thresholds and weight formula are starting values. |
| Coverage audit, delta recommendations | `competency/coverage.py`, `delta.py` | Built and tested. Coverage against SKKNI run once (EXP-024). Delta needs an uploaded curriculum; none has been used yet. |
| Versioned profile | `competency/profile.py` | Built. One DRAFT exists locally: `DATA/competency/profiles/drafts/2026-0-draf1/`. No release exists. |
| End-to-end pipelines P1–P3 | `competency/endtoend.py` | Built and tested with a fake model; rehearsed once on 12 postings (EXP-025). Not a comparison yet: sample too small, extractors unmeasured. |
| Figures | `competency/figures.py` | Built. Charts of the development experiments are committed under `docs/experiments/figures/`; charts of runs stay with the run under `DATA/`. |
| Dashboards | `dashboard_v3/public.py`, `dashboard_v3/admin.py`, `dashboard_v3/termmap_view.py` (the cluster map tab) | Built, tested headless. Not deployed. `dashboard/` and `dashboard_v2/` are the pre-approval versions, still wired to the old chain. |
| Configuration registry | `governance/config_registry.py` → `docs/CONFIG_REGISTRY.md` | Generated from the code; a test fails if it is out of date. 42 settings are still "starting value": they are the list of things to agree with the promotor or the experts. |
| Dictionaries | `fivetag/lexicons/v1`, `v2` (+O*NET), `v3` (+ESCO) | `fivetag` defaults to v1; the competency chain uses v2; v3 is built but not used by default (EXP-021). |

## 4. How to run and check things

Two Python environments, both inside the repository (details in `CLAUDE.md` §2):

```powershell
.venv-ml\Scripts\python.exe tests\test_fivetag.py        # everything except the collector
.venv\Scripts\python.exe    tests\test_annotation_server.py
```

There is no pytest. Each test file is run directly and prints `N/N passed`.
The full list with expected counts is in `CLAUDE.md` §3. Run the suites of any
part you touch before and after touching it.

Commands that cost nothing and show the system working:

```powershell
.venv-ml\Scripts\python.exe -m fivetag.evaluate dev
.venv-ml\Scripts\python.exe -m fivetag.benchmark synthetic
.venv-ml\Scripts\python.exe -m competency.pipeline e0 --n-sentences 20000 --tag check
.venv-ml\Scripts\python.exe -m acquisition.monthly status
```

Facts about this computer that are not in the code:

- Model downloads go to `D:\hf_cache` (`HF_HOME`), installer cache to `D:\temp`. Drive C is nearly full; keep large files on D.
- Operational state of the annotation services (logs, backups) lives outside the repository in `D:\Projects\_skill-extraction-ops\`.
- A full backup of the git history from before the corpus purge is at `D:\Projects\_skill-extraction-backup-2026-11-17\`. Do not delete it.
- GPU training happens on Kaggle (free T4). Steps: `fivetag/README.md`, "Rehearsal before the gold exists".
- API keys are in `api_keys/` (gitignored). Never print them, never commit them. LLM calls go through OpenRouter only.

## 5. Rules that must not be broken

Full text in `CLAUDE.md`; the ones with consequences that cannot be undone:

1. The scraped corpus is **local only**. The repository is public. Nothing under `DATA/` is committed; no corpus sentence or posting identifier goes into code, tests or documents. Scan before every commit.
2. Annotators stay **blind** to model output. Nothing from any model is written under `DATA/gold_standard/`.
3. The sealed test split is opened **once**, for the final configuration. No tuning, comparison or example selection on it.
4. Registered rules (`docs/experiments/PREREG_*.md`) are not edited after data exist; only their evidence section is amended.
5. Collection: no detection evasion, respect robots.txt, 24 h rest and at most 25 queries per session on detail-fetch platforms, a new posting source needs an audit and the promotor's sign-off recorded in `docs/corpus/SOURCE_AUDIT.md`.
6. No paid model call without the researcher's go-ahead and a hard spending cap.
7. Commit and push only when the researcher says so.
8. Every experiment is logged in `docs/experiments/EXPERIMENT_LOG.md` the day it runs.

## 6. Work in progress (session of 2026-11-19, evening)

The researcher asked for the following, in this order. Tick each line here as it
lands, with the file that holds it.

- [x] ESCO skills fetched through the official ESCO API and added as lexicon v3 — `fivetag/build_lexicon_v3.py`, EXP-021
- [x] Repair: KKNI step — `competency/mapping.py`; every statement now gets a level, but only 1 of 445 is confident (EXP-024). **Still weak: needs another method or expert placement.**
- [x] Repair: the LLM statement writer may name at most three technologies — `competency/statement.py`. Not re-run on real groups since the change.
- [x] Repair: the verifier's two lost spans explained (repeated text without an occurrence number; about 1% of spans) — EXP-022. Verifier unchanged; whether to change it is the researcher's decision.
- [x] Time analysis — `competency/temporal.py`, EXP-023
- [x] Gap audit, four coverage statuses — `competency/coverage.py`, EXP-024
- [x] Delta recommendations, five kinds — `competency/delta.py` (tested; not yet run on a real curriculum)
- [x] Versioned profile with change log — `competency/profile.py`
- [x] End-to-end pipelines P1, P2, P3 and the two ablations — `competency/endtoend.py`, EXP-025
- [x] Admin dashboard and public dashboard — `dashboard_v3/`
- [x] Figures (asked for during the session) — `competency/figures.py`

Added after that list, same night and after midnight (20 November):

- [x] Configuration registry — `governance/config_registry.py`, `docs/CONFIG_REGISTRY.md`
- [x] Clean-up audit; two files moved to `legacy/` — `CLAUDE.md` §4
- [x] Bridge to the earlier LLM generator — `competency/v2_generator.py`, EXP-026
- [x] Competencies from hard skills only, with tools, knowledge, soft skills and work behaviours attached — `competency/grouping.py`, EXP-027
- [x] KKNI made information only, held by a test — `competency/contract.py`
- [x] Two-stage grouping for the whole corpus, and rank stability between windows — `competency/grouping.py`, `competency/temporal.py`, EXP-027

- [x] A competency as verb + knowledge, statement without tool names — `competency/structure.py`, `competency/statement.py`, EXP-028
- [x] Cluster map of knowledge terms and technologies, as a dashboard tab and a still figure — `competency/termmap.py`, `dashboard_v3/termmap_view.py`, `competency/figures.py`
- [x] The earlier generator run on the 30 most frequent hard-skill competencies of the whole corpus, cost measured from the account — EXP-028

The account balance can be read (numbers only) through OpenRouter's `/credits`
endpoint with the key the code already loads; that is how EXP-028 was costed.
The old generator itself still reports no usage.

- [x] One competency per cognitive level of a family; level filter and relatives in the dashboard — `competency/structure.py`, `dashboard_v3/public.py`, EXP-029
- [x] Verb table as a sourced file, 203 verbs — `competency/verbs/`, EXP-029
- [x] Generator descriptions for more families; they describe the family, not one level — EXP-029

- [x] Clustering check: families are tight but fragmented, and about 10 of 24 sampled "valid" families were not competencies — EXP-030
- [x] Sentence filter (duty and requirement sentences only) — `governance/zoning.py`, `tests/test_zoning.py`, EXP-030
- [x] Merge of near-duplicate families — `competency/grouping.py` `merge_similar`, EXP-030
- [x] Verbs read from nouns; light verbs — `competency/statement.py`, `competency/structure.py` `Reader`, EXP-030
- [x] Intervals, pooled level mix, rank ranges, family-level rank stability — `competency/smoothing.py`, EXP-030
- [x] SKKNI documents read in full (all 29 in `DATA/master_skkni`, 2015–2025) — `competency/skkni.py`
- [x] ~~Competency units in the full SKKNI form (EXP-031)~~ — withdrawn the same day: the researcher meant the formulation of statements, not whole units
- [x] Statements formulated like SKKNI titles from the market evidence, with SKKNI wording where a competency is an SKKNI unit on the same level; shown in the public dashboard — `competency/formulate.py`, EXP-032
- [x] Fragments held back; families with the same statement on the same level merged (only through statements that name specific work) — `competency/statement.py` `is_fragment`, `competency/structure.py` `merge_same_statement`, EXP-033
- [x] Formulation checked by independent judges (3 blind SKKNI-match judges, 2 statement reviewers), revised to version 4.3 (a second model must confirm a "same as SKKNI"), and checked again on 40 held-out competencies — EXP-032
- [x] All 599 "kandidat tinjauan" competencies of run `e0_pool_all_v8` formulated with version 5 (558 accepted; $2.48) — EXP-034
- [x] Decided by the researcher on 2026-11-21 and built as version 5: competencies that are not work or mix works are MARKED (not left out); a fitting standard or quality is written — EXP-034
- [x] Public dashboard: the list can be ordered by priority (status, then the persistence weight) or by number of postings; the weight is shown (the researcher's question, 2026-11-21; EXP-034)
- [ ] For the researcher: in run v8, 32 competencies with 100 or more postings are 'eksploratif' and carry the blocker `okupasi_unmapped` (no okupasi mapped), 29 of them as their only blocker (corrected 2026-11-22, EXP-039), e.g. "Perform debugging" (1,832 postings); they were not formulated. Should a missing okupasi keep a competency out of review? (EXP-034)
- [x] Extractor rules v2: "Write clean, efficient, maintainable code" is no longer cut at the first comma (judged on 120 changes: 103 better, 9 worse); competency run v9 and draft 8 built on it; statements carried over where the writer's input did not change — EXP-035
- [x] Public dashboard: "Eksploratif" hidden until asked for; a statement carried over with changed evidence says so — EXP-035
- [ ] After a credit top-up (about $0.96 left): write the 38 least-demanded statements of run v9 and, if wanted, rewrite the 154 carried over with changed evidence (about $0.0046 each; `--ids`, see EXP-035)
- [ ] Open from EXP-035: statements built as "Perform <verb> and <verb> ..." (e.g. "Perform Develop and maintain automated tests") — a fault of the rule statement builder on verb lists
- [ ] Open from EXP-034: (1) the writer now often attaches a quality to the wrong noun (9 of 34 checked) — a next version should fix it and be checked on a fresh sample; (2) 44% of the review candidates are marked not work or mixed: improve the clustering and the sentence filter upstream; (3) the marks and the "same as SKKNI" calls are checked against model judges only; (4) "same" is found rarely (1 of 7 on the check sample)
- [ ] Repair the two defects EXP-030 found: fragments (spans cut before their object) and the same statement in two families
- [ ] A cognitive-level classifier that reads the whole phrase in context, checked against phrases labelled by experts. Waits for the pilot and for expert labels; nothing is built.
- [ ] Education required by the posting (SMK, D3, S1) per competency. Not built.
- [ ] Reweighting time windows to a common mix of platforms and countries. Not built.

Added 2026-11-21/22:

- [x] Robustness checks — `competency/robustness.py` (`robustness-v2`): runs compared by phrases and by evidence sentences (`compare`), a country-group run against the whole run within the group's postings (`within`), the time check with the run's own denominators, the window composition and a no-change null (`time`). Version 1's readings were withdrawn after two independent reviews; corrected numbers in EXP-036. `profile.match` no longer pairs two competencies on an identical generic statement alone.
- [x] "Too general" mark read on the written Indonesian statement; too-general duties hidden from the public list and listed under "Tugas umum yang banyak diminta" — `competency/formulate.py` `too_general`, `dashboard_v3/common.py` `general_duties`; draft `2026-0-draf9`; EXP-037
- [x] Root causes of bad statements traced on 59 competencies, two independent passes and a third reviewer — `DATA/competency/runs/e0_pool_all_v9/rootcause/REPORT.md` (local), EXP-038. Origins: grouping 14, extractor 13, sentence filter 11, writer 7, structure reading 3, guideline 3, the postings 3, none 5.
- [x] The causes found in EXP-038 repaired, each as a general rule with a switch: extractor `e0-rules-v3`, sentence filter `zoning-v2`, structure reading, catch-all split and same-work merge, the writer's carry-over and checks — EXP-040. The tool-area rule ("application development" beside Kotlin is mobile; tools of the same sentence only) — EXP-041. Run v10 and its comparison with v9 — EXP-042.
- [ ] For the researcher: the rule for important duties that are general in the postings themselves (keep as "Tugas umum" for the experts, or split by the tools the postings name); three guideline questions for the calibration session (TODO.md).
- [x] What each step of the framework uses and why: 111 components in 15 steps, `competency/framework_methods.json` -> `docs/FRAMEWORK_METHODS.md` (generated) and the dashboard tab "Cara kerja kerangka" — EXP-039. Updated on 2026-11-23 to the repaired steps and runs v10/v11 (`framework-methods-v2`, 114 components); after any change of a step, update the JSON and run `python -m competency.framework methods-doc`.
- [x] Coverage defect fixed: the SKKNI coverage audit had read 156 of 446 units (EXP-039).
- [x] Posting ids and one employer name removed from committed files (EXP-039); the earlier commits keep them: the researcher decides whether to rewrite the history.
- [ ] A usage-limit watchdog (session cron, every 30 minutes) resumes stopped workflows; it ends with the session.

Added in the night of 2026-11-22 to 23 (EXP-043, EXP-044):

- [x] Four paid checks of formulation version 6 (40 competencies each, $0.87 in all), the last two read by two independent reviewers against the bar written in EXP-042. **The bar is not met and the full formulation has NOT been run**: one reviewer each time found 3 written objects that are not the evidence's object (the bar allows 2).
- [x] Repairs the checks led to, all free: a quality counts only when said of the competency's own object (`qualifiers-v4`); a standard the statement itself names is not offered (`qualifiers-v4.1`); a family is one work only when at least half of its postings name it (`grouping-v2.4`); "monitoring and observability tools" is a noun phrase (`deterministic-v2.1`); a "sesuai …" clause needs a standard of the slots. All 29 suites pass.
- [x] Run v11 with those repairs (`DATA/competency/runs/e0_pool_all_v11/`): 610 families, 974 competencies, 586 review candidates; 86% of v10's candidates found again, their demand unchanged (Spearman 0.99) — EXP-044. v11 was the engineering run until v13 replaced it the same day (see below).
- [x] The researcher's four answers of 2026-11-23, built the same day (EXP-045): general duties moved out of the review candidates (`contract-v2`, blocker `statement_too_general`; listed in the dashboard, never dropped); a general object with a quality stays a competency; a quality enters a statement from 10% of the postings (the developer's value, on her delegation); "Perform programming" gets no exception (the developer, on her delegation). Runs v12 (superseded: it also moved out specific work) and **v13, the current engineering run** (532 review candidates, 54 general duties held back).
- [x] Fifth check of formulation version 6 on 40 fresh v13 candidates: the bar of EXP-042 is met on all six points (EXP-045). Statements then written for all 532 review candidates of v13: 495 accepted, 37 refused, $2.72 (EXP-046). **Draft profile `2026-0-draf10` is the current profile**; the public dashboard (127.0.0.1:8511) shows it. Paid on 22 and 23 November in all: $3.80 of the $9 approved.
- [ ] For the researcher: read draft 10 (dashboard, or `DATA\competency\runs\e0_pool_all_v13\formulated.csv`), the list "Tugas umum yang banyak diminta", and say whether the 10% share for qualities and the place of "Perform programming" should stay.
- [x] The 37 candidates without a statement: 9 or more had been written correctly and refused by the checker (no Indonesian form of "large-scale" or "intuitive"; "code" inside "Infrastructure as Code"). Checker repaired, the 37 written again: 19 accepted, run v13 now has 514 statements of 532 ($0.26; EXP-047).
- [x] The researcher read draft 10 and named statements still too general ("mendukung implementasi", "menerapkan solusi AI/ML", "merancang tests", "menerapkan AI", …) and the unclear cognitive level of "mendukung". Three readings added to `formulate.too_general`, each with a switch: participation verbs (support/mendukung) name no work and no level; placeholder nouns (solusi, teknologi) are general whatever their field; a kind of product named alone (tests, scripts, reports), and "apply" with a one-word object, are general. On v13 they would hold back 62 more candidates (8.3% of the demand). EXP-047.
- [x] Run v14 made on 2026-11-28 (the fourth attempt; EXP-048): 470 review candidates, 116 general duties held back (8,150 postings); v13's statements carried over at no cost (454 accepted); **draft `2026-0-draf11` is the current profile** (the dashboard is closed; open it with `.venv-ml\Scripts\streamlit.exe run dashboard_v3/public.py --server.port 8511 --server.address 127.0.0.1`). Blind review of the "too general" readings (two subagents and an adjudicator, EXP-048): of the 116 held back, 101 general duties, 5 not work, 10 competencies (all 35 "support" items confirmed; the 10 errors are "solusi" with a domain that names one kind of system); of 61 sampled candidates the reviewers call 30 still general duties (about half the list by level weight, 27% by demand).
- [ ] Waiting for the researcher (EXP-048): (1) "solusi" with a domain naming one kind of system: competency?; (2) does she agree with the reviewers on a short list of kept items they call general?; (3) rewrite a general duty to the more specific work most of its own postings name? Build nothing for these before she answers.
- [x] Her answers (2026-11-28, EXP-049): integration testing, code quality, best practices NOT too general; capabilities too general; experiments and bare architecture maybe; YES to rewriting a general duty to the specific work most of its postings name. Built and tested: `merge_modifier_variants` (structure v2.1), `participation_verb_gives_way` (rule statement v2.2), word lists (capabilities, experiments, architecture).
- [ ] Collection on due dates (the researcher, 2026-11-29: "let's scrap job postings on the due date instead of now"): Indonesia 2026-12-06, Jobstreet from 2026-12-13, Indeed-ASEAN 2026-12-15, Indeed-OECD 2026-12-28, Kalibrr 2027-01-31; `python -m acquisition.monthly run --go` once a day while something is due; log each round.
- [x] Run v15 (2026-11-28): a fault (merged spellings let quality words such as "high-quality" into objects); repaired in `structure._gram`, superseded, not to be cited. **Run v16 (2026-11-29) is the current engineering run**: 972 competencies, 468 review candidates, 117 general duties held back (7,646 postings); 21 rule statements changed against v14 ("Support integrations" -> "Integrate systems", "Support deployment" -> "Deploy applications", 8 candidates moved out by the word lists). v14's statements carried over, 20 written anew ($0.11; $4.17 of the $9 spent). **Draft `2026-0-draf12` is the current profile** (built 2026-12-02). EXP-049.
- [x] Blind check of the rewritten statements (2026-12-02, EXP-049): 13 of 15 rewritten candidates are competencies by both reviewers (11 fully faithful), all 8 moved out by her calibration words rightly out, 3/3 rewritten-but-held correctly held; wrong: "Perform integration" (11) and "Deliver customer-facing features" (12).
- [ ] **NEXT:** repairs built (statement `deterministic-v2.3`: `light_verb_needs_a_named_object`, `light_verb_never_sets_the_level`, `Statement.gave_way_from`, report block `participation_verbs`; formulate `writer_keeps_the_rule_s_work` with the rule statement's own verbs first). The first adversarial round found the first version blocking (the checker, not the writer, had caused "Mendukung pengelolaan insiden"); revised; the second round (2026-12-03, Fable high) found no blocking fault and a list of fixes, applied as a third revision (the checker is not held to the light verb; fingerprint unchanged; "integration testing" names a kind; a general noun counts only with specific work; word lists `named-object-words-v1`); all suites pass (competency 88/88, formulate 49/49). Six questions for the researcher are in TODO.md. No third adversarial round was run. Then, after the proposal-alignment audit (`wf_fff6b1b1-db4`) has reported: chain run v17 (free; ≥5 GB free memory), carry v16's statements (caps $0.10/$0.03/$0.01; 4 gave-way candidates rewritten), draft `2026-0-draf13`, log in EXP-049.
- [ ] **READ FIRST (EXP-051, 2026-12-03): the proposal-alignment audit.** Report: `DATA/competency/method_scripts_2026-11/reviews_2026-12-02/proposal_audit_report.txt`. Verdict: built as designed and nothing claimed as a finding, but (1) the human-data side is behind (Define interviews, Gate 1, promotor's signature on the source audit, annotators) while engineering is ahead; (2) deviations with no recorded decision, first of all: `contract.py` gives "kandidat tinjauan" without a valid corpus, against Tabel 3.8 (confirmed by the developer); country groups pooled; community okupasi counts as mapped; (3) promised items neither built nor tracked; (4) agreed changes not yet shown to the promotors in writing. 30 decisions for her are listed in the report. **Her decisions of 2026-12-03, built the same day:** `contract-v3` (a competency nothing blocks is `eksploratif_menunggu_korpus` until she declares the corpus valid; `competency.WORKING_STATUSES` is the working list; "kandidat tinjauan" appears only with a valid corpus); `competency/strata.py` (demand per country group, no minimum); community okupasi counts and is labelled. She reports that her promotors agreed to everything (no signed record in the repo yet) and asked to build the promised items; design workflow `wf_323ca6f2-41f` (script in the session's workflows/scripts folder). **Done 2026-12-03 evening: run `e0_pool_all_v17` is the current engineering run and draft `2026-0-draf13` the current profile** (972 competencies; 467 on the working list, all `eksploratif_menunggu_korpus`; 450 with a written statement; country-group figures and okupasi labels in every record; statements cost $0.008, $4.18 of the $9 spent; EXP-051 "Run v17"). **NEXT:** build the promised items from the design specs (`DATA/competency/method_scripts_2026-11/reviews_2026-12-02/promised_items_design.txt` and `.json`: six specs, each with the proposal's commitments, defects found, a design, build steps and the decisions that are hers; about 53 working days in all by the designers' estimate). Order: future weight (**DONE 2026-12-03, EXP-052**: `competency/future.py` future-v1.1, temporal-v2, priority-v2; reviewed and fixed; it orders nothing until the draft reference in `competency/future/` is checked against the WEF report, which she must supply; full sweep 29 suites passing), **Her word of 2026-12-03 evening: "use a workflow" for the remaining five; the three PDFs are in `docs/proposal/PDF/` (text extracted with page markers to `DATA/reference_sources/`, gitignored). Running since 18:30 with the script `build-promised-item-wf_db416216-eb9.js`: registrations drafts (`wf_db416216-eb9`, `docs/experiments/drafts/`) and Spektrum/CP reference + coverage-v2 (`wf_b7561fd5-25f`). Her seven answers of that evening are in EXP-049 ("The researcher's answers to the six questions"); two need building once no code workflow runs: (4) a "mendukung X" whose activity is on another level becomes a competency on the activity's level; (6) an adjective that names a kind of work counts as naming the object. Her gold-standard enlargement answer must go into the registration draft and be registered before the pilot is adjudicated.** Then: registrations (drafts only; one decision blocks: which gold-standard enlargement rule governs), DACUM chart + theme audit + review package, classes and class-aware ranking, Spektrum/CP coverage (the real reference needs the PDFs of Kepmen 244/M/2024 and of the CP decision in force, from her; the local Spektrum JSON is a stub with wrong programme names), operating model and user guide. Never run the chain while a build workflow edits code. The promotors' agreement is verbal, as she reported on 2026-12-03, and she decided no signature and no document for signature is needed ("it is fine, no need for signatures"); it is recorded in `docs/corpus/SOURCE_AUDIT.md`. Do not ask her for signatures again.
- [ ] **Late 2026-12-03 (EXP-053, EXP-054).** (1) Her practice annotation is done; the page now cuts brackets and quotes off span ends (`gold_standard/spans.py`, span-trim-v2, one rule for page, IAA and the model-span verifier), the admin link shows her overview, and `requirements.txt` pins the tested versions for Streamlit Cloud. Pushed with her approval: `08217f6`, `e653a06`; the rest of the uncommitted work is to be committed and pushed after the Spektrum workflow finishes and the full sweep passes (she asked: "ok commit and push to github"). **Hosting is LIVE (2026-12-03 ~22:00):** page `https://anotasi-rpl.streamlit.app` (Streamlit Community Cloud, main file `gold_standard/app.py`, Python 3.13, secret `GS_API_URL`); collector Fly app `rpl-annotation-collector` (org personal, region sin, one machine `shared-cpu-1x:256MB`, volume `gs_data` `vol_vwnp6nle8d9d3x1v`, 1 GB, encrypted, daily snapshots kept 5 days; created with `flyctl apps create`, `flyctl volumes create`, `flyctl deploy --ha=false`). flyctl is at `%USERPROFILE%\.fly\bin\flyctl.exe` (the `fly` alias was not created: it needed admin rights). Real tokens: `api_keys/annotation_tokens.json` (7: AV/AI/AD x pilot_100 + practice_10, ADMIN), links in `api_keys/annotation_links.txt`, both gitignored, never printed; set with `flyctl secrets set GS_TOKENS="$(cat ...)"` from Git Bash. Read-only end-to-end check passed: each token sees only its split (100 / 10 rows), annotators get 403 on admin, a wrong token 401, the page renders the admin overview and a practice workspace. Nothing saved yet. The pilot links must wait for registrations (f) and (c). After any edit to `gold_standard/app.py`, restart the practice stack (file watching is off by design). (2) The registration drafts are done (`docs/experiments/drafts/`, EXP-054): **(f) enlargement and (c) Gate 2 must be decided by her and registered BEFORE the first expert saves a pilot sentence**, i.e. before the real links go out; (b) hold-back before 31 December 2026; (a), (d), (e) before February 2027. A registration is a new `PREREG_*.md` written from the draft with her answers, plus a dated pointer in the evidence section of `PREREG_gold_standard_size.md`; the code each draft names under "How it will be enforced" does not exist yet. (3) The Spektrum/CP reference and its coverage step are built (EXP-055): `competency/reference.py`, `competency/reference_coverage.py`, `DATA/spektrum_keahlian/reference_v1/` (27 unchecked entries, waiting for HER row-by-row check; replace the third-party Kepmen copy with the official PDF before she signs); the v17 side file is computed with `--allow-unverified`; no new draft profile was built. Step 6 of that spec (expert verdict queue, C-2 export) is not built. Full sweep after both items: 33 suites passing. Next in the build order: dacum, classes_ranking, the WEF row check of `competency/future/external_prior_v1.tsv`, operating_model (one code-editing workflow at a time); her answers 4 and 6 of 2026-12-03 still to build when no workflow edits code.
- [ ] Ideas for the promotor (EXP-050): `docs/proposal/promotor/Gagasan_Pengembangan_Kerangka_2026-12-02.docx` (Indonesian, local). The 12 Define interviews of Tabel 3.15 (scheduled M1–M2) are in progress; the researcher expects them to finish by the end of December 2026 (2026-12-02). Informants not yet interviewed must not see the dashboard or a draft profile before their interview.
- Tools after the reset (2026-12-02): Node.js is installed through fnm at `C:\Users\ASUS\AppData\Roaming\fnm\node-versions\v26.14.0\installation\node.exe` (not on PATH outside an fnm shell); Git at `C:\Program Files\Git\cmd\git.exe`; Word (COM) renders .docx to PDF; no LibreOffice, Pandoc or Poppler.
- [ ] The laptop was reset (2026-11-29 to 2026-12-02): repository, data, both venvs and the backup bundle survived; Git reinstalled; the two logon tasks of the annotation stack (`\GoldStandard\`, dry-run mode) are gone. Register them again only when the pilot starts: `.\run_annotation_stack.ps1 install -Mode pilot`.
- [x] (was:) **NEXT** (2026-11-27: the exact prompts, reviewer briefs and scorer are now in `docs/experiments/review_briefs/`, the session scripts in `DATA/competency/method_scripts_2026-11/`; the writer-rules fingerprint was corrected), **waiting for the computer to be free (the researcher was rendering on 2026-11-23 and asked to pause): run v14** (`python -m competency.pipeline e0 --all --tag e0_pool_all_v14`; start it only with at least 5 GB of free physical memory: three attempts died for lack of memory, the last on 2026-11-27 with 3.3 GB free; it takes about 15 minutes), take v13's statements over without a call (`python -m competency.formulate --run …/e0_pool_all_v14 --all --out formulated --carry-from …/e0_pool_all_v13` with small caps), build draft `2026-0-draf11`, compare with v13, and add the numbers to EXP-047. She agreed on 2026-11-27 ("pick up where you left and continue").
- [x] Asked of the researcher: why is "Menulis unit tests" too general for her? Her answer of 2026-11-27: "changed my mind, it's not too general". The rule keeps "unit tests" as specific (a test holds it).
- [ ] Still not done after the rewrite (18 without a statement): the earlier list of causes, now without the checker's blind spots: the 37 candidates without a statement (among them Support testing 404 postings, Build user interfaces 361) need the English-word check and the "qualifier listed but not written" slip repaired, then a rewrite of those 37 (about $0.25); statements whose object repeats the verb ("Mengintegrasikan integrations"); employer text the sentence filter still lets through ("Membangun next evolution").
- [ ] Known and not repaired: the English-word check of the formulation is uneven ("Infrastructure as Code" refused, "technical problems" accepted); the marker marks about half of what reviewers call mixed or not work; a statement can take the wording of an SKKNI unit the second model did not confirm ("debugging" for "troubleshoot"); `competency/framework.py` (`_checks`) reads only `robustness_v8_vs_v9.json`, so a profile built from v10 or v11 will not show their comparisons until that is generalised.

Known faults of the attached lists, not yet repaired (EXP-027, "What is visibly
weak"): lift is not comparable across languages; spelling variants of one soft
skill are separate lines; a rule statement can be a fragment of one posting.

What comes next, in the order I would take it:

1. Put the annotation page online once the researcher has the Fly.io and
   Streamlit accounts (steps in `annotation_server/README.md`, "Deploy").
2. Run the earlier generator on the hard-skill-only groups of the whole corpus
   (EXP-026 used the older grouping) and have the researcher read the result.
   It costs credit: needs her go-ahead and `--max-usd`.
3. A better KKNI step. The generator's own proposal is not it (level 5 for all
   13 statements in EXP-026). KKNI is information only, so this blocks nothing.
4. Try the delta recommendations on a real SMK RPL curriculum document.
5. A larger P1–P3 rehearsal when credit allows; then the temporal-stability and
   repeated-run measurements the rehearsal could not make.
6. Everything that waits for the gold standard: tune the router on dev, choose
   the prompt and the adjudicator, train E1/E2 on Kaggle, the E0–E6 table.

If this list is partly ticked and the session ended, continue from the first
unticked line. Read `competency/README.md` and `fivetag/README.md` first; they
say what each layer assumes.

## 7. Decisions already taken (do not reopen without the researcher)

| Decision | Date | Where recorded |
|---|---|---|
| Pilot go/no-go thresholds | 2026-11-19 | `docs/experiments/PREREG_pilot_gate.md` |
| Overlapping spans allowed when the tags differ (guideline 6.9) | 2026-11-18 | `docs/IMPLEMENTATION_PLAN.md` |
| Two-of-three LLM agreement not accepted automatically until checked on gold | 2026-11-18 | `labeling/consensus.py` |
| A verb governing a list of nouns: the nouns are KNOWLEDGE; activity nouns ("unit testing") are SKILL_HARD | 2026-11-18 | `labeling/conformance.py` |
| Span boundary conventions C1–C6 | 2026-11-18/19 | `labeling/skillspan_guideline.py` |
| Prompt v0 stays the default (v2 not shown better) | 2026-11-19 | experiment log, EXP-006 |
| One tagging layer per tag in the encoder | 2026-11-19 | `fivetag/README.md` |
| ESCO and O*NET lists join the dictionary | 2026-11-19 | `fivetag/README.md` |
| Risk rule for D1/D2 conflicts and its acceptance thresholds (promotor agreed) | 2026-11-19 | `docs/experiments/PREREG_d3_conflict_routing.md` |
| Competencies come from SKILL_HARD. Each competency lists the tools and technology mostly used for it, and the soft skills and work behaviours expected with it | 2026-11-19 | `competency/__init__.py`, `competency/README.md` |
| A competency is a verb (placed on the taxonomy) plus a knowledge. The statement names no tool: "Perform programming", not "Perform programming using Python, PHP and JavaScript" | 2026-11-20 | `competency/structure.py`, `competency/statement.py` (tests hold both) |
| The cognitive level of a competency is read from the verbs the postings use (C1–C6), never from a default verb the method supplied | 2026-11-20 | `competency/structure.py` (a test holds it) |
| A group is a family; each cognitive level in it is a competency of its own, with its own statement and its own number of postings ("apply web programming" and "develop a website" are two competencies). No single level stands for a family | 2026-11-20 | `competency/structure.py` `split_by_level` |
| The verb-to-level table is a written, sourced file, to be reviewed by the researcher | 2026-11-20 | `competency/verbs/bloom_verbs_v2.tsv`, `SOURCES.md` |
| A phrase that names its work with a noun made from a verb takes that verb and its level: "Perform web application development" is "Develop web applications", C6 | 2026-11-20 | `competency/statement.py` `read_phrase`, `competency/verbs/deverbal_nouns_v1.tsv` |
| The promotors' definition of a competency: a measurable combination of knowledge, skills, abilities and behaviours; a task title ("develop web application") is a duty until it states how well, which standards and what outcome | 2026-11-20 | `competency/formulate.py`, `competency/qualifiers.py` |
| The researcher's correction: SKKNI unit titles are examples of how a competency statement is FORMULATED. The competencies come from the market (SKKNI is part of the problem; the programming standard is from 2016). Where a competency matches an SKKNI unit, the SKKNI wording may be used. NOT: translating competencies into whole SKKNI units (EXP-031 did that; withdrawn) | 2026-11-20 | `competency/formulate.py`, EXP-032 |
| Build the four improvements the developer recommended: read verbs from nouns, intervals and pooled shares, a filter for sentences that are not requirements, (later, after the pilot) a level classifier that reads context | 2026-11-20 | this file §6; EXP-030 |
| KKNI is additional information for the reader; it never enters the status or the order | 2026-11-19 | `competency/contract.py` (a test holds it) |
| The earlier LLM generator (`competency_generator_v2`) is the statement writer to build on, not the short rule statements | 2026-11-19 | `competency/v2_generator.py`, EXP-026 |
| Kitalulus and Kemnaker are in the monthly round (promotor agreed) | 2026-11-19 | `docs/corpus/SOURCE_AUDIT.md` K8, K10 |
| Training runs on Kaggle | 2026-11-19 | `fivetag/README.md` |
| Every experiment is logged | 2026-11-19 | `CLAUDE.md` §8 |
| The pre-approval dashboards (`dashboard/`, `dashboard_v2/`) are kept; the old orchestrator and its scripts therefore stay live | 2026-11-19 | `CLAUDE.md` §4 |

## 8. Decisions still open (the researcher's)

- The verb table (`competency/verbs/bloom_verbs_v2.tsv`, `verbs-v2-sourced-unreviewed`): the researcher has not reviewed it. The Indonesian rows are the developer's translations; a list her institution uses should replace them.
- Which cognitive levels suit which kind of institution (SMK, D3, S1). The dashboard only offers a filter; nothing maps a level to an institution.
- Whether the formulated statements of EXP-032 are what the promotors mean; who supplies measurable criteria the postings do not give.
- Whether SKKNI wording should also be used when the SKKNI title's verb is on another level than the postings ask (the developer's rule says no and shows both levels).
- **Whether the sentence filter (`governance/zoning.py`) and the later level classifier fit the approved plan or need the promotor's agreement.** The developer raised this before building; the researcher said to go ahead. The plan names a sentence relevance filter (`it_relevance_filter.py`, ADAPT); the zone filter is a cheap, weakly supervised relative of it. Not validated against people.
- Postings versus employers as the count of demand, the two contract thresholds, the verb table (`competency/README.md`).
- Whether a generator statement may be judged by the generator's own evidence filter (built that way; `docs/CONFIG_REGISTRY.md`).
- Which model is the registered adjudicator (provisional: Qwen 3.8 Flash; confirm on pilot gold).
- How the main annotation of 1,200 is paid for.
- Budget for labelling the whole corpus with the LLM ensemble.
- Whether the SkillSpan-derived files may stay in the public repository.
- Ethics position on storing annotators' work on a server in Singapore.
