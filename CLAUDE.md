# CLAUDE.md — read this before changing anything

> **Several assistants take turns here** (Claude Code, Codex, Antigravity). `AGENTS.md` is
> the short set of rules all of them follow, and `docs/NOW.md` (local) is the running note
> that lets the next one continue. Claude too: read `docs/NOW.md` first, write the task into
> it when you start and after every step (a usage limit gives no warning), and run
> `scripts\where_are_we.py` when the note may be behind. A new rule goes in the files, not
> only in Claude's own memory: the others cannot read that.
>
> **Picking this work up?** After this file, read `docs/HANDOFF.md` (where every
> part stands, what is decided, what was in progress) and
> `docs/experiments/EXPERIMENT_LOG.md` (every run, with its numbers).

Doctoral research codebase: analysing online job postings (OJP) to inform
Indonesian SMK software-engineering (RPL) curriculum design.

This file exists because the repo is **layered sediment**. Work from several
different assistants accumulated across 2026, much of it before the research
proposal was approved. Roughly 74% of the Python predates approval. Old code
here is not a maintenance obligation and **it is not a specification**. Every
session that skips this file re-derives the same archaeology and risks treating
superseded design as current requirement.

---

## 1. The two rules that matter most

### Rule 1 — `docs/IMPLEMENTATION_PLAN.md` is the only specification

The proposal was **approved 2026-10-04**; the build phase began **2026-10-20**.
`docs/IMPLEMENTATION_PLAN.md` is the living plan and the sole in-repo scope
authority. It marks each module **ADAPT / REPLACE / NEW**.

Where a document and the plan disagree, **the plan wins**. Where the plan is
silent, the thing is **out of scope**.

Everything in this list predates approval and describes the **superseded v1
pipeline**. It is history, not requirements:

| Stale (do not treat as current) | mtime |
|---|---|
| `README.md`, `PIPELINE.md` | 2026-05 |
| `SCIENTIFIC_METHODOLOGY.md`, `CALCULATIONS.md`, `RESEARCH_QUESTIONS.md` | 2026-05 |
| `docs/proposal/archive/KAJIAN_AKADEMIK.md`, `docs/proposal/archive/DOCUMENTATION_INDEX.md` | 2026-05 |
| `docs/proposal/archive/PROMPT_*.md` (incl. `PROMPT_REVISI_*`) | 2026-06 |

`docs/proposal/archive/` is where the researcher moved superseded documents on
2026-11-18: 19 pre-approval `.md` files plus old instrument drafts (v1.0/v2.0
`.docx`, gitignored). Nothing live reads it. Six files were deliberately left
OUT of the archive because something live depends on their path:
`docs/IMPLEMENTATION_PLAN.md`, `docs/PHASE_2_1_DESIGN.md`,
`docs/PHASE_2_2_DESIGN.md`, `docs/EXPERT_REVIEW_RUBRIC.md`,
`docs/EXTRACTOR_DECISION.md` and
`docs/proposal/PROMPT_INSTRUMEN_VALIDASI_AHLI_26062026.md` (the plan names it).
The validated instruments are the v3.0 set in
`docs/proposal/PDF/proposal_coworking/instruments/`; the annotation guideline is
`B_Paket_Design_Korpus_dan_Anotasi_v3.0.docx` (code: `AG-RPL-LIMA-v3.0`).

**The tell that proves they are stale:** they instruct you to use
`kkni_labeler.py`, which **does not exist**. The real module is
`competency_kkni_labeller.py`. A doc that names a non-existent file is not
describing this codebase.

> Known defect in the plan itself: line 3 cites
> `docs/proposal/Proposal_Disertasi_04102026_4D_final.pdf` as its source of
> truth. **That file does not exist.** The approved document is
> `docs/proposal/PDF/proposal_coworking/Proposal_Disertasi_04102026_4D_final.docx`.
> Until that pointer is fixed, the plan's own text is the de-facto top authority.

Subordinate scope docs the plan itself spawned (all post-approval, all
trustworthy): `docs/corpus/SOURCE_AUDIT.md`,
`docs/corpus/ACQUISITION_CADENCE.md`, `docs/experiments/split_spec_v1.md`,
`docs/experiments/PREREG_gold_standard_size.md`,
`docs/experiments/PREREG_test_scoring_rule.md`,
`docs/experiments/PREREG_pilot_gate.md`,
`docs/experiments/PREREG_d3_conflict_routing.md` (where a D1/D2 conflict goes:
the risk rule the researcher chose on 2026-11-19; a test keeps it identical to
`fivetag/conflict_routing.py`).

### Rule 2 — never date a file from `git log`

Commit dates in this repo **lie**. A single commit (message: *"feat: add
evidence-first core modules, corpus-prep scripts, and tests"*, dated
2026-10-20) bulk-tracked a large pile of files written months earlier. The
commit date is when a file was *tracked*, not when it was *written*.

```bash
ls -l --time-style=long-iso <file>     # mtime = the authorship signal
```

**mtime before 2026-10-04 → pre-approval.**

Also: **every commit SHA changed on 2026-11-17** when history was rewritten to
purge the scraped corpus (§6). Any SHA recorded before that date is dead. Find
commits by message.

### The corollary that prevents the worst mistake

**A pre-approval mtime does NOT mean legacy.** Of the 17 asset rows in the
plan's own inventory, **16 have pre-approval mtimes and are LIVE**, because the
plan names them for ADAPT. Age alone is never sufficient grounds to retire
something here. The test is:

- **LIVE** — the plan names it (any disposition, including ADAPT), *or*
  something the plan names imports it, *or* it is post-approval work, *or* a
  human still runs it as an entry point.
- **LEGACY** — pre-approval mtime **and** the plan never names it **and**
  nothing live reaches it.
- **UNSURE** — say so. A wrong LEGACY call breaks the pipeline; say UNSURE
  instead of guessing.

"Nothing imports it" is **not** evidence of death: entry-point scripts
(`scripts/smoke_*.py`, `plot_rq_figures.py`,
`docs/experiments/learning_curve/learning_curve.py`) legitimately have no
importers.

---

## 2. Which Python runs what

Two virtualenvs, **both inside the working tree**:

| Env | Use | Invoke |
|---|---|---|
| `.venv-ml/` | all ML / pipeline / gold-standard code, **including the Streamlit annotator UI** `gold_standard/app.py` (CPU torch, scipy, pandas, streamlit) | `.\run.ps1` wrapper, or `.venv-ml\Scripts\python.exe` |
| `.venv/` | the annotation collector only (fastapi, uvicorn) | `.venv\Scripts\python.exe` |

The two halves of the annotation stack need **different** venvs: the collector
(`annotation_server.api`, uvicorn) runs under `.venv`, which has fastapi and no
streamlit; the UI (`gold_standard/app.py`) runs under `.venv-ml`, which has
streamlit and no fastapi. Running either under the other's venv fails with
`No module named …`.

System Python on `C:` has **no** ML packages (since the 2026-05-12 migration).

Two consequences that have each cost real time:

1. **Running a suite under the wrong venv looks like a code failure.**
   `tests/test_annotation_server.py` scores 7/23 under `.venv-ml` (no fastapi)
   and 23/23 under `.venv`. A sweep that runs every suite under one interpreter
   is the wrong instrument for this repo.
2. **Both venvs pollute recursive searches.** A bare `grep -r` or
   `find .` returns thousands of `site-packages` hits and may time out before
   reaching project code. Always exclude them:
   ```bash
   grep -r --exclude-dir=.venv --exclude-dir=.venv-ml --exclude-dir=.git <pat> .
   ```
   Prefer `git ls-files` or the Grep tool, which respect this automatically.

---

## 3. Tests

**There is no pytest in this project** — no `pytest.ini`, `pyproject.toml`,
`setup.cfg`, `tox.ini` or `conftest.py`, and neither venv has pytest installed.
Tests are plain scripts with a `_run_standalone()` runner at the bottom:

```bash
.venv-ml\Scripts\python.exe tests\test_split.py
```

Current, passing, and the part of the repo you can trust:

| Suite | Tests | Venv |
|---|---|---|
| `test_split` | 45 | `.venv-ml` |
| `test_split_assert` | 42 | `.venv-ml` |
| `test_split_manifest` | 31 | `.venv-ml` |
| `test_split_groups` | 28 | `.venv-ml` |
| `test_split_seal` | 29 | `.venv-ml` |
| `test_split_logic` | 23 | `.venv-ml` |
| `test_split_keys` | 13 | `.venv-ml` |
| `test_iaa` | 50 | `.venv-ml` |
| `test_iaa_provenance` | 8 | `.venv-ml` |
| `test_spans` | 13 | `.venv-ml` |
| `test_metrics` | 25 | `.venv-ml` |
| `test_labeling` | 51 | `.venv-ml` |
| `test_labeling_run` | 18 | `.venv-ml` |
| `test_labeling_conformance` | 28 | `.venv-ml` |
| `test_gold_standard_pipeline` | 11 | `.venv-ml` |
| `test_after_annotation` | 20 | `.venv-ml` |
| `test_gold_to_models` | 10 | `.venv-ml` |
| `test_fivetag` | 93 | `.venv-ml` |
| `test_fivetag_additions` | 10 | `.venv-ml` |
| `test_batch` | 14 | `.venv-ml` |
| `test_rules_v1_1` | 8 | `.venv-ml` |
| `test_statement_rating` | 15 | `.venv-ml` |
| `test_competency` | 95 | `.venv-ml` |
| `test_zoning` | 21 | `.venv-ml` |
| `test_formulate` | 50 | `.venv-ml` |
| `test_skkni` | 27 | `.venv-ml` |
| `test_robustness` | 7 | `.venv-ml` |
| `test_stability` | 17 | `.venv-ml` |
| `test_steady_first_stage` | 7 | `.venv-ml` |
| `test_stability_gate` | 8 | `.venv-ml` |
| `test_work_rules` | 9 | `.venv-ml` |
| `test_outside` | 11 | `.venv-ml` |
| `test_quadrant_view` | 7 | `.venv-ml` |
| `test_grouping_split_merge` | 37 | `.venv-ml` |
| `test_config_registry` | 6 | `.venv-ml` |
| `test_dashboard_v3` | 24 | `.venv-ml` |
| `test_classes` | 19 | `.venv-ml` |
| `test_priority` | 23 | `.venv-ml` |
| `test_ranking_ablation` | 13 | `.venv-ml` |
| `test_dacum` | 10 | `.venv-ml` |
| `test_themes` | 14 | `.venv-ml` |
| `test_review_forms` | 5 | `.venv-ml` |
| `test_review_package` | 22 | `.venv-ml` |
| `test_leak_check` | 11 | `.venv-ml` |
| `test_enlargement` | 15 | `.venv-ml` |
| `test_main_gate` | 19 | `.venv-ml` |
| `test_holdback` | 15 | `.venv-ml` |
| `test_trend_check` | 8 | `.venv-ml` |
| `test_future` | 39 | `.venv-ml` |
| `test_reference_spektrum` | 11 | `.venv-ml` |
| `test_reference_coverage` | 16 | `.venv-ml` |
| `test_legacy_boundary` | 6 | `.venv-ml` |
| `test_acquisition_monthly` | 13 | `.venv-ml` |
| `test_public_repo_hygiene` | 2 | `.venv-ml` |
| `test_operating_model` | 32 | `.venv-ml` |
| `test_decisions` | 20 | `.venv-ml` |
| `test_annotation_help` | 5 | `.venv-ml` |
| `test_annotation_consistency` | 7 | `.venv-ml` |
| `test_span_checks` | 7 | `.venv-ml` |
| `test_save_sync` | 16 | `.venv-ml` |
| `test_visual_guide` | 10 | `.venv-ml` |
| `test_lexicon_versions` | 18 | `.venv-ml` |
| `test_corpus_profile` | 15 | `.venv-ml` |
| `test_warning_signs` | 11 | `.venv-ml` |
| `test_genuineness_check` | 7 | `.venv-ml` |
| `test_dashboard_explanations` | 10 | `.venv-ml` |
| `test_source_exclusions` | 10 | `.venv-ml` |
| `test_agent_handoff` | 8 | `.venv-ml` |
| `test_annotation_server` | 23 | **`.venv`** |

**Five suites silently do not run at all** — they are pytest-style with no
standalone runner, so they print nothing and exit 0 having executed zero tests:
`test_corpus_lineage_and_contract`, `test_evidence_first_repairs`,
`test_scientific_validation_pack`, `test_stability_ablation_pack`,
`test_upstream_evidence_repair`. This is **deliberate** (2026-11-16): every
module they test is marked ADAPT in the plan, so making them green would pin
pre-approval contracts the plan requires to change. Rewrite them *with* their
module's adaptation, not before it. `test_repair_sprint` is also pytest-style
(7 of 8 run standalone; one needs `tmp_path`).

---

## 4. Traps — each of these has already bitten someone

**`pipeline_orchestrator.py` is the v1 keystone. Do not move anything it
calls.** `dashboard/app.py:18` imports it, and `dashboard/` is plan-named
ADAPT — so the orchestrator is live *by coupling*. It subprocess-launches ~20
pre-approval root scripts (`generate_competencies.py`, `recommendations.py`,
`verify_skills.py`, `plot_generator.py`, `pipeline.py`, `import_feedback.py`,
`validate_parameters.py`, `export_*.py`, `evaluate_*.py`, …). Those files look
like textbook legacy and are **load-bearing today**. The plan's ADAPT of
`dashboard/` *is* rewriting that stage table onto
`scripts/run_full_v2_pipeline.py`. Do that first; quarantine the orphaned
stages in the same commit. Quarantining first breaks a plan-named module with
nothing built to replace it.

**`multitask_model.py` fails silently, not loudly.** It is imported by both
`train_jobbert_research.py:24` (legacy) and `pipeline.py:43` (live by
coupling). `pipeline.py:41-50` wraps that import **and** `import config` in one
`try/except ImportError` with a `DummyConfig` fallback. Move or rename
`multitask_model.py` and the pipeline does not crash — it runs on empty label
maps and emits plausible-looking garbage behind a single `Warning:` line.
Prefer a loud failure to this.

**`scripts/` has no `__init__.py`.** Only these are imported as `scripts.*`:
`apply_scientific_sprint1`, `audit_corpus_lineage`, `build_dacum_cbc_package`,
`build_scientific_validation_pack`, `build_stability_ablation_pack`,
`prepare_indonesian_corpus`, `test_clustering_on_real_data`.

**`run.bat` / `run_phase_2.bat` are v1 and already broken.** They call bare
`python`, which has had no ML packages since the venv migration. They are the
only remaining callers of several legacy scripts, so they must be retired in
the same commit as those scripts or they become dangling references a future
session reads as proof of liveness.

**The trained Skill-LLM adapter is local only, and this computer holds the only
copy of its weights.** Until 2026-11-22 the Kaggle output sat one level too
deep (`baseline_versions/skill_llm/skill_llm/…`), where it escaped the
`.gitignore` rules and nine of its small files were tracked. It was moved, at
the researcher's word, to where `baseline_versions/skill_llm/config.py`
expects it: `lora_adapter/` (weights `adapter_model.safetensors`, 109 MB,
SHA-256 starting `ab7806e5c8ab1ec1`) and `outputs/checkpoints/checkpoint-600/`;
the doubled folder's dataset copies were the same text as `datasets/` with
other line endings and were dropped. Both places are ignored by git, and the
doubled path is ignored too, so it cannot be tracked again. The weights were
never in git: do not delete `lora_adapter/`.

**The annotation stack auto-starts from Windows Task Scheduler, which is not in
git.** `run_annotation_stack.ps1` (repo root) is LIVE and supervises the pilot
collector + annotator UI; it is registered as two per-user logon tasks,
`\GoldStandard\collector-8000` and `\GoldStandard\annotator-ui-8501`. Nothing
imports it and no committed file invokes it, so it reads like an orphan — it is
not. Confirm with `Get-ScheduledTask -TaskPath '\GoldStandard\'`, and read
`annotation_server/README.md` §"Surviving a reboot" before changing it. Its
mutable state lives **outside the tree** at `D:\Projects\_skill-extraction-ops\`
(logs, backups, and the synthetic dry-run DB); the real pilot DB is
`DATA/gold_standard/collector/pilot_100.sqlite`. `-Mode pilot|dryrun` is a
contamination boundary enforced by using different files, not by convention.
The stack starts the page with `--server.fileWatcherType none` on purpose, so after
ANY edit to `gold_standard/app.py` run `.\run_annotation_stack.ps1 restart -Mode <mode>`:
otherwise the old code keeps running while Streamlit's cache reads the new file, and
the next visitor gets `tokenize.TokenError: unterminated string literal` (2026-12-03).

**`gold_standard/app.py` silently falls back to writing local JSON.** `app.py`
needs *both* `GS_API_URL` and a `?token=` in the URL to use the collector
(`api_enabled()`). Until 2026-11-17 a token-less visit rendered a fully working
annotator UI that wrote to `DATA/gold_standard/annotations/<split>_<code>.json`
— which is exactly where `gold_standard/iaa.py` reads from, so the work merged
into the reliability evidence unannounced. That contamination has happened once
already (`annotation_server/auth.py:7-8`). The app now refuses when a collector
is configured but no token is present; offline/local mode (no `GS_API_URL`) is
unchanged. Never set `GS_API_TOKEN` on the service: it makes every annotator
authenticate as one identity and UPSERT over each other, with no error anywhere.
A save sends the collector only the sentences the visit changed (`gold_standard/save_sync.py`,
`save-sync-v1`, 2026-12-30): the page copies what the collector holds when a visit loads its
answers and compares with that copy. Before, the copy started empty, so the first save of every
visit sent all earlier sentences again and a second tab could write an older copy over newer
answers. Do not go back to a copy that starts empty; `tests/test_save_sync.py` renders the real
page against an in-memory collector and holds it. Since 2026-12-31 (`page-speed-v1`, at her word)
the page asks the collector who the token is ONCE per visit and keeps one connection open: before,
every click waited for that question on a new connection. Streamlit reruns the whole file on every
click, so never put a call to the collector where a plain click reaches it. A visit opens on the
last sentence of the list that has an answer, not on sentence 1.

**Synthetic IAA numbers reached the real evidence directory once, and the route
was structural.** `gold_standard/iaa.py` took `--ann-dir` for *input* while
hardcoding its *output* directory, so every dry run wrote into
`DATA/gold_standard/iaa/`; and it never checked that an annotated sentence id
belonged to the split's sample. Four reports from a four-sentence fixture
(ids `s1`,`s3`,`s4`) therefore sat there labelled `split: pilot_100`, annotators
AV/AI/AD, Fleiss κ 0.657 "substantial" — indistinguishable from a real pilot
result. They are now in `DATA/gold_standard/_synthetic/` with a
`SYNTHETIC_DO_NOT_CITE.md` explaining the measurements that identify them.
`iaa.py` gained `--out-dir`, a fail-closed id-membership invariant, a refusal to
read quarantined input without redirecting output, and a `provenance` block in
every report. `tests/test_iaa_provenance.py` enforces it, including a test that
fails if any report in the evidence directory has unverified ids — so a fifth
fake set cannot sit there quietly. **Never hand-place a file in
`DATA/gold_standard/iaa/` or `DATA/gold_standard/annotations/`.**

**`gold_standard.sample` re-draws the pilot every time it runs.** Each run draws
`pilot_100` and `practice_10` again before anything else, including before
`--main`. The draw is seeded, so it is identical while the sentence pool is
unchanged — but the pool is rebuilt after corpus rounds, and the same command
would then have replaced the pilot sentences while the experts' annotations
still referred to the old ones. Since 2026-11-19 it refuses to overwrite a
sample whose sentences differ unless the split is named with `--redraw`. Never
redraw a sample that people have annotated.
And the pool itself is NOT rebuilt before `main_1200` is drawn (`PREREG_gold_enlargement_order.md`
section 6, `split_spec_v1.md` Part 2 item 1): the file on disk is the pool of 2026-11-16 the pilot
was drawn from (fingerprint `9061b3b07b7d971c`), and the competency chain reads the same file. So
"the next full run on the pool rebuilt after the December round" waits for the main draw (her
decision of 2026-12-31; EXP-092). Never run `gold_standard.build_pool` before that draw.

**Postings dated 2027-01-01 to 2027-06-30 are held back, and only the new chain
knows it.** `governance/holdback.py` (`holdback-v1`, `PREREG_temporal_holdback.md`)
withholds their text from every development read of the new chain (pool build,
competency pipeline, temporal, end-to-end) until one logged opening in July 2027;
collection still counts them. The pre-approval chain (`preprocess_jobs_pipeline.py`,
`scripts/run_full_v2_pipeline.py`) has no guard: never run it on postings collected
from 2027-01-01 on. The enlargement rule (`gold_standard/enlargement.py`) and Gate 2
(`gold_standard/main_gate.py`, the `main` rule of `gate.py`) are code too; their values
are parameters that this study's registration refuses to change, and Gate 2's lines can
only rise, by a dated `LineRaise`, before the first main sentence is saved. The taxonomy's
own measures for the same window are registered in
`docs/experiments/PREREG_taxonomy_holdback.md` (`taxonomy-holdback-v1`, 2026-12-11, written by
the manuscript session at her word); nothing computes them yet, and the compared release may
use no reference file dated after 2026-12-31.

**The trend is a description; whether it predicts anything is a registered question** (`competency/trend_check.py`,
`trend-check-v1`, added to `PREREG_temporal_holdback.md` on 2026-12-17 with her approval). At the opening of July 2027
the trend guess is compared with "the next window is the same as the last one"; if it is worse, the trend part of the
persistence weight goes to 0 in the next version (her decision). Write the guesses down with `freeze` BEFORE the opening
(it refuses afterwards). The rehearsal on past windows found the trend worse (ratio 1.21, EXP-084): do not call a
"naik" label a forecast, and do not tune the weight on either result.

**The class-aware priority score exists beside the order, never as it.**
`competency/classes.py` (`classes-v1`), `competency/priority.py`
(`class-priority-v1`) and `competency/ranking_ablation.py` write side files
(`classes.json`, `class_priority.json`, `ranking_ablation.json`) beside a finished
run; `delta.priority_order` keeps `order="persistence"` as its default and the
profile's `rank` is unchanged (EXP-059). Its values are a DRAFT
(`docs/experiments/drafts/PREREG_priority_score_DRAFT.md`, 17 questions for her): do
not make it the default order, and never tune a weight on C-4 answers. The form
`demand_product` at weight 1.0 lets the other components weigh as much as demand; do
not call it demand-led. The term list cites a source word for word in only 15 of 115
rows. The side files go stale when the term list, the evidence or the configuration
changes, and `profile.build` refuses a stale one: rerun the three commands after a
new run.

**The operating model is a draft that informants must not see, and every switch is
off.** `governance/operating_model.json` (`operating-model-v1`) is the one source of
the three Indonesian documents in `docs/operasi/` (`MODEL_OPERASIONAL`,
`PROTOKOL_LAYANAN`, `PANDUAN_PENGGUNA`); never edit those by hand: edit the JSON and
run `python -m governance.operating_model write` (`check` is the test). They carry
"Rancangan awal, menunggu hasil wawancara", and `docs/operasi/` is gitignored while
that label stands, because the repo is public and the Define interviews run to the end
of December 2026. `dashboard_v3/admin.py` imports `dashboard_v3/register_view.py`,
which reads the JSON: commit the three together or not at all. The decision register
(`governance/decisions.py`, `decision-record-v1`, `DATA/governance/decisions.jsonl`,
not yet created) is append-only with a checksum chain; a removed last line is found
only with `verify --expect-head`, so copy `decisions head` into the experiment log
with each decision. A switch (`pipeline_reads_register`, `require_release_record`,
`admin_register_page`, and two with no feature built) is on only when set with a
recorded decision; nine settings (release cycle, operator seat, hosting, …) are empty
because they are hers to choose (EXP-061). Never fill one in or record a decision for her.

**Nine tracked files always show as modified, and that difference IS the operating-model item.**
On 2026-12-11 everything built since `659b131` was pushed at her word, except the operating
model (when to commit it is her open decision). Seven files were committed WITHOUT their
hooks to it: `competency/pipeline.py` (`--facts-from`, `facts_for_run`),
`competency/profile.py` (`release_check`), `dashboard_v3/admin.py` (the register page),
`dashboard_v3/explanations.py` (the four `register.*` entries),
`governance/config_registry.py` (its rows), and `tests/test_dashboard_explanations.py` and
`tests/test_dashboard_v3.py` (which name `register_view.py`); `docs/CONFIG_REGISTRY.md` and
`docs/config_registry.json` were generated without its section. The working copies keep
everything. So ` M` on those nine, and `governance/operating_model.json|.py`,
`governance/decisions.py`, `dashboard_v3/register_view.py`, `tests/test_operating_model.py`,
`tests/test_decisions.py` and `docs/experiments/drafts/OPERATING_MODEL_plan_rows_DRAFT.md` as
untracked, is the correct state: never `git add` them or "clean up" the difference, and never
`git checkout` or `git restore` those nine (that deletes the hooks). To commit another change
to one of them, commit it without the hooks, the way `659b131` and the push of 2026-12-11
were made: in a clean worktree of HEAD, with the tests run there. Two check sheets that she
fills in (`LEMBAR_PERIKSA_*.xlsx`) are local too.

**Two Claude sessions work in this folder.** The manuscripts in `docs/manuscripts/` are
written by a Claude Desktop session ("manuscript session" in `ListAgents`; it was "Skill extraction"
until she renamed both on 2026-12-13, and this session is "Code Session"); this file, the code,
the runs and the library `docs/articles/` belong to the Claude Code session. Both write to
`docs/experiments/EXPERIMENT_LOG.md`, `docs/HANDOFF.md` and `TODO.md`: re-read before writing,
never rewrite the other's lines, claim the next EXP number by message before using it. Either
may commit at her word (pathspec only, announced first, the id sent after); before a push,
`git log origin/main..main` must hold only what she approved. A manuscript number is copied
only from a log entry, and no engineering-run number fills a result placeholder. The stages of
the taxonomy article that are not in the plan (S3 to S8, the release package, back-testing,
time to entry, M1 to M3) are NOT to be built until she decides.

**The pilot go/no-go rule is registered and must not change once pilot data
exist.** `docs/experiments/PREREG_pilot_gate.md` and `gold_standard/gate.py`
carry the same thresholds (a test keeps them identical). The researcher
approved it on 2026-11-19, before any annotation. Rehearsing it on synthetic
data is fine; editing the thresholds after a real pilot annotation is not.

**Nothing `fivetag/` has printed so far is a result.** No gold standard exists
yet (2026-11-19). The models were exercised on three things, none of which is
evidence: template-generated sentences (`fivetag.synthetic`), the guideline
conformance set, and SkillSpan sentences annotated under the guideline. The E0
lexicon was written with the last two in view, so E0's score on them is
optimistic by construction. The E1 numbers come from a tiny randomly-initialised
model (`fivetag.tiny`) that exists to prove the training loop runs. The router's
thresholds (`RouterConfig`) are starting values and must be fixed on the dev
split before the test split is opened. `labeling.versus_gold` and
`gold_standard.materialise` both refuse sealed test sentences; keep it that way.
E0 rules are at `e0-rules-v2` (2026-11-21, EXP-035): a comma inside a list of
qualities ("Write clean, efficient, maintainable code") or inside a verb list
that goes on with a verb missing from the lexicon no longer cuts the phrase.
"Write clean" had been a top fragment in every run; do not return to cutting
an object at the first comma. Judged on 120 changed spans: 103 better, 9 worse.
Since 2026-11-22 they are at `e0-rules-v3` (EXP-040), which follows the guideline
where v2 departed from it: no hard-skill span for the employer as subject, for
purpose clauses or pure outcomes; building relationships is a soft skill; an
activity noun inside a knowledge term ("programming languages") is knowledge.
Every rule is a field of `RulesConfig`; all off gives v2 back.

**The competency chain reads ONE dictionary version, `competency.CHAIN_LEXICON`, and it
is v5.** `fivetag/lexicons/v4` (v1 + O*NET 31.0) and `v5` (v4 + ESCO v1.2.1) were built on
2026-12-11 from the researcher's downloads in `docs/skill-taxonomy/` (local only;
EXP-068); they are the successors of v2 (O*NET 30.2) and v3 (ESCO through the web
service, version never recorded). She decided the same day to use them ("alright lets use
the dictionary"). The extractor of a run, the O*NET classes in `grouping` and `structure`,
the ESCO parent groups in `temporal` and the category links in `future` all read that one
constant: never give a step a version of its own again (a test reads the sources for it).
Runs up to `e0_pool_all_v19` used v2 and v3; `--lexicon v2` reproduces the old extractor.
Her second decision that night ("let's use version 5 there too") made v5 the default of
`fivetag` as well (`fivetag.lexicon.DEFAULT_VERSION`, which `CHAIN_LEXICON` now IS), so E0
in the benchmark, D1, D2 and the router read it; numbers before EXP-068 that name no
version were made with v1 and are reproduced with `version="v1"`. Never edit a version in place and never rerun `build_lexicon_v3.py` (it
stamps today's date into v3): `tests/test_lexicon_versions.py` pins all five hashes. v5's
builder adds three switches to v3's rules (`build_lexicon_v5.Rules`); a new exclusion is a
new version, not an edit.

**A `competency.pipeline` run is an engineering run until the extractor behind it
has been measured.** The first one (2026-11-19, E0 evidence, 581 postings) gave
445 statements; they are not findings and the output says so. Three things to
know before changing it: the clusterer's own "phrase seen in ≥ 2 postings"
filter is switched off on purpose (five-tag action phrases are long and mostly
unique; it discarded two thirds of the evidence), rarity is judged per group
instead; the KKNI labeller assigns almost nothing on this path (17 of 445)
because it was built to correct an LLM's suggestion; and the status "siap
ditelaah formal" is unreachable without three facts set by a person
(`contract.StudyFacts`). Lexicon `v2` (v1 + O*NET-derived technology names) is
what this pipeline used up to run v19 and `fivetag`'s default was `v1`; since 2026-12-11 both
read `v5` (see the paragraph on dictionary versions above).

**A competency is a verb plus a knowledge, and its statement names no tool.**
The researcher's decision of 2026-11-20 ("Perform programming", not "Perform
programming using Python, PHP and JavaScript"). `competency/structure.py` reads
the verbs and the shared object out of the group's hard-skill phrases;
`deterministic_statement` joins them and leaves the tools in the list beside
the competency. Do not put "using <tools>" back as the default (a test holds
it), and do not try to find the knowledge through the KNOWLEDGE tag: under 1%
of hard-skill phrases contain a KNOWLEDGE-tagged term, because the extractor
tags a governed noun phrase as part of the hard skill (EXP-028). The cognitive
level (C1–C6) is read from the verbs the postings use
(`structure.cognitive_profile`); a default verb such as "perform" is the
method's wording and must never set the level (her correction of 2026-11-20;
a test holds it). A group is a FAMILY: `structure.split_by_level` makes one
competency per cognitive level in it, each with its own statement and demand
("apply web programming" and "develop a website" are two competencies; her
words). Do not go back to one level per group. The verb-to-level table is the
file `competency/verbs/bloom_verbs_v2.tsv` with `SOURCES.md`; it is unreviewed,
and a changed row is a new version. The generator's paragraph blends levels, so
it is stored as the family's description, never as a competency statement.
`--reuse-v2-from <run>` takes over descriptions already paid for instead of
calling the model again.

**The competency chain drops sentences that are not requirements, and that
filter is unvalidated.** `governance/zoning.py` labels sentences from section
headers (weak labels), trains a small classifier on them and removes company,
benefit and legal sentences before anything is counted. It was built because
about 10 of 24 sampled "valid" families were things like "support you and your
family" or "apply early" (EXP-030). Its cut-off came from the developer reading
64 sentences. Do not quote its agreement figure as accuracy; when the gold
standard exists, measure how many expert spans sit in dropped sentences.
`--no-zone-filter` is the ablation. Related: a phrase that names its work with
a noun made from a verb ("web application development", "pengujian") is read
through `competency/verbs/deverbal_nouns_v1.tsv` and takes that verb's level;
"perform" in front of it is wording (the researcher's correction). And with
`--all`, families whose centres are at cosine >= 0.90 are merged, because the
clusterer splits one piece of work by its wording.

**The chain was repaired on 2026-11-22 after a root-cause trace, and every
repair is a general rule with a switch, never a patch for this corpus.** The
trace (EXP-038, 59 cases) put the first fault of a bad statement in the
grouping (14), the extractor (13) and the sentence filter (11) more often than
in the writer (7). The researcher's framing the same day: the study's
contribution is the FRAMEWORK (postings in, weighted competency recommendations
out); the dashboard exists to show that it works. So a repair must be a named,
versioned, bilingual rule with a configuration switch, registered parameters,
tests, and its effect in the run report (EXP-040). What stands now:
`zoning-v2` (now v3) drops employer and admin text that has no header above it (eleven
content rules); `grouping-v2.4` reads the one work each phrase names, marks and
cuts catch-all families, merges families that are the same work (Android + iOS
become mobile; her decision), and gives a phrase that names only a general noun
the area the tools of its SENTENCE point to ("application development" beside
Kotlin is mobile). Since v2.4 a family is one work only when at least HALF of
its postings name that work (it was a quarter: 46 families of run v10 passed
with 25% to 50%, and two reviewers called them mixed; EXP-043). Three things she decided about that last rule (EXP-041): the
tools of the sentence only, never of the whole posting (that reading was right
about half the time); an area makes a general duty a competency of that area;
frontend and backend are layers and are NOT folded into "web". No two review
candidates on one level keep the same statement (`pernyataan_sama` until
rewritten). Never call a run on today's sentence pool a "whole corpus" run: the
study's corpus is still being collected; say "the postings collected so far".

**A quality enters a statement only when it is said of the competency's own
object** (`qualifiers-v4.1`, EXP-043). Two paid checks of formulation version 6
wrote "scalable" into statements such as "analyse business processes": the word
stood in a neighbouring list item (fixed in v3), or inside the phrase but in
the noun phrase of another object ("... and convert them into scalable
system designs"; fixed in v4). The first idea, a higher share threshold for
qualities, was withdrawn before any paid run: it would also have removed
fitting qualities ("reliable data pipelines", 17%), because the fault was the
object, not the share. Do not bring a share bar back as the fix for an
unfitting quality. A standard the statement itself names is not a standard of
it either ("Build CI/CD pipelines" is not built "sesuai CI/CD").

**A general duty is held back from the review candidates, and a pass bar written
before a paid run is not lowered.** The researcher's decisions of 2026-11-23
(EXP-045): a general duty that no tool places ("Develop solutions", "Improve
systems") is moved out of the review candidates (`contract-v2`, blocker
`statement_too_general`) and listed in the dashboard under "Tugas umum yang
banyak diminta", never dropped; a general object of which the postings state a
quality stays a competency ("Mengembangkan sistem yang skalabel"); a quality
enters a statement from 10% of the competency's postings (she left the value
to the developer; a registered starting value). She also left "Perform
programming" (2,421 postings) to the developer, "whatever is scientifically
best": the rule is applied to it like to every other statement, no exception
for a popular item. Do not add exceptions by demand. The rule reads a rule
statement as it reads a written one: an empty noun with a modifier that names
its domain is specific ("data solutions", "test-driven development"); run v12
had moved those out and is superseded by v13.
Formulation version 6 was checked five times on 40 competencies against a bar
written before any paid call (EXP-042); three checks were read by two
independent reviewers. Twice the bar failed on one point and the cause was
repaired upstream instead of the bar being lowered; the fifth check met it,
and only then were the statements written for all 532 review candidates of
run `e0_pool_all_v13` (495 accepted, $2.72; EXP-046). **Since 2026-12-04
`e0_pool_all_v19` is the current engineering run and draft `2026-0-draf14` the
current profile** (EXP-062; run v18 is a fault, not to be cited). Known and not
repaired: the English-word check is uneven, the marker sees about half of the
mixed families, 27 written statements are marked not work, 19 of the 468 have no
statement.

**The list is not stable under a tiny change of the evidence, and run v20 is not the current
run.** Run `e0_pool_all_v20` (dictionary v5, 2026-12-12, EXP-070) differs from v19 only in the
extractor's dictionary: a run of the same code with `--lexicon v2` equals v19 in all 972
competencies. The dictionary took 246 of 128,117 hard-skill units out (0.19%), and the
grouping answered by regrouping about a fifth of the working list (368 of 465 statements the
same, carrying 93.5% of the demand; "Define requirements" 769 and "Build APIs" 583 appear,
"Develop models" halves). No code fault: this is what `stability_not_validated` stands for.
Consequences: never read a difference between two runs below the top of the list as an
effect of the setting that was changed, unless a stability check says how much the list
moves by itself; and no statements were written for v20 and no draft 15 built, so the
dashboards still show draft 14 from v19 (dictionary v2): she decided on 2026-12-12 to wait
for the next full run, on a pool that is rebuilt only AFTER `main_1200` is drawn
(`gold_standard.sample` paragraph above). Do not pay for statements of v20.

**How much the list moves by itself is measured, and the difference between v19 and v20 is
inside it** (`competency/stability.py`, `stability-v1`, EXP-072, 2026-12-12, at her word). The
chain is run again on a finished run's own evidence table with a small random part left out;
a leave-out of nothing must give the base run back, and did (929 of 929). On run v20: leaving
out 0.2% of the hard-skill units (256), five draws, brings back 80% to 85% of the working
list's lines (90% to 95% of the demand) and 8 or 9 of the top 10; 296 of 456 lines return in
all five and carry 85% of the demand. v19 against v20 in the same measures: 79%, 8 of 10. So
never present a difference of that size between two runs as the effect of a setting. It is a
jump, not a slope (3 units: nothing; 1%: 76%; 5%: 65%), and it starts in the first stage of
the grouping: 256 units of rare phrases only change nothing (99.6% return), 10 of the 3,975
clustered phrases change a fifth of the list. The module sets no pass mark and must not set
`StudyFacts.stability_validated` (a test reads its source): "stabilitas minimum ditetapkan
dahulu" is HER decision, to be registered before the confirmatory run. A stability run needs
the sentence pool the base run read (it refuses a changed pool); its output is
`DATA/competency/stability/<run>/`.

**The steadier first grouping stage is a switch that stays off in code; she decided the next
full run uses it** (`GroupingConfig.steady_first_stage`, `grouping-v2.5`,
`--steady-first-stage`; EXP-073, built at her word; her "1. yes" of 2026-12-13). The cause of
the unstable list was one step of the pre-approval clusterer: the density clustering leaves
about half of the frequent phrases over, a recovery pass put them into one cluster, and an
oversize split cut that cluster into pieces by a COUNT (size / 25); the cut moves whenever the
pool changes. With the switch each leftover phrase is a family of its own and nothing is cut
by a count. Measured on a trial run built from run v20's own evidence
(`e0_pool_all_v20_steady`): 97% of the working list's lines return at a 0.2% leave-out (old
stage 82%), 95% at 1% (76%), 88% at 5% (65%). The price: the working list carries 25,350
postings of demand against 34,425, reaches 10,569 postings against 12,499 (56.6% against
67.0% of the 18,667 read; 61% against 72% of the 17,308 that have a hard-skill unit), and one
work stands as several lines more often. The code default stays False so
that every run up to v20 is reproduced by the plain command: a run takes the switch by its
flag and reports it (`report.json`, `grouping.later_switches`; read an older run through
`stability.later_switches_of`, because the first steady trial run still says "grouping-v2.4"
in its report). A run with the switch on and one with it off are not comparable line by
line; do not cite a trial run as a current run. Never bring back a cut by a count.

**Two work rules exist as switches; she decided the next full run uses the verbs rule and NOT
the join rule** (`attach_rare_by_work`, `verbs_of_one_process_are_one_word`; all three later switches on
is `grouping-v2.6`; EXP-075, 2026-12-13, built at her "2. yes"). The join rule lets a rare
phrase join the family that names its work: reach rises from 56.6% to 77.7% of the postings
read and all four trial runs meet the registered minimum stability, but two blind readers
called 16 of 40 lines one work against 32 (31) without it, and about three in ten joined
phrases do not name the work of their line (71% fit against 85%). The loss sits where a
phrase reaches a line through another verb of the same level, and where a statement is
narrower than its family's work ("Perform automated testing" over testing in general). The
verbs rule ("develop APIs" with "build APIs") is small and did no measured harm (52 sets
joined, one same-work pair of eight gone). Her decision of 2026-12-13 ("1. i go with your
recommendation"): the next full run is made with `--steady-first-stage
--verbs-of-one-process`, without `--attach-rare-by-work`; the code defaults stay off. Do not turn the join rule on for a draft, and do not loosen or
tighten it in place: a stricter form (the phrase writes the verb of the line it lands on) is
a NEW switch, measured the same way (`python -m competency.stability rerun`, the registered
check, a blind reading) on the same evidence, at her word. Stability is not purity: a MET
says nothing about whether the lines are one work.

**The minimum stability is registered, and MET says only that she may set the study fact.**
`docs/experiments/PREREG_minimum_stability.md` (`minimum-stability-v1`, registered 2026-12-13
after her "ok i agree", EXP-074) and `competency/stability_gate.py` carry the same values (a
test keeps them identical): 1% of the POSTINGS left out, ten draws (seeds 1 to 10), the Jaccard
of the top 25, 50 and 100, a mean of at least 0.75 at each and no draw under 0.60, after a
self-check that gives the base run back line for line. `python -m competency.stability_gate
--base <run>` answers MET / NOT MET / NOT READY and writes `minimum_stability.json` in the
run's stability folder; it never sets `StudyFacts.stability_validated` (a test reads its
source). Never change a value once a confirmatory run exists, and never lower one. A check on
an engineering run is a REHEARSAL: it goes in the registration's Evidence section, never in
its decision. The promotors have not seen the registration yet.

**"Di luar daftar" is a report beside a run, and its page is committed with `admin.py` or not
at all.** `competency/outside.py` (`outside-the-list-v1`, EXP-076; her request of 2026-12-12)
follows every hard-skill unit of a finished run to the furthest step it reached (working
list, held-back competency, family without a competency, no family) and writes
`outside_the_list.json`, `outside_units.parquet` and `outside_postings.parquet` beside the
run; nothing in the chain reads them and the module decides nothing (a test reads the
sources). `dashboard_v3/outside_view.py` shows them; `dashboard_v3/admin.py`, one of the nine
files above, imports it. Two denominators are both right and must be named: the postings
READ (18,667 in run v20) and the postings that have a hard-skill unit (17,308). After a new
run build it again: `python -m competency.outside build --run <run> --trace-filter` (the
trace repeats the extraction, so not while a chain run is going). The extractor reads English
and Indonesian only: postings in other languages (931 of 18,667) almost never reach the list,
which is a question about the pool, not a fault of the grouping; she decided on 2026-12-13
that they stay in the pool for now, so say the limitation wherever the pool is described.

**"Peta permintaan dan cakupan" is a draft page of the admin dashboard only**
(`dashboard_v3/quadrant_view.py`, `quadrant-view-v1`, 2026-12-18, at her word): demand against the
similarity to the nearest CP element. A box is a position with a question for the reviewer, never
one of the five recommendations; the page prints no count per box, because the coverage is unscored.
It needs a current `coverage_spektrum_cp.json` in the run. Do not put it on the public page before
she has checked the CP reference. It is committed with its `admin.py` hook, in a clean worktree.

**A participation verb before a named activity is read on the activity's level,
but the grouping keys the phrase on its object AS WRITTEN** (`deterministic-v2.4`,
her answers (4) and (6) of 2026-12-03, EXP-062). "Support user acceptance
testing" counts with "test" (C5); "support testing" keeps "support" and stays a
general duty ("names no object"); an adjective right against the activity names
its kind ("continuous integration") unless it is a quality, vague, general or
manner word. `grouping.WorkReader` reads objects with
`participation_verb_reads_as_light` OFF (`_object_reading`): when the grouping
used the new reading too (run v18), "support incident management" was keyed on
"incident" and two families broke. Do not let the grouping take the v2.4 object
reading; a test holds it.

**Nothing is a "kandidat tinjauan" until the researcher declares the corpus valid.**
The audit of 2026-12-03 (EXP-051) compared the build with the approved proposal;
its Tabel 3.8 gives "Korpus valid" as a condition of "kandidat tinjauan". Her
decisions that day: `contract-v3` (and `contract-v4` since 2026-12-16) gives a competency that nothing blocks the status
`eksploratif_menunggu_korpus` (a sub-label of "eksploratif") until SHE sets
`StudyFacts.corpus_valid_for_indonesian_claim`; code that means "the working list"
uses `competency.WORKING_STATUSES`, never a comparison with `"kandidat_tinjauan"`.
Demand is also given per country group (`competency/strata.py`, side file
`by_stratum.json`): she chose separate Indonesian figures and NO minimum, so no
status may depend on them. A community-defined okupasi counts as mapped and is
labelled "komunitas". The promotors' agreement is verbal and she needs no
signature: do not ask again. Check new work against the proposal's own text
(extract it from the `.docx`) before building; the audit report and the design
specs of the items the proposal promises and nothing yet delivers are in
`DATA/competency/method_scripts_2026-11/reviews_2026-12-02/`.

**Five rules changed on 2026-12-16 after an outside audit, at her word (EXP-080).** `contract-v4`:
a missing okupasi match no longer holds a competency back from the working list, it blocks only
"siap ditelaah formal". `delta-v2`: "menambah" and "memperdalam" need "kandidat tinjauan", so
every addition reads "pemantauan" until she declares the corpus valid. `d3-routing-v2`: the
working list is high risk (dated amendment in the registration). `tabel-3.9-v1.1`
(`governance.rules.DEFAULT_RULES`): a weak title ("Business Developer") is decided by its
description; v1.0 stays on disk and the pilot sample is never redrawn for it.
`test-opening-v1` (`PREREG_test_opening.md`, `seal.declare_opening`): the sealed test is opened
once, for the selected configuration and the comparators declared beforehand. Run v19 and draft
14 were made before these. The pilot is under way since about then: its gate is frozen.

**The audit findings that were still open were repaired on 2026-12-17, at her word (EXP-083;
`docs/AUDIT_TRAIL.md` section 3.3).** New readings, each with a switch that gives the old one back:
`labeling` 0.2.0 (a span is whole words), `retriever-v2` (examples from `train` rows only, unless
`stand_in=` names another pool), `router-v2`, `typing-v2`, `tabel-3.9-v1.2` and governance 1.2.0
(a duplicate is confirmed by exact similarity; of a set of copies an eligible one is kept),
`zoning-v3` (a "Job Type: Full-time" line heads no section), `temporal-v3`, `delta-v3`,
`capability-part-v2`. Runs up to v20 were made before them: `--zoning-v2` gives their sentence
filter back, and no difference between v20 and a later run may be read as an effect of one
setting. The zone filter calls `zoning.filter_evidence` since then; do not go back to reading
`keep` alone. `evidence.cohesion` is the FAMILY's first-stage figure; a competency's own is
`evidence.cohesion_own`. After the opening of July 2027 the hold-back guard keeps withholding
until `holdback release --reason --by`, which is her step. None of these rules is validated
against people.

**Paid calls can go through OpenRouter's batch service at about half the price**
(`labeling/batch.py`, `--batch`; EXP-079; she prefers it where nobody waits). Never delete
`batches.jsonl` in a run folder: it is what keeps a batch from being paid twice. Not for
`competency.formulate`, whose calls depend on each other. No real batch has been sent yet.

**The rating forms are a draft study** (`competency/statement_rating.py`, EXP-081). Without
`docs/experiments/PREREG_statement_rating.md` only a rehearsal ("GLADI") can be built. Never put
the key (`DATA/competency/rating_keys/`) beside the forms, and never let a model write the
Indonesian text of the rule statements without her saying so: it is one of the things compared.

**The future weight orders nothing until its table is checked against the report.**
`competency/future.py` (side file `future_relevance.json`) links a competency's own
skills and tools to the skills a published report lists and shows what the link
rests on. Since 2026-12-17 (`future-v2`, EXP-082, her decision) it reads the Future of Jobs
Report **2027** (Figure 3.6, net increase), from files made by `competency/build_future_v2.py`;
version 1 (hand-set scores) stays on disk unchanged. No row is checked yet: only her marks on
`LEMBAR_PERIKSA_external_prior_v2.xlsx` make a row "checked", unchecked rows give no lift, and the
sheet is never overwritten. The 2025 edition is a label and a sensitivity check
(`editions_must_agree`), never a source of the order beside 2027: the maximum would take its
higher figures. `priority_order_v2` sits beside the old order and is not the default. Never edit `future_domains.csv`: the old dashboards
read it.

**The Spektrum/CP reference is keyed but unchecked, and its coverage counts are not
results.** `DATA/spektrum_keahlian/reference_v1/` (`spektrum-cp-v1`, EXP-055) holds the
Teknologi Informasi rows of Kepmen 244/M/2024 Lampiran I and the 13 CP elements of
Dasar-dasar PPLG (Fase E), RPL and Pengembangan Gim (Fase F) from Keputusan Kepala BSKAP
046/H/KR/2025, verbatim with pages; every row is `verified: false` until SHE checks it,
and the loader refuses it without `--allow-unverified`. The old stub
(`spektrum_keahlian.json`, wrong programme names) stays byte-identical; a test pins it.
The Kepmen gives names only, no task descriptions (proposal 2.4.1 assumed otherwise).
`competency/reference_coverage.py` (`reference-coverage-v2`) writes the side file
`<run>/coverage_spektrum_cp.json`; it records the hashes it was computed from, and
`profile.build` refuses a stale one, so after any `competency.formulate` run it again.
Its statuses swing with every switch (working list "tercakup jelas" 2 to 76 across the
variants tried) and the embedder makes wrong matches on short clauses ("menganalisis
perangkat keras komputer" attracts testing duties): never quote a count from it before
the experts have scored a sample.

**SKKNI titles show how a statement is FORMULATED; the competencies come from
the market.** The promotors defined a competency on 2026-11-20 as a measurable
combination of knowledge, skills, abilities and behaviours, and called "develop
web application" a duty until it states how well, which standards and what
outcome. The researcher then corrected the developer: SKKNI unit titles are
examples of how to formulate a statement, not a format to translate the
market's competencies into; SKKNI is part of the problem (the programming
standard is from 2016). `competency/formulate.py` writes one SKKNI-style line
per competency from its own evidence (`competency/qualifiers.py`), uses SKKNI
wording only where a competency IS an SKKNI unit on the same level, and refuses
tools, numbers and standards the postings do not give. Do not bring back the
whole-unit writer of EXP-031 (elements, KUK): that was the misreading. A
"same as SKKNI" call keeps SKKNI wording only when a second model of another
family (`CONFIRM_MODEL`, Qwen) agrees: alone, the writer (GPT) was wrong in 4
of its 10 "same" calls (EXP-032). Do not drop that step to save a call; a
missed "same" costs nothing, a wrong one replaces the market's wording. The
reference judges of EXP-032 were Claude subagents, not experts. Since
version 5 (the researcher's decisions of 2026-11-21) competencies that are
not work or mix different works are MARKED by a focused call of their own
(`MARK_MODEL`), never left out, and a fitting standard or quality must be
written. Do not move marking back into the writer's prompt: as a sixth task
it missed a case its own rule named (EXP-034). An
OpenRouter cost read from the account lags: read it again later.

**Competencies are built from SKILL_HARD only, and KKNI never decides anything.**
Both are the researcher's decisions of 2026-11-19. Tools and technology are
attached to a competency by sharing a sentence; soft skills, work behaviours
and KNOWLEDGE-tagged terms by sharing postings, each with a share and a lift
(that last list is the developer's reading). Do not put
KNOWLEDGE or SKILL_SOFT back into `GroupingConfig.competency_tags` as the
default, and do not let the KKNI level into `contract.decide` or
`delta.priority_order`: tests hold both. The good statement writer is the
pre-approval generator, reached through `competency/v2_generator.py` (paid,
capped); the short rule statements are the free fallback. On the whole corpus
the grouping runs in two stages (`core_min_postings`, `attach_threshold`); a
flat attach threshold and an audit that counted attached phrases both went
wrong once (experiment log, EXP-027).

**If you are new here, read `docs/HANDOFF.md` first.** It says where every part
stands, what is decided, what is open and what was in progress when the last
session ended. `docs/experiments/EXPERIMENT_LOG.md` has every run with its
numbers. Keep both current: they are what lets the next person, or the next
assistant, continue without the conversation that produced the code.

**Warning signs are flags, never a filter, and the manual check is registered.** `governance/warning_signs.py` (`warning-signs-v1.2`, her agreement of 2026-12-09: "manual checks and flags warning signs") marks four signs (no employer named, personal e-mail, applying by chat or mobile number, a fee not negated) in the corpus profile; no ladder rule, pool or competency step may read them (a test holds it). The text of a posting the hold-back guard withholds is not scanned, measured or titled in the profile (`corpus-profile-v2`). Their precision is measured by `PREREG_posting_genuineness_check.md` (`genuineness-check-v1`, registered 2026-12-10 with her approval): never redraw the sample
once she has answered on the sheet (the code refuses), never tune a word list on that sample
(a new list is v2, measured on new postings), and never fill in her answers.

**A source leaves the study only through the register, and only with a recorded decision.**
`governance/configs/source_exclusions.json` (`source-exclusions-v1`, 2026-12-11) is one switch for
three effects: `acquisition/run_batch.py` refuses the source, `governance/ladder.py` (governance
1.1.0) counts it out of N_eligible, and the MAIN gold-standard draw takes none of its sentences
(pilot and practice are never redrawn). An entry acts only as `agreed` with `agreed_on` and
`agreed_by`; a `draft` excludes nothing. LinkedIn is there as a DRAFT of K13
(`docs/corpus/drafts/K13_DRAF_mengeluarkan_LinkedIn.md`, EXP-066): never set it to `agreed`
until she says her promotors agreed, and then follow the steps in that draft.

**The dashboards in `dashboard_v3/` must stay unable to collect, pay or touch
the gold standard.** A test reads their source for it. Publishing a profile is
a draft unless a person ticks "sah untuk dirilis"; never make that the default.
`dashboard/` and `dashboard_v2/` are the pre-approval dashboards: `dashboard/`
still imports `pipeline_orchestrator` (see the first trap of this section).

**`python -m acquisition.monthly run --go` really collects.** Without `--go` it
is a preview and touches no network. It adds a schedule on top of
`acquisition.run_batch` and no fetching code of its own (a test checks this). Do
not run it with `--go` as a side effect of something else, and do not raise the
limits in `configs/monthly_roster.json` (25 queries per session and 24 h rest
for detail-fetch platforms): they are the standing constraints of §6. A source can be held
back until a date with `paused_until` and `paused_reason` in the roster (2026-12-23: she closed
the December round without Jobstreet after four HTTP 403 answers; it comes back by itself on
2027-01-01). A pause is her decision: never remove one early to "catch up".

**Bare-`python` root launchers are not the pattern; `run.ps1` is.** The last one,
`plot_aggregated.bat`, was moved to `legacy/` on 2026-11-19 with its two
siblings: it called bare `python` (no ML packages since the 2026-05-12 venv
migration) and `aggregate_results.py`, which was already in `legacy/`.

**A clean-up audit on 2026-11-19 found almost nothing else to move, and that is
the correct result.** Of 250 tracked code files, 10 were pre-approval, unnamed
in the plan and unreachable from live code; after reading them only
`plot_aggregated.bat` was certainly dead. The roughly twenty old-looking scripts
at the repo root are still launched by `pipeline_orchestrator.py`, which
`dashboard/app.py` imports (first trap of this section). They can go only when
the researcher agrees that `dashboard/` and `dashboard_v2/` are retired in
favour of `dashboard_v3/`. **She decided on 2026-11-19 to keep the old
dashboards** ("might still be useful"), so the old orchestrator and everything
it launches stay LIVE. Do not quarantine them.
Of the two entry-point scripts that were unsure: `ingest_future_domains.py`
stays, because it is the generator of `future_domains.csv` (plan-named, and read
by `competency/temporal.py`) and holds its source citations;
`skill_trend_holdout_validation.py` went to `legacy/` after the researcher
confirmed she does not run it (it reads the pre-approval `results/` files).

**No CI exists.** No `.github/`, no Makefile. Nothing is "run by CI", so that
can never be the reason a file is live. (A scheduled job that kept the hosted
annotation page awake was added and removed on 2026-12-04: GitHub would not run
it while her account is locked over billing, and she chose to wake the page by
hand.)

---

## 5. The live map

Authoritative detail is in `docs/IMPLEMENTATION_PLAN.md` §0. Orientation only:

| Layer | Modules | Status |
|---|---|---|
| 0 — acquisition | `acquisition/` (adapters, batch store, cadence; `monthly` = the monthly round as one command, driven by `configs/monthly_roster.json`), `job_scraping/` | NEW / ADAPT |
| 1 — corpus governance | `preprocess_jobs_pipeline.py`, `scripts/audit_corpus_lineage.py`, `governance/` (`rules.py`, `ladder.py`, `zoning.py` = duty/requirement sentence filter, `config_registry.py`, `holdback.py`, `leak_check.py`, `operating_model.py` + `decisions.py` = the draft operating model and the decision register, `corpus_profile.py` = one row per collected posting without text, for the data explorer; `warning_signs.py` = four flags that a posting may not be genuine, flags only; `genuineness_check.py` = the manual check of a sample that measures them), `it_relevance_filter.py` | ADAPT / NEW |
| 2 — gold standard | **`gold_standard/`** (pool, sampling, splits, IAA, seal; and the post-annotation kit: `after_annotation` = one command, `gate`, `calibration`, `adjudicate`, and `materialise` = seal the test labels and export train/dev for the models — see `docs/RUNBOOK_after_annotation.md`), `annotation_server/`, `gold_labeling_ui/` | **current work** |
| 2b — silver labels | `labeling/` (verifier, alignment, consensus, guideline-only prompt pack, OpenRouter runner with a hard spending cap, a SYNTHETIC guideline-conformance set and a SkillSpan probe for measuring prompt changes; output goes to the gitignored `DATA/labeling/`, never under `DATA/gold_standard/`), `gold_standard/metrics.py` (the one shared evaluation engine) | NEW, **current work** |
| 3 — extraction | **`fivetag/`** (every condition of proposal §3.3.1–3.3.3 behind one interface: E0 rules + versioned lexicon, E1/E2 encoder with layered BIO and the DAPT script, E3 GLiNER adapter, E4/E5 LLM with retrieval, E6 router, D1–D3 classifiers, `benchmark`; see `fivetag/README.md`), `baseline_versions/` (pre-approval benchmark material), `extraction_typing.py` (v1 classifier, still feeds the v1 competency stages), `llm_client_router.py` | NEW, **current work** / ADAPT |
| 4–5 — competency | **`competency/`** (five-tag evidence table → groups with the six validity statuses → grounded statement → KKNI / okupasi → status contract; one command, `python -m competency.pipeline`; plus `temporal` (windows, trend, volatility, persistence), `coverage` (four statuses against SKKNI or an uploaded curriculum), `delta` (five recommendation kinds), `endtoend` (P1–P3 and the two ablations), `structure` (the verbs and the knowledge of a competency), `termmap` (cluster map of knowledge terms and technologies); see `competency/README.md`). It REUSES `clustering/`, `pipeline_scientific_audits.py`, `competency_kkni_labeller.py`, `occupation_mapper.py`. `competency_generator_v2.py` and `competency_evidence_repair.py` are the pre-approval chain, still driven by `scripts/run_full_v2_pipeline.py` for the old dashboard | NEW, **current work** / REUSE |
| 6 — labels & refs | `competency_kkni_labeller.py`, `occupation_mapper.py`, `kkni.py`, `DATA/skema_okupasi_*`, `DATA/spektrum_keahlian/` | ADAPT |
| 7 — trends | `skill_time_trend_analysis.py`, `future_weight_mapping.py`, `future_domains.csv` | ADAPT |
| 8 — delivery | **`dashboard_v3/`** (`public.py` reads a published profile, shows the cluster map (`termmap_view.py`) and audits an uploaded curriculum; `admin.py` shows runs, works the two human review queues, publishes profiles and has the data explorer "Jelajah data" (`explorer_view.py`: composition, Tabel 3.9 outcomes, time, the E0 labels, one posting's text through the hold-back guard; every result has an "ⓘ Penjelasan" button, `common.explain`); both read-only towards collection, paid models and the gold standard), `competency/profile.py` (versioned profile), `competency/figures.py` (every chart, from the output files). Pre-approval and still wired to the old chain: `scripts/build_*_package.py`, `dashboard_v2/app.py`, `dashboard/`, `expert_review.py` | NEW, **current work** / ADAPT |
| chassis | `scripts/run_full_v2_pipeline.py` | ADAPT |

`gold_standard/` is the most current and best-tested part of the repo
(268 passing tests, a group-aware splitter with 17 fail-closed invariants, and
two pre-registrations). Treat it as the reference for how new work should look.

---

## 6. Data policy — the corpus is local only

The scraped job-posting corpus was **purged from all git history on 2026-11-17**
and force-pushed. The repo is **public**. Never commit:

- `DATA/preprocessing/`, `DATA/skillspan_ours/`, `DATA/samples/jobs_sample.csv`
- `DATA/fivetag/` (train/dev rows exported from the gold standard, LLM benchmark
  runs, checkpoints), `DATA/labeling/` (ensemble runs), `DATA/competency/`
  (evidence packages) and `DATA/taxonomies/` (raw O*NET / ESCO downloads)
- `results/`, `results_run1|3|4/`, `results_aggregated/`
- `skill_llm_*.jsonl`, `selected_skill_samples_*.html`
- `DATA/labels/gold_{skills,knowledge}*.csv`,
  `feedback_store/human_verified_skills.csv` — these embed raw Indeed job ids
  (`in-<16hex>` → `indeed.com/viewjob?jk=<id>`) plus lifted posting phrases, so
  they are **re-identifiable** even though the annotations are our own work.

`.gitignore` enforces all of the above; `git check-ignore` was verified for
every path. Pre-rewrite history is preserved outside the repo at
`D:\Projects\_skill-extraction-backup-2026-11-17\pre-purge-full.bundle`
(226 MB, all 133 commits, `git bundle verify` passed) — **do not delete it.**

**No posting id in any tracked file.** On 2026-11-22 the documenting of the method found 53 real
posting ids (`u-` + 16 hex) in committed review notes, a README and a test, and one employer's name
in two docstrings; they were removed (EXP-039). The researcher left the history question to the
developer, who decided NOT to rewrite the history a second time: the ids are one-way hashes of
posting links with no text, the name is a public company's, and a rewrite would change every
commit id again. `tests/test_public_repo_hygiene.py` now fails on any id of a posting's shape in a
tracked or new file; use invented ids (`u-0123456789abcdef`) in examples and tests.

Still open: past public exposure is not undone (the data was reachable for ~6
months; forks and caches keep it). A de-identified label release (hashed
`job_id`, no verbatim spans) is publishable later as its own decision.
`baseline_versions/**/datasets/*.jsonl` is SkillSpan-derived (Zhang et al.) and
was **not** purged — redistributing a reformatted copy of a licensed research
dataset is an undecided licence question.

### Collection constraints (standing, not negotiable)

- API keys and tokens never go in chat or git (`api_keys/` is gitignored).
- No anti-bot or detection evasion; respect `robots.txt`.
- A new external source needs a ToS/ethics audit plus promotor sign-off,
  recorded as a Kn decision in `docs/corpus/SOURCE_AUDIT.md`.
- Jobstreet sessions: ≥24 h cooldown, ≤25 terms / ~1,500–2,000 details per
  session, circuit breaker on 403/429.

---

## 7. `legacy/` — the quarantine

`legacy/` holds pre-approval code that nothing live reaches. It is kept, not
deleted, so provenance survives; it is **not** a source of requirements and
must never be imported by live code.

`tests/test_legacy_boundary.py` enforces this and fails if live code imports
from `legacy/`. If you need something in there, the answer is to port it
deliberately under the plan — not to import it.

---

## 8. Conventions

- `TODO.md` at the repo root is the researcher's running to-do list for the whole
  study (local, gitignored). When a task is finished, added or changed, update
  that file: tick the box, move finished items to "Done", and change the "Last
  updated" date. Keep its wording plain; the reader is the researcher, not a
  developer.
- Commit messages: conventional prefixes (`feat(scope):`, `fix:`, `chore:`,
  `docs:`). Say *why*, and state what was verified rather than asserting it
  works.
- Pre-registrations live in `docs/experiments/PREREG_*.md`. Amend the
  **evidence** section, never the registered decision, and date the
  registration before results exist.
- Adversarial review findings go in `docs/experiments/*_findings.md` with a
  resolution log. Findings that stay open are listed as open.
- **`docs/CONFIG_REGISTRY.md` is generated, never edited.** It lists every
  version, prompt hash, dictionary hash and threshold with its status
  (registered / decided / by design / starting value). After changing any of
  them run `python -m governance.config_registry`; `tests/test_config_registry.py`
  fails until you do.
- **Every experiment gets an entry in `docs/experiments/EXPERIMENT_LOG.md` on
  the day it is run** (researcher's instruction, 2026-11-19: she writes the
  dissertation from it). An experiment is anything that produces a number
  someone might quote: a model run, a prompt comparison, a rehearsal, a trial
  that cost credit. The entry gives the question, data, settings and versions,
  the numbers copied from the output files, the cost, the file paths, the
  status (DEVELOPMENT / REHEARSAL / ENGINEERING / CONFIRMATORY) and the limits.
  Never renumber or delete an entry. A run that is not in the log should be
  treated as not having happened.
- Report measured numbers, not expectations. If a suite fails, say so with the
  output.
