# Experiment log

Every experiment run in this study is recorded here, at the time it is run:
what was asked, on which data, with which settings, what came out, what it
cost, where the output files are, and what it does **not** show.

Owner: Listyanti Dewi Astuti. Started 2026-11-19. Entries before that date were
reconstructed on 2026-11-19 from the stored result files; every number in them
was re-read from those files, not copied from notes.

## How to read the status of an entry

| Status | Meaning | May it be reported as a finding? |
|---|---|---|
| **DEVELOPMENT** | Run on development data to build or choose something (a prompt, a rule, a model). | No. It may be reported as *how the instrument was developed*. |
| **REHEARSAL** | Run on stand-in data to prove a procedure works before the real data exist. | No. |
| **ENGINEERING** | Run on real corpus text with a component whose accuracy is not yet measured. | No. |
| **CONFIRMATORY** | Run on the gold standard or the sealed test set under a rule registered beforehand. | Yes. |

**As of 2026-11-19 there is no CONFIRMATORY entry.** The gold standard does not
exist yet. Nothing below is a result of the study.

## Rules for adding an entry

1. Add the entry on the day the experiment is run, before interpreting it.
2. Give it the next number. Never renumber, never delete; a superseded entry is
   marked superseded and kept.
3. Copy numbers from the output files, and name the files.
4. State the cost, the versions (prompt, lexicon, rules, model) and the seed.
5. Write the limits before the conclusion.

## Settings shared by the LLM experiments

- Access: OpenRouter only. Models and list prices used for the spending guard
  (USD per million tokens, input / output): `openai/gpt-5.4-mini` 0.75 / 4.50;
  `anthropic/claude-haiku-5.5` 0.10 / 0.50; `qwen/qwen3.8-flash` 0.15 / 0.47.
- Temperature 0; JSON output requested; hidden reasoning switched off
  (`reasoning: {"effort": "none"}`) from EXP-002b onwards.
- Prompt versions (`labeling/prompts.py`; each has a frozen SHA-256):
  `v0-guideline-only` (the condensed guideline B v3.0, no examples),
  `v1-sh-action-and-noun-lists`, `v2-boundary-conventions`.
- Every model answer passes the deterministic verifier (`labeling/verify.py`)
  before it is counted, unless the entry says "as returned".
- "Charged" is the larger of the provider's reported cost and the list-price
  estimate, so it is an upper estimate of what was spent.

## Development data sets

None of these is the gold standard, and none comes from the study's corpus
except where stated.

| Name | What it is | Size | Reference made by |
|---|---|---|---|
| Conformance set v0 | Invented sentences, one or more per guideline rule (`labeling/conformance.py`) | 109 items, 135 expected spans | Written by the AI assistant from the guideline; reviewed and approved as a whole by the researcher, 2026-11-18 |
| SkillSpan-G batch 1 | Real sentences from the public SkillSpan dev file, annotated under guideline B v3.0 with conventions C1–C6 | 42 items, 74 expected spans | Drafted by the AI assistant; reviewed and approved by the researcher, 2026-11-18 |
| SkillSpan-G batch 2 | Same, different sentences | 58 items, 120 expected spans | Same; approved 2026-11-19 |
| SkillSpan probe | 100 seeded SkillSpan dev sentences with SkillSpan's own two labels (seed 20261118) | 100 sentences, 160 skill spans | SkillSpan's annotators (Zhang et al., 2022) |
| SkillSpan (full) | The released SkillSpan files | 4,800 / 3,174 / 3,569 sentences | SkillSpan's annotators |
| Synthetic rows | Template-generated sentences (`fivetag/synthetic.py`) | any size | By construction |
| `pilot_100` | 100 sentences of the study's corpus, drawn for the pilot annotation | 100 | **No reference yet**: the experts have not annotated |
| Pool sample | Postings sampled from the study's sentence pool (seed 7) | about 20,000 sentences, 581 postings | None |

The three reference sets written with the AI assistant are **partial**: they
list only the spans the guideline settles. A model's extra span is therefore not
necessarily wrong, so precision is not defined on them. What is reported is
"expected spans found" and "items passed" (an item passes when every expected
span is found and no forbidden span is produced).

---

## EXP-001 — Learning curve for the size of the gold standard

- **Date / status:** 2026-11-16 · DEVELOPMENT
- **Question:** how many annotated sentences are worth paying for?
- **Record:** `docs/experiments/PREREG_gold_standard_size.md` (the registration
  and its evidence) and `docs/experiments/learning_curve/` (script and outputs).
  The figures are in those files and are not repeated here.

## EXP-002 — First run of the three-model ensemble (smoke test)

- **Date / status:** 2026-11-18 · DEVELOPMENT
- **Question:** does the ensemble run end to end, and do the models return usable output?
- **Data:** `practice_10` (10 corpus sentences, the annotators' warm-up split).
- **Method:** prompt v0, three models, verifier, alignment, consensus.

| Run | Hidden reasoning | Candidates | Unanimous | Majority | Charged |
|---|---|---|---|---|---|
| a. `practice_10_d03786b2` | provider default | 46 | 7 | 10 | $0.0280 |
| b. `practice_10_4a57334b` | off | 51 | 15 | 11 | $0.0209 |

- **Finding for the method:** with hidden reasoning left on, one model spent its
  token allowance on reasoning and returned empty answers for some sentences.
  Hidden reasoning is off in every later run, and an empty answer counts as an
  invalid output.
- **Limits:** ten sentences; no reference.
- **Files:** `DATA/labeling/runs/practice_10_*`.

## EXP-003 — Do the models keep the verb of a skill phrase? (SkillSpan probe)

- **Date / status:** 2026-11-18 · DEVELOPMENT
- **Question:** the researcher observed that the models cut the operational verb
  off hard-skill spans. How often?
- **Data:** SkillSpan probe (100 sentences, 160 human skill spans).
- **Measure:** of the human skill spans a model overlapped with a skill-type
  span, the share whose head (first word) it kept.

| Prompt | GPT-5.4 mini | Claude Haiku 5.5 | Qwen 3.8 Flash | Charged |
|---|---|---|---|---|
| v0 | 131/143 = 91.6% | 98/111 = 88.3% | 121/130 = 93.1% | $0.1954 |
| v1 | 122/141 = 86.5% | 102/116 = 87.9% | 110/119 = 92.4% | $0.2259 |

- **Reading:** the head is kept about nine times in ten under v0; v1, written to
  improve this, did not improve it.
- **Limits:** SkillSpan's skill label is not the study's SKILL_HARD.
- **Files:** `DATA/labeling/runs/skillspan_probe_*/skillspan_score.json`.

## EXP-004 — Do the models follow each guideline rule? (conformance set)

- **Date / status:** 2026-11-18 · DEVELOPMENT
- **Data:** conformance set v0 (109 items, 135 expected spans).

| Prompt | GPT items / spans | Haiku items / spans | Qwen items / spans | Unanimous candidates | Charged |
|---|---|---|---|---|---|
| v0 | 106 / 130 | 103 / 125 | 108 / 134 | 125/140 | $0.2009 |
| v1 | 107 / 134 | 106 / 130 | 109 / 135 | 130/142 | $0.2332 |
| v2 | 106 / 134 | 105 / 130 | 108 / 134 | 130/144 | $0.2793 |

- **Limits:** invented sentences, most of them the guideline's own examples; the
  set is close to its ceiling and cannot separate the prompts.
- **Files:** `DATA/labeling/runs/conformance_v0_*/conformance_score.json`.

## EXP-005 — Prompt versions on real sentences, batch 1

- **Date / status:** 2026-11-18 · DEVELOPMENT. **Batch 1 was used to write
  prompts v1 and v2**, so it cannot judge them.
- **Data:** SkillSpan-G batch 1 (42 items, 74 expected spans).

| Prompt | GPT found / items | Haiku found / items | Qwen found / items | Charged |
|---|---|---|---|---|
| v0 | 47 / 19 | 51 / 22 | 57 / 27 | $0.0817 |
| v1 | 50 / 21 | 43 / 20 | 54 / 24 | $0.0945 |
| v2 | 55 / 25 | 55 / 28 | 57 / 28 | $0.1126 |

- **Files:** `DATA/labeling/runs/skillspan_guideline_{f342a899,6c256264,079f7d73}`.

## EXP-006 — Prompt versions on unseen sentences, batch 2

- **Date / status:** 2026-11-18 (sentences approved 2026-11-19) · DEVELOPMENT
- **Question:** is v2 better than v0 on sentences that were not used to write it?
- **Data:** SkillSpan-G batch 2 (58 items, 120 expected spans).

| Prompt | GPT found / items | Haiku found / items | Qwen found / items | Charged |
|---|---|---|---|---|
| v0 | 101 / 41 | 111 / 50 | 106 / 46 | $0.1127 |
| v1 | 105 / 43 | 109 / 48 | 107 / 46 | $0.1305 |
| v2 | 98 / 40 | 113 / 52 | 112 / 50 | $0.1547 |

Paired comparison v0 against v2, exact McNemar test on the expected spans
(found under one prompt only):

| Model | Batch 2: only v0 / only v2 / p | Both batches (194 spans): only v0 / only v2 / p |
|---|---|---|
| GPT-5.4 mini | 12 / 9 / 0.664 | 16 / 21 / 0.511 |
| Claude Haiku 5.5 | 3 / 5 / 0.727 | 12 / 18 / 0.362 |
| Qwen 3.8 Flash | 0 / 6 / 0.031 | 4 / 10 / 0.180 |

- **Conclusion:** v2 is not shown to be better than v0. **Decision: v0 stays
  the default prompt.** No prompt is final until it is chosen on the gold dev
  split.
- **Limits:** 58 items; three comparisons, uncorrected for multiplicity; the
  reference is partial.
- **Files:** `DATA/labeling/runs/skillspan_guideline_b2_*`.

## EXP-007 — The ensemble on the pilot sentences (stored, blind)

- **Date / status:** 2026-11-19 · REHEARSAL of the labelling run; its output is
  the LLM side of the comparison the pilot exists to make.
- **Data:** `pilot_100`. **No reference exists yet.**
- **Method:** prompt v0, three models. Run `pilot_100_f342a899`.
- **Result:** 341 candidate spans; 135 unanimous (39.6%), 89 majority (26.1%),
  12 boundary disagreements. Charged $0.2029.
- **Blindness:** the output is under `DATA/labeling/`, never under
  `DATA/gold_standard/`; the annotators do not see it.
- **What it will be used for:** `labeling.versus_gold` once the experts' gold
  exists (runbook step 6).

## EXP-008 — Rehearsal of the post-annotation procedure

- **Date / status:** 2026-11-19 · REHEARSAL, synthetic annotators
- **Method:** the three LLMs stood in for the three annotators on `pilot_100`
  (`labeling/rehearsal.py`); then the agreement report, the registered go/no-go
  gate, the calibration page, the adjudication worksheet and the gold
  finalisation were run in order.
- **Result:** every step ran; the gate printed GO. The agreement figures of
  this rehearsal describe three LLMs, not experts, and are not reported.
- **Files:** `DATA/gold_standard/_synthetic/rehearsal/pilot_100/` (quarantined;
  marked SYNTHETIC_DO_NOT_CITE).

## EXP-009 — Rehearsal of "LLMs against the experts' gold"

- **Date / status:** 2026-11-19 · REHEARSAL, synthetic gold
- **Method:** `labeling.versus_gold` on run EXP-007 against the rehearsal gold of
  EXP-008 (100 sentences, 224 gold spans).
- **Result:** the command runs and labels every line SYNTHETIC. Strict F1:
  GPT 0.778, Haiku 0.822, Qwen 0.849; unanimous-only ensemble precision 1.000,
  recall 0.603.
- **Limit that voids the numbers:** the rehearsal gold was made from the same
  three LLMs, so the comparison is circular. It shows the command works and
  nothing else.

## EXP-010 — The rule baseline E0 on the development sets

- **Date / status:** 2026-11-19 · DEVELOPMENT
- **Method:** `fivetag.evaluate dev`; rules `e0-rules-v1`, lexicon v1
  (SHA-256 `dadafcd01247…`). No model, no cost.

| Set | Expected spans found | Items passed | By tag (found/expected) |
|---|---|---|---|
| Conformance | 128/135 | 106/109 | SH 37/37, SS 9/9, KN 18/25, TT 51/51, WB 13/13 |
| SkillSpan-G batch 1 | 41/74 | 16/42 | SH 13/20, SS 8/30, KN 3/3, TT 13/13, WB 4/8 |
| SkillSpan-G batch 2 | 106/120 | 49/58 | SH 16/24, SS 2/6, KN 8/8, TT 76/76, WB 4/6 |

- **Limit that matters:** the lexicon and rules were written with these very
  sets in view. The figures are optimistic and say nothing about unseen postings.

## EXP-011 — The deterministic classifiers D1, D2, D3 on reference spans

- **Date / status:** 2026-11-19 · DEVELOPMENT
- **Method:** each reference span is given with its boundaries; the model must
  return its tag. `typing-v1`, lexicon v1.

| Set (spans) | Model | Macro-F1 | Correct of decided | Abstain | Conflict |
|---|---|---|---|---|---|
| Conformance (135) | D1 | 0.951 | 98.4% | 6.7% | – |
| | D2 | 0.953 | 98.4% | 5.9% | – |
| | D3 | 0.951 | 98.4% | 5.9% | 0.7% |
| Batch 1 (74) | D1 | 0.843 | 96.2% | 29.7% | – |
| | D2 | 0.855 | 96.2% | 29.7% | – |
| | D3 | 0.837 | 96.1% | 28.4% | 2.7% |
| Batch 2 (120) | D1 | 0.881 | 99.1% | 9.2% | – |
| | D2 | 0.882 | 99.1% | 8.3% | – |
| | D3 | 0.881 | 99.1% | 8.3% | 0.8% |

- **Limits:** same as EXP-010 (the word lists were written with these sets in view).

## EXP-012 — LLM output as returned, after the verifier, and through the router

- **Date / status:** 2026-11-19 · DEVELOPMENT. Free: re-reads the answers of EXP-005/006 (prompt v0).
- **Conditions:** E4 = spans as the model returned them; "+verifier" = the same
  answers after the deterministic verifier; E6 = E0 first, the model's verified
  answer only for sentences where a router trigger fires (`router-v1`, untuned thresholds).

Expected spans found (batch 1 of 74 / batch 2 of 120):

| Model | E4 as returned | + verifier | E6 router | Sentences escalated |
|---|---|---|---|---|
| GPT-5.4 mini | 47 / 103 | 47 / 101 | 44 / 109 | 28 of 42 / 36 of 58 |
| Claude Haiku 5.5 | 51 / 113 | 51 / 111 | 50 / 115 | same |
| Qwen 3.8 Flash | 57 / 108 | 57 / 106 | 50 / 110 | same |
| E0 alone | 41 / 106 | | | |

- Output structure: valid JSON in 98–100% of answers; 0–1.2% of returned spans
  were not in the sentence.
- **Open observation:** on batch 2 the verifier removed two correct spans for
  each model. Not yet investigated.
- **Limits:** the router's thresholds are starting values; it escalated about
  two thirds of the sentences.

## EXP-013 — Wiring check on synthetic sentences

- **Date / status:** 2026-11-19 · REHEARSAL
- **Method:** `fivetag.benchmark synthetic`: 600 synthetic training sentences,
  200 for scoring; E0, a tiny randomly initialised encoder as E1, and E6 with an
  oracle in place of the LLM.
- **Result (last run of the day):** strict F1 0.789 (E0), 0.926 (toy E1), 0.912 (E6 with oracle). The
  toy encoder's dev F1 rose from 0 to 0.885 in eight epochs in a smoke run.
- **What it shows:** the training loop learns and the scoring is wired
  correctly. The numbers have no other meaning.

## EXP-014 — GLiNER without training (E3, zero-shot)

- **Date / status:** 2026-11-19 · DEVELOPMENT
- **Method:** `urchade/gliner_multi-v2.1`, `gliner` 0.2.30, label descriptions
  `gliner-labels-v1`, CPU, about 5 sentences per second.

| Threshold | Conformance (135) | Batch 1 (74) | Batch 2 (120) | Technology spans, batch 2 |
|---|---|---|---|---|
| 0.5 | 52 | 9 | 56 | 54/76 |
| 0.3 | 63 | 13 | 73 | 62/76 |

- **Reading:** untrained GLiNER behaves as a technology tagger. It finds almost
  no action phrases (batch 2: 1/24 at 0.5, 8/24 at 0.3) or soft skills.
- **Limits:** one set of label descriptions; no fine-tuning.
- **Files:** `DATA/fivetag/rehearsal/e3_dev_{0.5,0.3}.json`.

## EXP-015 — Training rehearsal of E1 on SkillSpan (Kaggle)

- **Date / status:** 2026-11-19 · REHEARSAL
- **Question:** does the E1 code, on a real encoder and GPU, reach the scores
  published for SkillSpan?
- **Data:** SkillSpan (full), its two labels mapped onto two of the five tag
  layers (SKILL → SH, KNOWLEDGE → KN). "Test" here is SkillSpan's own test file.
- **Method:** `fivetag.skillspan_rehearsal`; layered BIO; batch 16; body
  learning rate 3e-5, head 1e-3; seed 42; best epoch chosen on dev; Tesla T4.

| Run | Encoder | Epochs | Dev strict F1 (95% CI) | Test strict F1 (95% CI) | Test partial F1 | Test skill / knowledge | Minutes |
|---|---|---|---|---|---|---|---|
| a | xlm-roberta-base | 6 | 0.551 (0.525–0.577) | 0.557 (0.533–0.583) | 0.687 | 0.483 / 0.622 | 11.9 |
| b | bert-base-cased | 6 | 0.499 (0.472–0.526) | 0.510 (0.486–0.535) | 0.651 | 0.421 / 0.589 | 10.6 |
| c | xlm-roberta-base | 20 | 0.582 (0.556–0.606) | 0.591 (0.566–0.616) | 0.708 | 0.533 / 0.642 | 40.1 |

Published (Zhang et al., 2022, mean of five seeds, trained on 5,866 sentences
including a source that was not released): combined 59.35 (BERT-base, dev) and
59.73 (best model, test); skill 56.64 and knowledge 63.88 on test.

Dev strict F1 by epoch in run c: 0.251, 0.415, 0.513, 0.539, 0.534, 0.546,
0.544, 0.562, 0.564, 0.561, 0.560, 0.574, 0.579, 0.563, 0.574, 0.582, 0.580,
0.581, 0.578, 0.575.

Checks made to explain the gap after run a:
- not the multilingual encoder (run b is lower, not higher);
- not the data copy: against the original release (`jjzha/skillspan`), same
  sentence counts and span lists differing in 5 of 11,543 sentences;
- the number of epochs: run c closes the gap. The paper trained 20 epochs with a
  CRF layer.
- With the real XLM-RoBERTa tokenizer, 2,161 of 2,162 dev spans survive the
  conversion to tags and back.

- **Decision:** the default number of epochs was raised from 10 to 20 and early
  stopping (`patience`) was added.
- **Limits:** one seed per run; English; two labels; not the study's task.

## EXP-016 — Effect of dictionary version 2 (O*NET)

- **Date / status:** 2026-11-19 · DEVELOPMENT
- **Method:** lexicon v2 = v1 + 165 technology names derived from O*NET 30.2
  "Technology Skills" (SOC 15-12xx, hot or in-demand; rules in
  `fivetag/build_lexicon_v2.py`). E0 run with each version.
- **Result:** no change on the three development sets (same spans found, same
  items passed). On 20,000 pool sentences (seed 7): technology spans 5,353 (v1)
  and 5,528 (v2), +175 (3.3%); sentences with a technology 2,568 and 2,641.
- **Limits:** the new hits were read by the developer only (they look like
  technologies: "Windows", "EC2", "Power Automate"); no precision estimate.

## EXP-017 — First run of the competency chain

- **Date / status:** 2026-11-19 · ENGINEERING
- **Data:** pool sample, seed 7: 20,021 sentences from 581 postings.
- **Method:** `competency.pipeline e0`: evidence from E0 (lexicon v2);
  grouping `grouping-v1` (multilingual MiniLM embeddings, HDBSCAN, cohesion
  floor 0.55, no per-phrase frequency filter); deterministic statements;
  KKNI labeller and okupasi mapper; contract `contract-v1` (at least 5
  postings, grounding at least 0.80: starting values). No LLM. About 4 minutes.
- **Result:** 14,451 evidence units (SH 5,138; SS 1,874; KN 1,007; TT 5,495;
  WB 937). 7,447 of 8,019 groupable units were grouped into 528 groups: 445
  valid, 27 to split, 25 low frequency, 24 support process, 4 out of domain, 3
  mixed domain. 445 statements: 271 kandidat tinjauan, 174 eksploratif (121 for
  fewer than 5 postings, 81 with no okupasi match). 82 statements use a default
  verb. KKNI level assigned to 17 of 445. 433 statements in English, 12 in
  Indonesian.
- **An earlier attempt the same day,** with the clusterer's own "phrase seen in
  at least 2 postings" filter, kept 360 of 5,111 distinct phrases and grouped
  2,626 of 8,019 units into 31 groups. The filter was switched off for five-tag
  phrases and rarity is judged per group.
- **Limits:** the evidence is from the rule extractor, whose accuracy is
  unknown; statements inherit its mistakes; counts are from 581 postings.
- **Files:** `DATA/competency/runs/e0_pool20k/`.

## EXP-018 — Conflict routing rehearsal and adjudicator trial

- **Date / status:** 2026-11-19 · REHEARSAL. The rule was registered first
  (`PREREG_d3_conflict_routing.md`, `d3-routing-v1`).
- **Data:** the evidence of EXP-017.
- **Result:** 130 conflicts in 14,451 units (0.9%): 31 disagreements, 99 where
  one classifier abstained. Risk: 26 high, 104 others (all inside the audit
  sample of 150). Trial adjudicator `anthropic/claude-haiku-5.5`: 130 usable
  answers of 130; sided with D2 in 99, with D1 in 22, with neither in 9.
  Charged $0.0040.
- **Limits:** no human reviewed the audit sample, so the adjudicator's accuracy
  is unknown. Haiku was a trial, not a registered choice.

## EXP-019 — First trial of the LLM statement writer

- **Date / status:** 2026-11-19 · DEVELOPMENT
- **Data:** the 40 valid groups of EXP-017 with the most postings.
- **Method:** `openai/gpt-5.4-mini`; the answer must start with an operational
  verb of the table, name only technologies of the group, and reach grounding
  0.80, otherwise the rule statement is used.
- **Result:** 30 accepted, 10 rejected (6 for technologies not in the evidence,
  3 for grounding, 1 for the verb). Charged $0.0261.
- **Limits:** quality was judged by reading only; several accepted statements
  list every technology of the group.
- **Files:** `DATA/competency/runs/e0_pool20k/llm_statements_trial.json`.

## EXP-020 — Which model tags a span best? (choosing the adjudicator)

- **Date / status:** 2026-11-19 · DEVELOPMENT
- **Question:** which of the three models should adjudicate D1/D2 conflicts?
- **Data:** every reference span of the three development sets: 329 spans (135
  from the conformance set, 194 from SkillSpan-G batches 1 and 2).
- **Method:** `fivetag.conflict_routing.evaluate_adjudicator`. Each model is
  shown the phrase in its sentence and asked for one tag (SH, SS, KN, TT, WB or
  NONE); correct = the reference tag. Asked twice: on all spans with no
  candidates shown, and on the spans where D1 and D2 differ with the two
  candidates shown, as in real use. Temperature 0, hidden reasoning off,
  at most 40 output tokens. Adjudication prompt as in `conflict_routing.SYSTEM`
  on this date.

| Model | All 329 spans (95% CI) | SkillSpan-G spans only (194) | Unusable answers | Charged |
|---|---|---|---|---|
| GPT-5.4 mini | 299 = 90.9% (87%–94%) | 172 = 88.7% | 0 | $0.0512 |
| Claude Haiku 5.5 | 307 = 93.3% (90%–96%) | 180 = 92.8% | 0 | $0.0085 |
| Qwen 3.8 Flash | 315 = 95.7% (93%–97%) | 185 = 95.4% | 3 | $0.0080 |

Correct by reference tag (KN of 36, SH of 81, SS of 45, TT of 140, WB of 27):
GPT 32, 75, 30, 137, 25; Haiku 26, 77, 40, 140, 24; Qwen 33, 75, 44, 137, 26.

Paired comparison on the same 329 spans (exact McNemar; right for one model
only): GPT 9 / Qwen 25, p = 0.009; GPT 10 / Haiku 18, p = 0.185; Haiku 6 /
Qwen 14, p = 0.115. Three comparisons, uncorrected.

- **Reading:** Qwen 3.8 Flash is the most accurate here and clearly better than
  GPT-5.4 mini. Its lead over Claude Haiku 5.5 is not statistically reliable.
  The two cheapest models are also the two best.
- **Limits, which are serious:**
  - Only **4** of the 329 spans are real D1/D2 conflicts, and all three models
    got all 4 right. The comparison therefore measures general span tagging,
    not the conflict cases the adjudicator will actually see.
  - 135 of the spans are invented sentences; the references were drafted by an
    AI assistant and approved by the researcher, not annotated by the experts.
  - One prompt, one run per model.
- **Decision:** none registered. Qwen 3.8 Flash is the provisional choice, to be
  confirmed on real conflicts with expert tags once the pilot gold exists.
- **Files:** `DATA/fivetag/adjudicator_eval/` (`result.json`, raw answers).

## EXP-021 — Dictionary version 3: the ICT branch of ESCO

- **Date / status:** 2026-11-19 · DEVELOPMENT
- **Source:** ESCO (European Commission), read through its public API
  (`ec.europa.eu/esco/api`), no account. Branch ISCED-F 061, "information and
  communication technologies": 295 concepts (148 under software and applications
  development and analysis, 104 under database and network design and
  administration, 41 under computer use, 2 in a residual group). About 300
  requests with a pause between them; cached locally.
- **Method:** `fivetag/build_lexicon_v3.py` sorts each concept by a mechanical
  rule (does the name contain a proper-name token?) into technology names or
  knowledge terms. E0 was then run with v2 and with v3.
- **Result:** 232 technology entries and 150 knowledge terms added. On the three
  development sets nothing changes (same spans found, same items passed). On
  20,000 pool sentences (seed 7), technology plus knowledge spans go from 6,536
  to 6,703 (+167, 2.6%).
- **A first build was wrong and was corrected the same day:** it added 295
  technology entries and raised the pool count to 7,110, mostly through two bad
  matches: "Computer Science" (205 hits; in postings it is almost always a
  degree field) and "ML" (113 hits; in ESCO it is a programming language, in
  postings it means machine learning). On the development sets that build made
  three more items fail. Those names and a few like them were excluded, and
  phrases ending in a generic head word ("... software", "... systems") were
  moved from technology to knowledge.
- **Limits:** the sorting rule and the exclusions were chosen by the developer
  after reading the hits; no expert has reviewed `ESCO_DERIVATION.tsv`. No
  precision estimate. v3 is not the default anywhere.

## EXP-022 — Why the verifier removed two correct spans (follow-up to EXP-012)

- **Date / status:** 2026-11-19 · DEVELOPMENT. Free: re-reads stored answers.
- **Finding:** both lost spans, for all three models, were technology names that
  occur more than once in their sentence. The model returned the text without
  saying which occurrence, and the verifier rejects that as
  `UNSUPPORTED_AMBIGUOUS_TEXT` instead of guessing.
- **How often:** on the 100 pilot sentences (EXP-007): GPT 3 rejected against
  298 kept, Haiku 2 against 221, Qwen 4 against 240 — about 1% of spans.
- **Decision:** none; the verifier is unchanged. It is working as designed, at a
  known cost of about 1% of spans. Whether a repeated phrase should instead be
  accepted at every occurrence is a choice about the silver labels and is the
  researcher's.

## EXP-023 — Time analysis over the whole sentence pool

- **Date / status:** 2026-11-19 · ENGINEERING
- **Data:** every posting of the pool with a readable date: 18,667 postings.
- **Method:** `competency.temporal` (`temporal-v1`): E0 with lexicon v2 over all
  sentences; half-year calendar windows; a window needs at least 200 postings;
  an item needs at least 20 postings. Windows kept: 2025-01..06 (354 postings),
  2025-07..12 (4,336), 2026-01..06 (6,911), 2026-07..12 (6,919). Five earlier
  windows (1 to 139 postings) were left out.

| Tag | Items analysed | Volatility low / medium / high | Top-50 turnover between windows | Trend detected |
|---|---|---|---|---|
| Technology | 281 | 119 / 98 / 64 | 0.21, 0.18, 0.31 | none |
| Knowledge | 141 | 21 / 34 / 86 | 0.39, 0.21, 0.31 | none |
| Soft skill | 90 | 12 / 19 / 59 | 0.31, 0.31, 0.46 | none |
| Work behaviour | 39 | 12 / 13 / 14 | 0, 0, 0 (fewer than 50 items) | none |

- **Reading:** the machinery works on real dates. No trend passes the test, and
  none could: with four windows a slope has two degrees of freedom. "Not
  detected" here means "cannot tell".
- **Limits, which are serious:** the first window has 354 postings against
  about 7,000 in the last two, so its shares are noisy; the mix of platforms and
  countries differs between windows, so a change in share may be a change in
  what was collected; the counts come from the rule extractor. The persistence
  weight uses an unvalidated formula.
- **Abstraction laddering** found nothing to move in the first run, because the
  ESCO parent table (EXP-021) was built after it started. The run was repeated
  the same evening as `pool_all_20261119b`, with identical counts in the table
  above. Of the 281 technologies only 36 have a node in the ESCO ICT branch; 4
  of those are highly volatile and were moved up to their parent group (COBOL,
  Drupal, Groovy, MATLAB), 32 stay specific. The other 245 have no ESCO anchor,
  so the laddering cannot act on them: the ESCO ICT branch covers too little of
  what postings name.
- **Files:** `DATA/competency/temporal/pool_all_20261119/` and
  `pool_all_20261119b/` (JSON, CSV, figures).

## EXP-024 — Competency chain with time analysis, coverage and the repaired KKNI step

- **Date / status:** 2026-11-19 · ENGINEERING. Supersedes the output of EXP-017
  (same sample, same evidence; the statements and statuses are unchanged).
- **Data and method:** as EXP-017, plus: `kkni-nearest-descriptor-v1`,
  `coverage-v1` against the 156 SKKNI unit titles, `temporal-v1` inside the
  run's own 581 postings. 158 seconds.
- **KKNI:** every one of the 445 statements now has a proposed level (level 3:
  121, level 4: 186, level 5: 104, level 6: 11, level 7: 23). **Only 1 is
  marked confident** (similarity at or above 0.45). The step no longer stays
  silent, but its proposals are weak: short statements are not close to any
  level descriptor. This needs another method or expert placement.
- **Coverage by SKKNI (proposed, not validated):** tercakup jelas 27, tercakup
  sebagian 259, belum tercakup 86, masukan pembaruan 73.
- **Time analysis inside the run:** exploratory, as it should be: only two
  windows reach 200 postings (220 and 206).
- **D1/D2 conflicts:** unchanged from EXP-018 (130; 26 high risk).
- **A draft profile** was published from this run:
  `DATA/competency/profiles/drafts/2026-0-draf1/`. It is marked DRAFT.
- **Limits:** as EXP-017.

## EXP-025 — Rehearsal of the end-to-end comparison P1, P2, P3 and two ablations

- **Date / status:** 2026-11-19 · REHEARSAL
- **Question:** does the comparison harness run all five pipelines on the same
  postings and produce the table the proposal asks for?
- **Data:** 12 postings drawn from the pool with seed 11:
  418 sentences. The same sentences for every pipeline.
- **Method:** `competency.endtoend`. P1: E0 (lexicon v2), D1/D2 conflicts left
  out, rule statements. P2: `qwen/qwen3.8-flash` on
  every sentence with three retrieved examples and the verifier, statements by
  `openai/gpt-5.4-mini`, checked. P3: E0 first, the same LLM only for
  sentences where a router trigger fires (`router-v1`, untuned), conflicts
  adjudicated by the LLM, statements as P2. Two ablations of P3: no
  deterministic verifier (LLM spans as returned, statements unchecked), and no
  persistence module (order by postings). Contract with at least 3 postings.
  **The retrieval pool is a stand-in:** the reviewed development sentences, not
  a gold training split.

| Pipeline | Evidence | Groups | Statements | Kandidat tinjauan | Sentences sent to the LLM | LLM statements rejected by the checks | Would have been rejected (kept) | Below the grounding threshold | D1/D2 conflicts |
|---|---|---|---|---|---|---|---|---|---|
| P1 | 343 | 10 | 6 | 6 | 0 | 0 | 0 | 0 | 4 |
| P2 | 656 | 32 | 21 | 19 | 418 | 10 | 0 | 0 | – |
| P3 | 566 | 25 | 15 | 13 | 305 | 9 | 0 | 0 | 35 |
| P3-tanpa-verifier | 569 | 24 | 15 | 11 | 305 | 0 | 6 | 2 | 36 |
| P3-tanpa-persistensi | 566 | 24 | 14 | 11 | 305 | 7 | 0 | 0 | 35 |

- **Overlap of the top-20 lists** (competencies matched by the phrases they are
  made of): P1 and P2 0.04; P1 and P3 0.00;
  P2 and P3 0.35.
- **Cost:** the first run charged $0.1542, almost all
  of it P2's extraction of every sentence; the P3 variants reused those answers.
  A second run, made the same evening after a counting slip in the report was
  fixed, reused the cached extraction and charged $0.0303.
  The table above is from the second run.
- **What the rehearsal shows about the harness:** it runs; the ablation without
  the verifier lets through statements the checks stop, which is what that
  ablation is for; the router sent 73% of the sentences
  to the LLM, so with untuned thresholds P3 is not yet cheaper than P2 by much.
- **Repeated calls are not identical.** The two runs asked the adjudicator and
  the statement writer again (those answers are not cached between runs) at
  temperature 0. Differences between the first and the second run:
  P3-tanpa-verifier: evidence 570 then 569, statements 15 then 15; P3-tanpa-persistensi: evidence 565 then 566, statements 15 then 14.
  Within the first run, the three P3 variants, which ask the adjudicator the
  same questions, also differed by one adjudicated span. So a real measurement
  of stability between runs is needed, as the proposal requires.
- **Limits:** 12 postings; groups are tiny and most are one posting's wording;
  extractors unmeasured; retrieval pool a stand-in; no expert judgement; no
  temporal stability. The numbers compare nothing yet.
- **Files:** `DATA/competency/runs/endtoend_rehearsal_20261119/`
  (`comparison.json`, `comparison_first_run.json`, one folder per pipeline,
  figures).

## EXP-026 — The earlier LLM competency generator on five-tag groups (first trial)

- **Date / status:** 2026-11-19 · ENGINEERING
- **Why:** the researcher pointed out that the recommendation system built
  before approval (`competency_generator_v2`, shown in `dashboard_v2`) wrote
  much better competencies than the short rule statements of EXP-017 and
  EXP-024. The plan says to reuse it. A bridge was written
  (`competency/v2_generator.py`, `v2-generator-bridge-v1`) and tried once.
- **Question:** does the earlier generator work when it is fed groups built from
  five-tag evidence, and how do its statements compare with the rule statements
  for the same groups?
- **Data:** the 581-posting sample of EXP-017/EXP-024 (20,000 sentences, seed 7).
  Evidence from E0, lexicon v2. **Grouping was still the earlier design: groups
  built from hard-skill AND knowledge phrases.** The decision that competencies
  come from hard skills only was taken later the same day, so this trial does
  not use it.
- **Settings:** the 15 valid technical groups with the most postings; model
  `openrouter:gpt-5.4-mini`, temperature 0.3, at most 2,000 output tokens, at
  most 2 retries, one competency per group (`max_competencies_per_cluster = 1`),
  generator version `v2.0.0`, its evidence filter switched on. Soft-skill
  reference list: the most frequent soft-skill phrases of the run.
- **Numbers** (from `report.json` and `competencies.json`):

| | |
|---|---|
| Groups sent | 15 |
| Statements returned | 13 |
| Dropped by the generator's own evidence filter | 2 |
| Length of a generator statement | 51 words on average (40 to 59) |
| Length of the rule statement for the same 13 groups | 4.3 words on average (2 to 8) |
| Lexical grounding (share of statement words found in the group's phrases) | 0.03 to 0.61; none reaches the 0.80 of the status contract |
| The generator's own grounding badge | 0.00 to 0.94; "passed" for 8, "not passed" for 5 |
| KKNI level proposed by the model | level 5 for all 13 |
| KKNI level of the nearest descriptor for the same 13 | level 4 for 6, level 3 for 3, level 5 for 3, level 7 for 1; none confident |
| Soft skills chosen by the model per statement | 4 to 6 |
| Status given by the contract as it stood | eksploratif for all 13 (blocked by "grounding<0.80"; one also by "okupasi_unmapped") |
| Run time | 263 seconds for the whole chain |

- **Two examples, same group:**
  rule: "Perform debugging using Git, JavaScript and AWS";
  generator: "Troubleshoot and resolve software defects by systematically
  debugging application code and runtime behavior. Apply testing, code review,
  and root cause analysis to isolate failures, verify fixes, and prevent
  recurrence. Work from observed symptoms to implement effective solutions for
  routine issues and complex system problems."
  rule: "Explain relational databases"; generator: "Design and optimize
  application databases and database schemas for reliable storage, retrieval,
  and data integrity. Apply relational database concepts, SQL, and standard data
  modeling methods ..."
- **The two it dropped:** a cloud-infrastructure statement, because it named
  "IAM" and no source sentence does; a software-practice statement, because it
  named "SDLC" and the abbreviation is not in that group's 34 sentences (the
  full phrase is). The filter is literal by design.
- **What was learned:**
  1. The earlier generator works on five-tag groups without change, and its
     statements read as competencies; the rule statements do not.
  2. The status contract's grounding check (share of statement words found in
     the evidence, at least 0.80) was made for short rule statements. It rejects
     every generator statement, because the generator is asked to abstract. The
     earlier system had already met this: its own code says the grounding score
     is "label-only, not a gate" and that the gate is the evidence filter. The
     contract was changed after this run to do the same for generator statements
     (`grounding_check = generator_evidence_filter`; a starting value, see the
     configuration registry). This run's files still show the old outcome.
  3. The model's KKNI proposal does not discriminate: level 5 thirteen times.
     It cannot replace the KKNI step. KKNI is in any case information for the
     reader only (the researcher, 2026-11-19) and never enters the status.
  4. Six of the 13 groups were made mostly of KNOWLEDGE phrases ("algorithms",
     "data structures", "relational databases"). For them the generator had to
     invent the action, and for "algorithms" it took it from very few postings
     ("object detection, classification, sensing, perception, and robotic
     processing"). This is an argument for the decision taken afterwards:
     build competencies from hard skills, attach knowledge to them.
  5. One group ("professional development", 40 postings) is employer-benefit
     text that E0 tagged as a skill; the generator duly wrote a competency about
     designing career pathways for employees. A statement is only as good as
     the group behind it.
- **Cost:** not metered. The earlier generator does not report token use, so
  the exact charge is unknown. The cap check before the run priced the worst
  case (every retry, full output allowance) at **$0.5783**; that is the upper
  bound. A plain estimate from the prompt sizes with no retries is about $0.07.
- **Limits:** 15 groups, one model, one run, no repeat (the generator is not
  deterministic at temperature 0.3); nobody but the developer has read the
  statements; the groups are of the earlier design; evidence is from the rule
  extractor whose accuracy is unmeasured.
- **Files:** `DATA/competency/runs/e0_pool20k_v2gen/` (generator statements) and
  `DATA/competency/runs/e0_pool20k/` (rule statements for the same groups).

## EXP-027 — The competency chain on the whole pool: hard-skill competencies with their tools, knowledge, soft skills and work behaviours

- **Date / status:** 2026-11-19 to 2026-11-20 (two runs, the second finished after midnight) · ENGINEERING
- **Question:** does the chain run on every posting; what does a competency
  look like when it is built from hard skills only and described by the other
  four tags; and how stable is the ranking of competencies from one time window
  to the next?
- **Data:** the whole sentence pool: 662,248 sentences from
  18,667 postings (8,186 employer/template
  groups). Evidence from E0, lexicon v2: 470,280 units
  (SH 166,182, SS 61,881, KN 31,565, TT 179,969, WB 30,683).
- **Command:** `python -m competency.pipeline e0 --all --tag e0_pool_all --min-postings 5`.
  No paid call. 13 minutes on the laptop's CPU.

### Two runs, and why the first is not the result

**First attempt (earlier design, flawed grouping).** Groups were built from
hard-skill, knowledge and soft-skill phrases (259,628 units). To
make the whole pool fit, grouping was split in two stages: phrases seen in at
least 3 postings were clustered (139,715 units), and
each rarer phrase was attached to the nearest cluster if its cosine to the
cluster's centre reached a flat 0.75. Result: 912 groups, of which
**697 "perlu dipecah"** and only 99 valid;
99 statements. Two faults produced this, both mine:
  1. the flat threshold attached 103,005 of 109,425 rare phrases
     (94%): a loose cluster accepted almost anything;
  2. the validity audit counted the attached phrases as members, so every large
     group looked too big and too loose and was marked "to be split".
  Its report is kept as `report_first_attempt.json`. Its rank stability (93
  items; rank correlation 0.34, 0.69, 0.26,
  mean 0.43) is the stability of a bad list and
  should not be quoted.

**Second run (the result of this entry).** Three changes:
  1. the researcher's decision of 2026-11-19: competencies are built from
     SKILL_HARD only (`competency_tags = ("SH",)`);
  2. a rare phrase is attached only when its cosine reaches
     max(0.75, √cohesion of that cluster), so a tight cluster asks for more;
  3. the audit judges a group by its stage-1 members only.

### Numbers of the second run (from `report.json`, `competencies.json`)

| | |
|---|---|
| Hard-skill evidence units | 166,182 |
| in stage 1 (phrase seen in at least 3 postings) | 67,811 |
| rarer phrases offered to stage 2 | 89,866 phrases, 98,371 units |
| of these attached | 33,244 phrases (37%), 37,722 units |
| Units in a group / not in any group | 105,428 / 60,754 (37% left out) |
| Groups | 684: sahih 667, penampung_proses_penunjang 9, perlu_dipecah 6, bercampur_domain 1, di_luar_bidang 1 |
| Statements (rule statements) | 667: kandidat_tinjauan 477, eksploratif 190 |
| Held back by | okupasi_unmapped 189, postings<5 3 |
| Statements that use a default verb | 88 |
| KKNI proposals marked confident | 2 of 667 (information only; never part of the status) |
| Coverage by SKKNI unit titles (proposed, not validated) | tercakup_jelas 36, tercakup_sebagian 320, belum_tercakup 136, masukan_pembaruan 175 |

**What is attached to a competency** (at most 8 lines are listed per kind; an
item must occur in at least 2 of the competency's postings):

| Attached | How | Competencies with at least one | Median lift of the listed lines | Lines with lift above 1.5 |
|---|---|---|---|---|
| Tools and technology | same sentence | 431 of 667 | — | — |
| Knowledge | same postings | 660 of 667 | 2.24 | 72% of 4,799 |
| Knowledge | same sentence | 215 of 667 | — | — |
| Soft skills | same postings | 667 of 667 | 1.48 | 49% of 5,139 |
| Work behaviours | same postings | 666 of 667 | 1.41 | 45% of 5,040 |

Share = part of the competency's postings that also ask for the item. Lift =
that share divided by the item's share among all 18,667 postings.

- **Three competencies as the run wrote them** (percent = share, × = lift):
  - **Perform backend development using Node.js, Java and Python** — 579 postings, 437 employers/templates
    - tools named with it: Node.js (96), Java (91), Python (86), Go (35), .NET (34), Spring Boot (32)
    - knowledge: cloud platforms 18% (×2.35), relational databases 14% (×3.4), microservices architecture 11% (×4.85), system design 10% (×2.25)
    - soft skills: communication 50% (×1.08), problem-solving 39% (×1.58), collaboration 27% (×1.06), leadership 15% (×0.76)
    - work behaviours: responsible 21% (×0.89), passionate 19% (×1.18), reliable 17% (×1.57), flexible 12% (×0.66)
  - **Perform automated testing using Git, Playwright and Selenium** — 1,126 postings, 791 employers/templates
    - tools named with it: Git (87), Playwright (57), Selenium (51), Python (47), Cypress (45), Docker (36)
    - knowledge: cloud platforms 12% (×1.52), design patterns 8% (×1.75), software development lifecycle 8% (×2.4), programming languages 7% (×1.05)
    - soft skills: communication 53% (×1.15), collaboration 36% (×1.41), problem-solving 32% (×1.28), leadership 23% (×1.21)
    - work behaviours: responsible 26% (×1.13), flexible 20% (×1.12), reliable 19% (×1.74), passionate 17% (×1.06)
  - **Design relational databases using SQL, PostgreSQL and SQL Server** — 578 postings, 442 employers/templates
    - tools named with it: SQL (130), PostgreSQL (49), SQL Server (43), MySQL (40), Oracle (31), MongoDB (21)
    - knowledge: cloud platforms 13% (×1.67), relational databases 9% (×2.23), cloud infrastructure 7% (×1.52), design patterns 6% (×1.31)
    - soft skills: communication 46% (×0.99), problem-solving 31% (×1.26), collaboration 23% (×0.89), leadership 11% (×0.59)
    - work behaviours: responsible 28% (×1.21), flexible 16% (×0.86), reliable 14% (×1.3), passionate 13% (×0.77)

### Rank stability across time windows

Proposal: "kesamaan peringkat dan keanggotaan daftar kompetensi teratas ...
pada jendela waktu yang berbeda". For the 574 competencies with
enough postings, the share of postings in each half-year window was ranked and
consecutive windows compared. Windows used (postings):
2025-01..2025-06 (354), 2025-07..2025-12 (4,336), 2026-01..2026-06 (6,911), 2026-07..2026-12 (6,919).

| Windows compared | Spearman rank correlation | Top-20 overlap | Top-50 overlap | Top-100 overlap |
|---|---|---|---|---|
| 2025-01..2025-06 to 2025-07..2025-12 | 0.75 | 0.60 | 0.67 | 0.61 |
| 2025-07..2025-12 to 2026-01..2026-06 | 0.91 | 0.54 | 0.69 | 0.79 |
| 2026-01..2026-06 to 2026-07..2026-12 | 0.76 | 0.43 | 0.49 | 0.55 |

Mean rank correlation 0.81. Trend test: {'tidak_terdeteksi': 574}
(no trend detected for any competency over four windows). Volatility: {'tinggi': 256, 'sedang': 176, 'rendah': 142}.

- **What the stability figure measures and what it does not:** the competencies
  are formed once, from all postings, and then ranked inside each window. It is
  the stability of the RANKING of a fixed list. It does not show whether the
  same competencies would be formed from one window's postings alone; that
  needs the chain run separately per window and has not been done.

### What is visibly weak

1. **Soft skills and work behaviours barely differ between competencies.**
   "communication" is asked for in about half of the postings of nearly every
   competency, with a lift close to 1: it is asked for everywhere. The lift is
   what shows the specific ones (for example "attention to detail" and
   "reliable" with testing). Read the lift, not the share.
2. **Lift is distorted by language.** About 4% of the pool is Indonesian. An
   Indonesian soft skill ("komunikasi") is rare among all postings and common
   among the postings of an Indonesian-language competency, so its lift is 10
   to 20. That is the language, not the competency. The lift must be computed
   inside one language, or Indonesian and English forms of one skill merged,
   before these numbers are compared across languages. Not done.
3. **Spelling variants are separate lines** ("problem-solving" and "problem
   solving"), which splits their share.
4. **Some rule statements are a peculiar phrase from a few postings**: several
   of the 25 most frequent statements carry an employer's name or a fragment of
   a sentence. The rule statement takes the group's most frequent verb and the
   most frequent object of that verb; in a broad group where nearly every
   object occurs once or twice, the winner is an accident.
   The earlier LLM generator (EXP-026) writes from the whole group and would not
   have this fault; it has not been run on these groups.
5. **Same-posting attachment is weak evidence.** It shows that employers who
   want the competency also want the soft skill, not that the skill is used in
   that work.
6. 37% of hard-skill units are in no group (phrases too rare and too
   far from every cluster). Whether they are noise or lost competencies has not
   been examined.
7. An English default verb is put in front of an Indonesian label for some
   groups ("Perform pemrograman ...").

- **Limits:** evidence from the rule extractor, accuracy unmeasured; the first
  window has far fewer postings than the others and the mix of platforms and
  countries differs between windows, so part of any instability is collection,
  not demand; `core_min_postings`, `attach_threshold`, the 8-line limit and the
  2-posting minimum are starting values chosen without tuning; cluster centres
  and cohesion are those of stage 1 and are not recomputed after attaching;
  attaching KNOWLEDGE is the developer's reading and awaits the researcher.
- **Files:** `DATA/competency/runs/e0_pool_all/` (evidence table, groups,
  competencies, `report.json`, `report_first_attempt.json`, figures).

## EXP-028 — A competency as verb + knowledge, the cognitive level read from the postings, the cluster map, and the earlier generator on the 30 most frequent competencies

- **Date / status:** 2026-11-20 · ENGINEERING
- **Why:** three instructions of the researcher on this day. (1) "A competency
  is actually verb + knowledge ... 'develop machine learning algorithm':
  'develop' is the verb (according to taxonomy) and 'machine learning
  algorithm' is a knowledge"; tools and technology support it. (2) The
  statement must not name tools: "Perform programming", not "Perform
  pemrograman using Python, PHP and JavaScript"; tools, work behaviours and
  soft skills are listed for the competency. (3) After seeing the dashboard:
  the cognitive level shown did not match what the postings ask; a group whose
  postings say "membangun"/"develop" (C6) was shown as "apply" (C3). She also
  asked for a view of the clusters of knowledge and of tools and technology,
  and approved running the earlier LLM generator.
- **Data:** the whole sentence pool, 662,248 sentences from
  18,667 postings; evidence from E0, lexicon v2
  (470,280 units). Same grouping as EXP-027 (684 groups, sahih 667, penampung_proses_penunjang 9, perlu_dipecah 6, bercampur_domain 1, di_luar_bidang 1).
- **Runs:** `e0_pool_all_v2gen` (the chain with the generator on the 30 most
  frequent valid groups; paid) and `e0_pool_all_v3` (the same chain after the
  cognitive-level correction; the generator statements of the first run were
  taken over with `--reuse-v2-from`, 29 reused, 0 not, no new call;
  11 minutes). The numbers below are from `e0_pool_all_v3` unless said otherwise.

### 1. Verb and knowledge read from the phrases (`verb-knowledge-v1`)

| | |
|---|---|
| Hard-skill units in groups | 105,428 |
| of these opening with a verb of the table | 72,640 (69%) |
| of these containing a term that is tagged KNOWLEDGE anywhere in the corpus (vocabulary of 934 terms seen in at least 3 postings) | **662 (0.6%)** |
| Groups with at least one shared knowledge object | 651 of 684 |
| Groups whose first knowledge object is also a KNOWLEDGE-tagged term | 3 |

The third row is the reason the knowledge of a competency is read from the
object of the verb and not from the KNOWLEDGE tag: the extractor tags a term
KNOWLEDGE when it stands alone, and when a verb governs it the whole phrase is
a hard skill. Requiring the tag would have left almost every competency without
a knowledge. Method (no part-of-speech tagger): the object is cut at the first
preposition; its head word is taken (last word in English, first in
Indonesian); the most shared head is lengthened a word at a time while more
than half of its postings keep the longer form.

Rule statements (638; median length 2 words; none names a tool):
562 are a verb of the postings plus the shared knowledge object,
75 are a default verb plus the group's most frequent noun phrase,
1 use the literal object. For the first kind, the share of the
group's postings behind the object: median 0.60; at least 0.20 for
482; below 0.05 for 3.

Status: kandidat_tinjauan 456, eksploratif 211; held back by okupasi_unmapped 210, postings<5 3.
(EXP-027, with tool names in the statements: 477 and 190. The okupasi step
compares the statement text, and a two-word statement matches less often.)

### 2. Cognitive level: before and after the correction

Before: the level shown was the level of the statement's verb, including a
DEFAULT verb the method had supplied. After: the level is read from the verbs
the postings use; a posting counts once for each level; the level is the one
most postings ask for (C1 remember … C6 create); a default verb sets nothing.

| | |
|---|---|
| Competencies with a level read from the postings | 635 of 667 |
| without (their postings use almost no verb) | 32 |
| by level | C6 276, C3 262, C5 63, C4 34, none 32 |
| Competencies present in both runs | 667 |
| whose shown level CHANGED | **84** (13% of those with a readable level) |
| of these, shown before with the level of a default verb | 40 |
| most frequent changes (before → after) | apply → create: 43; create → apply: 23; evaluate → apply: 7; apply → evaluate: 5; apply → analyze: 3 |
| Rule statements whose verb is still on another level than the postings ask | 46 (a default verb, or no verb of that level is used with the object) |

| Statement as shown before (EXP-027) | Level shown before | Rule statement now | Level read from the postings | Verbs of the postings |
|---|---|---|---|---|
| Perform pemrograman using Python, PHP and JavaScript | apply | Melakukan pemrograman | C6 create (65% of 266) | menulis, membangun, melakukan, membuat |
| Design relational databases using SQL, PostgreSQL and SQL Server | create | (generator statement) | C3 apply (56% of 512) | design, optimize, maintain, develop |
| Troubleshoot issues using SQL, Azure and Datadog | analyze | Troubleshoot issues | C4 analyze (100% of 345) | troubleshoot, melakukan |
| Perform web development using JavaScript, CSS and HTML | apply | Perform web development | none readable |  |
| Melakukan pengujian menggunakan Git, Android dan JIRA | apply | Melakukan pengujian | C5 evaluate (50% of 142) | test, melakukan, analyse, mengembangkan |
| Design REST APIs using Postman, Python and Java | create | Develop RESTful APIs | C6 create (71% of 331) | develop, integrate, build, design |

The first row is the researcher's own example.

### 3. The cluster map of knowledge and technology (`termmap-v1`)

500 terms (the 250 most frequent KNOWLEDGE terms and the 250 most frequent
technology names, each in at least 5 postings) in 20 clusters. Method:
positive pointwise mutual information of sharing a posting, truncated SVD to
32 dimensions, average-linkage clustering on cosine distance; t-SNE (seed
20261120) for the drawing only.

| Cluster | Terms | Knowledge | Technology | Named after |
|---|---|---|---|---|
| 1 | 125 | 55 | 70 | JavaScript, Git, React |
| 2 | 87 | 31 | 56 | AWS, Azure, Docker |
| 3 | 55 | 23 | 32 | Python, SQL, Power BI |
| 4 | 30 | 8 | 22 | Java, Jira, Oracle |
| 5 | 18 | 1 | 17 | C#, .NET, SQL Server |
| 6 | 19 | 16 | 3 | C++, programming languages, algorithms |
| 7 | 21 | 8 | 13 | Android, iOS, Kotlin |
| 8 | 22 | 15 | 7 | Salesforce, SAP, ServiceNow |
| 9 | 14 | 7 | 7 | Postman, Selenium, JMeter |
| 10 | 18 | 9 | 9 | Figma, WordPress, Google Analytics |

The other 10 clusters hold 91 terms, almost all rare KNOWLEDGE terms.
The clusters are of co-occurrence, not of meaning; their number
(20 = the square root of the number of terms, capped at 20) is a setting.
Shown as the tab "Peta pengetahuan & teknologi" of the public dashboard and as
`figures/term_map.png`.

### 4. The earlier generator on the 30 most frequent valid groups

Model `openrouter:gpt-5.4-mini`, generator `v2.0.0`, one competency per group, its evidence
filter on.

| | |
|---|---|
| Groups sent | 30 |
| Statements returned | 29 |
| Dropped by its evidence filter | 1 (it named "APIs" where no source sentence of the group does literally) |
| Length | 50 words on average (36 to 59) |
| Statements that name a tool of the group | 4 of 29 (reported, not removed: the old generator's prompt is not edited) |
| KKNI level proposed by the model | level 5: 28, level 6: 1 |
| Status under the contract (generator statements are judged by the generator's evidence filter) | kandidat_tinjauan 29 |
| Worst case priced before the run | $1.2504 (cap $1.80) |
| **Charged, read from the account** | **$0.1627** (usage $88.6437 → $88.8063) |

- **Reading of the 29 by the developer only:** most describe software work and
  read as competencies. 3 are clearly not software work: they are about
  employees' professional development, career development and an inclusive
  workplace. Those groups are
  employer-benefit and company-culture sentences that the rule extractor tagged
  as hard skills; the generator wrote a fluent statement for each. A fluent
  statement is no evidence that the group behind it is a competency.
- The model's KKNI proposal again does not discriminate (level 5 for 28 of 29).
- **What the cost measurement adds:** OpenRouter's `/credits` endpoint, read
  with the key the code already loads, gives usage before and after. The run
  cost 13% of its priced worst case. Credit on the account after the run:
  $95.00 bought, $88.81 used, **$6.19 left**. EXP-026 could not be
  costed this way afterwards; its true cost stays unknown (at most $0.5783).

### Limits

Evidence from the rule extractor, accuracy unmeasured, and visibly wrong for
some of the most frequent groups (benefit and culture sentences; spans cut
short, which give objects such as "clean"). The verb table that places each
verb on a level is the developer's and unreviewed (`verbs-v1-unreviewed`):
every level in section 2 follows from it. "The level most postings ask for" is
one of two possible rules; the highest level asked for by a fifth of the
verb-using postings is recorded beside it. The head-of-object rule is word
order, not grammar. One model, one run, no repeat for the generator; nobody but
the developer has read its statements.

- **Files:** `DATA/competency/runs/e0_pool_all_v3/` (final), `e0_pool_all_v2gen/`
  (the paid run), `e0_pool_all/` (EXP-027, the "before").

## EXP-029 — One competency per cognitive level of a family; the verb table written down; more family descriptions

- **Date / status:** 2026-11-20 · ENGINEERING
- **Why:** the researcher's review of the dashboard. (1) She does not want one
  level, highest or lowest, to stand for a group: "maybe generate several
  related competency with different cognitive levels and give informations of
  how many they demand each one ... I do not want to mislead anyone using the
  recommendation. Also, there are different levels of educational institutions
  that might use this recommendation." And: "'apply web programming' and
  'develop a website' are two different competencies and two different
  cognitive levels." (2) The verb table should be written down, "as detailed as
  we need and as many as it need be", with research on Bloom's verbs. (3) More
  statements from the earlier generator.
- **Data:** the whole sentence pool, 662,248 sentences from
  18,667 postings; evidence from E0, lexicon v2 (470,280 units).
  Same grouping as EXP-027 and EXP-028: 684 groups, now called families.
- **Run:** `e0_pool_all_v4` (21 minutes). Command:
  `competency.pipeline e0 --all --statements v2 --reuse-v2-from …_v2gen
  --v2-families-from …_v3 --v2-max-groups 110 --max-usd 5.00`.

### 1. Method

- **Split by level** (`structure.split_by_level`). Every hard-skill phrase of a
  family is read for the verbs it opens with; each verb is placed on a Bloom
  level by the verb table; the family is cut into one part per level. A phrase
  with verbs of two levels is in both parts. Phrases that open with no verb
  form a part without a level. A level that fewer than 2 postings ask for
  makes no part. Each part is described like a group (its own postings, tools,
  soft skills, work behaviours), gets its own statement (a verb of that level
  plus the knowledge the phrases of that level share) and its own status.
- **Verb table v2** (`competency/verbs/bloom_verbs_v2.tsv`, version
  `verbs-v2-sourced-unreviewed`): 203 verbs against 69 in version 1, each with the
  Anderson–Krathwohl process it is read as, the other levels where published
  lists place it, and the basis of the row. Sources and what is not sourced:
  `competency/verbs/SOURCES.md`. Two verbs the extractor uses changed level
  against version 1: "monitor" (analyze → evaluate) and "define" (apply →
  create). The rule extractor can open a hard-skill phrase with 52 verbs only,
  so the longer table changes little today; it is there for the extractors
  that will follow.

### 2. Numbers (from `report.json`, `competencies.json`)

| | |
|---|---|
| Families (groups of phrases with one meaning) | 684 |
| Parts made, all families | 1,743 |
| Competencies (parts of valid families) | 1,677 |
| Families with more than one level | 433 |
| Hard-skill units on a level too small to stand | 124 |
| Families by number of competencies | 1: 198, 2: 193, 3: 104, 4: 90, 5: 71, 6: 11 |
| Status | kandidat_tinjauan 1,100, eksploratif 577 |
| Held back by | okupasi_unmapped 376, postings<5 234 |
| Rule statements whose verb is on another level than the competency | 0 (EXP-028: 46) |

| Level | Competencies | kandidat tinjauan | eksploratif | Median postings |
|---|---|---|---|---|
| C6 create | 449 | 306 | 143 | 34 |
| C5 evaluate | 282 | 164 | 118 | 20 |
| C4 analyze | 128 | 71 | 57 | 11 |
| C3 apply | 510 | 347 | 163 | 32 |
| C2 understand | 12 | 3 | 9 | 2 |
| C1 remember | 2 | 0 | 2 | 4 |
| no level (no verb) | 294 | 209 | 85 | 17 |

Examples of one family cut by level (statement, postings):
  - family of 852 postings — C6: "Develop web applications" (594); C3: "Maintain websites" (347); C5: "Optimize pages" (98); no level: "Perform WordPress development" (79); C4: "Troubleshoot website" (26)
  - family of 578 postings — C3: "Maintain databases" (323); C6: "Design databases" (266); C5: "Monitor database performance" (179); no level: "Perform database development" (87); C4: "Troubleshoot issues" (32)
  - family of 621 postings — C6: "Develop models" (254); C3: "Implement models" (222); C5: "Optimize models" (178); C4: "Analyse data" (109); no level: "Perform Model based development" (21); C2: "Interpret complex datasets" (7)
  - family of 5,365 postings — no level: "Perform programming" (5,283); C6: "Develop applications" (88); C3: "Maintain applications" (62); C5: "Review code" (25); C4: "Analyse Java code" (8)

The last example shows what the split makes visible: of the 5,365 postings of
that family almost all name programming as a noun, with no verb. For them no
cognitive level can be read from the posting at all, and the page now says so
instead of showing "apply".

Rank stability between consecutive half-year windows (950 competencies with
enough postings): rank correlation 0.60, 0.85, 0.65
(EXP-028 and EXP-027, on whole families: 0.75, 0.91, 0.76). Finer units are
less stable; the same caution applies as before (ranking of a fixed list).

### 3. Family descriptions from the earlier generator

Because the generator writes one paragraph per group and blends levels on
purpose, its text is now kept as the DESCRIPTION OF THE FAMILY and shown under
each competency of that family. It is no longer a competency statement and no
longer decides a status.

| | |
|---|---|
| Descriptions taken over from EXP-028 (no new call) | 29 |
| Families sent to the model in this run (the most frequent ones that had a "kandidat tinjauan" competency in EXP-028) | 110 |
| New descriptions kept | 91 |
| Dropped by the generator's evidence filter | 7 |
| Lost to the generator's own duplicate filter (it merged the text into another family's) | 12 |
| Families with a description now | 120 of 684 |
| Descriptions that name a tool of the family | 10 |
| Length | 51 words on average |
| Worst case priced before the run | $4.6137 (cap $5.00) |
| **Charged, read from the account** | **$0.6073** (usage $88.8063 → $89.4136) |

Credit after the run: $95.00 bought, $89.41 used, **$5.59 left**.
Per family sent: $0.0055. The duplicate filter is the old
generator's own; a family it merges away is paid for and gets no text.

### What is visibly weak

1. **Many competencies have no level.** 294 of 1,677 come from phrases without
   a verb. This is a property of the postings (and of the rule extractor, which
   tags a noun such as "programming" as a hard skill), not something the method
   may fill in.
2. **Small parts carry extraction noise.** A level asked for by a handful of
   postings takes its statement from very few phrases, and some read badly or
   are fragments. 234 competencies are held at "eksploratif" for having fewer
   than 5 postings.
3. **The same statement can appear twice in a family**: once without a level
   (postings that name the work as a noun) and once on C3 (postings that write
   "perform ..."). Both are what the postings say; "perform" is a real verb
   there, but a generic one.
4. **The level follows from the verb table**, which is unreviewed, and a verb
   alone does not fix a level (Stanny 2016). "Develop" is read as C6 here.
5. The benefit and culture families of EXP-028 are still there, now split by
   level as well.

- **Limits:** evidence from the rule extractor, accuracy unmeasured; one model,
  one run, no repeat for the generator; nobody but the developer has read the
  statements or the descriptions; `min_variant_postings` is a starting value.
- **Files:** `DATA/competency/runs/e0_pool_all_v4/` (`competencies.json`,
  `family_descriptions.json`, `groups.json` = the families, `report.json`,
  figures); draft profile `2026-0-draf4`.

## EXP-030 — Checking the clustering; sentence filter, merged families, verbs read from nouns, intervals

- **Date / status:** 2026-11-20 · ENGINEERING
- **Why:** the researcher asked to "look carefully through the results, and check
  whether the clustering works well", pointed out that "Perform web application
  development" and "Perform mobile development" look like C3 but are developing
  (C6), and asked to build the developer's recommendations: verbs read from
  nouns, intervals and pooled shares, a filter for sentences that are not
  requirements (a level classifier that reads context waits for expert labels).

### 1. The check of the families of EXP-029 (run `e0_pool_all_v4`)

Method: for each of the 684 families, the posting-weighted centre of the
embeddings of its 12 most frequent phrases (the shared sentence embedder);
"tightness" = mean cosine of those phrases to their own centre; pairs of
families compared by the cosine of their centres; 24 valid families drawn at
random (seed 20261120) and read by the developer.

| | |
|---|---|
| Postings per family | median 64, largest 5,365 |
| Tightness of a family | median 0.93 (10th percentile 0.75) |
| Pairs of families with centres at cosine ≥ 0.90 / ≥ 0.85 / ≥ 0.80 | 119 / 353 / 687 |
| Families less tight than their similarity to the nearest other family | 185 |
| Of 24 random valid families, read by the developer | about 7 company, benefit or culture text ("support you and your family", "build on our values of respect", "create a workforce"), 4 vague, the rest software work |

Reading: the families are TIGHT but FRAGMENTED. The clusterer separates one
piece of work by its wording ("REST API development", "integrating REST APIs",
"design and implement RESTful APIs" were three families), and a large share of
"valid" families are not requirements at all.

### 2. What was built

- **Sentence filter** (`governance/zoning.py`, `zoning-v1`). Section headers in the
  postings ("Responsibilities", "Qualifications", "What we offer", "Tentang
  kami") give weak labels to the sentences under them (17,272 headers in
  8,873 of 18,667 postings; 246,472 sentences under a header).
  A tf-idf + logistic-regression classifier trained on them judges the
  398,504 sentences with no header above. A sentence is dropped under a
  company, benefit or administrative header, or when the classifier gives it
  P(duty or requirement) < 0.5. The cut-off was chosen by the developer
  after reading 64 sentences in bands of P.
- **Merging of near-duplicate families** (`grouping.merge_similar`): families
  whose centres are at cosine ≥ 0.90 are merged, complete linkage.
- **Verbs read from nouns** (`statement.read_phrase`, `structure.Reader`,
  `verbs/deverbal_nouns_v1.tsv`): "web application development" = develop web
  applications, "pengujian" = menguji, also behind "perform" / "melakukan". The
  object is confirmed by postings that write the verb with it, or completed when
  at least 5 postings write a longer object with that verb.
- **Intervals** (`competency/smoothing.py`): 95% Wilson interval of each
  share; 90% range of each rank over 200 bootstrap resamples of postings; each
  family's level shares pooled across families (Dirichlet-multinomial, strength
  estimated by maximum likelihood: 0.794 postings).

### 3. The run (`e0_pool_all_v5`, 52 minutes)

| | before (EXP-029) | now |
|---|---|---|
| Sentences kept by the filter | all | 480,353 of 662,248 (181,895 dropped) |
| Evidence units | 470,280 | 424,873 |
| Evidence dropped, by tag | — | KN 4.2%, SH 11.5%, SS 9.4%, TT 5.9%, WB 27.9% |
| Families | 684 | 517 (53 merged away in 47 sets) |
| Family status | sahih 667, perlu_dipecah 6, penampung_proses_penunjang 9, bercampur_domain 1, di_luar_bidang 1 | sahih 489, perlu_dipecah 17, penampung_proses_penunjang 10, di_luar_bidang 1 |
| Pairs of families at cosine ≥ 0.90 / ≥ 0.85 / ≥ 0.80 | 119 / 353 / 687 | 19 / 150 / 332 |
| Competencies | 1,677 | 1,150 |
| Status | kandidat_tinjauan 1,100, eksploratif 577 | kandidat_tinjauan 774, eksploratif 376 |
| Competencies without a readable level | 308 | 98 |
| Hard-skill units whose verb was read from a noun | 0 | 29,877 |
| Rank correlation between half-year windows, competencies | 0.60, 0.85, 0.65 | 0.67, 0.87, 0.71 |
| … families | — | 0.79, 0.93, 0.82 |

How the level of each hard-skill unit was read: deverbal, object completed 1,162; deverbal, object confirmed 10,057; deverbal, object no object 9,756; deverbal, object stated 14; deverbal, object unconfirmed 7,633; light+deverbal, object completed 17; light+deverbal, object confirmed 328; light+deverbal, object no object 246; light+deverbal, object stated 318; light+deverbal, object unconfirmed 343; verb, object stated 69,012.
Statements by (verb source, object source): evidence/knowledge 970, default/phrase 83, light verb/noun phrase 68, evidence/phrase 29.
Held back by: okupasi_unmapped 236, postings<5 150, grounding<0.80 8.

The researcher's examples:

| As it was | Now | Level | Postings |
|---|---|---|---|
| Perform mobile development (305 postings, no level read) | Develop mobile applications | C6 | 398 |
| Perform code reviews (2,498 no level; 93 at C3 from "perform") | Review code | C5 | 2,558 |
| Melakukan pemrograman (412, no level read) | Melakukan pemrograman | C6 | 465 |
| Perform unit testing (620 no level; 77 at C3 from "perform") | Perform unit testing | C5 | 676 |

**The filter, measured against its own weak labels** (sentences under a
header, in 1,747 postings held out of training): accuracy 0.8303, precision of
"drop" 0.3564, recall of "drop" 0.7172. This is agreement with the headers,
not accuracy against people. The low precision says that many sentences the
classifier would drop sit under a duty or requirement header; some of those are
company introductions placed under "About the role", some are real
requirements. How many expert-tagged spans the filter removes is the number
that matters, and it can only be measured on the gold standard. The filter
removed 11.5% of hard-skill and 27.9% of work-behaviour evidence.

**The same 24-family reading on the new run** (seed 20261120, same procedure;
the families are different): about 12 software work, 5 company or benefit
text ("career development", "support our employees and their families"), 2
mixed, 4 FRAGMENTS (spans cut short: "deliver reliable", "Perform functional",
"Design and implement robust"), 1 knowledge term tagged as a skill
("operating systems"). Junk is reduced, not removed.

### What is still wrong (found by this check)

1. **Fragments**: the rule extractor cuts spans before their object ("Write
   clean", "Design scalable", "Perform Design, develop"). They become
   statements. Not repaired.
2. **The same statement in two families**: "Develop web applications" (C6)
   is the statement of two families (185 and 174 postings), one written with
   the verb, one with the noun ("web application development"). Their centres
   are below 0.90, so they were not merged. Not repaired.
3. **Company and benefit families remain** (about 5 of 24).
4. The 120 family descriptions paid for in EXP-029 could not be carried over:
   the families changed, and a description is reused only for a family made of
   exactly the same evidence.

- **Limits:** evidence from the rule extractor, accuracy unmeasured; the
  filter is unvalidated and its cut-off is the developer's; the merge threshold
  0.90 and the completion minimum 5 are starting values; "junk" and "fragment"
  in the 24-family readings are the developer's judgement.
- **Files:** `DATA/competency/runs/e0_pool_all_v5/`; draft profile `2026-0-draf5`.

## EXP-031 — Competency units in the SKKNI form, from the posting evidence (first trials)

> **Withdrawn the same day (2026-11-20).** The researcher clarified that the
> SKKNI units the promotors showed are examples of how a competency STATEMENT
> is formulated, not a format to translate the market's competencies into:
> SKKNI is part of the problem the study addresses, and where a competency
> matches an SKKNI unit, its wording may be used. The whole-unit writer
> (elements, KUK, range, assessment guide) was removed; the evidence profile
> and the SKKNI reader were kept. What replaced it: EXP-032. The entry below
> is kept as the record of what was run and paid for.

- **Date / status:** 2026-11-20 · DEVELOPMENT
- **Why:** the promotors' definition, forwarded by the researcher: "A
  competency is a measurable combination of knowledge, skills, abilities, and
  behaviors needed to perform a task or role effectively ... 'develop web
  application' alone is too broad and vague to count as a well-defined
  competency — it is a general job duty or task. To turn it into a true
  competency, you need to specify how well it is done, which skills/standards
  are applied, and what measurable outcome it achieves." Their examples were
  SKKNI units (J.620100.004.02 Menggunakan struktur data, …).

### 1. SKKNI units read in full (`competency/skkni.py`, `skkni-parser-v1`)

`DATA/master_skkni/json/skkni.json` held unit titles only. The document
"Software Development Pemrograman.pdf" was parsed: **47 units, 151 elements, 392 performance
criteria (KUK)**, each unit with its range of variables and assessment guide.
One unit has an element whose KUK did not parse (reported, not hidden). The
code series in this document is J.620100.xxx.01/02; the promotors' table cites
some units with a later version number (.02 where this document has .01).

### 2. The evidence profile of every competency (free)

For each competency of `e0_pool_all_v5`, the words in its phrases and right
after them in the same sentence: quality words (each mapped by the developer to
an ISO/IEC 25010 characteristic), named practices and standards, purpose
clauses. Of the 774 competencies with status "kandidat tinjauan": **480
have a quality word, 301 a named standard, 121 an outcome clause**
(each in at least 2 of the competency's postings).

### 3. The writer (`competency/unit.py`, `skkni-unit-v1`)

Model `openai/gpt-5.4-mini`, shown the real unit J.620100.016.01 as the model of form,
writes title, description, 2–4 elements with 2–3 KUK each, range of variables
and assessment guide, citing for every element and KUK the evidence ids it
rests on. A checker refuses a unit whose title is not on the competency's
cognitive level, whose element sits above it, whose KUK is not a passive
observable statement or cites no evidence, which names a tool outside
"peralatan" or a number the evidence does not hold. One retry.

Five competencies, chosen by the developer to cover levels C3–C6:
Develop mobile applications (C6), Maintain web applications (C3), Review code
(C5), Perform debugging (C4), Develop APIs (C6).

| | trial 1 | trial 2 |
|---|---|---|
| Accepted | 2 of 5 | 5 of 5 |
| Calls | 9 | 6 |
| Change between the trials | — | checker accepts the hyphenated passive ("di-review"); 28 Indonesian verbs added to the verb table (v2.2: menangani, menjaga, menetapkan, menyajikan, menelaah …); the writer is given the Indonesian verbs allowed on and below the level |

Why trial 1 refused three: twice an element above the unit's level
("Mengevaluasi" in a C3 unit, "Memverifikasi" in a C4 unit: right to refuse);
three times an Indonesian verb missing from the table (a gap of the table); and
"di-review", "di-evaluasi" (passive, refused for the hyphen: a fault of the
checker).

**Cost of both trials, read from the account:** $0.0693 (usage $89.4136 → $89.4829).
The account showed only part of it right after the first trial and the rest an
hour later; a cost read from the account must be read again later. Credit left:
$5.52.

### What the units show (developer's reading of the five)

- They have the SKKNI form, and each KUK carries the postings behind it:
  "API dirancang sesuai prinsip REST" (REST, 56 postings), "Kode diperiksa
  untuk memastikan kepatuhan terhadap praktik terbaik" (best practices, 335).
- **"How well" and "which standards" come from the postings; "measurable
  outcome" mostly does not.** Postings name qualities (scalable, secure,
  reliable) and standards (best practices, coding standards, REST), rarely a
  threshold. Many KUK therefore end in SKKNI's own neutral "sesuai kebutuhan /
  sesuai standar yang berlaku". A measurable criterion has to come from experts
  or from SKKNI, not from postings.
- Wording is uneven: "Menganalisis dan Memecahkan Masalah Debugging" where
  SKKNI has "Melakukan Debugging" (J.620100.025); one unit left its work
  attitudes in English.
- Five units, one run each, read by the developer only. No expert has seen them.

- **Files:** `DATA/master_skkni/json/skkni_units_pemrograman.json`;
  `DATA/competency/runs/e0_pool_all_v5/unit_profiles.json`, `units_trial1.*`,
  `units_trial2.*` (the units, `units_trial2.md` readable).

---

## EXP-032 — Competency statements formulated in the SKKNI style, checked by independent judges

- **Date / status:** 2026-11-20 · DEVELOPMENT. The competencies come from the
  engineering run `e0_pool_all_v8` (EXP-033), whose extractor is not yet
  measured. The judges are language models (Claude subagents), not experts.
- **Why:** the researcher's correction of the same day: "The competencies from
  SKKNI are examples of how competency statements should be formulated. Not
  that we need to translate our competencies to SKKNI terms. The SKKNI
  themselves are part of a problem ... If any of our competency match those of
  SKKNI, you might use the SKKNI wordings." With the promotors' definition
  (EXP-031): a statement says how well, which standard and what outcome.
- **Question:** can a model write, from a competency's own postings, one line
  shaped like an SKKNI unit title (a verb on the competency's level, the
  specific object of work, the standard, quality or outcome the postings ask
  for, no tool names), and recognise when the competency IS an SKKNI unit, so
  that the SKKNI wording can be used?

### 1. SKKNI read in full (`competency/skkni.py`, `skkni-parser-v2`)

All 29 SKKNI documents in `DATA/master_skkni` (decrees 2015–2025): **770
units** with their elements and performance criteria. The 2019 document is
laid out as a training package (codes ICT…, BSB…; decree 22/2019) and needed a
second reader: 79 units, 307 elements, 1,313 criteria. An independent check of
that reader's output found 16 defects in 15 units; all were fixed and are
held by `tests/test_skkni.py` (27 tests). Two units stay wrong because the
document itself is. The code "J.62010.033.02" is printed so in its document (a
misprint of J.620100.033.02) and is kept as printed.

### 2. How a statement is formulated (`competency/formulate.py`)

Free steps: the competency's qualifiers (a standard, quality or outcome asked
for in at least 5% and 3 of its postings; qualities mapped to ISO/IEC 25010)
and its 8 nearest SKKNI units (multilingual sentence embedding of title,
description and elements). Paid steps: the writer (`openai/gpt-5.4-mini`,
temperature 0) writes the line, its English gloss, and says whether one unit
is the same competency (sama), overlaps it (sebagian) or none does (tidak). A
checker refuses a line whose verb is not on the level or is not the postings'
own verb, that names a tool, a number, or a standard or quality the slots did
not give, that leaves an ordinary word in English, or whose SKKNI wording does
not begin with the title as written; one retry. The SKKNI title is used only
for a "same" whose title's head verb is on the competency's level, and (from
version 4) only when a second model (`qwen/qwen3.8-flash`), shown the
competency and that one unit and nothing the writer decided, also says "same".

### 3. Development sample and judges

43 competencies of `e0_pool_all_v8` with status "kandidat tinjauan", spread
over the levels, most frequent first (median 311 postings). The prompts were
changed after reading them, so their figures are optimistic.

**Match judges (round 1):** three Claude subagents, each alone, read the 43
cases (the competency's evidence and its 8 nearest SKKNI units, nothing of
what the formulator decided) and called each sama, sebagian or tidak. They
agree almost perfectly with each other: **Fleiss' kappa 0.913** (observed
agreement 0.953). Their majority (on all 43: 8 sama, 28 sebagian, 7 tidak) is
the reference below; it does not depend on the formulator's version.

**Statement reviewers:** two per round, each alone. Lens A: the promotors'
definition and the SKKNI way of formulating. Lens B: fidelity to the evidence,
and language. Each statement: ok, minor (small wording fix) or major (wrong,
misleading or unusable).

### 4. The versions, on the development sample

"Relation agrees" counts a refused competency as a disagreement.

| Version | What changed | Accepted | Relation agrees | "Same" calls right | True "same" found (of 8) | SKKNI wording right | Charged |
|---|---|---|---|---|---|---|---|
| try 1 (v1) | first trial | 43 | 28 | 4 of 6 | 4 | 4 of 5 | $0.0778 |
| v1 | the run the judges read in round 1 | 43 | 25 | 6 of 19 | 6 | 6 of 11 | $0.0998 |
| v2a | first run of v2 | 43 | 30 | 6 of 11 | 6 | 6 of 8 | $0.1329 |
| v2 | after round 1: the judges' strict definition of "same"; the postings' own verb (no swap for another verb of the level); a glossary for ordinary words; qualities on artefacts; the SKKNI title used as written, with its own English; the title's HEAD verb decides its level | 43 | 33 | 5 of 7 | 5 | 5 of 6 | $0.1229 |
| v3 | after round 2: more glossary; no-level work as "Melakukan + activity noun"; nothing added to the object; an SKKNI title may take one standard or outcome; sentence case | 41 | 31 | 6 of 10 | 6 | 6 of 8 | $0.1249 |
| v4 | the second model must confirm a "same" | 42 | 34 | 4 of 4 | 4 | 4 of 4 | $0.1316 |
| v4.1 | the checker reads the verb before a "sesuai… / according to…" clause; 12 Indonesian activity nouns (noun list v1.1); the writer sees the same 8 units as the judges (was 5); confirmation allowance 1,200 → 4,000 tokens and one retry (4 of 14 confirmations had been cut off); "deliver" = menerapkan (C3) or menghasilkan (C6) | 42 | 30 | 3 of 3 | 3 | 3 of 3 | $0.0914 |
| **v4.3** (final) | v4.2: a statement may name its own work with a practice term ("Melakukan code review"); a slip in the SKKNI fields (a code beside "tidak", a "sebagian" without a code: 8 of 53 answers) no longer refuses the statement. v4.3: such a slip is asked about once; the first answer is kept if the second is worse | 43 | 30 | 4 of 4 | 4 | 4 of 4 | $0.0073 |

The final set holds 38 entries made by v4.1, 3 by v4.2 and 2 by v4.3 (the
held-out sample of section 5: 33, 6 and 1). A v4.1
entry was redone only when one of its attempts met a rule that v4.2 or v4.3
handles differently; the others are what v4.3 gives for the same answers
(the prompts did not change after v4.1).

Statement reviews of the development sample:

| Round | Statements | Lens A ok / minor / major | Lens B ok / minor / major | Major for either | Ok for both |
|---|---|---|---|---|---|
| 1 | v1 | 12 / 16 / 15 | 20 / 13 / 10 | 16 | 9 |
| 2 | v2 | 13 / 21 / 9 | 23 / 17 / 3 | 9 | 9 |
| 3 | v4.3 | 17 / 18 / 8 | 30 / 9 / 4 | 9 | 14 |

**Correction:** the developer's first reading of rounds 1 and 2 had lens A and
lens B swapped (the workflow journal lists answers in the order the agents
finished; the label is in a separate record). The table above is joined by
label; the combined columns were not affected.

### 5. The held-out check

- **Sample:** 40 competencies drawn at random, in proportion to level (C3 15,
  C4 4, C5 8, C6 13; seed 20261121), from the 557 "kandidat tinjauan"
  competencies that were not in the development sample. Median 30 postings.
  No C1, C2 or no-level candidate was left to draw.
- **How independent it is:** no prompt was changed on it and no judge had seen
  it. But its first run (v4) showed checker faults that v4.1–v4.3 fixed (the
  "deliver" verb, the qualifier clause, cut-off confirmations, the slips in
  the SKKNI fields), so its acceptance (38 of 40) is not an independent figure.
- **Match judges (round 3):** the same setup. Fleiss' kappa 0.865 (observed
  0.933). Majority: 3 sama, 27 sebagian, 10 tidak.

| On the held-out sample | Result |
|---|---|
| Accepted by the checker | 38 of 40 (2 refused correctly: "execute automation scripts" rewritten as programming, C6 for C3; "monitoring and troubleshooting", two levels in one line) |
| Relation agrees with the judges | 22 of 40 (development: 30 of 43) |
| "Same" calls / right | 1 / 0 — "Membuat dokumentasi teknis" (H22) for ICAICT408A, confirmed by the second model; the judges call it partial because the family is mixed. Its twin H24, with the same statement and clean evidence, is "same" for all three judges; the writer called H24 partial |
| True "same" found | 0 of 3 (all 3 units were among the writer's candidates) |
| "Partial" where the judges see none | 9 — mostly competencies that are not work (below) |
| Statements, lens A ok / minor / major | 14 / 13 / 11 (of 38) |
| Statements, lens B ok / minor / major | 15 / 14 / 8 (of 37: one case missing from its answer) |
| Major for either / ok for both | 12 of 38 / 8 of 38 |

What the reviewers found, most frequent first (both lenses):

1. **The competency list, not the formulation:** 7 of the 38 held-out
   "competencies" are not work (a work behaviour, "operate independently"; a
   purpose clause, "support decision-making"; employer branding, "build
   first-class products"; self-development, "develop competencies"; a cut
   phrase, "write unit [tests]"; one employer's sentence repeated in 15
   postings). 6 are mixed families whose statement takes a minority object
   ("RPA" for 7 of 101 postings). The formulation turns all of them into
   fluent statements instead of refusing them.
2. **Allowed qualifiers left out:** 8 of the 19 held-out cases where one fits
   (development: 13 of 25), so the line does not say how well or to which
   standard although the postings ask for it.
3. Duty-level objects where the evidence names something narrower
   ("Mengembangkan aplikasi", "Mengembangkan web", "Melakukan optimasi solusi").
4. Unidiomatic Indonesian ("melaksanakan solusi", "melakukan dukungan",
   "mengembangkan web"), "Mendukung" as a verb (not observable), and the
   English glosses of SKKNI titles left in Title Case.
5. One piece of work split by wording or by the postings' language (debugging
   three times in the development sample; H22 and H24).

### 6. Cost

Provider-reported, call by call (the logs below): the 8 rows above plus the
version-4 and version-4.1 runs of the held-out sample ($0.1316 and $0.0918)
and its redo ($0.0105). **Total $1.0225.** Account usage read afterwards:
$90.5055. It was $89.9027 before v3: $0.6028 more, where the logs of the runs
since then add up to $0.5891 (the account lags and is the authority). The judges ran inside the developer's session (no API
credit); round 3: 7 agents, about 910,000 tokens, 17.5 minutes.

### 7. Reading (the developer's)

- The second model does what it was added for: on the development sample the
  writer's SKKNI wording was wrong 11 times in 38 uses before it (try 1 to v3)
  and 0 times in 11 after (v4, v4.1, v4.3). It did not catch a mixed family whose statement
  looks clean (H22).
- "Same" is found rarely (4 of 8; 0 of 3 held-out). A missed "same" costs
  little: the market's statement is kept and the unit is shown as overlapping.
- The line between "partial" and "none" is noisy: the same prompt gave 25 to
  34 of 43 across versions with no trend after v2, and on the held-out sample
  the writer claims an overlap where the judges see none 9 times. The
  dashboard therefore no longer says "not covered by the standard" for
  "none", only that none of the 8 nearest units is the same or overlapping
  according to the writer.
- Most major defects come from the competency list: about a third of the
  held-out candidates are not work or are mixed families. The formulation is
  the wrong place to fix that, but it could flag them for the review queue.

### 8. Limits

- The judges are one model family (Claude), not experts. Their kappa shows
  that they agree with each other, not that they are right.
- Small numbers: 8 and 3 "same" cases.
- The development sample tuned the prompts; the held-out sample tuned the
  checker (section 5).
- The competencies come from an engineering run; the extractor is unmeasured.

- **Files:** `competency/formulate.py` (`formulate-v4.3`),
  `competency/qualifiers.py`, `competency/skkni.py`,
  `competency/verbs/deverbal_nouns_v1.tsv` (v1.1); tests `test_formulate` (13),
  `test_skkni` (27). `DATA/competency/runs/e0_pool_all_v8/`: `formulated.json`
  / `.csv` (both samples, 83, 81 accepted), `formulated_dev43_v43.*`,
  `formulated_heldout.*`, the earlier versions `formulated_{try1,v1,v2a,v2,v3,v4,
  heldout_v4,v41_before_redo,heldout_v41_before_redo}.json`, every call in
  `*_llm_log.jsonl` and `*_confirm_log.jsonl`; the judges' cases, answers and
  scripts in `validation/` (its `README.md` says which is which). Draft
  profile `DATA/competency/profiles/drafts/2026-0-draf6/`.

---

## EXP-033 — Two clean-ups of the competency list: fragments held back, families with the same statement merged

- **Date / status:** 2026-11-20 · ENGINEERING (no paid call). Run before the
  formulation runs of EXP-032, which all use the run `e0_pool_all_v8` built here.
- **Why:** reading run `e0_pool_all_v5` for the researcher's question "check
  whether the clustering works well", the developer found two faults that no
  number showed. (1) Statements cut before their object, presented as
  competencies: "Write clean", "Design scalable", "Perform Design, develop".
  They come from extraction spans that stop early. (2) One piece of work shown
  twice: "develop web applications" (verb) and "web application development"
  (noun, read as develop since EXP-030) were two families giving the same
  statement on the same level.
- **What changed:** `competency/statement.py` `is_fragment`: no plain noun after
  the verb, only verb forms (a verb list such as "Design, develop"), or a quality
  word or participle at the end. The contract gives such a competency the
  blocker `statement_is_a_fragment` (it cannot reach "kandidat tinjauan") and
  the formulation never sends it to a model. `competency/structure.py`
  `merge_same_statement`: families giving the same statement on the same level
  are joined (union-find) and split by level again, but only through a
  statement that names specific work (`names_specific_work`: not a fragment, on
  a level, its object not one of the general nouns in `GENERIC_NOUNS` such as
  "solutions", "applications", "issues").
- **Data and settings:** E0 evidence, lexicon v2, the whole pool (18,667
  postings), duty and requirement sentences only (zone filter of EXP-030),
  near-duplicate merge at cosine 0.90. Verb table v2.2 in these runs.

| Run | Change | Families | Competencies | Kandidat tinjauan | Same-statement merge |
|---|---|---|---|---|---|
| `e0_pool_all_v5` | before (EXP-030) | 517 | 1,150 | 774 | — |
| `e0_pool_all_v6` | merge through any shared statement | 403 | 874 | 516 | 52 sets, 114 families merged away |
| `e0_pool_all_v7` | merge only through statements naming specific work; fragment rule | 448 | 1,001 | 609 | 47 sets, 69 merged away; 86 fragments held back |
| `e0_pool_all_v8` | fragment rule also catches verb lists ("Design, develop") and keeps nouns in "-s" | 447 | 998 | 599 | 48 sets, 70 merged away; 97 fragments held back |

- **v6 was withdrawn the same hour:** general statements ("Develop solutions",
  "Troubleshoot issues", "Design solutions", "Build applications") linked
  unrelated work into catch-all families, one of them "Develop applications"
  with 4,229 postings. That is why only specific statements may link.
- **What is left (v8, the current run):** 26 statements on one level are still
  shared by more than one competency (65 competencies; 19 of these statements
  by more than one review candidate). All have a general object ("Build
  applications", 581 + 278 + 3 postings; "Design solutions"; "Implement
  solutions"; "Troubleshoot issues"). They are different phrase clusters behind
  one general statement and are deliberately not merged; the formulation flags
  them "terlalu umum". Some linked statements are not work at all ("Build
  relationships", "Create culture", "Improve lives", "Perform duties",
  "Develop skills"): sentences the zone filter let through, merged with each
  other only.
- **Limits:** both rules are the developer's, checked by reading, not against
  people. The fragment rule reads words, not grammar: "Write clear" is a
  fragment it misses ("clear" is in no word list).
- **Files:** `DATA/competency/runs/e0_pool_all_v6/` (withdrawn), `_v7/`, `_v8/`
  (`report.json` → `levels.same_statement_merge`, `levels.same_statement_links`).

---

## EXP-034 — Formulation version 5: a fitting standard or quality is written, and what is not work or mixed is marked

- **Date / status:** 2026-11-21 · DEVELOPMENT (same limits as EXP-032).
- **Why:** the researcher's two decisions of 2026-11-21, after EXP-032:
  "1. yes, mark them" (competencies that are not work, or mix different works,
  are marked, not left out) and "2. yes" (a statement names the standard or
  quality its postings ask for, when one fits).
- **What changed (`formulate-v5`):** the writer must write the most frequent
  fitting qualifier, or say why none fits; a qualifier listed as used must be
  written (English or Indonesian form); a quality written as a standard
  ("sesuai prinsip efisien") is refused; Indonesian forms of named standards
  are recognised both ways; "query" is "kueri". Marks come from a focused call
  of their own (`MARK_MODEL`, qwen/qwen3.8-flash), shown only the evidence; a
  competency whose postings share at most 0.3 distinct sentences per posting
  is marked "kalimat berulang" for free. Marks change no status; what is
  marked not work keeps no SKKNI link. English glosses of SKKNI titles are in
  sentence case.
- **Dry runs (before the check):** 4 competencies of the EXP-032 held-out
  sample (already judged, so the fresh sample stays unseen), twice. In the
  first, the writer itself marked: it missed "support decision-making"
  although its own rule named that example, and it listed the quality
  "efficient" as used without writing it. Hence the separate marker and the
  "is it written" check. The second dry run marked as the reviewers had, and
  showed the quality-as-standard fault. Cost of both: $0.0506 by the capped
  callers' estimates ($0.0303 + $0.0203); the first dry run's call log was
  deleted before the second, so no provider-reported figure exists for it.
- **The check, stated before its results:** a fresh sample of 40
  "kandidat tinjauan" competencies of `e0_pool_all_v8` (random, in proportion
  to level, seed 20261122, excluding the 83 of EXP-032), formulated once with
  v5 and judged as in EXP-032 (3 blind match judges, 2 statement reviewers).
  The reviewers also say, for each competency and without seeing the marks,
  whether it is work, whether its family is mixed, and whether a fitting
  allowed qualifier is left out. Version 5 passes when (a) at most 1 SKKNI
  wording is wrong by the match judges' majority; (b) lens A finds a fitting
  qualifier left out in fewer than 42% of the cases that have one (the v4.3
  rate was 8 of 19); (c) of the competencies both reviewers call not work, the
  marker marks at least half, and at least half of its "not work" marks are
  shared by at least one reviewer (not evaluable if no such case). Passing
  leads to the full run (cap $1.80, stated to the researcher on 2026-11-21);
  failing stops it and is reported.

### The run on the fresh sample (before the judges)

- **Sample:** 40 drawn from the 517 candidates not used in EXP-032 (C3 16,
  C4 3, C5 8, C6 13; median 50 postings); ids in
  `validation/round4_v5/check_v5_ids.txt`.
- **Accepted:** 34 of 40 (28 at the first attempt). Refused: 3 for a verb the
  postings do not use ("Deploy applications", "Apply online", "Maintain
  contribute"), 1 for a verb off the level ("Melakukan pemecahan masalah" for a
  C3 "Memperbaiki masalah"), 1 for adding "best practices" ("Review Java
  code"), 1 for listing "large-scale" without writing it ("Build
  infrastructure"). Version 4.3 had refused 2 of 40 on the earlier sample.
- **Qualifiers:** of the 15 accepted competencies that had an allowed
  qualifier, 14 now write one and 1 gives a reason (v4.3: 8 of 19 left one out,
  by lens A).
- **Marks:** 5 not work, 11 mixed, none both (16 of 40); 4 marker answers
  needed the retry and 1 stayed unreadable even then. 1 "kalimat berulang",
  11 "terlalu umum". 4 competencies marked not work lost their SKKNI link.
- **SKKNI:** 1 SKKNI wording; relations among the accepted: 1 sama, 25
  sebagian, 8 tidak.
- **Cost, provider-reported:** writer $0.1458 (52 calls; about 3,500 tokens in
  per call), confirmation $0.0022 (7), marker $0.0365 (44; it reasons about
  1,550 tokens per answer and 5 answers ran out of their 4,000 tokens):
  **$0.1845**, $0.0046 per competency, twice version 4.1 (the longer prompt,
  and less of it billed at the cached rate). The second dry run: $0.0181.
- **Consequence:** the remaining 559 candidates would cost about $2.58, above
  the $1.80 cap stated in the morning. The developer said so; the researcher
  answered (2026-11-21): "it's alright even though it costs 2.58$". The full
  run still waits for the bar above.

### The judges (round 4) and the bar

- **Judges:** workflow `wf_dd280351-6ae`, 5 Claude subagents, about 685,000
  tokens, 28 minutes. Match judges agree almost perfectly: Fleiss' kappa
  0.94 (observed 0.967); majority 7 sama, 24 sebagian, 9 tidak.
- **The bar: PASSED.** (a) SKKNI wording wrong: 0 (1 used, right). (b) Lens A
  finds a fitting qualifier left out in 1 of 15 cases (7%; v4.3: 8 of 19).
  (c) Of the 6 competencies both reviewers call not work, the marker marked 4
  (it marked V18 mixed instead, and its answer for V29 was unreadable); all 4
  of its "not work" marks are shared by a reviewer.
- **Mixed families (reported, no bar):** of the 8 both reviewers call mixed,
  the marker marked 6; 6 of its 8 "mixed" marks are shared by a reviewer.
- **SKKNI relation:** agrees with the judges' majority on 24 of 40 (6 refusals
  count as disagreements); the writer found 1 of the 7 "same" cases (the
  unit was among its candidates in 6), so SKKNI wording stays rare.
- **Statements:** lens A 10 ok / 12 minor / 12 major; lens B 10 / 11 / 13 (34
  reviewed). Major for either reviewer: 14 of 34. **11 of those 14 are
  competencies the marker flagged**; among the 22 unflagged, 3 are major: an
  employer-slogan family whose marker answer was unreadable (V29), a cut object
  that carries the free "kalimat berulang" mark (V31), and "Mengembangkan
  aplikasi web" (V25), the promotors' own example of a duty.
- **What the qualifier rule costs:** lens B finds a qualifier attached to the
  wrong noun or in the wrong role in 9 cases ("kebutuhan kinerja yang
  berkinerja tinggi"; "sesuai prinsip REST dan skalabel"; a quality put on
  what is analysed or optimised rather than on the artefact). Omission fell
  (8 of 19 → 1 of 15); misplacement is the new main fault of the writer.
- **Other recurring defects:** duty-level objects (solusi, aplikasi, desain,
  perubahan: 15 cases by lens A, most of them in flagged families); objects
  cut or narrowed (6, lens B); unexpanded acronyms ("SIT"), "alat" for
  software tools.
- **Reading:** the marks do what the researcher asked: they point a reviewer
  to most of the problem statements without removing anything. The writer
  still turns a mixed or non-work family into a fluent line; the mark is what
  tells the reader not to trust it. Statements of unflagged competencies are
  usable in most cases (19 of 22 without a major defect).
- **Files:** `validation/round4_v5/` (`journal.jsonl`, `summary_v5.json`,
  the case files); `formulated_v5.json` / `.csv`, `formulated_v5_*_log.jsonl`.

### The full run (after the bar passed)

- **What:** the other 559 "kandidat tinjauan" competencies (the 83 of EXP-032
  among them, redone with v5), in three parallel parts of 187, 186 and 186
  (`formulated_v5_part{1,2,3}.*`, ids in `validation/round4_v5/full_v5_part*.txt`;
  caps per part: writer $0.85, confirmation $0.02, marker $0.20 by the callers'
  estimates). No part stopped at its cap. Merged by
  `validation/scripts/merge_v5_parts.py` into `formulated_v5.json`, which is now
  the run's `formulated.json`; the 83 of version 4.3 are kept as
  `formulated_v43_83.*`.
- **All 599 candidates, version 5:**

| | |
|---|---|
| Accepted / refused | 558 / 41 (refusals by the first problem of the last attempt: 13 verb off the level, 11 qualifier listed but not written, 7 a verb the postings do not use, 5 SKKNI-title rules, 3 an English word, 2 an added standard or quality) |
| Marked not work / mixed / both | 110 / 208 / 53 — **265 of 599 (44%) marked**; 8 marker answers unreadable after the retry; in the full run 39 of 594 marker calls ran out of their 4,000 tokens, most recovered on the retry |
| Other marks | 8 "kalimat berulang"; 206 "terlalu umum" |
| SKKNI | 8 "same" confirmed (7 in SKKNI wording; in 1 the levels differ), 43 "same" not confirmed and read as partial; 377 partial, 173 none; 70 links dropped because the competency is marked not work |
| Qualifiers | 185 of the 199 accepted competencies that have one write it; 14 give a reason |
| Accepted by level | C2 2, C3 202, C4 50, C5 117, C6 180, no level 7 |

- **Cost, provider-reported:** writer $2.0068 (717 calls), confirmation $0.0193
  (46), marker $0.4562 (594): **$2.4823** for 559, $0.0044 each, within the
  $2.58 the researcher approved. EXP-034 in all: $2.4823 + check $0.1845 +
  dry runs $0.0181 (reported) and $0.0303 (estimate, log deleted) =
  **$2.7152**. Account usage $93.2058 afterwards, from $90.5055 before the dry
  runs: $2.7003. Credit left about $1.79.
- **Draft profile `2026-0-draf7`:** 998 recommendations, 558 with a formulated
  statement, 7 in SKKNI wording, 247 of the accepted ones marked; change log
  against draft 6 empty (same competencies, same statuses). The public
  dashboard renders it without an error (checked headless) and runs on
  127.0.0.1:8511.
- **Reading:** nearly half of the competencies the status contract lets
  through to review are marked as not work or mixed, in line with what the two
  reviewers found on the check sample. That is a finding about the competency
  list (the clustering and the sentence filter upstream), not about the
  formulation; by the researcher's decision nothing is removed and no status
  changes.
- **Limits:** only the 40 of the check were judged; the marker's agreement with
  people is unmeasured (the reviewers are models); the competencies come from
  an engineering run.
- **The order of the list is not the order of demand** (the researcher's
  question, 2026-11-21). The profile orders by status, then the persistence
  weight (`competency/temporal.py`: 0.50 × percentile of the share of postings
  in the latest window + 0.25 × percentile of its relative slope + 0.25 × the
  future-domain prior; starting values), then postings; the weight is nearly
  unique per competency, so postings almost never decide. Among the 599
  candidates of draft 7 the rank correlation with postings is 0.918
  (Spearman); the most demanded, "Melakukan pemrograman" (5,040 postings), is
  69th; 191 candidates have no weight (too few dated postings) and come last in
  their status. Since 2026-11-21 the public dashboard offers both orders
  ("Prioritas" or "Jumlah lowongan terbanyak") and shows the weight.
  **Correction (found later the same day, EXP-036):** the competency chain
  calls the time analysis without the future-domain prior
  (`competency/pipeline.py`, `T.analyse(items, months, temporal_cfg)`), so
  every competency gets the default prior 0.5 and its 25% part is the same for
  all. The order is in fact two thirds the current share and one third the
  trend; the WEF future weight of proposal §3.3.4 does not yet reach the
  competencies. The dashboard caption said otherwise and was corrected.
- **High demand held back by the okupasi rule** (seen in the demand order): 46
  "eksploratif" competencies have 100 postings or more; 32 of them are blocked
  by `okupasi_unmapped` (no occupation mapped), e.g. "Perform debugging",
  1,832 postings, C4; 14 by `statement_is_a_fragment`, 3 by grounding. Only
  "kandidat tinjauan" competencies were formulated, so these have no
  formulated statement. Whether a missing okupasi should keep a competency out
  of review is the researcher's decision (the contract's thresholds are
  starting values).

---

## EXP-035 — Extractor rules v2: a comma inside a list of qualities or verbs no longer cuts the phrase

- **Date / status:** 2026-11-21 · DEVELOPMENT (E0 is one of the study's
  extraction conditions; this changes it before the gold standard exists).
- **Why:** the researcher, on the dashboard: "what is this 'write clean'. It
  keeps showing since years ago no matter what kind of pipeline we built."
  The E0 rules ended a verb's object at the first comma
  (`fivetag/e0_rules.py`), which cut two frequent patterns before their noun:
  a list of qualities ("Write clean, efficient, maintainable, and well-tested
  code" -> "Write clean") and a verb list that goes on with a verb the lexicon
  lacks ("Design, develop, and manage databases" -> "Design, develop"). In run
  `e0_pool_all_v8` the 97 statements held back as fragments (EXP-033) hold
  about 4,900 postings counted per statement; 88% of their evidence stops
  right before a comma. "Write clean" alone: 676 postings. Those postings never
  counted for the real competencies. The researcher approved the repair on
  2026-11-21 ("yes, do it").
- **What changed (`e0-rules-v2`):** (1) when everything in an object so far is
  a quality word (`QUALITY_MODIFIERS`, built from the words that ended the cut
  phrases) and a comma follows, the rule reads on through the listed
  qualities to the noun; (2) a verb list continues through words that look
  like verbs of the same form (an -ing word in an -ing list; a meN-/ber- word
  in Indonesian; in English a plain word without a noun ending) when the list
  ends with a conjunction and a verb that has an object. Everything else is as
  in v1: an object that already holds a noun still ends at its comma.
- **Reference sets:** conformance 128/135 spans, SkillSpan batch 1 41/74,
  batch 2 106/120 — identical to v1, item by item (the sets contain no such
  list, so they show nothing got worse but cannot show the gain). Tests:
  `test_fivetag` 73/73.
- **The whole pool, v1 against v2** (`e0_v1_v2_diff.py`, lexicon v2, before
  the sentence filter): 662,248 sentences, 6,721 changed (1.0%); hard-skill
  spans 166,182 -> 167,668; 5,274 spans lengthened, 1,641 new, 49 lost.
- **Independent check, stated before its results:** a seeded random sample of
  120 changed spans (seed 20261121) goes to three Claude subagents, each alone,
  who judge v2 against v1 in its sentence: better, same, or worse. The rules
  go into the competency run only if the majority calls at most 12 of the 120
  (10%) worse; otherwise the worse cases are read and the rules fixed first.

### The judges' verdict

- Workflow `wf_a9c96a76-99a`, 3 Claude subagents, about 213,000 tokens, 13
  minutes. Each judge: 103 better; 7, 5, 5 same; 10, 12, 12 worse. They agree
  almost perfectly: Fleiss' kappa 0.912 (observed 0.978).
- **Majority: 103 better, 5 same, 12 worse: the bar is met, exactly at its
  limit.** The worse cases, in the judges' words: the new verb-list rule fires
  in recruitment and marketing prose and makes spans with no object of work
  ("apply, and believe", "build, solve, and operate", "create, innovate and
  make an impact on the world"); noun modifiers read as verbs ("test scripts",
  "monitoring, logging, and alerting systems"); a span that runs across a
  lost bullet boundary ("...compassionate care Optimising the use of digital
  technology"); new cut fragments where a modifier is not on the quality list
  ("Design, prepare and execute functional").
- **One tightening after the verdict:** when a verb list made longer by v2
  finds no object, the rule falls back exactly to v1 (a list of verbs is no
  hard skill). On the 120 judged cases it removes exactly 3 spans, all three
  judged worse ("apply, and believe", "build, solve, and operate", "defining,
  evolving and advocating"), and changes nothing else; so the final rules
  stand at 103 better, 5 same, 9 worse (7.5%) on this sample. That figure is
  computed from the judges' verdicts, not judged again. Tests 74/74; the
  reference sets unchanged. The whole pool with the final rules: 6,673
  sentences changed; hard-skill spans 166,182 -> 167,623; 5,271 lengthened,
  1,596 new, 49 lost (`DATA/competency/runs/e0_rules_v2_final/diff_summary.json`).
- **Downstream:** most remaining worse cases are in sentences the sentence
  filter removes before counting (recruitment, mission text), or are cut
  fragments the fragment rule holds back (EXP-033).
- **Files:** `DATA/competency/runs/e0_rules_v2_check/` (`diff_sample.json`,
  `diff_summary.json`, `journal.jsonl`, `judges_summary.json`, the workflow and
  the comparison script).

### The competency chain with rules v2 (`e0_pool_all_v9`)

Same command and settings as v8 (`competency.pipeline e0 --all --tag
e0_pool_all_v9`: lexicon v2, whole pool, sentence filter, merge at 0.90); only
the extractor rules differ. 13 minutes.

| | v8 (rules v1) | v9 (rules v2) |
|---|---|---|
| Evidence units (hard-skill) | 424,873 (147,161) | 425,837 (148,495) |
| Families / competencies | 447 / 998 | 412 / 943 |
| Kandidat tinjauan / eksploratif | 599 / 399 | 606 / 337 |
| Held back as a fragment | 97 | **40** |
| "Write clean" | 676 postings, held back | gone |
| "Write code" (C6, kandidat tinjauan) | 579 postings | **1,178 postings** |

Fewer families because cut pieces now join the family of their work. The 40
fragments left hold 650 postings (counted per statement; v8: about 4,900):
mostly verb lists whose sentence gives no object ("Perform Design, develop",
99; "Perform Develop, maintain", 91), "Build robust" (70), and statements built
as "Perform <verb> and <verb> ..." ("Perform Develop and maintain automated
tests", 16; "Perform Troubleshoot and debug", 15): the latter is a fault of the
rule statement builder on verb lists, not of extraction, and is still open.

### Statements for v9: carried over, or written (the researcher's choice)

- **What changed for the writer:** of the 606 candidates, 231 have exactly the
  same input as in v8 (rule statement, level, qualifiers offered, top objects,
  main verbs, example phrases) and take their v8 statement over
  (`--carry-from`, no call). 162 have the same rule statement, level and
  qualifiers but other supporting evidence; 153 are new competencies (a rule
  statement or level v8 did not have); 61 have other qualifiers (e.g. "Write
  code"). Writing all 375 that differ would cost about $1.72 of the $1.79 of
  credit left, more than the developer had estimated ("probably well under
  $1"), so the researcher was asked. **Her choice (2026-11-21): write the new
  ones and those with other qualifiers (213), hard cap $1.00; the 162 with only
  other supporting evidence keep their v8 statement, shown in the dashboard as
  carried over.**
- **Run:** a free carry-over pass (393: 231 exact, 162 with changed supporting
  evidence), then the 213 in three parallel parts, most demanded first,
  interleaved; caps by the callers' list-price estimates: writer 3 × $0.273,
  marker 3 × $0.055, confirmation 3 × $0.005 = $1.00, so the provider's charge
  stays below $1.00.
- **A setting error (the developer's):** the confirmation cap of $0.005 per
  part was smaller than two of its worst-case reservations (about $0.004 per
  call, hidden reasoning included), so each part stopped at its 3rd or 4th
  "same as SKKNI" call: 52 of the 213 written (10 + 37 + 5; 49 accepted), $0.31
  by the callers' estimates. The rest went into a second, single run in
  demand order with the $0.69 left under the cap, split by expected use
  (writer $0.54, marker $0.12, confirmation $0.03).
- **Result:** the second run wrote 123 before the writer's cap stopped it, as
  planned: **175 of the 213 written** (162 accepted, 13 refused). The 38 not
  written are the least demanded (at most 14 postings, median 11) and show
  their rule statement. In all, run v9 has 568 entries for its 606 candidates
  (231 carried exactly, 162 carried with changed supporting evidence, 175
  written) and **533 accepted statements**; 7 in SKKNI wording; marks: 100 not
  work, 198 mixed, 250 marked in all. "Write code" (1,178 postings) became
  "Menulis kode sesuai best practices".
- **Cost, provider-reported:** writer $0.6476 (234 calls), confirmation
  $0.0067 (19), marker $0.1734 (193): **$0.8276**, within the $1.00 cap.
  Account usage $94.0381 afterwards (from $93.2058): $0.8323. Credit left
  about $0.96.
- **Draft profile `2026-0-draf8`** (from `e0_pool_all_v9`): 943
  recommendations (606 kandidat tinjauan, 337 eksploratif), 533 with a
  formulated statement (154 carried with changed evidence, shown as such),
  7 in SKKNI wording. Change log against draft 7: 21 up, 17 down, 191 new,
  246 gone (the repair regrouped families). The public dashboard renders it
  without an error (checked headless), hides "Eksploratif" until asked for
  (the researcher's approval, 2026-11-21), offers both orders, and runs on
  127.0.0.1:8511.
- **Files:** `DATA/competency/runs/e0_pool_all_v9/` (`formulated.json`/`.csv`,
  `formulated_carried_only.json`, `formulated_v9_part{1..4}.*` with their call
  logs, `scripts/merge_v9_parts.py`); the run's console output was not kept
  beyond its summary lines.

---

## EXP-036 — Robustness of the competency list: country groups, settings, and whether the priority weight predicts demand

- **Date / status:** 2026-11-21 · REHEARSAL. The method of the plan's
  robustness step (Workstream G: "temporal/country holdout, ablations") run on
  the engineering run `e0_pool_all_v9`, to be run again on the real corpus with
  the configuration chosen on the gold standard. No paid call.
- **Why:** the researcher chose this free work on 2026-11-21, while noting
  "we are kind of building a version1 while waiting for the real corpus".
- **Tool:** `competency/robustness.py`: the core of the plan's stability pack
  (top-K overlap, rank agreement between runs) for the five-tag chain; the old
  `scripts/build_stability_ablation_pack.py` reads only the v2 chain and is
  left as it is. Shares of postings, not counts, so runs over corpora of
  different sizes compare. Version 1 (tests 4/4) was reviewed the same day by
  two independent reviewers (Claude subagents, workflow `wf_f515b11e-b68`;
  their reviews are summarised under "Review" below); version 2 (tests 6/6)
  carries their corrections, and the numbers below are version 2's unless
  marked otherwise.
- **How competencies of two runs are paired (corrected):** version 1 used
  `profile.match`, which paired two competencies when their member phrases
  overlapped (Jaccard ≥ 0.5) OR their statements were identical, an identical
  statement counting as a full overlap. Generic statements repeat within a run
  ("Develop applications" 4 times in v9), so 133 of the 752 v8–v9 pairs rested
  on an identical statement alone, 19 of them with no phrase in common. I had
  written that pairing was "by the phrases" and that the top-K overlap was
  "conservative"; both were wrong. `profile.match_detail` now pairs by phrases,
  and by an identical statement only when that statement occurs once in each
  run and the two share at least one phrase; ties go to the larger phrase
  overlap, not to the id order. For runs over the same corpus the tool also
  pairs by the sentences the evidence comes from (`match_by_sentences`), which
  renaming and repaired span boundaries cannot break. The same correction
  reaches the profile change log and `endtoend.top_overlap`, which use
  `profile.match`; numbers already logged from them (EXP-025) were computed
  with the old rule.
- **A gap found on the way:** the competency chain calls the time analysis
  without the future-domain prior (`competency/pipeline.py`), so its 25% share
  of the persistence weight is the same for every competency. The priority
  order is two thirds the current share and one third the trend; the WEF
  future weight of proposal §3.3.4 (aggregated from the skills) does not reach
  the competencies yet. Recorded in EXP-034 and in the dashboard caption.

### 1. How much the extractor repair changed the list (v8 against v9)

Output: `DATA/competency/runs/e0_pool_all_v9/robustness_v8_vs_v9.json`
(version 2). Candidates are "kandidat tinjauan" or above; the top-K lists are
the candidates ranked by share of postings (not the dashboard's priority order).

| v8's 599 review candidates, paired with v9's 606 | by evidence sentences | by phrases only | by phrases or a unique identical statement |
|---|---|---|---|
| Found in v9 | **68.8%** | 65.8% | 78.1% |
| Found as a candidate | 67.1% | 63.8% | 75.5% |
| Top-25 / top-50 / top-100 overlap | **0.44 / 0.46 / 0.56** | 0.40 / 0.40 / 0.47 | 0.44 / 0.48 / 0.63 |
| Spearman of the shares, pairs where both are candidates | 0.989 (n = 402) | 0.991 (n = 382) | 0.957 (n = 452) |
| Spearman among v8's top 50 that are paired | 0.774 (n = 36) | 0.871 (n = 30) | 0.621 (n = 38) |

733 pairs in all, 94 of them by a unique identical statement. The level mix of
the candidates is nearly the same: posting-weighted C6 47.5% / 47.5%, C3
28.4% / 29.5% (a posting counts once for every competency it supports); by
number of competencies C6 193 / 195, C3 221 / 215, C5 122 / 121.

**Reading:** about seven in ten of v8's candidates survive the extractor
repair as the same evidence, and those that survive keep their order (0.99),
but the top of the list moved: fewer than half of the top 25 or 50 are the same
competency. The repair regrouped families, so a number of high-demand
competencies changed their make-up, not only their wording.

**Withdrawn (version 1, logged earlier the same day):** "80% found (77% as
candidates); Spearman 0.93; top-25/50 overlap 0.48, top-100 0.65; the overlap
is conservative". Those numbers rest on the statement-only pairs described
above; the first column of the table replaces them.

### 2. Does the priority weight predict the next period's demand?

The weight is computed on the windows 2025-01, 2025-07 and 2026-01 only, and
the competencies are ranked by it; the truth is each competency's share of
postings in the window cut off, 2026-07. Output (version 2):
`DATA/competency/runs/e0_pool_all_v9/robustness_time_v2.json`; version 1's
file `robustness_time.json` is kept. One forecast origin (2026-01 → 2026-07),
the only one four windows allow. Denominators are every posting of the run,
as the chain divides (checked: the windows equal the run's report).

| | All dated postings (392 competencies) | Null: nothing changes (100 simulations) | Indeed only (383) | Null, Indeed |
|---|---|---|---|---|
| Spearman with the next share: persistence weight | 0.727 | 0.838 (0.820–0.859) | 0.771 | 0.829 (0.811–0.849) |
| Spearman: current share alone | **0.831** | 0.947 (0.935–0.958) | **0.869** | 0.935 (0.922–0.945) |
| Gap, current share minus weight | 0.104 | **0.108 (0.091–0.123)** | 0.098 | 0.106 (0.092–0.120) |
| Spearman: trend alone | -0.118 | -0.072 (-0.163–0.021) | -0.090 | -0.067 (-0.162–0.040) |
| Spearman: trend with the next CHANGE | -0.079 | -0.133 (-0.223 to -0.039) | -0.066 | -0.118 (-0.193 to -0.042) |
| Top-20 precision: weight / current share | 0.35 / 0.55 | | 0.35 / 0.60 | |
| Top-50 precision: weight / current share | 0.50 / 0.60 | | 0.56 / 0.72 | |

The null keeps each competency's share the same in every window and draws its
postings at random from the real window sizes (`robustness.no_change_null`,
seed 36); the ranges are the middle 95% of the simulations.

- **Reading (corrected):** on these windows the persistence-weight order
  ranks the next window's shares less well than the current share alone (0.73
  against 0.83). A world in which nothing changes gives the same gap (0.108,
  observed 0.104) and the same slightly negative trend values. With three
  windows the least-squares trend is (last − first) / 2, so it rests on the
  2025-01 window of 354 postings, in which 99 of the 392 competencies have no
  posting at all. The check therefore shows that **this trend estimate adds
  no usable signal on these windows**; it cannot show whether rising demand
  persists or fades. One reviewer's simulation found that even real trends of
  ±20% per half-year that persist perfectly would lose to the current share
  here (300 of 300 runs); the weight breaks even only at about ±30%. Both
  orders sit below their null values (0.83 against 0.95), so the windows
  differ by more than sampling noise: the collection rounds differ.
- **The windows are the collection rounds**, not periods of one market (shares
  of each window's postings, from the output file): 2025-01 is 46% batch-001
  and 46% batch-000 (postings still online 6–14 months after their date);
  2025-07 is 76% batch-000; 2026-01 is 75% batch-001; 2026-07 is all batch-002,
  collected in October–November 2026 with the broadened Indonesian query list
  and the new Indonesian platforms (Indeed 58%, Jobstreet 26%, Glints 9%,
  LinkedIn 3%). The country mix swings: OECD 30% → 50% → 61% → 22%, Indonesia
  43% → 22% → 13% → 52%. Every posting is dated (from the platform's own field);
  the newer platforms enter only in the last window. The Indeed column removes
  the platform change in the predicted window only, and Indeed's own country
  mix also moves (OECD 62% → 38%, ASEAN 27% → 45%). A reviewer's reweighting of
  every window to one country mix kept the comparison (0.80 against 0.89).
- **Leakage and selection:** the competencies were formed on all four windows,
  so the check is out of sample for the counts only. It evaluates the 392 of
  943 competencies with at least 20 dated postings before the cut (303
  candidates and 89 exploratory); candidates alone give the same picture
  (0.758 against 0.861, reviewer's figure). 41.7% of the predicted window's
  postings belong to an employer or template group that also posted before the
  cut; dropping them lowers both orders (0.83 → 0.76 and 0.73 → 0.66).
- **Intervals (reviewer's posting bootstrap, 1,000 replicates):** gap in
  Spearman 0.10–0.14; top-20 gap 0.15–0.40; top-50 gap 0.00–0.18. The top-K
  boundaries in the truth are one posting apart.
- **Limits:** one forecast origin; six months ahead is not the 3–4 years of
  the curriculum argument; the WEF part, meant for that horizon, is not
  applied.
- **For the researcher:** proposal §3.3.4 says the formula of the persistence
  weight is set in development and validated by experts. This check, on these
  windows, cannot inform the trend weight in either direction. On the real
  corpus, collected every month with the fixed roster (`acquisition.monthly`),
  it should be run on quarterly windows with several forecast origins and the
  null beside every result.
- **Withdrawn (version 1, logged earlier the same day):** the reading "what
  rose in one window did not tend to keep rising", "it is not a platform
  artefact", and "this is evidence for a lower trend weight"; the limits
  sentence "the windows hold 200 to 1,500 dated postings and the newer
  platforms carry no date" (both false: 354 / 4,336 / 6,911 / 6,919, and every
  posting is dated). Version 1 also divided by the postings that carry a
  competency (16,419 of 18,667) instead of every posting of the run; that
  changed no reported value beyond the third decimal (0.7263 → 0.7266).

### Review (two independent reviewers, 2026-11-21)

Workflow `wf_f515b11e-b68` (Claude subagents, not experts): one reviewer of the
method and statistics, one of the code. Their verdict: every number of
version 1 reproduces from the code and the stored runs, and the sections'
readings do not stand. Findings and what was done:

| Finding | Severity | Resolution |
|---|---|---|
| The time check cannot tell whether rises persist: a no-change simulation gives the same gap; the trend uses only the first and last window, the first holding 354 postings | major | reading rewritten; the null, the trend-with-the-next-change statistic and the window sizes are now in the output |
| The windows are collection rounds with different countries, query lists and platforms; the Indeed column does not remove that | major | reading rewritten; each window's site, country group and batch mix is now in the output |
| Pairing by an identical statement counted as a full overlap; "conservative" wrong | major | `profile.match_detail`; sentence pairing added; section 1 rewritten; test added |
| "200 to 1,500 dated postings", "newer platforms carry no date" false | minor | corrected here and in the module docstring |
| Leakage (competencies formed on all windows) and selection (392 of 943) not stated | minor | stated above |
| Point values only, one origin | minor | null ranges in the output; the reviewer's bootstrap intervals quoted above; origin stated |
| The v8–v9 numbers were never saved | minor | saved: `robustness_v8_vs_v9.json` |
| The time check divided by postings with a competency, not by every posting | minor | now the run's own denominators, checked against the run's report |
| Candidates left out "siap ditelaah formal" | minor | included |
| Ties broken by id; the level mix posting-weighted without saying so | nit | ties in pairing go to the larger overlap; the level mix reports both counts and the posting-weighted share; top-K ties at the boundary remain (no reported value changes) |
| Windows read from the full analysis; overlapping or non-adjacent windows not refused | nit | refused now (tests) |
| `--out` had no guard against `DATA/gold_standard/`; results keyed by folder name; unequal lengths gave None | nit | guard added; keyed by full path; an error now |
| Passing the prior alone would not close the WEF gap (labels do not match the prior's terms) | nit | open: the prior must be aggregated from the member skills (`temporal.aggregate`) |

The reviewers' scripts were in the session scratchpad
(`scratchpad/exp036/`: review.py, boot.py, power.py, extrap.py, zeros.py,
denom.py, extra.py, cmp.py, cmp2.py, sentpair.py); copies are kept in
`DATA/competency/runs/e0_pool_all_v9/validation_exp036/` so the quoted
reviewer figures can be traced.

### 3. Country groups

A note on words: "all postings collected so far" below means v9's input, the
18,667 postings in the sentence pool on 2026-11-21. It is NOT the study's
corpus, which is still being collected (Indonesia had 5,718 of the 10,000
eligible postings it needs); every run in this entry is a version-1
rehearsal on today's collection.

The chain was run on each country group alone (`e0_pool_{indonesia,asean,oecd}_v9`,
same code and settings as v9; started side by side on 2026-11-21 they ran out
of memory, then were run one at a time, the last on 2026-11-22). Output:
`DATA/competency/runs/e0_pool_all_v9/robustness_country_groups.json`
(`robustness within`). A first comparison with `compare` paired almost nothing
(Indonesia: 3.6% of the candidates found): a Jaccard between a group's family
and a family built from all postings collected so far is about the group's
share of the collection, not about sameness. `compare_within` instead pairs a
group competency with the v9 competency that holds at least half of its
evidence sentences (containment), and recomputes every v9 competency's share
within the group's own postings (tests 7/7).

| | Indonesia | ASEAN | OECD |
|---|---|---|---|
| Postings | 5,667 | 5,000 | 8,000 |
| Competencies / review candidates of the group run | 375 / 261 | 291 / 204 | 403 / 259 |
| Group candidates that lie inside a v9 competency | 54.0% | 48.0% | 56.4% |
| ... inside a v9 candidate | 48.3% | 42.2% | 50.2% |
| Top-25 / 50 / 100 overlap with v9's list within the group | 0.32 / 0.24 / 0.28 | 0.20 / 0.20 / 0.24 | 0.16 / 0.14 / 0.23 |
| Spearman of the shares, candidate pairs | 0.73 (n = 126) | 0.70 (n = 86) | 0.65 (n = 130) |

How differently the groups ask for v9's 606 candidates (within-group shares; a
description of today's collection, not a robustness figure): Indonesia against
OECD Spearman 0.72, top-50 overlap 0.58; ASEAN against Indonesia 0.75 / 0.70;
ASEAN against OECD 0.85 / 0.70. The posting-weighted level mix is alike (C6 45%
to 51%).

**Reading:** the demand the groups express for the same competencies is fairly
similar, but the chain run on one group alone forms different competencies:
about half of a group run's candidates do not lie inside any v9 competency, and
the most demanded lists overlap by a quarter or less. The instability sits in
forming the families (the grouping), not in the market; the root-cause trace
(EXP-038) reaches the same stage from the other side.

### 4. Settings

Each run changes one setting of v9 (`robustness_strata_settings_part1.json`,
`compare`; pairing by evidence sentences shown):

| Variant | Competencies / candidates | v9 candidates found (as candidates) | Top-25 / 50 / 100 | Spearman, candidate pairs | Among v9's top 50 |
|---|---|---|---|---|---|
| No sentence filter (`--no-zone-filter`) | 1,171 / 719 | 58.6% (57.1%) | 0.52 / 0.44 / 0.43 | 0.987 (n = 346) | 0.94 (n = 24) |
| No merge of near-identical families (`--no-merge`) | 1,062 / 684 | 96.2% (95.7%) | 0.76 / 0.78 / 0.83 | 0.996 (n = 580) | 0.95 (n = 48) |
| Two-stage grouping with phrases in 2+ postings as the core (`--core-min-postings 2`; `robustness_setting_core2.json`) | 1,893 / 1,159 | 31.5% (28.4%) | 0.32 / 0.22 / 0.14 | 0.955 (n = 172) | 0.93 (n = 12) |

**Reading:** the setting of the grouping's first stage changes the list most:
clustering only the phrases seen in two or more postings first, and attaching
the rest, doubles the number of competencies and keeps only a third of v9's
candidates as the same evidence. The sentence filter comes next: without it
the chain makes 228 more competencies (113 more candidates), and four in ten
of v9's candidates are not found as such, because employer and benefit
sentences then join the families. The merge step changes which families exist
little, but moves about a fifth of the top lists. With section 3, this points
at how families are formed as the least stable step of the chain.

**Run notes:** the first attempt started the six runs side by side; three
ran out of memory or crashed without a message and the country runs left
empty folders. Run again one at a time (2026-11-21 15:17 to 2026-11-22 00:40);
Indonesia and ASEAN failed once more for lack of memory while the root-cause
tracers were querying the evidence, and succeeded on the third attempt.

---

## EXP-037 — The "too general" mark: four revisions on the researcher's review of draft 8; read on the written statement; general duties listed, not dropped

- **Date / status:** 2026-11-21 · ENGINEERING. A marking rule on the
  engineering run `e0_pool_all_v9`; no paid call; the statements themselves
  are not changed, only the mark `terlalu_umum` and what the dashboard does
  with it.
- **Why:** the researcher, on draft 8 with screenshots of statements such as
  "Menerapkan perubahan", "Menjaga standar", "Menerapkan teknologi": "ini
  beberapa sampel yang sepertinya kurang tepat disebut sebagai competency
  statement. Too broad". Then: "bagaimana jika kompetensi yang dianggap
  terlalu umum itu bobotnya tinggi?", and her answer to the developer's
  proposal: "kompetensi yang penting tidak boleh dibuang. Kita harus mencari
  cara supaya competency statement-nya lebih memenuhi definisi kompetensi.
  Bisa jadi perlu aturan pemrosesan berbeda untuk kompetensi yang masuk
  kategori penting tapi terlalu umum".
- **Starting point:** formulation v5 (EXP-034/035) marked 200 of the 568
  formulated statements of v9 `terlalu_umum` (object in a short list of
  general nouns). The file as written is kept as
  `formulated_before_reflag.json`; every revision below recomputes the mark
  from it (`scripts/reflag_too_general.py`), so the counts compare.

| Revision (same day) | Marked of 568 | Against the file as written |
|---|---|---|
| 1. General nouns widened (every generic noun the competency builder knows, plus changes, standards, relationships, app, website) | 256 | +56 |
| 2. Split into EMPTY nouns (name no work: solution, work, task, change, standard, technology, …; always too general) and CATEGORY nouns (a kind of artefact: application, system, feature, product, service, process, …; too general only when bare: no specific modifier, no quality, no qualifier used) | 166 | +52, −86 |
| 3. A verb that names specific work (debug, troubleshoot, monitor, test, deploy, configure, secure, migrate, integrate, automate, optimise, refactor) carries a category object | 146 | +47, −101 |
| 4. Read on the written Indonesian statement itself, head first; an EMPTY noun is not too general when a modifier names its domain; an unknown verb: the words after it are the object | **101** | +42, −141 |

- **Why revision 4:** until then the mark was read on the English rule
  statement's object, also where the writer had named the work more precisely,
  so statements such as "Mengembangkan antarmuka pengguna yang responsif",
  "Mengintegrasikan komponen solusi artificial intelligence (AI)" and
  "Mengevaluasi kualitas data" were hidden as too general. Indonesian puts the
  head noun first ("aplikasi web", "antarmuka pengguna"), English last.
- **The rule now** (`formulate.too_general`; the word lists are a starting
  value, registered with their hash): the object of the written statement is
  read before its qualifier clause (`work_part`: "sesuai …", "yang …",
  "untuk …"). Too general when its head is an EMPTY noun and no modifier names
  a domain ("Menerapkan solusi yang skalabel dan andal": a quality never
  rescues an empty noun; "Merancang solusi penyimpanan data" is not marked), or
  a CATEGORY noun left bare with no qualifier and no verb naming specific work
  ("Mengembangkan aplikasi", "Mengembangkan aplikasi web", "Mengembangkan
  fitur baru"). Not marked: a category with a qualifier clause or quality
  ("Mengembangkan aplikasi web sesuai kebutuhan pengguna", "Mengembangkan
  sistem yang skalabel dan andal"). Without a written statement the rule
  statement is read as before. Tests: `test_formulate` 17/17 (one new test).
- **Draft 9 rebuilt** (`DATA/competency/profiles/drafts/2026-0-draf9`, from
  v9, rebuilt in place the same day after each revision): 606 review
  candidates, 182 hidden by a mark, 424 shown (after revision 3: 225 hidden,
  381 shown). Marks among the candidates: 189 mixed family, 110 too general
  (101 on written statements, the rest on rule statements of the 73
  candidates without a written statement), 97 not work, 8 repeated sentence
  (one competency can carry several). The hidden candidates hold 26.0% of the
  candidates' posting-weighted demand (29.9% after revision 3); 7.4% of the
  postings that carry a candidate carry only hidden ones; 30 of the 100 most
  demanded candidates are hidden, 19 of them as too general.
- **General duties listed, not dropped:** the public dashboard now shows,
  under the list, "Tugas umum yang banyak diminta (N): perlu dirinci menjadi
  kompetensi": the candidates marked too general and not marked not-work or
  repeated, most demanded first, with postings, share, persistence weight,
  level, the phrases most postings use and the most frequent technologies.
  Draft 9 has 83 such duties, 29 with at least 100 postings, 15 among the 100
  most demanded. Tests: `test_dashboard_v3` 12/12.
- **Seen while building the list (to be measured in EXP-038):** several of
  the most demanded general duties are built largely from company or
  marketing sentences, for example the phrases "deliver end-to-end services
  and solutions with our deep industry …", "deliver on the promise of a safer
  world", "operate a small food stall". For those the problem is not the
  wording of the statement but what reached the family.
- **Limits:** a word-list rule, built by the developer on this run and checked
  by eye on about 40 statements, not by experts; it will both miss and over-mark.
  Whether a category noun with a quality ("sistem yang skalabel dan andal")
  meets the promotors' definition is for the experts.
- **Files:** `DATA/competency/runs/e0_pool_all_v9/formulated.json` (block
  `info.flags_recomputed`), `formulated_before_reflag.json`,
  `scripts/reflag_too_general.py`; `competency/formulate.py`
  (`too_general`, `_too_general_written`, the word lists);
  `dashboard_v3/common.py` (`general_duties`, `frequent_phrases`) and
  `dashboard_v3/public.py`.

---

## EXP-038 — Where bad competency statements start: a two-pass trace of 59 competencies

- **Date / status:** 2026-11-21 (two traces), 2026-11-22 (third reviewer on
  the disagreements) · DEVELOPMENT: a diagnosis of the engineering run
  `e0_pool_all_v9`, judged by Claude subagents, not by experts. No paid call.
- **Why:** the researcher, 2026-11-21: "do not forget to trace where is the
  root cause for bad competency statements. It can also because the extractor
  or the annotator or something else".
- **Sample (59 competencies, review candidates only, the most demanded first
  in each stratum):** 14 marked too general (after EXP-037), 8 not work, 8
  mixed family, 4 repeated sentence, 5 without a written statement, 12
  unmarked and most demanded, 8 unmarked drawn at random from rank 61 on (seed
  37). No candidate was held back as a fragment, so that stratum is empty. The
  strata were chosen, so the counts below describe this sample, not the share
  of each cause in the whole list.
- **What each tracer saw:** one file per competency
  (`rootcause/build_cases.py`): the rule statement with how its verb, object
  and level were read; the written statement, its qualifiers, SKKNI link and
  marks with the marker's reason; the family and its other levels; the 25
  phrases most postings use; 14 sentences with the phrase bracketed and every
  span the extractor found in them. A read-only look-up tool
  (`rootcause/query.py`) answered further questions from the run's evidence.
  The tracers also read the code and the guideline text (`labeling/prompts.py`).
- **Method:** the chain was written out as eleven stages: the postings
  themselves, the sentence filter, the guideline, the extractor (E0 rules v2,
  lexicon v2), the grouping, the structure reading, the level split, the rule
  statement, the writer (formulation v5, with carry-over), the marking, or
  none. Each stage came with what going wrong looks like there. For every case a tracer
  gave a verdict (good / borderline / bad against the promotors' definition
  and the researcher's decisions), the defects, the FIRST stage that went wrong
  (origin), the stages that added to it, whether the evidence holds more
  specific content than the statement and where it was lost, an assessment of
  the marks, and a fix. Two independent passes with different lenses: A
  forward, from the sentences to the statement (5 tracers, 12 consecutive cases
  each); B backward, from each word of the statement to its source (4 tracers,
  cases interleaved). A third reviewer settled the 13 cases where A and B
  differed in verdict or origin (sided with A 10 times, with B 3 times).
  Workflow `wf_feab29b6-b75`; its first adjudication attempt stopped at a usage
  limit and was re-run from the cache on 2026-11-22.
- **Agreement between the passes:** origin 49 of 59 (83%), Cohen's κ 0.80;
  verdict 51 of 59 (86%), κ 0.72.

| Sampled as | n | bad | borderline | good | Origin (final) |
|---|---|---|---|---|---|
| marked too general | 14 | 14 | 0 | 0 | grouping 5, extractor 4, sentence filter 3, the postings 2 |
| marked not work | 8 | 8 | 0 | 0 | sentence filter 4, extractor 4 |
| marked mixed family | 8 | 4 | 4 | 0 | grouping 5, extractor 2, writer 1 |
| marked repeated sentence | 4 | 4 | 0 | 0 | sentence filter 3, structure reading 1 |
| no written statement | 5 | 3 | 2 | 0 | extractor 2, writer 2, structure reading 1 |
| unmarked, most demanded | 12 | 4 | 4 | 4 | none 4, writer 3, grouping 2, extractor 1, guideline 1, the postings 1 |
| unmarked, random from rank 61 | 8 | 3 | 4 | 1 | guideline 2, grouping 2, sentence filter 1, structure reading 1, writer 1, none 1 |
| **all** | **59** | **40** | **14** | **5** | **grouping 14, extractor 13, sentence filter 11, writer 7, none 5, the postings 3, structure reading 3, guideline 3** |

Stages named as origin or as a contributor, of 59: grouping 39, extractor 38,
writer 35, structure reading 30, sentence filter 29, marking 15, level split
11, guideline 9, the postings 5, rule statement 5. Among the bad or borderline
statements, the evidence holds more specific content than the statement (yes
or partly) in 45 of 54 (pass A) and 44 of 53 (pass B): most general statements
are made general by the chain, not by the postings.

**The recurring causes** (each named by several tracers in both passes; the
counts are read from the run's evidence):

1. **The extractor departs from the guideline.** E0's verb-led rule accepts any
   verb of its list (support, deliver, build, develop, create, maintain …)
   with any object. So employer voice ("we deliver …"), purpose clauses ("… to
   support decision-making"; 148 of 304 postings of one sampled competency),
   quality goals ("while maintaining high standards"), relationship and
   team-building (soft skills under the guideline), self-development and
   slogans all become hard skills, although the guideline leaves such text
   untagged or tags it SS. Its activity-noun rule fires inside knowledge
   terms. The most demanded competency of the run, "Perform programming"
   (5,033 postings), rests on the bare word "programming" in 6,862 of its
   7,026 evidence units: 31% of them come from "programming language(s)", 9%
   from "knowledge of programming", 9% from "experience in programming".
   Modifiers that change the meaning are dropped ("server-side programming",
   "object-oriented programming" become "programming"). Nouns are read as
   verbs ("test cases", "release notes", "training data", "building codes"),
   and comma lists are still cut where a quality adjective is missing from
   the list repaired in EXP-035.
2. **The sentence filter keeps employer and admin text that has no header
   above it:** one employer template's culture slogan (270 postings), one
   notice about AI in hiring (226 postings), a diversity sentence (59), a
   job-board fee disclaimer (37), benefit lines, background-check notices,
   company self-descriptions.
3. **The grouping forms catch-all families** held together by a shared verb,
   suffix or generic word ("development", "service", "work", "project",
   "platform", "write", "deliver", "support") or by quality adjectives
   (secure, scalable), while families for the same works exist beside them.
   The audit calls them valid. Example: the family behind one "Develop
   applications" holds 458 distinct phrases over 548 postings, its main
   object 5%.
4. **The structure reading:** a verb form that opens a compound noun is read as
   a verb ("create and execute test cases" gives "Execute cases"); objects are
   cut at "as" or "of" ("infrastructure as code", "Support parts" from "parts
   of the hiring process"); a verb can become the object; the shared object
   is chosen by counting postings, so one employer's template can win; a
   noun label is used when noun units are a minority.
5. **The writer and the carry-over:** the writer can substitute a different
   minority object ("services" became "solusi"; a slogan became "sistem"),
   place a quality on the wrong noun, or take neighbouring list items for
   standards ("unit testing, code reviews, and CI/CD"); the SKKNI wording
   drops the standard the market statement carried. The carry-over of
   EXP-035 copied refused entries without a new attempt, so the fifth most
   demanded competency, "Perform automated testing" (1,082 postings), has no
   statement. It also copied the marker's verdicts, judged on run v8's
   evidence, to 162 of the 393 carried statements whose evidence had changed.
6. **The marks miss many bad statements.** Of the 20 unmarked controls, the
   final verdicts are 7 bad, 8 borderline, 5 good.

**On "the annotator":** no human or LLM annotation feeds this chain yet; the
evidence comes from the rule extractor E0, which was written to follow the
guideline. Where E0 departs from the guideline, the cause is the extractor. The
guideline itself was the origin in 3 of 59 cases, and the tracers named three
gaps in it: no explicit rule for employer, benefit and notice sentences (§3.1
covers non-relevant sentences in general); the list split (6.5, 7.13) and the
tool separation (6.8) can detach the domain or object that list items share
("Melakukan review, testing, dan validasi kode"; "model development" inside an
ML pipeline sentence); a bare activity noun such as "programming" may stand as
a span. These are questions for the calibration session, not changes the
developer can make: the guideline is a validated instrument. The postings
themselves were the origin in 3 cases (for example "application development"
named as a field of experience, with no shared domain or standard).

- **Limits:** the tracers are Claude subagents, the same model family as the
  developer who built the chain, and they were given the developer's stage
  list (a frame that can anchor them); agreement between two passes of one
  model family is not agreement between experts. The sample is stratified and
  small. One engineering run. The verdicts use the promotors' definition as
  the developer worded it.
- **What follows:** fixes at each stage, free of charge, each by its own
  developer and checked by an independent reviewer (EXP-039 onward); the
  chain is then run again and compared with v9 with `competency.robustness`.
  Rewriting the statements of changed families needs the credit top-up.
- **Files (local, they quote posting phrases):**
  `DATA/competency/runs/e0_pool_all_v9/rootcause/`: `build_cases.py`,
  `cases/case_01.md` … `case_59.md`, `index.json`, `query.py`,
  `trace_AB.json` (both passes), `adjudication.json`, `final.json`,
  `make_report.py`, `REPORT.md` (every case with both traces, the adjudication
  and the fixes proposed).

---

## EXP-039 — Documenting the framework: what each step uses and why, and what the documenting found

- **Date / status:** 2026-11-22 · DEVELOPMENT (documentation of the method; no
  paid call). The work was done by Claude subagents, not by experts.
- **Why:** the researcher, 2026-11-22: "for each work in the framework, explain
  what tools/routine/tech/model/algorithm that is being used, and why", then
  "also, write it in the dashboard as well". The same day: "this research is
  actually developing a framework on how to take corpus of online job postings
  and recommend competencies from it (with all the weightings)" and "the
  dashboard is to visualize and prove that the framework works".
- **How:** six readers, one per part of the framework (corpus collection and
  governance; guideline, gold standard and agreement; silver labels and the
  extraction conditions; sentence filter and grouping; competency structure
  and statements; weighting, coverage, profile, dashboards and checks), read
  the code and the project records and checked every model id and parameter in
  the code (workflow `wf_38673684-8eb`; a first attempt stopped at a weekly
  usage limit). Six writers turned the notes into Indonesian, one component per
  tool, model or algorithm, each with what it does, tools, models, algorithm
  and parameters with their registry status, why with its source, what is not
  yet validated, and the files; six fact-checkers compared the text with the
  notes and the code and corrected it in place (workflow `wf_82df8d40-8f0`,
  after a first attempt stopped at a 5-hour limit; 12 + 16 + 14 + 8 + 12 + 15
  corrections). Files under repair were read at the last commit, so the text
  describes the committed method and names the repairs in progress.
- **Result:** 111 components in 15 steps, stored once in
  `competency/framework_methods.json` (`framework-methods-v1`). The public
  dashboard shows them in the tab "Cara kerja kerangka" (one panel per step of
  the run, plus the steps before and after a run), and
  `python -m competency.framework methods-doc` writes the same text to
  `docs/FRAMEWORK_METHODS.md`; a test fails if the two drift apart
  (`test_dashboard_v3` 13/13). Checked before keeping it: no run of 50
  characters is shared with any of the 425,837 evidence sentences of run v9,
  and the leak scan finds no posting id or secret.
- **Found on the way, and what was done:**
  1. **A defect in the coverage audit.** `coverage.load_skkni_units` read only
     the field `unit_title`; 8 of the 15 domains of `DATA/master_skkni/json/skkni.json`
     store the title as `unit_title_en`, so 290 of its 446 units were skipped
     (internet of things 41, video game development 61, IT service management
     19, computer operation 17, the combined programming/network/operation
     domain 79, software development programming 47, software quality
     assurance 12, requirement analysis and design 14). Every coverage status
     against SKKNI since EXP-024, including the column "Rujukan resmi
     (usulan)" of drafts 1 to 9, was computed on 156 units. Fixed the same day
     (both fields are read; 446 units load); it takes effect from the next run.
     The coverage audit still uses this file of titles while the formulation
     uses the 770 units the SKKNI reader takes from the documents
     (`competency/skkni.py`); one source for both is an open item.
  2. **Posting ids and one employer's name in committed files** (the repository
     is public). Three review notes of the splitter
     (`docs/experiments/split_review_findings.md`, `split_reattack_findings.md`,
     `split_integration_report.md`) quoted 53 posting ids; the annotation
     server's README and one test used a real posting id as a format example;
     the docstrings of `gold_standard/groups.py` and `gold_standard/textsig.py`
     and two review notes named one employer. All were replaced the same day
     (ids by `u-[id]` or an invented id of the same shape, the name by
     "[employer]"); `test_annotation_server` 23/23, `test_split_groups` 28/28,
     `test_split_keys` 13/13 afterwards; a scan of every tracked file against
     the 18,667 pool posting ids finds none. The earlier commits, public since
     2026-11-17, still hold them. **Decision (2026-11-22):** the researcher
     left it to the developer ("i really have no clue, you decide"); the
     developer decided not to rewrite the history a second time, because the
     ids are one-way hashes of posting links with no posting text, the name is
     a public company's, and a rewrite would change every commit id again and
     need another forced push. A guard was added instead:
     `tests/test_public_repo_hygiene.py` (2/2) fails if an id of a posting's
     shape appears in any tracked or new file.
  3. **Numbers measured by the documenting agents and not yet re-checked by
     the developer** (kept out of the methods text until they are; their
     scripts are kept in `DATA/competency/runs/e0_pool_all_v9/methods_doc/scripts/`):
     of 46,159 eligible postings admitted by their title, 5,659 have fewer than
     two description signals (OECD 4,196, ASEAN 880, Indonesia 583), and 171 of
     192 eligible titles containing "business develop…" were admitted by the
     title rule, a rule that skips the description check; 51 eligible
     Indonesian postings have no sentence in the pool (the platform split given
     in the notes is not confirmed); a posting's age when first collected,
     median / 90th percentile in days: Indeed 28/213, Jobstreet 11/43, Glints
     18/204, Kalibrr 16/70, Kemnaker 24/74, LinkedIn 17/124, Kitalulus 6/20,
     with 10.6% of pooled postings older than 180 days when first collected.
  4. **Corrections to earlier wording:** of v8's 46 exploratory competencies
     with 100 or more postings, 32 carry `okupasi_unmapped`, 29 of them as their
     only blocker (3 are also fragments); `docs/HANDOFF.md` said "only because"
     for all 32 and is corrected. PREREG_gold_standard_size §2 gives 0.424 and
     0.468 where the results file holds 0.42347 and 0.46748 (rounded twice); a
     footnote may be needed in the method chapter.
- **Limits:** the readers, writers and checkers are Claude subagents; the text
  is as good as the code and the records it was read from, and five steps will
  change when the repairs land (the text must then be updated).
- **Files:** `competency/framework_methods.json`, `docs/FRAMEWORK_METHODS.md`,
  `competency/framework.py` (`methods_markdown`, the `methods-doc` command),
  `dashboard_v3/framework_view.py`; the readers' notes, the written parts and
  the measurement scripts in `DATA/competency/runs/e0_pool_all_v9/methods_doc/`.

---

## EXP-040 — Repairs of the chain after the root-cause trace: five steps, each built, reviewed and fixed

- **Date / status:** 2026-11-22 · DEVELOPMENT (changes to the method, measured on
  the stored data of the engineering run `e0_pool_all_v9`; no paid call). Built
  and reviewed by Claude subagents, integrated by the developer; not expert
  judgement.
- **Why:** EXP-038 traced bad statements mostly to the grouping, the extractor
  and the sentence filter. The researcher's decisions of the same day: if two
  competencies are the same work, merge them ("develop android and develop ios
  can be merged into develop mobile app"); split the catch-all groups; drop
  employer text; no two review candidates on one level keep the same statement;
  general duties must not stay general ("If the tools suggest mobile or web,
  they should be rewritten or groupped into develop mobile application or
  develop web application"); and the framing: the study develops a FRAMEWORK
  (a corpus of postings in, weighted competency recommendations out), so every
  repair is a general rule with a switch, its parameters registered, its
  effect recorded in the run report.
- **How:** one developer per step on its own files, an independent reviewer
  per step (read-only, with counter-examples it ran), then the developer fixed
  the findings that held (workflow `wf_1879ec90-978`; interrupted three times
  by usage limits and once by an editor crash, resumed each time from the
  finished steps). Review findings and fixes: filter 0 major / 6 minor, 9
  fixed, 2 rejected with reasons; extractor 0 / 6, 9 fixed, 5 rejected;
  structure 2 / 4, 9 fixed, 2 rejected; grouping 2 / 8, 16 fixed, 1 rejected;
  formulation 2 / 8, 18 fixed, 1 rejected. The full reports (every rule in one
  sentence, its switch, parameters, measurement, review and fix) are in
  `DATA/competency/runs/e0_pool_all_v9/rootcause/repairs_report.json`. The
  developer then wired the steps into `competency/pipeline.py`, added the
  status blocker `statement_names_no_work`, registered the new versions,
  switches and word-list hashes (registry: 100 entries, 42 starting values),
  and built the tool-area rule (below). Every suite passes afterwards (29
  suites; `test_fivetag` 85, `test_competency` 84, `test_zoning` 20,
  `test_formulate` 41, `test_grouping_split_merge` 36).

| Step | Version | What it does now (each rule has a switch; all off = the earlier version) | Measured on run v9's stored data |
|---|---|---|---|
| Sentence filter | `zoning-v2` | Eleven named content rules put employer and admin text that has no header above it in the company, benefit or admin zone, in English and Indonesian: employer voice, mission and culture, company profile, benefit offer, growth offer, call to apply or contact, equal opportunity, AI in hiring, personal data, background check, fee or fraud notice. A sentence that states a duty or requirement of the candidate stays | Of the 237,665 evidence sentences that had passed v1: 12,948 dropped (in 5,997 postings), 14,813 evidence units, 7,535 of them hard-skill. Largest rules: employer voice 3,594 sentences, mission and culture 2,442, apply or contact 2,019, equal opportunity 1,600, benefit offer 1,600. Samples of dropped sentences read by the developer (59) and the reviewer (40) held no clear duty |
| Extractor | `e0-rules-v3` | Follows the guideline where v2 departed from it: no hard-skill span for the employer as subject, for purpose and quality-goal clauses, or for pure outcomes; relationship, trust and team building are soft skills, self-development is no skill of the job; an activity noun inside a knowledge term ("programming languages", "bahasa pemrograman") is knowledge; a modifier that changes the meaning stays in the span ("server-side programming"); a noun that opens with a verb form ("test cases") is not a verb; 67 more quality words for the comma-list repair | On 30,000 sampled sentences: 2,976 spans changed (1,478 dropped, 1,032 re-bounded, 414 re-tagged); hard-skill spans 19,074 to 17,184 (-9.9%), soft 6,977 to 7,133, knowledge 3,981 to 4,208. On the reviewer's 20,000 held-out sentences: -9.7%. Bare "programming" units of v9: 7,368 to 2,935 (-60%). Development sets: no item worse (conformance 128/135 unchanged; SkillSpan-G 41 to 42 of 74 and 106 to 107 of 120) |
| Grouping | `grouping-v2.2` | Reads the one work each phrase names; a family whose main work is named in under 25% of its postings (or is a general noun in under 50%) is a catch-all, marked "perlu dipecah" and cut into parts by the work its phrases name (10 postings from 3 employers or templates each); families that are the same work are merged (other tools, other language), never through a general noun alone; a tool named alone takes the area the corpus most often names with it | 345 families judged, 69 catch-alls (59 of them "sahih" before), 43 cut into 212 parts; 52 same-work merges (98 families merged away), e.g. mobile 640 postings (the mobile, Android and iOS families and one part), English and Indonesian "develop applications" 642; 8 of the 11 families the trace blamed on grouping are flagged and split; families 412 to 526 |
| Structure reading | `verb-knowledge-v2`, `deterministic-v2` | A verb form that opens a compound noun is no verb; objects are not cut inside fixed expressions; a verb is never the object; the shared object is chosen by employer and template groups; a noun label names the statement only when noun units are the majority; no doubled verb; a light verb on a noun that names a thing ("Perform test plans") is marked and held back (`statement_names_no_work`); two candidates on one level with the same rule statement are told apart where their own evidence allows | With the old settings all 943 stored statements come back word for word; with the new ones 318 change (202 among review candidates), fragments 40 to 37, default-verb statements 62 to 39, and 23 "Perform <thing>" candidates become exploratory |
| Formulation | `formulate-v6`, `qualifiers-v2` | A refused entry is written again, never carried; marks are judged again when the evidence or the marker's input changed; the written object must be the rule's object, a more specific form of it, or one at least 20% of the postings name; SKKNI wording may not drop a qualifier; a standard counts only when it governs the phrase (not a neighbouring list item); qualities are pooled by ISO/IEC 25010 characteristic and the most frequent is written; a light verb on a bare activity noun is too general; same statements on one level are marked `pernyataan_sama` and the writer is told the statements already taken | A free recheck of v9's 568 entries: 179 would go back to the writer (offer changed 96, refused before 35, object swapped 30, top quality missing 17), 128 to the marker, 261 kept; 3,780 list-neighbour "standards" left out; `pernyataan_sama` marks 32 candidates in 13 statements. Not run on v9: v10 replaces it |

- **The tool-area rule (the developer, same day; `grouping-v2.2`):** a phrase
  that names only a general noun ("application development") takes the area
  that more than half of the area-bearing tools of its sentence, failing that
  of its posting, point to, when the corpus itself writes that area with that
  noun as one compound in at least 5 postings. A family whose work is a
  general noun is then cut by area; the parts join the families that name the
  area themselves; what no tool places stays the general family. Where a part
  stands alone, the rule statement writes the area with the noun ("Develop
  mobile applications", "Mengembangkan aplikasi mobile";
  `pipeline.with_tool_area`). For the "too general" mark an area word (web,
  mobile, desktop) now makes a category noun specific; this replaces the
  developer's earlier reading in EXP-037, where "Mengembangkan aplikasi web"
  was still marked. On v9's stored families: 13,630 general phrases in a
  sentence, 473 placed by tools of the sentence and 1,476 by tools of the
  posting; of 34 general-noun families 9 are cut into 21 area parts holding
  589 postings, e.g. "application development" (506 postings): mobile 25,
  backend 23, web 19, frontend 16, and 426 stay general, because no tool, or
  no majority of tools, places them. An independent review of this rule was
  started the same evening; its findings follow in EXP-041.
- **Open, for the researcher (the developers' questions, shortened):**
  1. Sentences in the employer's voice that describe the team's work ("we
     build our pipelines on …") are dropped as employer text; the guideline is
     silent. Keep, or count as the job's work?
  2. A tool's area comes from the corpus (the object most often named with
     the tool), because O*NET and ESCO cannot say mobile, backend or web for
     today's tools (O*NET files Android and iOS under operating systems and
     has no Kotlin, Swift, Flutter or Golang). Acceptable as the method, or
     should a reviewed table of tool areas be made, like the verb table?
  3. A family whose one work is a general noun said by most of its postings
     ("develop software", 2,069 postings) counts as one work and stays in
     review as a general duty. Wanted?
  4. A neighbouring duty in one sentence no longer counts as a standard of
     the work, so "code review" loses "sesuai best practices" (governed in 67
     of 2,742 postings, where the old window counted 345). Agreed?
  5. Parts that name a thing ("test cases", "test plans") now read "Perform
     test cases" and are held back. Use the verb the corpus most often writes
     with that object instead, or list them as knowledge beside the families?
  6. Guideline questions for the calibration session, added to those of
     EXP-038: are activity compounds ("test automation", "release
     management") hard skills everywhere; is a purpose clause that names real
     work its own span; is "develop your skills" a work behaviour?
- **Not done, known:** the sentence filter can cut a sentence at an employer
  or admin tail and keep the list before it, but the chain still drops such a
  sentence whole (about 454 units on v9); the fringe of a family with one
  dominant work is not re-homed (trace cases 23, 26, 27, 43, 54); the
  clusterer still embeds quality words; the chain has no command-line switch
  for single rules yet (the switches are configuration fields); the methods
  text of EXP-039 still describes the earlier versions of these five steps.
- **Limits:** every measurement is on the stored evidence of one engineering
  run, with the rules written with that run's faults in view (the reviewers'
  held-out samples are the only out-of-sample checks); precision samples were
  judged by the developers' and reviewers' agents, not by people.
- **Files:** `governance/zoning.py`, `fivetag/e0_rules.py`,
  `competency/statement.py`, `competency/structure.py`,
  `competency/grouping.py`, `competency/formulate.py`,
  `competency/qualifiers.py`, `competency/pipeline.py`,
  `competency/contract.py`, their test files and
  `tests/test_grouping_split_merge.py` (new); the reports and measurement
  scripts under `DATA/competency/runs/e0_pool_all_v9/rootcause/`.

---

## EXP-041 — Independent review of the tool-area rule, and the rule as corrected (`grouping-v2.3`)

- **Date / status:** 2026-11-22 · DEVELOPMENT (measured on the stored evidence
  of the engineering run `e0_pool_all_v9`; no paid call). The reviewer is a
  Claude subagent, not an expert.
- **Why:** the tool-area rule of EXP-040 (`grouping-v2.2`) was written by the
  developer alone; it was given to an independent reviewer (read-only, with
  invented counter-examples it ran and a seeded sample of real placements)
  before any run used it. A v10 run started with v2.2 was stopped unfinished
  and its empty folder removed.
- **What the review found (3 major, 6 minor):**
  1. **Tools elsewhere in the posting place a phrase about as well as a coin.**
     The reviewer took the 8,272 phrases that write their area themselves
     ("mobile applications") and asked what the rule would have said from the
     tools: the tools of the same sentence agree in 913 of 1,303 (70%; about
     87% when web is counted with frontend and backend with api), the tools of
     other sentences only in 518 of 1,019 (51%; about 60%). Of 1,686
     posting-level placements 713 rested on a single tool. In a seeded sample
     of 40 placed units (judged by the reviewer): 14 right, 12 wrong, 14
     unclear; the posting-level ones 11 / 10 / 12. Typical errors: a field of
     study or a company description given an area by one tool; full-stack
     postings forced into the area with more tool names.
  2. **Placing units changed what a family is.** Read through the placed
     units, three general families of v9 fell under the 50% bar and were cut as
     catch-alls, their remainders left "perlu dipecah", and the merge of the
     English and Indonesian "develop applications" was lost.
  3. **The later merge of families with the same statement could undo the
     cut** for nouns the two modules list differently ("apps", "modules"),
     because the area was written into the statement only after that merge.
  Minor: a sentence naming two areas was overruled by the posting; the
  compound guard let "test" + "programs" and area + "experience" through; the
  statement function doubled an area already said ("mobile mobile-first
  applications", "aplikasi seluler mobile") and lower-cased acronyms; a writer
  could escape the "too general" mark by adding an area the evidence does not
  give; the report did not say whether the rule acted or how often per area.
- **The rule as corrected:** (a) only the tools of the SAME SENTENCE place a
  phrase by default (`tool_area_context = "sentence"`); the posting is an
  option, and then speaks only where the sentence names no tool with an area
  and at least two tools vote. (b) Only a noun that names a kind of artefact
  takes an area (application, app, software, system, solution, service,
  feature, product, platform, website, module, component), never experience,
  performance or support. (c) A family is judged on what its phrases say: the
  area decides only where a unit is cut to; a part cut by area carries its
  area's profile and joins the family that names the area itself; what is left
  stays the general family and can still merge. (d) The rule statement itself
  writes the area (`statement.with_tool_area`, inside
  `deterministic_statement`), right before the head noun in English and after
  it in Indonesian, not when the statement already says the area, acronyms in
  capitals, and before the same-statement merge compares statements; `object`
  stays what the phrases wrote and `area_from_tools` records the source. (e)
  For the "too general" mark an area word makes a written statement specific
  only when the competency's own rule statement names that area. (f) The
  report gives the context used, whether the rule acted, the placements by
  area and the general families seen and cut. Tests:
  `test_grouping_split_merge` 37/37, `test_formulate` 41/41,
  `test_competency` 84/84.
- **Measured again on v9's stored families (sentence tools only):** 11,693
  general phrases in a sentence, 357 placed (mobile 120, backend 111, frontend
  61, web 37, others 28); of 37 general-noun families 4 are cut: "develop
  software" (2,069 postings) gives backend 48, mobile 28, frontend 21;
  "application development" (506) gives mobile 18 and backend 13 and 476 stay
  general; two more give backend 11 and mobile 17. Against v2.1 the rest is
  unchanged: 52 same-work merge sets, the five general-noun sets kept (the
  English and Indonesian "develop applications" among them), 43 remainders.
- **Reading:** the rule does what the researcher asked where the evidence
  allows it, and the evidence allows it rarely: about 3% of the general
  phrases have, in their own sentence, tools that point to one area. Most
  postings that say "application development" name no tool beside it. The
  posting-level option would place about five times as many and be wrong
  about half the time, so it is not the default; the general duties that
  remain are general in the postings themselves and go to the experts
  ("Tugas umum yang banyak diminta").
- **For the researcher:** (1) keep the conservative default (sentence tools
  only), or accept the posting-level option with its error rate? (2) The
  promotors' example called "develop web application" a duty until it states
  how well; the developer reads her decision of 2026-11-22 as: an area makes a
  duty a competency of that area ("develop mobile application or develop web
  application"). Confirm, because it reverses the earlier reading in EXP-037.
  (3) Should frontend and backend be shown as "web"? The corpus's own area
  words are kept as they are.
- **The researcher's answers (2026-11-22, the same evening):** (1) keep the default
  (tools of the same sentence only). (2) Confirmed: an area makes a duty a competency
  of that area. (3) Frontend and backend are not folded into "web": "frontend and
  backend can also be mobile"; they name a layer, web and mobile a platform, so the
  corpus's own area words stay as they are.
- **Not fixed, known:** the areas are whatever object the corpus most often
  names with a tool (api, infrastructure and model also occur); the formulation
  has no switch for the area reading of "too general"; nothing downstream reads
  `area_from_tools` except that mark.
- **Files:** `competency/grouping.py` (`unit_key`, `_context_area`,
  `AREA_TAKING_NOUNS`), `competency/statement.py` (`with_tool_area`),
  `competency/formulate.py` (`AREA_MODIFIERS`), their tests; the reviewer's
  scripts in the session scratchpad (`area_review/`, its sample of 40 quotes
  posting text and stays local), copied with the developer's measurements to
  `DATA/competency/runs/e0_pool_all_v9/rootcause/repair_scripts/`.

---

## EXP-042 — Run v10: the repaired chain on the postings collected so far, and the bar for formulation version 6

- **Date / status:** 2026-11-22 · ENGINEERING (the chain with every repair of
  EXP-040 and EXP-041 on the 18,667 postings collected so far; the extractor is
  still unmeasured against experts, and the study's corpus is still being
  collected, so nothing here is a finding). No paid call in the run itself.
- **Command:** `python -m competency.pipeline e0 --all --tag e0_pool_all_v10`
  (22:37 to 22:56; the chain's own time 737 s). Versions: `e0-rules-v3`,
  lexicon v2, `zoning-v2`, `grouping-v2.3`, `verb-knowledge-v2`,
  `deterministic-v2`. Output: `DATA/competency/runs/e0_pool_all_v10/`.

| | v9 | v10 |
|---|---|---|
| Evidence units after the sentence filter | 425,837 | 400,592 |
| ... hard-skill / soft-skill / knowledge / tool / work-behaviour | 148,495 / 56,131 / 30,094 / 169,304 / 21,813 | 128,117 / 55,224 / 31,607 / 166,365 / 19,279 |
| Share of hard-skill units the sentence filter drops | 11.4% | 11.4% (of fewer units: the extractor no longer tags most employer text) |
| Families (sahih / perlu dipecah / support-process / out of field) | 487 (464 / 12 / 10 / 1) | 510 (434 / 66 / 10 / 0) |
| Competencies / review candidates | 943 / 606 | 889 / 539 |
| Held back: no okupasi / under 5 postings / fragment / names no work / grounding | 193 / 134 / 40 / – / 9 | 175 / 171 / 15 / 33 / 7 |
| Rule statements shared by several review candidates | 16 statements, 40 candidates | 10 statements, 21 candidates |
| Review candidates whose rule statement is too general (posting-weighted) | not computed with today's rule | 105 of 539 (20%) |

(Note added 2026-11-23: the row on shared rule statements counts a statement
whatever its level. Counted on one level, as the uniqueness rule reads it and
as EXP-044 reports it, v10 has 8 statements shared by 17 candidates.)

- **Grouping in v10:** 64 catch-alls found, 56 families cut into 254 parts
  (6,414 units moved, 17,341 left in remainders); 71 same-work merges, 154
  families merged away, 85 of them parts that joined the family naming their
  work. The tool-area rule saw 9,669 general phrases in a sentence and placed
  394 by the tools of that sentence (mobile 132, backend 120, frontend 58, web
  53, others 31); 4 of 34 general-noun families were cut by area; no statement
  needed an area written from tools, because every area part joined a family
  that names the area itself. The uniqueness step found 11 sets of equal
  statements among the candidates (27 competencies), told 7 competencies apart
  by a modifier of their own evidence (for example "Develop LLM-powered
  applications", "Troubleshoot network issues", "Maintain enterprise
  applications") and left 17 equal (8 sets, among them three "Develop
  applications"); none could be told apart by the O*NET class of its tools.
- **The most demanded review candidates (postings):** Review code 2,639;
  Perform programming 2,408 (v9: 5,033); Write code 1,618; Develop web
  applications 1,477; Perform automated testing 1,398; Develop backend services
  1,218; Develop models 1,053; Develop mobile applications 634; Perform unit
  testing 603; Deploy models 593; Build data pipelines 571; Maintain web
  applications 549; Develop frontend applications 544; Maintain technical
  documentation 543; Develop RESTful APIs 528. In v9 the same places held two
  "Develop applications" (548 and 506), "Perform shell scripting" (716, a
  catch-all of "write …" phrases) and the Indonesian twin "Melakukan
  pemrograman" (465).
- **Against v9 (`robustness compare`,
  `e0_pool_all_v10/robustness_v9_vs_v10.json`):** by evidence sentences 29.0% of
  v9's 606 candidates are found in v10 (28.1% as candidates); top-25 / 50 / 100
  overlap 0.28 / 0.26 / 0.20; Spearman of the shares of the 170 candidate
  pairs 0.97. By phrases 26.9%. The posting-weighted level mix: C6 49.5%
  (47.5%), C3 27.8% (29.5%), C5 20.0% (18.6%). **Reading:** v10 is largely a
  different list, as intended: the repairs removed, split or merged most of
  what the root-cause trace called bad; where a competency survives as the
  same evidence its demand is nearly unchanged. Whether the new list is
  BETTER is not shown by these numbers; that is what the check below, and
  later the experts, are for.
- **Limits:** one engineering run; the repairs were written with v9's faults
  in view; "too general" is the developer's rule; no person has judged v10.

### The bar for formulation version 6 (written before any paid call)

The researcher approved spending up to $9 on 2026-11-22 ("go ahead and spend
9$ if it needs be"). Plan: a check on 40 review candidates of v10 drawn by the
tool's own seeded sample (seed 20261122, spread over levels), cap $0.30; if the
bar is met, statements for all review candidates of v10, cap $4.00. Two
independent reviewers (Claude subagents, not experts) read the 40 with their
evidence. The full run follows only if ALL of these hold:

1. at least 32 of the 40 get an accepted statement (version 5's check: 34);
2. no accepted statement names a tool, and the reviewers find a written object
   that is not the evidence's object in at most 2;
3. where a standard or quality is offered and fits, it is left out in at most
   15% of the cases (version 5: 7%; version 4.3: 42%);
4. no SKKNI wording is wrong, and none drops a qualifier the market statement
   wrote;
5. of the competencies both reviewers call not work, the marker marks at least
   60%, and at least 75% of its not-work marks are shared by a reviewer;
6. no two of the 40 on one level carry the same written statement without the
   mark `pernyataan_sama`.

If one fails, the cause is repaired first and the check repeated on a fresh
sample.

---

## EXP-043 — Formulation version 6 on run v10: three paid checks of 40, two reviewers, and the repairs they led to

- **Date / status:** 2026-11-22 to 2026-11-23 (night) · DEVELOPMENT (paid checks on
  samples of the engineering run `e0_pool_all_v10`; the reviewers are Claude
  subagents, not experts; nothing here is a finding). The full formulation of
  v10 was NOT run: the bar of EXP-042 was not met on one point.
- **Question:** does formulation version 6 meet the bar written in EXP-042
  before any paid call, so that statements can be written for all review
  candidates?
- **Approval and caps:** the researcher approved up to $9 on 2026-11-22. Each
  check had a hard cap of $0.30 (writer $0.22, marker $0.06, second model
  $0.02). Models as in EXP-034: writer `openai/gpt-5.4-mini`, marker and second
  model `qwen/qwen3.8-flash`, through OpenRouter.

### Check 1 and check 2: qualities said of something else

| | Check 1 | Check 2 |
|---|---|---|
| Output (in `DATA/competency/runs/e0_pool_all_v10/`) | `formulated_v6_check40.*` | `formulated_v6_check40b.*` |
| Sample | the tool's seeded sample, seed 20261122, 40 review candidates | seed 20261123; 38 of the same 40 (the sampler takes the most demanded first, so a new seed is not a new sample) |
| Qualifier reader | `qualifiers-v2` | `qualifiers-v3` |
| Accepted | 36 of 40 | 36 of 40 |
| Wording from the market / from SKKNI | 35 / 1 | 33 / 3 |
| Marks: mixed family / too general | 6 / 1 | 6 / 3 |
| Accepted statements that carry a quality | 25 | 17 |
| ... of which a quality the final reader (v4) no longer offers | 17 | 9 |
| Cost: writer + second model + marker | $0.168487 + $0.005599 + $0.022864 = $0.196950 | $0.185342 + $0.006670 + $0.021361 = $0.213373 |

- **What went wrong in check 1:** once pooled qualities had to be written
  (rule (e) of version 6), "skalabel" and similar words appeared in statements
  whose work they do not describe: "Menganalisis proses bisnis yang skalabel",
  "Mengembangkan model yang skalabel", "Melakukan review kode dengan
  maintainability". The reader counted a quality word anywhere in the 160
  characters after a phrase.
- **Repair 1 (`qualifiers-v3`, switch `attached_qualities_only`):** a quality
  counts only inside the phrase or in the rest of its own list item, not in a
  later item of the sentence.
- **Check 2 still wrote them** ("Menganalisis proses bisnis yang skalabel"
  again, from 7 of 114 postings; "Menganalisis kebutuhan bisnis yang
  well-structured"; "Mengembangkan API yang skalabel" for the competency
  "Develop models").
- **A repair that was withdrawn before any paid run:** the developer first
  set a higher share for qualities (20% of the postings instead of 5%) and
  told the researcher so. The offers then measured on all v10 candidates showed
  the fault is not the share: at 17% "reliable" is said of data pipelines by
  the postings themselves, while "scalable" at 6% stood in sentences such as
  "analyze business requirements and convert them into scalable system
  designs" (paraphrased; posting text stays local), where it describes the
  designs. The 20% bar would have removed 113
  of 186 offers, fitting ones included. It was taken out again; no run used
  it.
- **Repair 2 (`qualifiers-v4`, switch `quality_of_own_object`):** a quality
  counts only when it is said of the competency's own object: the quality word
  stands in the noun phrase of the head of the statement's object ("reliable
  data pipelines"; "APIs that are secure"; "aplikasi web yang aman"; "code
  reliability"; "reliability of the system"). A preposition, or a verb after a
  list separator, ends that noun phrase. Heads are compared in one form for
  both languages (the grouping's noun table), so Indonesian evidence counts
  under an English statement and the reverse. Measured on the 539 review
  candidates of v10 without any call: qualities offered 186 to 95,
  competencies offered a quality 132 to 69; by share of postings: 20% and more
  73 to 47, 10% to 20% 48 to 24, 5% to 10% 65 to 24. Left out, for example:
  "scalable" for "Analyse business processes" and "Develop models",
  "reliability" for "Write unit tests" (an outcome of testing, said of the
  code), "secure" for "Secure system" (the verb). Kept: "clean" for "Write
  code" (722 of 1,618 postings), "scalable" for "Build data pipelines" (168 of
  571), "reliable" for the same (92 of 571).

### Check 3: 40 candidates no earlier check had used, read by two reviewers

- **Sample:** the tool's sampler (seed 20261123) over the review candidates
  NOT in checks 1 and 2 (42 used before): 10 each on C3, C4, C5 and C6, 5 to
  525 postings (median 183). Because the most demanded candidates were used
  up by checks 1 and 2, this sample is less demanded than those.
- **Run:** `python -m competency.formulate --run …/e0_pool_all_v10 --ids <40
  ids> --out formulated_v6_check40c --max-usd 0.22 --mark-max-usd 0.06
  --confirm-max-usd 0.02`; `formulate-v6`, `qualifiers-v4`. Writer 58 calls,
  second model 8, marker 41. **Cost $0.200065 + $0.002574 + $0.027714 =
  $0.230353.**
- **Result:** 38 of 40 accepted (both refusals: a qualifier listed as used but
  not written; one also an English word). Wording from the market 37, from
  SKKNI 1. Marks: mixed family 8, too general 3, same statement as another
  candidate 1, not work 0. Refusals on the way, by kind: SKKNI fields 9,
  qualifier listed but not written 5, English word 4, added quality 2, added
  standard 2, other verb 1, verb off the level 1, object swapped 1. The reader
  left out a quality said of another object for 34 of the 40 competencies (765
  posting-quality pairs) and a standard named only by a list neighbour for 29
  (279 pairs).
- **Reviewers:** two independent Claude subagents (A on the session's model,
  B on Opus), read-only, each given the same pack and not the other's
  judgement: per competency the rule statement, verbs and objects with their
  postings, the most frequent phrases, the tools, 12 random evidence sentences,
  what the writer was offered, and what was written and marked. Pack and
  judgements: `review_pack_40c.json`, `review_40c_A.json`, `review_40c_B.json`
  in the run folder (local; the pack quotes postings).

| On the 38 accepted statements | Reviewer A | Reviewer B | Both | Agreement (kappa) |
|---|---|---|---|---|
| Verdict good / borderline / bad | 12 / 12 / 14 | 12 / 15 / 11 | 11 / 11 / 11 | 33 of 38 (0.80) |
| Names a tool | 0 | 0 | 0 | |
| Written object is not the evidence's object | 3 (cases 3, 9, 37) | 1 (case 9) | 1 | 0.48 |
| A standard or quality written that does not fit | 3 (4, 5, 7) | 3 (4, 5, 7) | 3 | 1.00 |
| A fitting offer left out | 1 of 8 cases with a fitting offer | 1 of 9 | 1 (case 38) | 1.00 |
| SKKNI wording wrong | 0 | 0 | 0 | |
| Family is not work | 0 | 0 | 0 | |
| Family mixes different works | 11 | 18 | 11 | 0.62 |
| Statement too general to teach or assess as one competency | 11 | 10 | 10 | 0.93 |

- **Against the bar of EXP-042:** (1) at least 32 accepted: **met** (38).
  (2) no tool named: **met**; written object wrong in at most 2: **not met by
  reviewer A's count (3), met by B's (1)**; the bar says "the reviewers find",
  so it is read as not met. (3) a fitting qualifier left out in at most 15%:
  **met** (1 of 8, 1 of 9). (4) no wrong SKKNI wording, none drops a
  qualifier: **met** (one SKKNI wording, the same words as its market
  statement). (5) marker against the reviewers on "not work": **not tested**
  (no reviewer and no mark called any of the 40 not work). (6) no unmarked
  equal statements on one level: **met**. By the rule written with the bar,
  the cause is repaired and the check repeated; the full run waits.
- **What the reviewers found beyond the bar (both, independently):**
  1. The three unfitting "standards" are the object's own name: "Membangun
     pipeline CI/CD sesuai CI/CD" (twice) and "Mengintegrasikan RESTful APIs
     sesuai prinsip REST", offered in 100% and 99% of "their" postings because
     the object matched the pattern of a named standard.
  2. General objects are the largest group of bad statements: "Mengembangkan
     solusi", "Melaksanakan implementasi solusi", "Melakukan analisis",
     "Menerapkan solusi data", "Melakukan troubleshooting masalah",
     "Meningkatkan otomasi". The tool marked 3 too general; both reviewers 10.
     Four of the other seven carry the mixed-family mark; three carry none:
     "Meningkatkan otomasi", and "Mengembangkan sistem yang skalabel" and
     "Memelihara sistem yang skalabel dan andal", where by the rule of EXP-037
     a quality makes a category noun a competency.
  3. Mixed families are under-marked: the marker's 8 marks are all shared by
     both reviewers, but both reviewers call 11 mixed and B 18.
  4. Wrong objects come from before the writer: "monitoring and observability
     tools" read as "monitor" plus the object "observability tools" (case 9);
     a family of every kind of "X programming" named by its most frequent
     phrase, "pair programming", 34% of its postings (case 37); a family that
     is mostly cloud-native application development written as "Merancang
     arsitektur infrastruktur cloud" (case 3).
  5. "Sesuai kebutuhan bisnis dan teknis" was written without being a
     registered qualifier (case 21); the check did not see it.
  6. English words with an Indonesian form are refused in one statement and
     pass in others ("software", "metrics", "flows", "backend services").
  7. A quality fits the level it was said on: "scalable" is asked of pipelines
     being built, and was also written for optimising them (cases 26, 35; both
     reviewers "unclear" or borderline).

### The repairs that followed (all free; a new chain run is needed for the last two)

| Repair | Version, switch | Rule in one sentence | Measured |
|---|---|---|---|
| A standard the statement itself names | `qualifiers-v4.1` (inside `restates`) | A named standard whose pattern matches the competency's own rule statement is the competency restated, not a standard of it | 25 of the 539 review candidates of v10 name a listed standard as their own object (unit testing 603 postings, RESTful APIs 528, CI/CD pipelines 488 and 317, …) |
| One work means a majority | `grouping-v2.4`, `catch_all_max_share` 0.25 to 0.5 | A family is one work only when at least half of its postings name that work; otherwise it is a catch-all and is cut by the work its phrases name | In v10, 46 of 454 profiled families had a main work named by 25% to 50% of their postings and passed as one work (6,951 family-postings), among them the "X programming" family and the cloud, data, business and automation families the reviewers called mixed |
| Joined "-ing" words before a noun | `deterministic-v2.1`, `joined_gerunds_describe_their_noun` | A phrase that opens with an -ing word, a joiner and a noun phrase is a noun phrase when the corpus writes that -ing word with the closing noun as an object ("monitoring and observability tools": the corpus writes "monitoring tools") | effect counted in the report of run v11 |

- **Not changed, and why:** the rule that a quality makes a general category
  noun a competency ("Mengembangkan sistem yang skalabel") follows the
  promotors' definition (a duty becomes a competency when it says how well);
  the reviewers disagree with it, so it is a question for the researcher and
  the experts, not a repair. The glossary's uneven English-word check and the
  unregistered "sesuai …" clause are known and not yet repaired. A quality
  asked by 5% to 10% of the postings of its own object is still written
  (24 offers on v10, for example "scalable" for "Develop web applications",
  107 of 1,477): the threshold is the researcher's to set.
- **Tests after the repairs:** all 29 suites pass (`test_formulate` 44,
  `test_competency` 84, `test_grouping_split_merge` 37); registry regenerated
  (100 entries, 42 starting values).
- **Cost of this entry:** $0.196950 + $0.213373 + $0.230353 = **$0.640676**
  (the tool's sums of the provider's per-call figures).
- **Limits:** three samples of 40 from one engineering run; checks 1 and 2
  share 38 competencies; check 3 is less demanded than they were; the
  reviewers are language models and saw 12 sentences per competency; the bar's
  point 5 was not exercised; each repair was written with the cases of these
  checks in view and has not been checked on a fresh sample yet (EXP-044).
- **Files:** the three `formulated_v6_check40*` sets with their writer, marker
  and second-model logs, the review pack and both judgement files in
  `DATA/competency/runs/e0_pool_all_v10/`; `competency/qualifiers.py`,
  `competency/formulate.py`, `competency/grouping.py`,
  `competency/statement.py`, `competency/structure.py` and their tests.

- **Note added 2026-11-27 (the researcher: "if you're experimenting with
  different prompts, weights, values, etc, do not forget to log them"):** what
  stands behind the numbers of this entry, and one fault of method.
  1. *The reviewers' brief.* The exact instructions of the two reviewers, the
     script that built their packs and the script that scores them are now in
     `docs/experiments/review_briefs/` (`formulation_v6_reviewers.md`,
     `review_pack.py`, `score_reviews.py`). Run on the stored files, the scorer
     gives every reviewer number of this entry again. Reviewer A ran on the
     session's model (Claude Fable 5.2), reviewer B on Claude Opus 5.5.
  2. *A prompted finding.* In check 3 the brief gave one example of an
     unfitting qualifier, "CI/CD pipelines following CI/CD", which the developer
     had already seen in the check's output. Both reviewers then reported that
     fault (cases 4, 5, 7): the finding was prompted, not found independently.
     Reviewer A of check 3 was also not told that a second reviewer existed.
     Both points were corrected in checks 4 and 5.
  3. *Prompts.* The writer's, marker's and second model's prompts were the same
     in all three checks (fingerprints in `info.prompts` of each output file:
     writer `0cedf1bd3f6c55a7`, marker `c817496c89ae147f`, marker shown the statement's object `0fcfbe43700ca440`, second model `348613b0ca71635e`). The full messages sent to the models, prompt and evidence, are in
     each check's `*_llm_log.jsonl`, `*_mark_log.jsonl` and
     `*_confirm_log.jsonl`. The values that differed between the checks are in
     `info.settings` and `info.qualifier_settings` of each output file
     (`qualifiers-v2`, `v3`, `v4`).
  4. *The developer's own scripts* behind the other numbers of this entry
     (offers by share band, the qualities the new reader no longer offers, the
     samples) are kept locally in `DATA/competency/method_scripts_2026-11/`,
     with a README that maps each script to its number.

---

## EXP-044 — Run v11 (the repairs of EXP-043) and the fourth check of formulation version 6: the bar is still not met

- **Date / status:** 2026-11-23 (night) · ENGINEERING run, then a DEVELOPMENT
  check with one paid sample of 40. The reviewers are Claude subagents, not
  experts. The full formulation was NOT run.
- **Run v11:** `python -m competency.pipeline e0 --all --tag e0_pool_all_v11`
  (03:51 to 04:07; the chain's own time 614 s), on the 18,667 postings
  collected so far. Versions: `e0-rules-v3`, lexicon v2, `zoning-v2`,
  `grouping-v2.4`, `verb-knowledge-v2`, `deterministic-v2.1`. No paid call.
  Output: `DATA/competency/runs/e0_pool_all_v11/`.

| | v10 | v11 |
|---|---|---|
| Evidence units after the sentence filter | 400,592 | 400,592 (the same evidence) |
| Catch-all families found (of 354 judged) / postings in them | 64 / 19,316 | 113 / 28,541 |
| Families cut / parts / units moved to parts / left in remainders | 56 / 254 / 6,414 / 17,341 | 99 / 395 / 12,288 / 21,104 |
| Same-work merge sets / families merged away / parts that joined a family | 71 / 154 / 85 | 88 / 194 / 125 |
| Families (sahih / perlu dipecah / support-process) | 510 (434 / 66 / 10) | 610 (486 / 111 / 13) |
| Competencies / review candidates | 889 / 539 | 974 / 586 |
| Held back: under 5 postings / no okupasi / names no work / fragment / grounding | 171 / 175 / 33 / 15 / 7 | 209 / 183 / 31 / 12 / 9 |
| Rule statements shared by several review candidates on one level | 8 statements, 17 candidates | 8 statements, 18 candidates |
| Review candidates whose rule statement is too general (posting-weighted) | 105 of 539 (20.0%) | 108 of 586 (19.1%) |
| General phrases in a sentence / placed by the tools of that sentence | 9,669 / 394 | 10,156 / 416 |

- **What the two repairs did:** the family of every "X programming" (353
  postings under "Perform pair programming" in v10) is cut: "Perform pair
  programming" now stands on its own 123 postings and "Perform functional
  programming" on 35. The rule for joined -ing words acted on 122 units (119
  postings, 31 distinct phrases); "Monitor observability tools" is gone and
  the family reads "Improve observability". The most demanded review
  candidates: Review code 2,631; Perform programming 2,421; Perform automated
  testing 1,443; Write code 1,371 (v10: 1,618); Develop backend services
  1,247; Develop models 1,070; Develop web applications 1,033 (v10: 1,477);
  Develop mobile applications 634; Perform unit testing 618; Deploy models
  613; Build data pipelines 571; new among the first twenty: Develop
  full-stack applications 458.
- **Against v10 (`robustness compare`,
  `e0_pool_all_v11/robustness_v10_vs_v11.json`):** by evidence sentences 85.9%
  of v10's 539 candidates are found in v11 (84.2% as candidates); top-25 / 50
  / 100 overlap 0.88 / 0.80 / 0.78; Spearman of the shares of the 454
  candidate pairs 0.99. By phrases 84.8% found. The repairs moved about one
  candidate in seven; what stayed kept its demand.

### Check 4: 40 review candidates of v11 that no earlier check had used

- **Sample:** the tool's sampler (seed 20261124) over the v11 review
  candidates whose rule statement and level were in none of the three earlier
  checks (82 statements used): 10 each on C3 to C6, 5 to 458 postings, median
  57. The earlier checks used up the most demanded candidates, so this sample
  is the less demanded part of the list; 16 of the 36 accepted have 100
  postings or more.
- **Run:** `python -m competency.formulate --run …/e0_pool_all_v11 --ids <40
  ids> --out formulated_v6_check40d --max-usd 0.22 --mark-max-usd 0.06
  --confirm-max-usd 0.02`; `formulate-v6`, `qualifiers-v4.1`. Writer 56
  calls, second model 5, marker 42. **Cost $0.192360 + $0.001621 + $0.031196 =
  $0.225177.**
- **Result:** 36 of 40 accepted, all with market wording (no SKKNI wording was
  used). Refused: an English word twice ("code" inside "Infrastructure as
  Code"; "tools"), qualifiers listed but not written, a verb off the level.
  Marks: mixed family 9, too general 6 (5 on accepted statements), not work
  0. Five competencies were offered a quality, none a standard. The reader
  left out a quality said of another object for 24 of the 40 (275
  posting-quality pairs).

| On the 36 accepted statements (mixed and not work: on all 40) | Reviewer A | Reviewer B | Both | Agreement (kappa) |
|---|---|---|---|---|
| Verdict good / borderline / bad | 10 / 14 / 12 | 7 / 13 / 16 | 7 / 10 / 12 | 29 of 36 (0.70) |
| Names a tool | 0 | 0 | 0 | |
| Written object is not the evidence's object | 2 (cases 9, 26) | 3 (7, 9, 26) | 2 | 0.79 |
| A standard or quality written that does not fit | 2 (19, 21) | 1 (21) | 1 | 0.65 |
| A fitting offer left out | 0 | 0 | 0 | |
| SKKNI wording wrong | none used | none used | | |
| Family is not work | 3 (11, 15, 27) | 1 (11) | 1 | 0.48 |
| Family mixes different works | 12 | 18 | 12 | 0.69 |
| Statement too general to teach or assess as one competency | 13 | 12 | 12 | 0.94 |

- **Against the bar of EXP-042:** (1) at least 32 accepted: **met** (36).
  (2) no tool named: **met**; wrong object in at most 2: **met by A (2), not
  met by B (3)**, read as not met. (3) fitting qualifier left out in at most
  15%: **met** (none). (4) SKKNI wording: **not tested** (none used).
  (5) marker on "not work": **not met on one case** (both reviewers call
  "Support analytics" not work; the marker marked nothing). (6) no unmarked
  equal statements: **met**. **The full run was not started.**
- **What the reviewers found (both, independently):**
  1. General objects again: both call 12 of the 36 too general
     ("Meningkatkan solusi", "Meningkatkan platform", "Merancang solusi",
     "Menerapkan solusi digital", "Mengembangkan otomatisasi", "Mendukung
     analitik", "Meneliti teknologi yang sedang berkembang", "Melakukan
     evaluasi praktik terbaik", …). The tool marked 5 of them. Ten of the
     12 statements both reviewers call bad are in this group; the other two
     are the wrong objects of point 3.
  2. Mixed families: both call 12 of the 40 mixed, B 18; the marker marked 9,
     7 of them among the reviewers' 12. The majority rule of `grouping-v2.4`
     cut what could be cut; families held together by one general word
     ("digital", "business", "AI", "automation") stay.
  3. Wrong objects: "Perform AI-assisted development" (327 postings) names the
     smaller of two senses in its family (using AI to write code; building AI
     applications is the larger); "Troubleshoot applications" was written
     "Melakukan debugging aplikasi", the wording of an SKKNI unit the second
     model had not confirmed, although the postings say troubleshoot (reviewer A: in 24
     of 25); "Apply AI" became "Menerapkan AI pada solusi".
  4. Purposes and general abilities pass as work: "to support analytics", "to
     improve the platform", "analyse technical problems".
  5. Low-share qualities: "lintas platform" (6%) and "berkinerja tinggi" (8%)
     written into "Memelihara aplikasi mobile", which narrows it to a subtype;
     "berkinerja tinggi" (7%) into "Meningkatkan sistem".
  6. "Sesuai kebutuhan" written without a registered qualifier (case 21), as
     in check 3.
  7. The English-word check refuses "Infrastructure as Code" and accepts
     "technical problems", "tests", "data storage", "website".
  8. Nothing names a tool; no fitting offer was left out.
- **Repair made after this check (free, not yet checked on a sample):** a
  clause that states a standard ("sesuai …", "berdasarkan …", "according to
  …") is refused when the statement uses no standard of the slots
  (`standard_clause_needs_a_standard`; `test_formulate` 44/44).
- **Reading:** across checks 3 and 4 the writer does what it controls: 74 of
  80 accepted, no tool named, one fitting qualifier left out, no wrong SKKNI
  wording, and since `qualifiers-v4` no quality said of another object. What
  the reviewers call bad (11 to 14 of 38, then 12 to 16 of 36) comes from
  before the writer: a general object or a mixed family, which a statement can
  only mark, not mend. On this less demanded sample the reviewers agree on
  "good" for 7 of 36. Writing statements for all 586 candidates now would
  spend about $3.30 (at this check's cost per competency) on a list in which,
  on this evidence, a third or more of the less demanded statements would be
  bad, and the tool's marks would show about half of them (6 of the 12 both
  reviewers call bad carry a mark).
- **Decisions this needs from the researcher (asked 2026-11-23):**
  1. A general duty that no tool places ("Develop solutions", "Improve
     systems"): keep it among the review candidates with a mark, or hold it
     back as a general duty (shown in "Tugas umum yang banyak diminta") the way
     "Perform test cases" is held back? On v11 this concerns 108 of 586
     candidates (19% by postings).
  2. Does a quality make a general object a competency ("Mengembangkan sistem
     yang skalabel")? The rule of EXP-037 says yes (the promotors: a duty
     becomes a competency when it says how well); both reviewers say no.
  3. From what share of its postings may a quality enter a statement? Today
     5%; the reviewers question 6% to 8%.
  4. Run the full formulation on v11 as it is (about $3.30, marks included), or
     only after 1 to 3 are settled?
- **Cost of this entry:** **$0.225177**. Paid in the night of 22 to 23
  November in total: $0.640676 + $0.225177 = $0.865853 of the approved $9.
  The account, read right after the last check (numbers only): bought $105,
  used $94.7460, left $10.2540; before the first check it showed $94.0381
  used, so the account has $0.7079 for these four checks so far (it lags
  behind the calls; read it again later).
- **Limits:** one more sample of 40, from the less demanded part of one
  engineering run; reviewers are language models reading 12 sentences per
  competency; points 4 and 5 of the bar rest on none and one case; the repairs
  of EXP-043 were confirmed on the cases they were written for, and nothing
  shows yet that they did no harm elsewhere beyond the comparison with v10.
- **Files:** `DATA/competency/runs/e0_pool_all_v11/` (run, comparison,
  `formulated_v6_check40d.*` with logs, `review_pack_40d.json`,
  `review_40d_A.json`, `review_40d_B.json`).

- **Note added 2026-11-27:** the reviewers' brief, pack builder and scorer
  are those of the note on EXP-043 (`docs/experiments/review_briefs/`); in this
  check both reviewers were told that another reviewer judges the same pack, and
  the brief gave no example of a fault. The scorer gives every reviewer number
  of this entry again. Prompt fingerprints as in EXP-043 (writer `0cedf1bd3f6c55a7`, marker `c817496c89ae147f`, marker shown the statement's object `0fcfbe43700ca440`, second model `348613b0ca71635e`); the full
  messages are in `formulated_v6_check40d_*_log.jsonl` in the run folder.

---

## EXP-045 — The researcher's four decisions built (runs v12 and v13), and the fifth check of formulation version 6: the bar is met

- **Date / status:** 2026-11-23 · ENGINEERING runs, then a DEVELOPMENT check
  with one paid sample of 40. The reviewers are Claude subagents, not experts.
- **The decisions (the researcher, 2026-11-23, answering EXP-044; her words in
  quotes):**
  1. General duties that no tool places: "move them out" of the review
     candidates.
  2. "Mengembangkan sistem yang skalabel": "i think it is a competency".
  3. The share of postings from which a quality enters a statement: "i'm not
     sure how much. you decide".
  4. Statements for all candidates: "after".
  And later the same morning, on "Perform programming" (2,421 postings)
  falling under decision 1: "i'm not sure what to do. You decide whatever is
  scientifically best".
- **How they were built (all free, each with a switch):**

| Decision | Built as | Rule in one sentence |
|---|---|---|
| 1 | `contract-v2`, blocker `statement_too_general`, switch `hold_back_general_duties` | A competency whose rule statement is too general (`formulate.too_general`, read with the standards, qualities and outcome its own postings offer) is held back from the review candidates; the dashboard lists it under "Tugas umum yang banyak diminta" when that is its only blocker; nothing is dropped |
| 2 | unchanged rule of EXP-037 | A general category noun of which the postings state a quality, standard or outcome stays a competency ("Build systems", asked for as scalable systems) |
| 3 | `FormulateConfig.quality_min_share = 0.10` (the developer's value, a starting value) | A quality enters a statement when at least one posting in ten of the competency asks it of its object; a standard keeps the bar of 5%. Reason for 10%: in EXP-043 and EXP-044 two reviewers questioned qualities written from 6% to 8% of the postings and none written from 12% up |
| "Perform programming" | no exception (the developer, on her delegation) | The rule is applied the same way to every statement: a light verb on a bare activity noun, of which the postings state no standard or quality, is a general duty however many postings ask for it; it stays visible in the general duties with its demand and tools, and the switch reports the list with and without the rule |

- **Run v12** (`python -m competency.pipeline e0 --all --tag e0_pool_all_v12`,
  783 s): decisions 1 to 3 as first built. 974 competencies, 488 review
  candidates; 150 statements too general, 98 of them held back for that alone
  (7,044 postings). **Fault found by reading the held-back list:** on a rule
  statement the rule called an empty noun ("solutions", "development") too
  general whatever stood before it, while on a written statement a modifier
  that names the domain has made it specific since EXP-037. So "Perform
  test-driven development" (124), "Perform Agile development" (131), "Design
  data solutions" (265) and "Implement cloud solutions" (123) had been moved
  out. As long as the rule only set a mark this cost little; as a status
  blocker it hides specific work.
- **Repair (switch `domain` of `too_general`,
  `FormulateConfig.domain_names_an_empty_object`):** the rule statement is
  read like the written one: an empty noun with a modifier that names its
  domain is not too general; words that only say how new a thing is
  ("emerging", "latest", "terbaru") name no domain. The count "too general:
  105 of 539 (v10), 108 of 586 (v11)" in EXP-042 and EXP-044 was made with the
  rule before this repair.
- **Run v13** (same command, tag `e0_pool_all_v13`, 742 s): `e0-rules-v3`,
  lexicon v2, `zoning-v2`, `grouping-v2.4`, `deterministic-v2.1`,
  `contract-v2`. 610 families (486 sahih / 111 perlu dipecah / 13), 974
  competencies, **532 review candidates**. 76 statements too general, **54
  held back for that alone (5,146 postings)**: Perform programming 2,421;
  Develop solutions 335; Design solutions 225; Implement solutions 217; Perform
  Design 137; Build digital experiences 136; Develop software solutions 130;
  Deliver digital solutions 117; Develop systems 104. Eleven general objects
  stay review candidates because their postings state a qualifier (decision
  2), for example Build systems 304 and Maintain systems 208. Other blockers:
  under 5 postings 209, no okupasi 183, names no work 31, fragment 12,
  grounding 9. Equal rule statements on one level among the candidates: 5
  statements, 11 candidates. The most demanded review candidates: Review code
  2,631; Perform automated testing 1,443; Write code 1,371; Develop backend
  services 1,247; Develop models 1,070; Develop web applications 1,033; Develop
  mobile applications 634; Perform unit testing 618; Deploy models 613; Build
  data pipelines 571.
- **v13 against v11 (`robustness compare`,
  `e0_pool_all_v13/robustness_v11_vs_v13.json`):** the families are the same
  (only statuses changed): every one of v11's 586 candidates is found, 90.8%
  still as a candidate; top-25 / 50 / 100 overlap 0.96 / 0.92 / 0.88; Spearman
  of the shares of the 532 candidate pairs 1.00.

### Check 5: 40 review candidates of v13 that no earlier check had used

- **Sample:** the tool's sampler (seed 20261125) over the v13 review
  candidates whose rule statement and level were in none of the four earlier
  checks (121 statements used): 10 each on C3 to C6, 5 to 145 postings,
  median 51. Again the less demanded part of the list.
- **Run:** `python -m competency.formulate --run …/e0_pool_all_v13 --ids <40
  ids> --out formulated_v6_check40e --max-usd 0.22 --mark-max-usd 0.06
  --confirm-max-usd 0.02`; `formulate-v6` with the switches of today
  (`quality_min_share` 0.10, `standard_clause_needs_a_standard`),
  `qualifiers-v4.1`. Writer 51 calls, second model 5, marker 44. **Cost
  $0.176578 + $0.001542 + $0.032942 = $0.211062.**
- **Result:** 36 of 40 accepted, all with market wording. Refused: a verb off
  the level, an English word twice ("code", "tools"), a qualifier listed but
  not written. Marks: mixed family 6, not work 1 ("Deliver training"), too
  general 0. Six competencies were offered a quality and two a standard; the
  lowest share behind a written quality is 11%.

| On the 36 accepted statements (mixed and not work: on all 40) | Reviewer A | Reviewer B | Both | Agreement (kappa) |
|---|---|---|---|---|
| Verdict good / borderline / bad | 16 / 14 / 6 | 19 / 10 / 7 | 14 / 8 / 6 | 28 of 36 (0.64) |
| Names a tool | 0 | 0 | 0 | |
| Written object is not the evidence's object | 1 (case 16) | 0 | 0 | |
| A standard or quality written that does not fit | 1 (38), 2 unclear (29, 34) | 1 (38), 2 unclear (29, 34) | 1 | 1.00 |
| A fitting offer left out (accepted statements) | 0 | 0 | 0 | |
| SKKNI wording wrong | none used | none used | | |
| Family is not work | 0 | 1 (15) | 0 | |
| Family mixes different works | 8 | 11 | 8 | 0.80 |
| Statement too general to teach or assess as one competency | 9 | 5 | 5 | 0.65 |

- **Against the bar of EXP-042:** (1) at least 32 accepted: **met** (36).
  (2) no tool named, wrong object in at most 2: **met** (A 1, B 0).
  (3) fitting qualifier left out in at most 15%: **met** (none among the
  accepted; the two fitting offers not written belong to refused statements).
  (4) no wrong SKKNI wording: **met** (none used, so not exercised). (5) the
  marker on "not work": no competency is called not work by both reviewers;
  the marker's one "not work" mark is shared by reviewer B: **met** (on one
  case). (6) no unmarked equal statements on a level: **met**. **All six
  points hold: the full formulation of v13 was started** (cap $4.00; its
  result follows in EXP-046).
- **What the reviewers still found (both, independently):**
  1. The six statements both call bad come from the family, not the writer:
     "Mendukung desain sistem" (a stock phrase, "support the design,
     development …"), "Mengevaluasi akurasi" (a quality with its owner cut
     off), "Meneliti model dan perilakunya" and "Memelihara jaringan secara
     large-scale" (mixed families; the second holds benefit text),
     "Melaksanakan pelatihan" (training mixed with boilerplate),
     "Mengembangkan embedded software yang berorientasi objek" (the standard
     comes from other work in a mixed family).
  2. The marker marked 6 families mixed; both reviewers call 8 mixed, 5 of
     them among the marker's 6. A mark does not stop a statement.
  3. Two qualifiers at 11% are doubtful ("sesuai prinsip REST" for
     integrations, "secara large-scale" for networks, which is also English
     and attached to the verb).
  4. "Perform test-driven development" was written "Mengembangkan tests
     dengan test-driven development": the practice became a way of developing
     tests (A: wrong object; B: borderline). The level C6 of practices named
     with "development" (Agile, TDD, games) comes from that noun alone.
  5. The English-word check is uneven: "code" and "tools" refused; "games",
     "automated test scripts", "security best practices", "embedded software",
     "machine learning models" accepted.
  6. Benefit and culture sentences still reach some families ("support
     networks" as a benefit, a home-office allowance).
- **Reading:** with the general duties moved out and the 10% bar, the same
  kind of sample (less demanded candidates) reads clearly better: both
  reviewers call 14 of 36 good and 6 bad, against 7 good and 12 bad in check
  4. What is left is upstream: mixed families the marker sees only in part,
  and cut objects.
- **Cost of this entry:** **$0.211062**. Paid on 22 and 23 November for the
  five checks: $0.865853 + $0.211062 = $1.076915 of the approved $9.
- **Limits:** one sample of 40 from the less demanded part of one engineering
  run; reviewers are language models reading at most 12 sentences per
  competency; points 4 and 5 of the bar rest on none and one case; the bar was
  met on the first sample drawn after the decisions were built, and no second
  sample was drawn.
- **Files:** `DATA/competency/runs/e0_pool_all_v12/`, `…/e0_pool_all_v13/`
  (run, comparison, `formulated_v6_check40e.*` with logs,
  `review_pack_40e.json`, `review_40e_A.json`, `review_40e_B.json`);
  `competency/contract.py`, `competency/pipeline.py`,
  `competency/formulate.py`, `competency/profile.py`, `dashboard_v3/common.py`,
  `dashboard_v3/public.py` and their tests.

- **Note added 2026-11-27:** brief, pack builder and scorer as in the note on
  EXP-043; the scorer gives every reviewer number of check 5 again. Prompt
  fingerprints as in EXP-043 (writer `0cedf1bd3f6c55a7`, marker `c817496c89ae147f`, marker shown the statement's object `0fcfbe43700ca440`, second model `348613b0ca71635e`). The writer-rules fingerprint of the
  entries of check 5 (`aturan_penulis`, the hash of the writer's prompt, the
  settings it and the checker read, and the checker's word lists) is
  `1a5b3282a961e0e8`; the values behind it are in `info.settings` of
  `formulated_v6_check40e.json` (`quality_min_share` 0.10, `min_share` 0.05,
  `standard_clause_needs_a_standard`, `own_object_qualities`,
  `domain_names_an_empty_object` and the other switches all on).

---

## EXP-046 — Statements for all review candidates of run v13 (formulation version 6), and draft profile 10

- **Date / status:** 2026-11-23 · ENGINEERING (paid full run on the review
  candidates of the engineering run `e0_pool_all_v13`; the extractor is still
  unmeasured against experts and the study's corpus is still being collected,
  so the statements are not findings). Started only after the bar of EXP-042
  was met in EXP-045.
- **Run:** the 36 accepted statements of check 5 were kept as the start of
  `formulated.json`; then `python -m competency.formulate --run
  …/e0_pool_all_v13 --all --skip-existing --out formulated --max-usd 3.30
  --mark-max-usd 0.55 --confirm-max-usd 0.15` (hard cap $4.00), 09:57 to about
  12:59. `formulate-v6` (`quality_min_share` 0.10), `qualifiers-v4.1`; writer
  `openai/gpt-5.4-mini`, marker and second model `qwen/qwen3.8-flash`. No code
  changed between check 5 and this run.
- **Cost:** writer 689 calls $2.406481, second model 60 calls $0.024156, marker
  511 calls $0.291433: **$2.722070** for 496 competencies ($0.0055 each). Not
  stopped by the budget. With the five checks: $1.076915 + $2.722070 =
  **$3.798985 of the approved $9**. The account, read right after the run
  (numbers only): bought $105, used $97.1750, left $7.8250; against $94.0381
  before the first check that is $3.1369 so far (the account lags).
- **Result (all 532 review candidates of v13):**

| | |
|---|---|
| Statements accepted / refused | 495 / 37 |
| Wording from the market / from SKKNI (same unit, same level, confirmed by the second model) | 485 / 10 |
| Accepted by level C2 / C3 / C4 / C5 / C6 | 1 / 185 / 37 / 89 / 183 |
| Accepted with a qualifier written (quality / standard / outcome) | 67 (51 / 17 / 0) |
| Lowest share of postings behind a written quality | 10.2% |
| Marks on accepted statements: mixed family / not work / same statement / too general / repeated sentence | 35 / 34 / 7 / 7 / 3 |
| Accepted statements without any mark (their share of the accepted statements' postings) | 416 (84%) |
| Qualities left out as said of another object (competencies / posting pairs) | 253 / 2,685 |
| Standards left out as named only by a list neighbour (competencies / posting pairs) | 230 / 2,615 |

- **Refusals on the way (attempts, by kind):** SKKNI fields 67, another verb
  than the postings' 55, verb off the level 45, English word 41, added
  standard 23, added quality 20, object swapped 18, qualifier listed but not
  written 18, tool named 11, same statement as another candidate 11, SKKNI
  title without its qualifier 5, SKKNI title 4, top quality missing 1. Each
  refused answer was asked again once.
- **The 37 competencies left without a statement** include some in demand:
  Support testing (404 postings), Build user interfaces (361), Build
  distributed systems (179), Maintain Infrastructure as Code (119), Develop
  infrastructure as Code (112). Causes seen in checks 4 and 5: the uneven
  English-word check ("code" inside "Infrastructure as Code"), a qualifier
  listed but not written, a verb off the level. They stay review candidates
  with their rule statement.
- **SKKNI wording (10):** Melakukan code review (2,631 postings), Melakukan
  pengujian kualitas perangkat lunak secara otomatis (1,443), Melaksanakan
  pengujian unit program (618), Membuat dokumentasi teknis (533), Melakukan
  debugging (87), Merancang struktur perangkat lunak (51), Melakukan
  performance tuning (32), Mengevaluasi hasil pemodelan (26), Membuat business
  intelligence (12), Mengimplementasikan user interface (9).
- **The most demanded statements:** Melakukan code review (2,631); Melakukan
  pengujian kualitas perangkat lunak secara otomatis (1,443); Menulis kode
  bersih dan efisien (1,371); Mengembangkan backend services (1,247);
  Mengembangkan model (1,070; marked mixed); Mengembangkan aplikasi web
  (1,033); Mengembangkan aplikasi mobile (634); Melaksanakan pengujian unit
  program (618); Melakukan deployment models (613; marked mixed); Membangun
  pipeline data skalabel (571); Memelihara dokumentasi teknis (546);
  Mengembangkan aplikasi frontend (544).
- **Draft profile `2026-0-draf10`** (`python` call of
  `competency.profile.build`, previous version draft 9;
  `DATA/competency/profiles/drafts/2026-0-draf10/`): 974 competencies, 532
  review candidates, 495 with a written statement; 491 shown in the default
  list (41 hidden by a mark: too general, not work or repeated sentence); 61
  general duties listed under "Tugas umum yang banyak diminta" (the 54 held
  back for being too general, and 7 candidates whose written statement is
  marked too general), led by Perform programming (2,421), Develop solutions
  (335), Design solutions (225). The profile's framework summary now shows the
  run's own comparison with an earlier run (`robustness_v11_vs_v13.json`;
  `competency/framework.py` read only the v8-v9 file before). The public
  dashboard was restarted on 127.0.0.1:8511.
- **Faults visible in the result, not repaired:** "Mengintegrasikan
  integrations sesuai prinsip REST" and "Mengembangkan pengembangan berbantuan
  AI" (an object that repeats the verb); English left where an Indonesian form
  exists ("Melakukan deployment models", "backend services"); 34 statements
  marked not work are still written ("Membangun capabilities", "Membangun
  next evolution", "Membangun foundation": employer text the sentence filter
  did not drop); the marker sees about half of the mixed families the
  reviewers saw (EXP-043 to EXP-045).
- **Limits:** no person has read these 495 statements; the two reviewers
  read 110 accepted statements in three samples (EXP-043 to EXP-045), 36 of
  which are in this set; the
  bar was met on one sample (EXP-045); the statements rest on an extractor not
  yet measured against the gold standard.
- **Files:** `DATA/competency/runs/e0_pool_all_v13/formulated.json`, `.csv`,
  `formulated_llm_log.jsonl`, `formulated_mark_log.jsonl`,
  `formulated_confirm_log.jsonl`; the draft profile; `competency/framework.py`.

- **Note added 2026-11-27:** the 459 statements written in this run and the
  36 of check 5 carry the same writer-rules fingerprint, `1a5b3282a961e0e8`
  (prompt fingerprints as in EXP-043: writer `0cedf1bd3f6c55a7`, marker `c817496c89ae147f`, marker shown the statement's object `0fcfbe43700ca440`, second model `348613b0ca71635e`); the settings are in `info.settings`
  of `formulated.json`, and every message sent in `formulated_llm_log.jsonl`,
  `formulated_mark_log.jsonl` and `formulated_confirm_log.jsonl` (the same files
  also hold the calls of check 5's seed and of the rewrite of EXP-047, which
  came later).

---

## EXP-047 — The 37 statements the checker had refused, the researcher's reading of draft 10, and three more readings of "too general"

- **Date / status:** 2026-11-23 (afternoon) · DEVELOPMENT (a repair of the
  formulation's checker with a paid rewrite of 37 competencies of the
  engineering run `e0_pool_all_v13`; then rules built from the researcher's
  reading of draft 10 and measured on v13 without any call). **The chain run
  with the new rules (v14) has NOT been made yet**: see the last point.

### Why 37 review candidates had no statement, and the rewrite

- **Cause found in the writer's log:** for at least 9 of the 37 the writer had
  written a correct Indonesian statement and the CHECKER refused it:
  "Membangun sistem terdistribusi berskala besar" and "… yang responsif dan
  intuitif" were refused as not saying the offered quality, because the
  checker knew no Indonesian form of "large-scale" or "intuitive" (the same
  statement with the English word passed: "secara large-scale", EXP-045);
  "Memelihara Infrastructure as Code" was refused for the English word "code".
- **Repair (checker only; the writer's prompt is unchanged):** Indonesian
  forms for the quality words of every ISO/IEC 25010 characteristic a
  statement can be offered (`_QUALITY_ID`: "berskala besar", "intuitif",
  "ketersediaan tinggi", "mudah dibaca", …); "<something> as code" is kept as
  a term of art (`_ENGLISH_KEPT_RX`). `test_formulate` 46/46. A free recheck
  of the 532 stored entries under the repaired checker
  (`formulated_recheck_v47.json`): all 495 accepted statements stay accepted,
  the 37 refused go back to the writer.
- **Rewrite:** `python -m competency.formulate --run …/e0_pool_all_v13 --ids
  <the 37> --out formulated --max-usd 0.30 --mark-max-usd 0.05
  --confirm-max-usd 0.03`; the file before it is kept as
  `formulated_before_exp047.json`. Writer 66 calls, second model 2, marker 39.
  **Cost $0.235784 + $0.000889 + $0.025378 = $0.262051.**
- **Result:** 19 of the 37 accepted, 18 refused again; run v13 now has **514
  accepted statements of 532**. Recovered, by demand: Mengembangkan antarmuka
  pengguna yang responsif (361 postings), Membangun sistem terdistribusi
  berskala besar (179), Mengimplementasikan infrastructure as code (119),
  Mengembangkan infrastructure as code skala besar (112), Mengimplementasikan
  user interface yang responsif dan intuitif (97), Mengoperasikan sistem
  terdistribusi berskala besar (70), Mengembangkan pipeline ETL/ELT (66).
  Still without a statement: Support testing (404), Execute test cases (93),
  Develop AI/ML solutions (59), Develop NET applications (56), Write
  integration tests (54), Maintain unit tests (50) and 12 smaller ones;
  causes: a C3 competency of testing work written with "Melaksanakan
  pengujian …" (read as C5), a tool in the rule statement (".NET", Linux), an
  English word left, an object swapped.
- **Paid on 22 and 23 November in all:** $3.798985 + $0.262051 = **$4.061036
  of the approved $9**.
- **Values and prompts of the rewrite (note added 2026-11-27):** the writer's,
  marker's and second model's prompts are those of EXP-043 (unchanged); the 37
  rewritten entries carry the writer-rules fingerprint `1b996d76df089477`
  (`1a5b3282a961e0e8` before), which differs because the checker's word list
  of Indonesian qualities changed. A gap found on 2026-11-27: the new rule for
  "<something> as code" (`_ENGLISH_KEPT_RX`) is not part of that fingerprint,
  and the switches that only set the "too general" mark
  (`domain_names_an_empty_object` and the four readings below) are counted in
  it although they do not decide whether a statement is accepted. **Corrected
  the same day, before any further call:** the "as code" rule is now part of
  the fingerprint and the five mark-only switches (with
  `bare_activity_too_general`, which already was) are not; a test holds both
  (`test_formulate` 47/47). Every entry written from now on carries the
  corrected fingerprint, so it changes exactly when the rules of acceptance
  change.

### The researcher's reading of draft 10

- **Her words (2026-11-23, after reading draft 10 in the dashboard):** "ada
  'menerapkan AI', 'merancang tests', 'menerapkan solusi AI/ML', 'mendukung
  implementasi', 'melakukan SIT', 'mendukung pelaporan', 'menulis tests',
  'menulis unit tests', 'mendukung analytics', di antara beberapa hasil lain
  yang menurut saya masih terlalu umum. Kata kerja 'mendukung' juga belum
  jelas level kognitifnya".
- **What the examples have in common (measured on the 532 review candidates
  of v13):** a verb that only says one takes part ("support", 33 candidates,
  4.6% of the candidates' demand; the verb table places "support" and
  "mendukung" on C3 by the developer's own choice, basis DEV / ID, no source);
  the noun "solutions" whatever its field (the developer had let a domain word
  make it specific in EXP-045, against the two reviewers of EXP-043 and
  EXP-044); a kind of work product named alone ("tests"); "apply" with a
  one-word object ("AI").
- **Three readings added to `formulate.too_general` (free; each a switch of
  `FormulateConfig` and a parameter of the function; all off = run v13):**

| Reading | Switch | Rule in one sentence |
|---|---|---|
| Participation verb | `participation_verb_names_no_work` | A verb that only says one takes part (support, assist, help, participate, contribute; mendukung, membantu, berpartisipasi, berkontribusi) names no work of its own and no cognitive level: a statement built on it is a general duty whatever its object and qualifiers; a written statement that opens with one is marked too general |
| Application verb | `application_verb_needs_an_object` | A verb that only says something is used (apply, use, utilize, leverage, adopt; menerapkan, menggunakan, memanfaatkan) with a one-word object names no work ("Apply AI"); with a fuller object it does, and "menerapkan" stays the C3 verb of a written statement |
| Placeholder noun | `placeholder_noun_is_always_general` | No modifier names what a placeholder noun stands for (solution, technology, work, things, value, impact, initiatives and their Indonesian forms): "solusi AI/ML" and "solusi data" are general; the other empty nouns are still named by their modifier ("test results", "coding standards", "test-driven development") |
| Bare kind of product | `bare_kind_of_product_is_general` | A kind of work product named alone (tests, scripts, reports; skrip, laporan) with a verb that names no specific work and no qualifier of the postings is general ("Write tests"); with its kind it is specific ("unit tests", "automation scripts") |

- **Measured on v13 (no call):** the readings would hold back 62 more of the
  532 review candidates, 3,004 postings (8.3% of the candidates' demand):
  participation verb 32 (Support testing 404, Support integrations 357,
  Support deployment 224, Support production systems 115, …), placeholder noun
  22 (Design data solutions 265, Deliver data solutions 176, Implement cloud
  solutions 123, Deploy AI/ML solutions 87, …), bare kind 6 (Write scripts 97,
  Maintain reports 90, Write tests 39, …), application verb 2 (Apply AI 129,
  Apply expertise 25). Among the remaining candidates 5 written statements
  would newly be marked too general ("Merancang tests", 129 postings;
  "Mendukung compliance"). Tests: `test_formulate` 47/47, `test_competency`
  84/84, `test_dashboard_v3` 13/13.
- **Of her nine examples:** eight are covered ("menerapkan AI", "merancang
  tests", "menerapkan solusi AI/ML", "mendukung implementasi", "melakukan SIT"
  (rule statement "Support SIT"), "mendukung pelaporan", "menulis tests",
  "mendukung analytics"). **"Menulis unit tests" is not**: the rule reads
  "unit tests" as a specific kind of test. Asked of the researcher the same
  day: is it too general because it does not say tests of what or how well, or
  because of the English wording? **Her answer (2026-11-27): "changed my mind,
  it's not too general".** The rule stays as built: a kind of work product
  named with its sub-kind ("unit tests", "automation scripts") is specific; the
  kind alone ("tests", "scripts", "reports") is general.
- **The cognitive level of "mendukung":** the readings above take the verb
  out of the review candidates; the verb table itself is not changed here (a
  changed row is a new version of the table, and the table awaits the
  experts' review). Phrases with "support" inside other families still count
  as C3 in a family's level split: known, not repaired.
- **Run v14 (the chain with these readings): not made.** The first attempt
  stopped with "not enough memory" (2.9 GB of 16 GB free: the researcher's
  other programs were using the rest; the chain needs about 3.5 GB); the
  second was stopped at the researcher's request ("can you pause? i cannot
  close blender … because i'm rendering"); the third (2026-11-27, 23:17, with
  3.3 GB free at the start) ended in a segmentation fault while the phrases were
  being embedded for the grouping, after the sentence filter and the extractor
  had run (400,592 evidence units, as in v13). No file of v14 exists. **The
  fourth attempt succeeded on 2026-11-28: see EXP-048.** The
  chain needs about 3.5 GB of free memory at its peak, and more room than that
  to start safely. To do when
  the computer is free: `python -m competency.pipeline e0 --all --tag
  e0_pool_all_v14`, then take the statements of v13 over without a call
  (`--carry-from`), build draft 11, and add the numbers here.
- **Limits:** the three readings were written from nine examples of one
  reader and have not been checked on a sample; "support" is held back as a
  whole, including work some would call specific ("Support production
  systems"); the lists of verbs and nouns are the developer's.
- **Files:** `DATA/competency/runs/e0_pool_all_v13/formulated.json` (514
  accepted), `formulated_before_exp047.json`, `formulated_recheck_v47.json`,
  the logs; `competency/formulate.py`, `tests/test_formulate.py`.

---

## EXP-048 — Run v14 (the researcher's reading of draft 10 applied), draft 11, and a blind review of the readings of "too general"

- **Date / status:** 2026-11-28 · ENGINEERING run (no paid call), then a
  DEVELOPMENT review by Claude subagents (not experts). Continues EXP-047.
- **Run v14:** `python -m competency.pipeline e0 --all --tag e0_pool_all_v14`,
  started 04:21, chain time 605 s, on the 18,667 postings collected so far.
  Versions: `e0-rules-v3`, lexicon v2, `zoning-v2`, `grouping-v2.4`,
  `verb-knowledge-v2`, `deterministic-v2.1`, `contract-v2`; the "too general"
  reading of `formulate.too_general` with the four switches of EXP-047 on
  (`participation_verb_names_no_work`, `application_verb_needs_an_object`,
  `placeholder_noun_is_always_general`, `bare_kind_of_product_is_general`) and
  `domain_names_an_empty_object` on. Output: `DATA/competency/runs/e0_pool_all_v14/`.
- **Memory (why it took four attempts):** the three earlier attempts died for
  lack of memory (EXP-047). The fourth ran after the researcher closed Chrome
  (6.9 GB of physical memory free at the start). What limits a run on this
  computer is the commit limit: 25.8 GB, with a fixed page file of 9.5 GB, of
  which background programs hold much (an audio service about 2.0 GB, the NVIDIA
  overlay 1.7 GB, an ASUS service 1.1 GB, OneDrive 0.7 GB, measured at 04:23).
  A system-managed page file would remove the limit; that is the researcher's
  choice.

| | v13 | v14 |
|---|---|---|
| Families (sahih / perlu dipecah / support-process) | 610 (486 / 111 / 13) | the same 610, the same ids |
| Competencies / review candidates | 974 / 532 | 974 / 470 |
| Statements too general (rule statement, with the qualifiers the postings offer) | 76 | 167 |
| ... held back for that alone (blocker `statement_too_general`) | 54 (5,146 postings) | 116 (8,150 postings) |
| ... of them by reading: activity noun without object / general object / participation verb / bare kind of product / "apply" + one word | 6 / 48 / – / – / – | 6 (2,633) / 67 (3,386) / 35 (1,704) / 6 (273) / 2 (154) |
| Other blockers: under 5 postings / no okupasi / names no work / fragment / grounding | 209 / 183 / 31 / 12 / 9 | the same |
| Review candidates by level C2 / C3 / C4 / C5 / C6 | 1 / 207 / 39 / 92 / 193 | 1 / 163 / 36 / 89 / 181 |
| Demand of the review candidates (postings, summed) | 36,284 | 33,280 |
| Equal rule statements on one level among the candidates | 5 statements, 11 candidates | the same |

- **Against v13 (`robustness compare`, `e0_pool_all_v14/robustness_v13_vs_v14.json`):**
  every one of v13's 532 candidates is found (the competencies are the same),
  88.4% of them still as candidates (470); top-25 / 50 / 100 overlap 0.96 /
  0.90 / 0.88; Spearman of the shares of the 470 candidate pairs 1.00. Only the
  status of 62 competencies changed: all 62 moved to the general duties.
- **Statements carried over, at no cost:** `python -m competency.formulate --run
  …/e0_pool_all_v14 --all --out formulated --carry-from …/e0_pool_all_v13
  --carry-refused --max-usd 0.0001 --mark-max-usd 0.0001 --confirm-max-usd
  0.0001` (the tool refuses a cap of 0; every call is priced at its worst case
  before it is sent, and no call costs less than $0.0001, so none could be
  sent). 470 entries carried, 0 calls, $0. 454 accepted, 16 refused (v13's 18,
  less "Support testing" and "Develop AI/ML solutions", now general duties).
  Marks on the accepted: mixed family 32, not work 30, same statement 7, too
  general 12, repeated sentence 3. Writer-rules fingerprint of this run (after
  the correction of EXP-047) `8dc8aac7d9dfd6c0`; the carried entries keep their
  own (`1a5b3282a961e0e8` 438, `1b996d76df089477` 32).
- **Written statements marked too general:** 5 newly, by the new readings
  ("Merancang tests" 129 postings, "Mengembangkan solusi e-commerce" 12,
  "Mendukung compliance" 11, "Mengembangkan solusi data berbasis cloud" 9,
  "Mengembangkan solusi jaringan hiperskala pusat data" 8), and 7 already in
  v13. Two of the old ones look wrong to the developer: "Melakukan pemrograman
  sistem" (44; systems programming is a specific discipline) and
  "Mengembangkan situs web" (8; the area check does not see "web" inside the
  rule statement's one word "websites"). Not repaired yet.
- **Draft profile `2026-0-draf11`** (`competency.profile.build`, previous
  draft 10; `DATA/competency/profiles/drafts/2026-0-draf11/`): 974
  competencies, 470 review candidates, 454 with a written statement, 429 shown
  in the default list (41 hidden by a mark), 127 general duties listed under
  "Tugas umum yang banyak diminta" (8,566 postings: the 116 held back and 11
  candidates whose written statement is marked too general), led by Perform
  programming 2,421, Support testing 404, Support integrations 357, Develop
  solutions 335, Design data solutions 265. The framework summary shows the
  comparison with v13. The public dashboard was left closed (the researcher
  closed it on 2026-11-23); to open it: `.venv-ml\Scripts\streamlit.exe run
  dashboard_v3/public.py --server.port 8511 --server.address 127.0.0.1`, then
  http://127.0.0.1:8511.
- **Cost of this part:** $0.

### The blind review of the readings: results

- **Run:** workflow `wf_0fbf0f01-47c` (script, brief, pack builder and scorer in
  `docs/experiments/review_briefs/`: `general_duty_review_workflow.js`,
  `general_duty_reviewers.md`, `general_duty_pack.py`, `score_general_review.py`).
  It was stopped twice by the subscription's 5-hour usage limit (first reviewer B
  of chunks 2 and 3 and the adjudicator, then the adjudicator again) and resumed
  each time after the reset with the finished agents taken from the cache; it
  ended at about 19:30. Subagent tokens of the three attempts: 993,729 +
  341,103 + 92,271 = 1,427,103 (subscription usage; no money).
- **Agreement:** the two reviewers gave the same label to 168 of the 177 items
  (95%; Cohen's kappa 0.88 over the four labels, 0.87 for "general duty or
  not"). The adjudicator settled the other 9: 7 general duties, 2 competencies.

| Final label | Held back (116) | Kept, sampled (61 of 470) |
|---|---|---|
| general duty | 101 | 30 (1,007 of the sample's 3,681 postings) |
| not work | 5 | 1 |
| competency | 10 (240 of their 8,150 postings) | 30 |

| Held back, by the reading that held it back | general duty | not work | competency |
|---|---|---|---|
| participation verb (support) | 31 | 4 | 0 |
| general or placeholder object | 57 | 0 | 10 |
| bare kind of work product | 6 | 0 | 0 |
| activity noun without object | 6 | 0 | 0 |
| "apply" with a one-word object | 1 | 1 | 0 |

- **Held back, but competencies by the reviewers (10):** Develop enterprise
  applications (92 postings), Develop Salesforce solutions (37), Perform secure
  software development (35), Implement data storage solutions (18), Analyse
  business needs and translate them into technical solutions (13), Design data
  storage solutions (12), Design business intelligence solutions (12,
  adjudicated), Build payment solutions (10), Optimize data warehouse solutions
  (6), Implement payment solutions (5). Their reason: the postings mean one kind
  of system (payment, data storage, data warehouse, the Salesforce platform,
  business intelligence); "enterprise" names a kind of application; "secure" is
  a quality. Her "solusi AI/ML" stays general because its postings mean several
  different works. All 35 "support" items were confirmed, and in none of them
  could either reviewer read a cognitive level.
- **Kept, but general duties by the reviewers (30):** among them Test
  integrations (443), Design business applications (86), Build capabilities
  (62), Optimize data systems (49), Design experiments (31), Facilitate
  workshops (27), Apply software engineering best practices (27), Implement
  corrective actions (24), Improve deployment (23), Test cloud-native
  applications (23), Implement architectures (23), Analyse systems (18). Their
  reasons fall into four kinds: (a) a catch-all object the rules do not list
  (capabilities, templates, fixes, corrective actions, validation, compliance,
  graphics, data systems, data infrastructure); (b) an object that is a property
  or an outcome (code quality, performance, "improve deployment"); (c) a bundle
  or a whole field (software engineering best practices, analytics, data
  strategy, business applications); (d) the rule statement dropped the
  qualifier most postings give ("architectures" are microservices
  architectures, "services" back-end services, "desain" UI/UX design).
- **What it would mean for the list:** weighted by the size of each level, about
  242 of the 470 candidates (51%) would be general duties by these reviewers;
  weighted by demand within the sample, 27% of the postings. A rough estimate
  from 61 items, and from reviewers who extend her examples by analogy: they
  called "Test integrations" (443 postings, written "Melaksanakan pengujian
  integrasi program") a general duty by analogy with her "melakukan SIT".
- **One more specific work behind a general duty:** both reviewers named the
  same more specific work for 18 held-back items (988 postings), for example
  "Support integrations" (357): integrating applications with other systems
  through APIs; "Support deployment" (224): deploying applications to servers or
  the cloud; "Maintain reports" (90): building and maintaining BI reports and
  dashboards; "Write tests" (39): writing automated unit tests; "Support data
  migration" (31): migrating data; and for 7 kept items ("Implement
  architectures": microservices architecture; "Optimize services": back-end
  services; "Membuat desain": UI/UX design).
- **Reading:** the readings hold back almost only what the reviewers also call
  general duties (106 of 116, 91%; all 35 "support" items); their errors are in
  the placeholder reading, where a domain names one kind of system. But they
  catch only part of what the reviewers call too general: by the reviewers'
  extension of her examples, about half of the remaining candidates still are.
  Whether that extension is hers is a question for her, not a repair.
- **Asked of the researcher (2026-11-28):** (1) is "solusi" with a domain that
  names one kind of system (payment, data storage, Salesforce) a competency, as
  the reviewers say; (2) does she agree with the reviewers on a short list of
  kept items they call general duties; (3) should a general duty be rewritten to
  the more specific work most of its own postings name (from their phrases, as
  the tool-area rule does from tools)? No rule was changed after the review.
- **Limits:** the reviewers are language models, not experts, and were given her
  examples, so they apply her standard as they understand it; 8 evidence
  sentences per item; one sample; the estimate for the whole list rests on 61
  items.
- **Cost of this entry:** $0.
- **Files:** `DATA/competency/runs/e0_pool_all_v14/review_general/` (packs,
  key, `result.json`, `scores.json`; local, they quote postings).

---

## EXP-049 — The researcher's answers to the review of EXP-048: general duties rewritten to the work their postings name, and her calibration of "too general"

- **Date / status:** 2026-11-28 (evening) to 2026-12-02 · DEVELOPMENT (rules
  built and tested, measured on the stored data of run v14 without any call),
  then ENGINEERING runs v15 (a fault, superseded) and v16, the statements of v16
  (a small paid call), draft profile 12, and a blind check of the rewritten
  statements by Claude subagents (not experts).
- **Her answers (2026-11-28), to the kept items the reviewers had called too
  general:** "Melaksanakan pengujian integrasi" (integration testing) -> no;
  "Merancang eksperimen" -> maybe yes; "Meningkatkan kualitas kode" -> no;
  "Menerapkan best practices rekayasa perangkat lunak" -> no;
  "Mengimplementasikan arsitektur" -> maybe yes; "Membangun capabilities" -> yes.
  And: "Should a general duty be rewritten to the specific work most of its own
  postings name? -> YES".
- **Reading of her calibration:** her standard is narrower than the reviewers'.
  Of their four kinds of "still too general" (EXP-048), she confirms the
  catch-all object ("capabilities"), leans to a bare kind of work product
  ("experiments", like her "tests") and a bare category ("architecture", like a
  bare "aplikasi"), and rejects an object that is a property or outcome ("code
  quality") and a bundle ("best practices"). Integration testing names a kind
  of test, as "unit tests" did (2026-11-27). The reviewers' estimate that about
  half of the candidates are still too general is therefore not hers; no rule
  for properties, outcomes or bundles was made.

### What was built (each a switch; all off = run v14)

| Part | Version, switch | Rule in one sentence |
|---|---|---|
| Structure reader | `verb-knowledge-v2.1`, `merge_modifier_variants` | Spelling variants of a modifier count as one when the reader decides whether the shared object takes it (one spelling per word through `grouping._norm_word`: area suffixes such as -based or -powered, hyphens and plurals; English only); the form shown is the one most written |
| Rule statement | `deterministic-v2.2`, `participation_verb_gives_way` | A statement built on a verb that only says one takes part (support, assist, help, participate, contribute and their Indonesian forms) takes, when at least half of the part's postings use it, the verb that names specific work by itself (`grouping.SPECIFIC_WORK_VERBS`, on the part's level) with the object most written with it; else, when its object is a noun of an activity on the part's level, the verb is read as a light verb; otherwise it stays and is held back as a general duty |
| "Too general" word lists | (formulate) | "capability", "capabilities", "kapabilitas": empty placeholder nouns (her "yes"); "experiment(s)", "eksperimen": a bare kind of work product (her "maybe yes"); "architecture(s)", "arsitektur": a category noun, general when bare, specific with a modifier or a quality the postings ask for (her "maybe yes") |

- The guard on the participation rule is the developer's: a plain majority verb
  would have made "Support customers" into "Deliver customers"; only a verb that
  names specific work by itself may stand in, and the level must not change.
- **Tests:** `test_competency` 86/86, `test_formulate` 48/48,
  `test_grouping_split_merge` 37/37; registry regenerated (103 entries, 43
  starting values).

### Measured on v14's stored data (estimates; the run itself may differ a little)

- **Spelling variants merged:** 12 statements would name the modifier most of
  their postings write, among them "Build applications" (58 postings, a general
  duty) -> "Build LLM-powered applications"; "Design architectures" (39) and
  "Implement architectures" (23) -> microservices architectures; "Troubleshoot
  issues" (19) -> data issues; "Build applications" (12, C6) -> frontend
  applications; "Optimize applications" (9) -> LLM-based applications;
  "Troubleshoot applications" (6) -> web applications.
- **"Support" gives way:** of the 56 statements on a participation verb, 4 would
  take a majority verb (the guard leaves 2: "Support integrations" (357) ->
  "Integrate systems", 199 postings integrate; "Support deployment" (224) ->
  "Deploy applications", 122 deploy) and 6 an activity noun on the level
  ("Support data migration" (31) -> "Perform data migration"; "Support incident
  management" (9) -> "Perform incident management"; "Support integration" (11);
  "Support implementation", "Support delivery" and "Support management", which
  the bare-activity reading then still holds back as too general). "Support
  testing" (404; testing is on another level), "Support analytics", "Support
  SIT", "Support design" and the rest stay general duties, as her examples of
  2026-11-23 want. The reviewers of EXP-048 had named a more specific work for
  18 held-back items; the rules reach 5 of them ("Support integrations",
  "Support deployment", "Support data migration", "Support incident
  management", "Build applications").
- **Cost:** $0.

### Run v15 (2026-11-28, finished 19:54): a fault, superseded, not to be cited

- `python -m competency.pipeline e0 --all --tag e0_pool_all_v15` (no paid call),
  on the 18,667 postings collected so far, with the rules above. 974
  competencies, 469 review candidates, 117 held back only for being too general
  (7,646 postings). 29 rule statements differed from v14.
- **The fault:** when the spellings of a modifier were merged, a quality
  adjective was treated as a modifier like any other, so the object took a
  quality word the postings use to say how well, against the rule of structure
  v2 that a quality never lengthens an object (EXP-038). 8 of the 29 changed
  statements came from it: "Deliver software" (66 postings) became "Deliver
  high-quality software", "Deliver features" (46) "Deliver high-quality
  features", "Deliver solutions" (36) "Deliver high-quality solutions",
  "Implement storage" (9) "Implement high-performance storage", "Deliver Linux"
  (5) "Deliver high-performing Linux", "Research system architectures" (3)
  "Research large-scale system architectures", "Develop software" (3) "Develop
  high-quality software", and "Build applications" (12, C6) "Build frontend
  applications" (the frontend part of family h0431; see v16).
- **Repair (2026-11-28/29, free):** `structure._gram` leaves a quality adjective
  as it is when it merges spellings, so it can never join the object whatever
  its spelling; `test_spelling_variants_of_a_modifier_count_as_one_for_the_object`
  holds the v15 case ("high-quality software" stays "software"). The version
  name `verb-knowledge-v2.1` was kept, because nothing of v15 was used: the
  repair completes the rule before its first use. v15's output stays on disk
  (`DATA/competency/runs/e0_pool_all_v15/`) as the record of the fault.

### Run v16 (2026-11-29, finished 00:30): the rules of EXP-049 applied

- `python -m competency.pipeline e0 --all --tag e0_pool_all_v16` (no paid call).
  Versions: `e0-rules-v3`, lexicon v2, `zoning-v2`, `grouping-v2.4`,
  `verb-knowledge-v2.1` (`merge_modifier_variants` on, with the repair above),
  `deterministic-v2.2` (`participation_verb_gives_way` on), `contract-v2`, the
  "too general" readings of EXP-047 with the word lists of EXP-049. The chain
  merged 71 families that gave the same statement on the same level (v15: 70);
  the frontend part of family h0431 ("Build applications", 12 postings, a review
  candidate, and "Evaluate frontend systems", 3) is no longer separate, most
  likely one of those merges (not traced further). Output:
  `DATA/competency/runs/e0_pool_all_v16/`.

| | v14 | v16 |
|---|---|---|
| Families (sahih / perlu dipecah / support-process) | 610 (486 / 111 / 13) | the same 610 |
| Competencies / review candidates / exploratory | 974 / 470 / 504 | 972 / 468 / 504 |
| Statements too general (rule statement, with the qualifiers offered) | 167 | 175 |
| ... held back for that alone | 116 (8,150 postings) | 117 (7,646 postings) |
| Review candidates by level C2 / C3 / C4 / C5 / C6 | 1 / 163 / 36 / 89 / 181 | 1 / 167 / 36 / 87 / 177 |
| Demand of the review candidates (postings, summed) | 33,280 | 33,772 |

- **What the rules changed (v16 against v14, same competency ids):** 21 rule
  statements. Seven general duties became review candidates: "Support
  integrations" (357) -> "Integrate systems", "Support deployment" (224) ->
  "Deploy applications", "Build applications" (58, C6) -> "Develop LLM-powered
  applications", "Support data migration" (31) -> "Perform data migration",
  "Deliver features" (12) -> "Deliver customer-facing features", "Support
  integration" (11) -> "Perform integration", "Support incident management" (9)
  -> "Perform incident management". Eight candidates were moved to the general
  duties by the word lists of her calibration: "Build capabilities" (62 and 10),
  "Define architecture" (51), "Design experiments" (31), "Implement
  capabilities" (15), "Execute experiments" (13), "Improve architecture" (10),
  "Improve capabilities" (6). Candidates whose statement now names the modifier
  most postings write: "Design architectures" (39) -> "Design microservices
  architectures", "Implement architectures" (23) -> "Implement microservices
  architecture", "Design data platforms" (9) -> "Design cloud-native data
  platforms", "Optimize applications" (9) -> "Optimize LLM-based applications",
  "Troubleshoot applications" (6) -> "Troubleshoot web applications". Three
  general duties were rewritten and stay held back as bare activities ("Support
  implementation" (22) -> "Perform implementation", "Support delivery" (12) ->
  "Perform delivery", "Support management" (6) -> "Perform management").
- **Changes the developer did not intend (seen on reading the list, before the
  blind check):** "Test cloud-native applications" (23, C5) became "Optimize
  cloud-native applications": with the merged spellings the object is now
  "cloud-native applications", shared by only 4 of the 23 postings, and the verb
  most written with it is "optimize" (7 postings, against 6 "test"); "Maintain
  architectures" (6, C3) became "Secure cloud architecture", where "secure" (2
  postings) was read as the verb; "Define data strategy" (13, C6) became "Develop
  data strategy" (develop 7 postings, define 5).
- **Against v14 (`robustness compare`,
  `e0_pool_all_v16/robustness_v14_vs_v16.json`):** 469 of v14's 470 candidates
  are found (99.8%), 461 still as candidates (98.1%); top-25 / 50 / 100 overlap
  0.96 / 0.96 / 0.97; Spearman of the shares of the 461 candidate pairs 1.00.
- **Statements (2026-11-29, 05:21–05:29):** `python -m competency.formulate --run
  …/e0_pool_all_v16 --all --out formulated --carry-from …/e0_pool_all_v14
  --carry-refused --max-usd 0.40 --mark-max-usd 0.08 --confirm-max-usd 0.02`.
  448 carried from v14 (0 with changed evidence), 20 written anew by the writer
  (GPT-5.4 mini) with marks by Qwen 3.8 Flash and the second-model check of
  "same as SKKNI" by Qwen 3.8 Flash; not stopped by a cap. 451 accepted, 17
  refused (2 of the 20 new ones: "Develop cloud-native applications" (210, C6;
  marked mixed family) and "Secure cloud architecture" (6; the writer's English
  line added the quality "secure")). Refusals on the way, by kind: SKKNI fill-in
  6, English word 3, another verb from the postings 2, adds a standard 2, adds a
  quality 2, object replaced 1. Marks on the accepted: mixed family 31, not work
  27, same statement 7 (3 statements), too general 15, repeated sentence 3.
  Writer-rules fingerprint of this run `0c2448a7dd3eaba1` (20 entries); the
  carried entries keep their own (`1a5b3282a961e0e8` 418, `1b996d76df089477`
  30).
- **New statements, as written:** "Mengintegrasikan sistem sesuai prinsip REST"
  (357), "Melakukan deployment aplikasi" (224), "Mengembangkan aplikasi berbasis
  LLM" (58), "Merancang arsitektur microservices yang skalabel sesuai prinsip
  REST" (39), "Melakukan migrasi data" (31), "Mengimplementasikan arsitektur
  microservices" (23), "Mengoptimalkan aplikasi cloud-native" (23, marked mixed
  family), "Mendefinisikan strategi data" (13), "Menerapkan fitur yang berhadapan
  langsung dengan pelanggan" (12, marked mixed family), "Mengoptimalkan aplikasi
  berbasis LLM" (9), "Melakukan troubleshooting aplikasi web" (6), and others.
- **A fault of the writer:** for two of the rewritten general duties the writer
  went back to the verb the rule had replaced: "Perform integration" was written
  "Mendukung integrasi data" (11) and "Perform incident management" "Mendukung
  pengelolaan insiden" (9). The written-statement check marks both too general,
  so the dashboard lists them with the general duties; the rule statement and
  the written statement therefore disagree on these two. Not repaired yet (the
  blind check below was run first).
- **Draft profile `2026-0-draf12`** (`competency.profile.build`, previous draft
  11, built 2026-12-02; `DATA/competency/profiles/drafts/2026-0-draf12/`): 972
  competencies, 468 review candidates, 451 with a written statement, 427 shown
  in the default list (41 hidden by a mark), 131 general duties listed under
  "Tugas umum yang banyak diminta" (8,108 postings: the 117 held back and 14
  candidates whose written statement is marked too general), led by Perform
  programming 2,421, Support testing 404, Develop solutions 335, Design data
  solutions 265, Design solutions 225, Implement solutions 217. Change log
  against draft 11: 7 rose, 8 fell, 0 entered, 2 left. Among the written
  statements now marked too general: "Meningkatkan arsitektur sistem" (30) and
  "Mendefinisikan dan mendesain arsitektur sistem" (5), by the new
  "architecture" list; whether "arsitektur sistem" is the bare category she
  meant is open.
- **Cost:** $0.1105, provider-reported (writer $0.0850 in 31 calls, marker
  $0.0250 in 28, second model $0.0006 in 2); the tool's upper estimate $0.1356.
  Of the $9 the researcher approved for this work, $4.17 is spent.
- **Interruption:** the laptop was reset between 2026-11-29 and 2026-12-02. The
  repository, the data, both virtual environments and the backup bundle on D:
  survived; Git was reinstalled by the researcher (same last commit, same 51
  uncommitted changes); the two logon tasks of the annotation stack were lost
  (they were in dry-run mode; the pilot has not started).

### The blind check of the rewritten statements (2026-12-02)

- **Run:** workflow `wf_faeb2152-c67` (brief, pack builder, workflow script and
  scorer in `docs/experiments/review_briefs/`: `rewrite_reviewers.md`,
  `rewrite_pack.py`, `rewrite_review_workflow.js`, `score_rewrite_review.py`).
  44 items (seed 20261128): every competency of v16 whose rule statement or
  status the rules changed and that is a review candidate or held back as too
  general (15 rewritten candidates, 3 rewritten and still held back, 8 newly held
  back), and 18 unchanged controls (12 candidates, 6 held back), shuffled and
  numbered so that nothing told an item's kind. Two reviewers and an adjudicator,
  all Claude Opus 5.5 at the highest reasoning effort (the researcher's
  instruction of 2026-12-02); 337,909 subagent tokens (subscription usage, no
  money); 13.7 minutes.
- **Agreement:** the same label on all 44 items (Cohen's kappa 1.00); the same
  faithfulness answer on 42 (95.5%, kappa 0.90). The adjudicator settled the two
  faithfulness differences ("Automate build" and "Implement solutions": partly,
  because each keeps one member of a list). Two instances of one model agree
  more than two different models did in EXP-048 (95% of labels, kappa 0.88); the
  agreement here is therefore weaker evidence of a clear standard.

| Kind of item | n | Final label | Faithful (yes / partly / no) | What the rules meant, met |
|---|---|---|---|---|
| Rewritten, now a review candidate | 15 | competency 13, general duty 2 | 11 / 4 / 0 | 11 (faithful and a competency) |
| Rewritten, still held back | 3 | general duty 3 | 0 / 3 / 0 | 3 |
| Newly held back (calibration word lists) | 8 | general duty 7, not work 1 | 7 / 1 / 0 | 8 out of the list (7 as general duties) |
| Control: unchanged candidate | 12 | competency 8, general duty 2, not work 2 | 8 / 4 / 0 | 6 |
| Control: unchanged general duty | 6 | general duty 5, not work 1 | 2 / 4 / 0 | 5 |

- **Right:** "Integrate systems" (357), "Deploy applications" (224), "Develop
  LLM-powered applications" (58), "Design microservices architectures" (39),
  "Perform data migration" (31), "Implement microservices architecture" (23),
  "Develop data strategy" (13), "Perform incident management" (9), "Design
  cloud-native data platforms" (9), "Optimize LLM-based applications" (9),
  "Troubleshoot web applications" (6): faithful and competencies by both.
  Every item moved out by her calibration words is out rightly; one of the two
  "Build capabilities" (10) is team mentoring, not work.
- **Wrong (rewritten, kept, called general duties):** "Perform integration" (11;
  the postings mean data, system or monitoring integration, and the bare noun
  names none) and "Deliver customer-facing features" (12; about half the phrases
  are customer-support and customer-experience text; "customer-facing" names an
  audience, not an area). **Kept but only partly faithful:** "Secure cloud
  architecture" (6; "secure" is the verb in one phrase and an adjective in a list
  of qualities in another, while most phrases define, design or maintain cloud
  architectures) and "Optimize cloud-native applications" (23; the part mixes
  optimising, evaluating and testing cloud services, and only 4 postings name
  cloud-native applications).
- **The reviewers' patterns (both):** rewriting "support X" as "Perform X" is
  right when X names what is worked on (data migration, incident management) and
  wrong when X stands alone (integration, delivery, implementation, management),
  because "to support delivery" is usually the purpose of another task; faithful
  but partial statements come from a defining modifier dropped ("sales cycle" ->
  "cycle"), a list cut at its first member ("build, test and deployment" ->
  "build"), or a second object of a coordination taken as the object ("analyse
  data and produce reports" -> "Analyse reports"); employer text still reaches
  the candidates ("Maintain workplace", 17; "Build next evolution", 22; both
  controls); families still carry some non-IT postings (food safety,
  manufacturing). For bare "experiments" and "architecture" they followed her
  "maybe yes" but noted that the postings often name the kind (A/B tests, ML
  evaluation; application or software architecture).
- **Baseline from the controls:** of 12 unchanged review candidates, 8 are
  competencies by these reviewers (2 not work, 2 general duties: "Build stack",
  "Improve design"). One sample; a rough figure.
- **Limits:** the reviewers are one language model, not experts, given her
  examples; 8 evidence sentences per item; 44 items.
- **Files:** `DATA/competency/runs/e0_pool_all_v16/review_rewrite/` (pack, key,
  `blind/` copy, `result.json`, `scores.json`; local, they quote postings).

### Repairs after the blind check, and their adversarial checks (2026-12-02)

- **First version (afternoon):** (1) the light verb stands in for a participation
  verb only when the object has two words or more; (2) a written statement may not
  open with a participation verb when its rule statement does not, and the writer is
  not offered one. Tests passed (formulate 49/49, competency 87/87, grouping 37/37).
  Measured on v16's stored data: 4 rule statements change ("Perform integration",
  "Perform implementation", "Perform delivery", "Perform management" go back to
  "Support ..."), of which only "Perform integration" (11) changes status (to a
  general duty); 3 written statements would be refused.
- **First adversarial round** (workflow `wf_64391376-d8f`, two Claude Opus 5.5
  reviewers at the highest effort, one on the code and one on the method;
  read-only; 512,266 subagent tokens): both called the writer repair BLOCKING. The
  v16 writer log shows the cause was the checker, not the writer: the writer first
  wrote "Melakukan integrasi" and "Melakukan pengelolaan insiden", the checker
  refused both because neither "perform" nor "manage" is among the postings' verbs,
  and only then did the writer answer "Mendukung ...". The first repair removed
  "support" without adding the rule statement's own verbs, so on the real profile
  (support 6, implement 3 postings) it would have forced the minority verb
  "implement", and where no other verb exists it switched the verb check off. Its
  test passed for the wrong reason (a one-verb fixture). Should-fix findings: the
  two-word test counted articles, adjectives, manner words and general nouns ("the
  implementation", "timely delivery", "system implementation"), read no object after
  "of", and on the path where a phrase keeps its own verb counted that verb ("Perform
  support delivery"); a light verb could set the level on a part without one, against
  her rule of 2026-11-20; "Melakukan dukungan ..." escaped both readings; the writer
  rule would also lift "Maintain compliance" (3 of 11 postings maintain, 7 support)
  out of the general duties by a minority verb; the new refusal kind was not in the
  recheck report; the participation word list was not in the writer-rules fingerprint;
  nothing in the run report counted the rule; the change was not yet logged.
- **Revised repairs (each a switch, all off = v16):** `deterministic-v2.3` with
  `light_verb_needs_a_named_object` (a word names what is worked on only when it is a
  content word that is not an article, an adjective or manner word, a vague or plain
  modifier, a general, empty or placeholder noun of `formulate`, nor another activity;
  the activity is read before "of" in English and first in Indonesian, where a "yang"
  clause is a quality; the phrase's own verb is no word of the object) and
  `light_verb_never_sets_the_level`; the statement records the verb that gave way
  (`gave_way_from`) and every declined light verb in its notes; the run report counts
  the rule (`participation_verbs`). `formulate`: `writer_keeps_the_rule_s_work` now
  holds only where a participation verb gave way; the writer is given the rule
  statement's own verbs first ("perform", "manage"), then the postings' other main
  verbs without participation verbs; a participation verb is refused when read as the
  first word or through its noun; the too-general reading of a written statement also
  reads "support" said as a noun behind a light verb ("Melakukan dukungan ..."), not
  a service ("Memberikan dukungan teknis"); the participation word list is part of the
  writer-rules fingerprint; the input fingerprint of the gave-way competencies adds
  their rule verbs, so those are written again. Generic nouns ("system", "project")
  do not count as naming the object: the developer's registered reading, put to the
  researcher.
- **Tests:** `test_competency` 87/87, `test_formulate` 49/49 (both rewritten on the
  real shapes: support 6 / implement 3, the "Maintain compliance" shape, the phrase
  that keeps its own verb), `test_grouping_split_merge` 37/37, `test_config_registry`
  5/5 (registry regenerated, 103 entries), `test_dashboard_v3` 13/13,
  `test_robustness` 7/7, `test_zoning` 20/20, `test_skkni` 27/27, `test_fivetag`
  85/85, `test_public_repo_hygiene` 2/2.
- **Expected effect on the next run (from v16's stored data):** the same 4 rule
  statements change and "Perform integration" becomes a general duty; "Mendukung
  compliance" stays as written and stays listed with the general duties. (What is
  written again was corrected after round two; see below.)
- **Second adversarial round** (workflow `wf_5ba6fdae-8b3`, 2026-12-03; stopped
  twice by the usage limit; on the researcher's word of 2026-12-03 "switch to fable
  high to even out usage" both reviewers ran on Claude Fable 5.2 at high effort, not
  Opus as in round one): both verdicts "sound with fixes", no blocking finding; the
  two blocking findings of round one are resolved. New findings, all without effect
  on v16's stored data: (code) giving the checker the light verb "perform" switched
  on its light-verb exemption, so "Melakukan koordinasi migrasi data" was accepted
  for "Perform data migration"; the fingerprint addition ignored the switch and
  would have paid again for three stored statements that pass today's checker;
  joiners other than "and" ("&", "/"), numbers and possessives counted as naming
  the object; a second verb of a phrase survived the strip ("Perform and maintain
  integration"); the level note was written too early. (method) "another activity
  never names the object" declined "integration testing", against her call of
  2026-11-28; a general noun never naming the object contradicted the standing
  reading that a verb of specific work with a category object is a competency
  ("Deploy applications" but not "application deployment"); Indonesian adjectives
  and demonstratives counted as naming; "Melakukan dukungan produksi" (support as a
  service) was marked as taking part.
- **Third revision (2026-12-03, each still behind the same switches):** the checker
  is held to the verbs read in the rule statement ("manage"), not to its light verb,
  which only the writer is shown; the input fingerprint is unchanged, so carry-over
  decides by the recheck (a stored statement that passes is kept, "Mendukung ..." is
  written again); the object test reads a noun of an activity directly at the head
  as its kind ("integration testing", "configuration management") and two activities
  joined by a joiner or separator as a coordination; a general noun names the object
  only with an activity whose verb names specific work (`formulate.SPECIFIC_VERBS`,
  `grouping.SPECIFIC_WORK_VERBS`: "application deployment", "system integration";
  not "system implementation", "project delivery"); the activity is read before any
  of nine prepositions; word lists `named-object-words-v1` (joiners, spaced
  compounds, manner words, Indonesian demonstratives and plain adjectives; an open
  list: a word it lacks counts as naming the object); a verb run at the start of a
  kept phrase is no part of the object; the level note is written only where a light
  verb could have stood in, and a third decline is noted and counted (the activity is
  on another level than the part); the gave-way note states the object's share; the
  too-general reading takes "dukungan" as taking part only beside another noun of an
  activity. Known cost, registered: an adjective never names the object, also one
  that names a kind ("continuous integration", "automated testing").
- **Tests after the third revision:** `test_competency` 88/88 (a test of the run
  report's counts added), `test_formulate` 49/49, `test_grouping_split_merge`
  37/37, `test_config_registry` 5/5, `test_dashboard_v3` 13/13, `test_robustness`
  7/7, `test_zoning` 20/20, `test_skkni` 27/27, `test_fivetag` 85/85,
  `test_public_repo_hygiene` 2/2, `test_legacy_boundary` 6/6.
- **Expected on the next paid formulation (corrected):** the 17 statements refused
  in v16 are sent to the writer again because the writer rules changed (their
  fingerprint), plus "Mendukung pengelolaan insiden", which fails today's checker:
  about 18 writer jobs, not 4. "Mengintegrasikan sistem sesuai prinsip REST",
  "Melakukan deployment aplikasi" and "Melakukan migrasi data" pass and are carried.
- **Left open, by decision or for the researcher:** "migrasi" and other rows missing
  from the Indonesian noun table (a new table version when added); only "support"
  and "mendukung" of the nine participation verbs are in the verb table, so only
  they can act; six questions for her are in `TODO.md` (general noun with specific
  work; a bare noun of specific work after "support"; must the named object be in
  most postings, where "data migration" has 39% and "incident management" 44%; the
  level of a part whose level comes only from "support"; support as a service;
  adjectives that name a kind). Raw results:
  `DATA/competency/method_scripts_2026-11/reviews_2026-12-02/` (`round2_*`).
- **Cost:** $0 (subscription usage only; round two 400,389 + 229,889 subagent tokens
  on the finished attempts).

### The researcher's answers to the six questions (2026-12-03, evening)

Asked one by one with real examples; her answers:

1. "Mendukung deployment aplikasi", "mendukung integrasi sistem" (a general noun with
   specific work): **a competency** ("Melakukan deployment aplikasi"). The rule as
   built stays.
2. A bare "mendukung deployment" (38 postings), "mendukung monitoring" (7): **a general
   duty.** The rule as built stays.
3. Must most postings name X when "mendukung X" becomes "melakukan X"? "I'm not sure.
   Melakukan migrasi data dan melakukan incident management adalah kompetensi." So **no
   majority condition** is added to the light-verb reading; both stay competencies
   (their objects are named by 39% and 44% of their postings).
4. "Mendukung user acceptance testing" (34 postings; its level came only from
   "mendukung"): **a competency on the level of its activity** ("Melakukan user
   acceptance testing", C5). NOT BUILT YET: today the light verb is declined when the
   activity is on another level than the part (13 statements in run v17).
5. Support as a service ("Support production systems" 115, "Support customers" 59,
   "dukungan TI"): **a general duty**, as built.
6. An adjective that names a kind of work ("continuous integration", "automated
   testing"): **it counts** as naming the object; quality adjectives (cepat, lancar,
   tepat waktu) still do not. NOT BUILT YET: the rule declines every adjective.
7. (Asked with them) Which gold-standard enlargement rule governs: **enlarge, once at
   most, only for a tag the enlargement can lift to 120 test spans; a tag too rare for
   that (probably WORK_BEHAVIOR) is declared support-limited in advance and reported as
   it is.** To be written into the registration draft and registered before the pilot
   is adjudicated; it narrows a registered rule (`PREREG_gold_standard_size.md`), so
   the amendment is dated and says so.

---

## EXP-050 — Ideas for developing the framework, for the researcher's discussion with her promotor

- **Date / status:** 2026-11-28 to 2026-12-02 · DEVELOPMENT (no paid call, no run).
- **Question:** what would make the recommendations more useful, more trustworthy or
  more used by educational institutions (the researcher, 2026-11-29: "the goal is
  clear. Provide educational institutions with data-driven competency
  recommendations")?
- **Method:** workflow `competency-framework-ideas`: four Claude Opus 5.5 generators
  at the highest effort, each from one lens (school and curriculum; data and methods;
  validity and trust; delivery and adoption), read the plan, the handoff, the methods
  document, the to-do list and the code read-only and proposed 8 ideas each (32); a
  critic (same model) checked them against the plan and the rules, merged
  duplicates, rejected 3 and ranked 10. The first run (`wf_b757d7e1-f20`) was stopped
  by the subscription's usage limit before any agent finished (988,318 tokens lost);
  the second (`wf_890e7989-300`, 2026-12-02) finished: 1,531,041 subagent tokens.
- **Numbers the ideas quote, checked by the developer on draft profile
  2026-0-draf12 (run v16):** 0 of 972 records carry their demand interval; the
  profile's delta summary is empty (no curriculum delta in any record); 7 of 972
  competencies (2 of 468 review candidates) have a KKNI level marked confident; 368
  of 468 review candidates have a community-defined okupasi as first match and 175
  an official okupasi in their top three; the profile carries 4,400 sample sentences
  from postings; the coverage thresholds 0.65 / 0.45 are the starting values of
  `competency/coverage.py`, taken over from `curriculum_coverage.py`
  (all-MiniLM-L6-v2); `temporal.aggregate` exists but the prior is not aggregated
  from member skills (open item of EXP-036); EXP-036 measured Spearman 0.727 for the
  persistence weight against 0.831 for the current share alone. A count of employer
  groups the critic quoted could not be confirmed quickly and was left out.
- **From the proposal (Tabel 3.1, 3.15):** the Indonesian corpus target is
  10,000–20,000 unique postings; the interviews with 12 informants were scheduled for
  M1–M2 and were not tracked anywhere in the project (the researcher, 2026-12-02:
  they are in progress and should finish by the end of December 2026; the document
  was updated to say so); the annotation pilot is scheduled for M3–M4.
- **Output:** a Word document for the promotor, in Indonesian,
  `docs/proposal/promotor/Gagasan_Pengembangan_Kerangka_2026-12-02.docx` (local,
  ignored by git): the monthly update cycle (written on 2026-11-28/29), the 10 ranked
  ideas, the 3 set aside, a priority table and 5 questions. The document states that
  AI reviewers gathered the ideas and that the numbers describe the tool, not
  findings. Raw result, the document's source and its builder:
  `DATA/competency/method_scripts_2026-11/reviews_2026-12-02/` (local; also the
  findings of the first adversarial round of EXP-049, `repair_findings.*`).
- **Cost:** $0.

---

## EXP-051 — Audit: is the work built as the approved proposal says, and as agreed since?

- **Date / status:** 2026-12-02 to 2026-12-03 · DEVELOPMENT (a read-only audit by
  Claude subagents, not experts; no run, no paid call).
- **Question (the researcher, 2026-12-02):** "are we sure we are building and
  developing as the proposal propose? plus whatever we have agreed in previous
  discussions?"
- **Method:** workflow `proposal-alignment-audit` (`wf_fff6b1b1-db4`; script kept as
  `proposal_audit_workflow.js`). Three readers (Claude Opus 5.5, highest effort)
  listed 150 commitments of the approved proposal (text extracted from
  `Proposal_Disertasi_04102026_4D_final.docx`), 107 of the implementation plan and
  127 recorded decisions. Seven auditors, one per area (corpus, gold standard,
  extraction, competency, weighting, delivery, evaluation), compared them with the
  code, the run outputs and the log; a sceptic per area tried to refute every claimed
  deviation and listed what the auditor missed; one agent wrote the report. Auditors,
  sceptics and the report ran on Claude Fable 5.2 at high effort (the researcher,
  2026-12-03: "switch to fable high to even out usage"). Stopped twice by the usage
  limit and resumed from the cache. Subagent tokens of the three attempts: 3,442,450
  + 2,796,795 + 2,286,262.
- **Counts:** auditors' findings: aligned 53, not yet due 60, agreed deviation 26,
  deviation without a recorded decision 29, unclear 20, beyond scope 8, behind
  schedule 7. The sceptics confirmed 61 of the 90 disputed findings, changed 29, and
  added 74 commitments the auditors had missed.
- **Overall verdict (the report's):** every stage of the proposal exists as working,
  tested code and nothing has been presented as a finding; most departures rest on
  the researcher's dated decisions. Four things stop a plain yes: (1) the human-data
  side is late or at risk (Define interviews and Gate 1 due M1–M2 not closed; the
  source audit unsigned by the promotor; Aiken's V not computable from the workbook;
  no annotator recruited in M3), while the engineering side is about three months
  ahead; (2) some things differ from the proposal with no recorded decision;
  (3) several promised items are neither built nor tracked; (4) most agreed changes
  were agreed between the researcher and the developer only.
- **Checked by the developer after the audit:** Tabel 3.8 of the proposal gives
  "Korpus valid" as a minimum condition of "kandidat tinjauan";
  `competency/contract.py` gives that status with the corpus-validity fact unset (it
  only lists it under `blockers_to_formal_review`). So under the proposal's own table
  all 468 review candidates of draft 12 would be "eksploratif". Confirmed.
- **Other deviations without a recorded decision (the report's, not re-checked by
  the developer):** all country groups are pooled (43 of 468 candidates have no
  Indonesian posting, 205 fewer than 5); 293 candidates pass the okupasi condition
  only through the community list, and the dashboard does not show which; the domain
  rule admits a posting on its title alone; the gold sample is not stratified by year
  or occupation; the time data are labelled "memadai" although the windows are
  collection rounds; demand shares use the capped pool of 18,667 postings, not the
  85,740 eligible; corpus-layer and gold-sample settings are missing from the
  configuration registry; no competency classes or class-aware ranking (section
  3.6.5); Karier.mu and LinkedIn have no consistent source decision.
- **Promised and neither built nor tracked (the report's):** the WEF future weight
  reaching a competency, Spektrum Keahlian coverage, the demand-theme audit, the
  DACUM worksheet, the a-priori decision matrix, a held-back time window, the Gate 2
  reliability value, the operating model and user guide.
- **Corrections the developer adds:** the Define interviews are in progress and the
  researcher expects them finished by the end of December 2026 (her word of
  2026-12-02); the instrument validation of 2026-11-18 is recorded in the
  assistant's notes as complete (three validators, no revisions), and the audit only
  says it cannot be shown from the files.
- **Output:** `DATA/competency/method_scripts_2026-11/reviews_2026-12-02/`
  (`proposal_audit_report.txt` to read, `proposal_audit_report.json`,
  `proposal_audit_result.json` with every finding and verdict). The report lists 21
  agreed changes the promotors should see in writing, 30 decisions that are the
  researcher's, and 14 next steps.
- **Limits:** language models, not experts; nothing outside the repository could be
  checked (signatures, consent forms, spoken agreements, transcripts); the instrument
  packages were opened only in part; the numbers are those of the ladder of
  2026-11-15, run v16 and draft 12; mixed models across stages.
- **Consequence for the plan:** chain run v17 is held until the researcher has
  decided on the status rule (Tabel 3.8) and on how country groups combine, since
  either changes what a run should produce.
- **Cost:** $0.

### The researcher's decisions on the audit (2026-12-03), and what was built

- **Her answers.** (1) Status rule: she asked for the developer's suggestion (follow
  Tabel 3.8; everything "eksploratif" until she declares the corpus valid, with a
  sub-label for what meets every other condition) and answered "yes, i agree".
  (2) Country groups: "I think it's better to have separate indonesian figures
  because i'm not sure how to set the minimum scientifically". (3) Community okupasi:
  "Yes, but label them as such". (4) A written list of the agreed changes for the
  promotors: "yes". She also reported the same day: "my promotors agreed on
  everything" (her report; no signed record is in the repository yet), asked "can we
  build these promised items?", and said the study now waits for the pilot and the
  interviews.
- **Built (free; each a switch or a new step):**
  `contract-v3`, `ContractConfig.candidate_needs_a_valid_corpus` (on): a competency
  that nothing blocks has the status `eksploratif_menunggu_korpus` ("Eksploratif ·
  memenuhi syarat lain, menunggu korpus valid") until
  `StudyFacts.corpus_valid_for_indonesian_claim` is set by a person; then "kandidat
  tinjauan". `competency.WORKING_STATUSES` is the working list the writer, the
  comparisons and the dashboard's default view follow; off = contract-v2.
  `competency/strata.py` (`strata-v1`): per competency and country group, its
  postings and their share of THAT group's postings in the run with a 95% Wilson
  interval; no minimum, no status depends on it; written as `by_stratum.json` by every
  pool run, carried into the profile with the pooled demand interval (which the
  profile had dropped), shown in the public dashboard (two list columns and a line per
  competency). The okupasi line labels each okupasi "resmi" or "komunitas".
- **Measured on run v16 (`e0_pool_all_v16/by_stratum.json`):** postings per group
  5,667 Indonesia / 5,000 ASEAN / 8,000 OECD (the pool's caps); of the 468
  competencies of the working list 43 have no Indonesian posting, 205 fewer than 5,
  the median is 5. The same numbers as the audit's. All 972 competency counts add up
  to the run's own.
- **Tests:** full sweep of 29 suites, all passing (`test_competency` 89/89 with a
  test of the contract rule and one of the country-group figures;
  `test_dashboard_v3` 13/13; `test_annotation_server` 23/23 under `.venv`); registry
  regenerated, 106 entries.
- **Not yet applied to a run:** chain run v17 (contract-v3, statement rules v2.3,
  country-group figures) waits for free memory (3.5 GB free at 11:50; it needs 5).
- **Run v17 (2026-12-03, 17:10–17:20; ENGINEERING; no paid call in the chain):**
  `python -m competency.pipeline e0 --all --tag e0_pool_all_v17` after a restart of
  the laptop (8.5 GB of commit free), chain time 497 s, on the 18,667 postings
  collected so far. Versions: `e0-rules-v3`, lexicon v2, `zoning-v2`,
  `grouping-v2.4`, `verb-knowledge-v2.1`, `deterministic-v2.3`, `contract-v3`,
  `strata-v1`, `temporal-v2` (no prior passed: weights as before), and the side
  file of `future-v1.1` (draft reference: unchecked rows give no lift, so 0 of 467
  are lifted). 972 competencies: 467 `eksploratif_menunggu_korpus` (the working
  list; no "kandidat tinjauan" exists while the corpus is not declared valid) and
  505 `eksploratif`. Working list by level C2 / C3 / C4 / C5 / C6: 1 / 166 / 36 /
  87 / 177; its demand 33,761 postings summed. Too general 176, held back for that
  alone 118 (7,657 postings).
- **Against v16:** the same 972 ids; 4 rule statements changed, all by the rule that
  a light verb needs a named object: "Perform implementation" (22), "Perform
  delivery" (12) and "Perform management" (6) are "Support ..." again (held back
  before and after), and "Perform integration" (11) is "Support integration" and
  leaves the working list (468 -> 467), as the blind check of EXP-049 asked. The
  run's own count of the participation rule: 2 rewritten to a verb that names the
  work, 2 with a light verb, 52 kept on a participation verb, light verb declined 4
  times for a missing named object and 13 times because the activity is on another
  level than the part. `robustness compare`
  (`e0_pool_all_v17/robustness_v16_vs_v17.json`): every working competency of v16
  found, 99.8% still on the working list, top-25/50/100 overlap 1.00, Spearman 1.00
  on 467 pairs.
- **Country groups (`e0_pool_all_v17/by_stratum.json`):** 5,667 / 5,000 / 8,000
  postings; of the 467, 43 have no Indonesian posting, 204 fewer than 5, median 5.
- **Statements:** carry-over from v16 with caps $0.25 / $0.05 / $0.02: 466 carried,
  1 written anew ("Mendukung pengelolaan insiden" failed today's checker as a verb
  that only takes part and was written "Melakukan incident management", accepted);
  450 accepted, 17 refused (carried as refused); marks on the accepted: mixed family
  31, not work 27, too general 13, same statement 7, repeated sentence 3. Cost:
  $0.0082 provider-reported (writer $0.0047 in 2 calls, marker $0.0036 in 2); the
  tool's estimate $0.0107. The 17 refused entries were not sent again, contrary to
  the expectation written above; why was not traced.
- **Draft profile `2026-0-draf13`** (previous draft 12): 972 competencies, 467 on the
  working list, 450 with a written statement, 428 shown by default, 130 general
  duties listed (8,099 postings). Every record carries the pooled demand interval
  and the figures per country group; okupasi are labelled "resmi" or "komunitas".
  Its change log reports 468 "turun": that is the status rule (contract-v3), not a
  change in the market or in the evidence.
- **Design pass for the promised items:** workflow `design-promised-items`
  (`wf_323ca6f2-41f`, six read-only designers on Claude Fable 5.2 at high effort):
  future weight, Spektrum Keahlian coverage, DACUM worksheet and demand-theme audit,
  competency classes and class-aware ranking, operating model and user guide, and
  the registrations due before the first gold-standard score.

---

## EXP-052 — The future-relevance step (future-v1.1, temporal-v2, priority-v2): built, reviewed, and why it orders nothing yet

- **Date / status:** 2026-12-03 · ENGINEERING (free, local; no paid call, no
  network). First of the items the proposal promises and nothing delivered (EXP-051;
  the researcher, 2026-12-03: "can we build these promised items?").
- **What the proposal commits to (3.3.4, 3.6.5, Tabel 1.2):** a skill the WEF Future
  of Jobs Report lists as rising gives a competency that contains it a higher future
  weight; the weight is matched at skill level and aggregated ("nilai maksimum atau
  rerata berbobot prevalensi"); it orders only inside a status, is traceable to its
  source, and its evidence status is shown. Before this entry every competency had the
  neutral value 0.5, so the weight did nothing.
- **How it was made:** a design pass (workflow `wf_323ca6f2-41f`), then workflow
  `build-future-weight` (`wf_e75985c2-56b`): one implementer, two read-only reviewers
  (code, method), one fixer; all Claude Fable 5.2 at high effort. The first fixer was
  cut off by a network failure mid-edit; the second finished the work. Specs, reports
  and both reviews: `DATA/competency/method_scripts_2026-11/reviews_2026-12-02/`
  (`promised_items_design.*`, `future_weight_build_and_reviews.json`).
- **What exists now:** `competency/future.py` (`future-v1.1`) writes the side file
  `<run>/future_relevance.json` and changes nothing in a run. Member skills of a
  competency: its own hard-skill phrases and knowledge objects, and the tools and
  knowledge terms of the same sentence. A member matches a report skill by exact key,
  by a phrase of two or more whole words, by a compound term inside a key ("ci/cd"),
  or through its O*NET category. Aggregation: the maximum over members named in at
  least 10% of the competency's postings AND in at least 3 postings
  (`min_member_share`, `min_member_postings`, starting values); the mean over all
  member skills is stored beside it. Raise only: a "declining" row is a label. Only
  WEF-cited rows may order; other reports are shown with their name. A competency no
  source lists has no value (never 0.5). Every value names its member, the report
  skill, the source row and the share. `temporal-v2`: a prior per item with its
  source, the three parts of the persistence weight stored (a run without a prior is
  bit-identical to before). `priority-v2` (`delta.priority_order_v2`): status, then
  (1 - lambda) x percentile of the demand share + lambda x lift, lambda 0.25 (starting
  value); beside the old order, never the default. Profile: `future` and `rank_v2` per
  record. Dashboard: three labelled signals per competency (permintaan with country
  groups; arah di korpus, marked eksploratif; relevansi masa depan with its basis) and
  a third order option offered only when the profile carries it. Registry: 117
  entries, 54 starting values.
- **The reference is a DRAFT and therefore orders nothing.**
  `competency/future/external_prior_v1.tsv` holds the 24 rows of the pre-approval
  `future_domains.csv` (12 cite WEF, 6 O*NET, 3 McKinsey, 2 ESCO, 1 "Expert
  consensus"), with its hand-set scores, no published figure and no page: 0 of 24
  rows are checked against the report, which is not in the repository. By default
  only checked rows give a value (`checked_rows_only`), so **on run v16 and on run v17
  0 competencies are lifted and the v2 order equals the demand order.** 310 of the 468
  working competencies of v16 have a member matched to some source; 92 show a label.
- **The exercise with the unchecked rows (`--include-unchecked-rows`, written to
  `future_relevance_unchecked_rows.json`, read by no profile), run v16:** 48 of 468
  lifted (cloud computing 33, big data 7, AI 6, networks 1, platforms 1); the deciding
  member is the competency's own phrase or object in 23 and only a tool of the same
  sentence in 25; with lambda 0.25 the top 20 shares 3 items with the demand order
  (top 50: 36; Spearman 0.969). Under the first build's settings (share floor only)
  76 were lifted, 34 of them through a member named in fewer than 3 postings ("Design
  UI/UX" through a cloud tool in 2 of 17 postings), and 50 through the row "cloud
  computing", which the file's own generator does not list among the report's skills;
  those findings of the reviewers led to the posting floor and to unchecked rows not
  ordering. With today's near-binary draft scores lambda 0.25 works as a fixed bonus:
  the head of the v2 order is a tier of listed competencies, not a blend.
- **Reviews:** both "sound with fixes", no blocking finding. Fixed: the v2 option
  shown on a profile without v2 ranks; a mean rule without a named deciding member;
  the share-only floor; unchecked rows ordering; a wrong trace for three CI/CD
  competencies (a two-word product name the extractor cuts to its first word: worked
  around here, the lexicon entry is a new lexicon version and is NOT made); the mean
  computed over listed members only; the docstring that claimed the four components of
  3.6.5 (priority-v2 holds two: demand and the lift; grounding and the per-class
  ranking belong to the class item).
- **Tests:** `tests/test_future.py` 37/37 (invented data), `test_dashboard_v3` 17/17,
  `test_competency` 89/89; the developer's own full sweep after the fixes: 29 suites,
  all passing, and `test_annotation_server` 23/23. The old chain's files
  (`future_domains.csv`, `future_weight_mapping.py`, the old dashboards) are
  unchanged.
- **Not done:** the reference checked against the report (needs the WEF Future of Jobs
  Report 2025 from the researcher); the three-part persistence weight entering the
  default order (stored as a reported quantity only); NDCG@K (no reference ranking
  exists); the lexicon repair; the methods document. **The researcher's and the
  promotors' decisions:** which reports may order, how a score is taken from the
  report, lambda, the two floors, maximum or mean, and which order is the default.
- **Limits:** member skills come from the unmeasured rule extractor; the link table
  (term or category -> report skill) is the developer's draft, unreviewed; a global
  report is no evidence of Indonesian need (proposal 2.15) and the value never touches
  a status.
- **Cost:** $0.

---

## EXP-053 — The researcher's practice annotation, and the four changes to the annotation page it led to

- **Date / status:** 2026-12-03 · REHEARSAL (practice split, dry-run collector; no
  model call, no network beyond localhost). Nothing here is gold-standard evidence.
- **What happened:** the researcher annotated all of `practice_10` three times, once
  under each practice code (AV 11:41–11:55, AI 11:58–12:06, AD 12:09–12:23 UTC; 30
  sentences, 93 spans), on the local dry-run stack
  (`D:\Projects\_skill-extraction-ops\dryrun\annotations_dryrun.sqlite`, synthetic by
  definition). Her notes, verbatim in substance: (1) "creating, compiling, and
  debugging programs": one span or three? (2) SKILL_SOFT against WORK_BEHAVIOR needs
  more edge-case examples; (3) some spans were already highlighted when she first
  opened the practice links, and they were wrong; (4) "there will surely be special
  characters like brackets and commas that attached to the words"; (5) the admin page
  did not work ("Token tidak terhubung ke anotator/split yang sah").
- **What the data show:** in sentence `…0e#024` her three passes differ between SS and
  WB (her note 2, seen in her own data). In `…5c#020` all three passes say has_5tag =
  TIDAK and still mark 4 spans; the page already warns about that contradiction. The
  pre-highlighted spans of note 3 were the synthetic answers of the 2026-11-16 dry run,
  saved under the same practice codes in the same dry-run database; she overwrote them.
  Real annotators get freshly minted tokens and a new database, so their practice
  starts empty.
- **Answers that needed no change:** note 1 is convention C1 of
  `labeling/skillspan_guideline.py` (verbs sharing one object are ONE SKILL_HARD span;
  "creating program" cannot be marked because a span is one unbroken stretch of text;
  the competency step later reads each verb with the shared object). C1 is NOT in
  guideline B v3.0: it must be added before the pilot or settled at calibration. Note 2
  is a guideline question for calibration, not a page change.
- **Changes (all free, local):**
  1. `gold_standard/spans.py` (NEW), `span-trim-v2`: one definition of the span-end rule
     (guideline 6.7) imported by the page, the agreement measure (`iaa.py`) and the
     model-span verifier (`labeling/verify.py`). v1 cut separators only; v2 also cuts,
     at the two ends, a bracket whose partner is not inside the span, a bracket or
     quotation pair around the whole span, and a dash standing alone as a bullet. Marks
     that belong to a name stay ("Azure Kubernetes Service (AKS)", "C++", "C#", ".NET",
     "CI/CD", "(a) and (b)"). `brackets=False` gives v1 exactly (tested on every
     substring of 11 texts).
  2. The page shows the researcher's overview for an admin token (sentences judged per
     annotator, first and last save, export of the agreement-ready ZIP) instead of
     refusing it; `annotation_server/make_tokens.py` prints the admin link as the plain
     page link (it printed `/admin?token=`, a path the page never had) and gains
     `--links-out`, so real links never appear on a screen or in a transcript.
  3. The page puts the project root on the import path itself: `streamlit run
     gold_standard/app.py`, locally and on Streamlit Community Cloud, puts only
     `gold_standard/` there.
  4. `requirements.txt` (what Streamlit Community Cloud installs) pins the versions the
     page was tested with: streamlit 1.57.0, pandas 3.0.3, requests 2.34.0, pyarrow
     24.0.0. Streamlit 1.57 warns that `use_container_width`, used on the page, "will be
     removed"; an open range would let the cloud install a release without it mid-pilot.
- **Numbers:** of the 93 practice spans, 5 are cut differently by v2 (all brackets:
  "(rapi" -> "rapi", "percaya diri)" -> "percaya diri" three times, "(mampu berinteraksi
  dengan klien)" -> "mampu berinteraksi dengan klien"). Of the 5,592 model spans in the
  14 stored runs under `DATA/labeling/runs/`, **0** change: models quote exact text, so
  v2 changes only what a word-by-word selection on the page drags along. No real
  annotation exists, so no stored gold-standard judgement changes.
- **Checks:** `tests/test_spans.py` 13/13 (new); `test_iaa` 49/49,
  `test_iaa_provenance` 8/8, `test_gold_standard_pipeline` 11/11,
  `test_after_annotation` 20/20, `test_gold_to_models` 10/10, `test_labeling` 48/48,
  `test_labeling_run` 18/18, `test_labeling_conformance` 28/28,
  `test_public_repo_hygiene` 2/2, `test_legacy_boundary` 6/6, `test_annotation_server`
  23/23 (`.venv`). The page was rendered headless (Streamlit `AppTest`) against the
  running practice collector: the admin token shows the overview with AV, AI, AD at
  10 sentences each and a working export; a practice annotator token shows the normal
  workspace. A trial mint into a scratch folder gave 7 tokens (1 admin), 7 links in
  the links file, none on screen, and a refusal to overwrite.
- **After the change:** the running practice page (started 18:38, with file watching
  off by design) raised `tokenize.TokenError: unterminated string literal` on the
  researcher's admin link: it still ran the 18:38 code, whose cache decorator sat at
  line 116, while Streamlit read the edited file at that line. A restart of the
  practice stack loaded the new code; her 30 practice annotations were untouched
  (`/admin/progress` after the restart: AV, AI, AD at 10 each). The rule is now in
  CLAUDE.md: restart the stack after any edit to the page.
- **Commits (pushed 2026-12-03 with her approval):** `08217f6` (a posting id, an
  employer name and a misplaced model folder out of the public repo) and `e653a06`
  (this entry's page changes). The rest of the uncommitted work follows once the two
  running build workflows are finished and reviewed.
- **Not done:** guideline addendum for C1 and for SS/WB edge cases (a validated
  instrument: wording to be settled at calibration, with the researcher); registry row
  for `span-trim-v2` (added after the running workflow that edits
  `governance/config_registry.py` finishes).
- **Cost:** $0.

---

## EXP-054 — Drafts of the six rules the proposal promises to register before the first gold-standard score

- **Date / status:** 2026-12-03 · DEVELOPMENT (documents only; no code, no data, nothing
  registered; free). Second of the promised items (EXP-051; the researcher: "how to
  build the remaining five promised items: use a workflow").
- **How it was made:** workflow `build-promised-item`, run `wf_db416216-eb9` (item
  "registrations"): one writer, one read-only method reviewer, one fixer. The writer ran
  on Claude Fable 5.2 (high); after a network failure and a usage limit the run was
  resumed at 21:03 with the reviewer and fixer on Claude Opus 5.5 (extra-high). Result
  with both reports: `DATA/competency/method_scripts_2026-11/reviews_2026-12-02/
  registrations_build_and_reviews.json`. The proposal text and instrument texts the
  drafts quote by line are kept beside it in `source_texts/` (proposal extraction
  1,860 lines, SHA-256 prefix b47baf9d8cdc20da).
- **What exists now:** `docs/experiments/drafts/` with `README.md` and six files headed
  "DRAFT PROPOSAL — NOT REGISTERED": (a) choice of configuration
  (`DRAFT_PREREG_configuration_selection.md`), (b) temporal hold-back window, (c) Gate 2
  reliability on the main sample, (d) minimum strict F1 per tag, (e) agreement between
  reviewers and groundedness raters, (f) order of gold-standard enlargement. Every value
  that is the researcher's or the promotors' carries [TO DECIDE] beside a recommended
  value; borrowed figures not in the proposal's literature carry [TO VERIFY]. No
  signature rows (her decision of 2026-12-03). No existing PREREG file,
  `split_spec_v1.md` or `split_registry.json` changed (`git diff` empty).
- **Numbers (from the writer's checks):** 87 [TO DECIDE] marks in the first pass, 6
  [TO VERIFY]; 171 quoted fragments, 145 found word for word in their sources, the 26
  others the writer's own terms or code strings. Proposal extraction: 0 hits for
  "Landis" and for "PABAK", and no F1 value stated for any system.
- **Review:** verdict "sound with fixes", 2 blocking and 9 should-fix findings, all 11
  fixed. The two blocking ones: (f) kept an enlargement trigger her decision of
  2026-12-03 rules out (the pilot density alone could enlarge to 2,400 with no tag the
  enlargement can lift); (c) let the Gate 2 bar be fixed after the pilot's agreement
  was known. Others: (f) asked her again a question she had answered; (c) did not say
  whether "met with limits" passes Gerbang 2; (c) and (f) did not fit together (an
  added 1,200 would be annotated after the freeze); (a) excluded D1-D3 from the choice
  the proposal promises; (d) narrowed the baselines to E0 and E1 (E2 restored as
  recommended); (f) did not say that guideline B recruits annotators for 1,300
  sentences; (b) proposed an Indonesian minimum against her no-minimum decision (now
  follows it); (f) left open which density decides; (e) ignored Tabel 3.3 row H3,
  which names who settles unclear grounding.
- **Findings about registered records (described in evidence sections, not repaired,
  because registered files are not edited):** the two registered enlargement rules
  contradict each other for any pilot density from 1.5 to 2.5 spans per sentence;
  `PREREG_gold_standard_size.md` §4 reads the density both as "the pilot's first
  computed output, before any agreement coefficient" and on "the adjudicated pilot";
  the commit recorded in every `split_registry.json` entry no longer exists (history
  rewrite of 2026-11-17); the registered pilot gate rests on Landis and Koch, which the
  approved proposal does not cite.
- **Deadlines that follow:** (f) and (c) must be registered before the first pilot
  agreement figure exists; the safe moment is **before the first expert saves a pilot
  sentence**, i.e. before the real links are sent. (b) before 31 December 2026 (the
  recommended window starts 1 January 2027). (a), (d), (e) before the first model score
  against the gold standard (month 5, February 2027).
- **Limits:** drafts only; none of the code they describe exists. Landis and Koch's
  bands, Krippendorff's levels and the SkillSpan figures are unverified against the
  originals. The test failures the reviewers saw (`test_config_registry`,
  `test_dashboard_v3`) came from the Spektrum item being built in the same tree at the
  same time, not from these files.
- **Cost:** $0.

---

## EXP-055 — The official reference beside SKKNI: Spektrum Keahlian and Capaian Pembelajaran, keyed from her PDFs, and coverage against it

- **Date / status:** 2026-12-03 · ENGINEERING (free, local, offline; embedding model
  from `D:\hf_cache`). Third of the promised items (EXP-051). Every count below rests on
  an unchecked reference, an unmeasured extractor and the postings collected so far:
  none is a finding.
- **How it was made:** workflow `build-promised-item`, run `wf_b7561fd5-25f` (item
  "spektrum"): one implementer (Claude Fable 5.2, high), two read-only reviewers (code;
  method and fidelity to the documents) and one fixer (Claude Opus 5.5, extra-high
  after the resume of 21:03). Result with all reports:
  `DATA/competency/method_scripts_2026-11/reviews_2026-12-02/spektrum_build_and_reviews.json`;
  the keying, ablation and example scripts in `.../spektrum_scripts/`.
- **Sources (her PDFs of 2026-12-03, text with page markers in `DATA/reference_sources/`):**
  Kepmen 244/M/2024 (25 pages; SHA-256 prefix DCE1291A303777F3); the CP file, which
  states its own decree: Keputusan Kepala BSKAP Kemendikdasmen Nomor 046/H/KR/2025 (p. 1),
  "Ditetapkan di Jakarta pada tanggal 16 Juli 2025" (p. 6), revoking 32/H/KR/2024
  (diktum KETUJUH, p. 5); SMK part Lampiran III from p. 348 (prefix F8E5F478DE4DC179).
- **What exists now:** `competency/reference.py` (`spektrum-cp-v1`; fail-closed loader:
  a missing file, unknown code, repeated id, empty text, page outside the document, or
  any unchecked row stops it unless `--allow-unverified`, whose output is labelled
  "rujukan belum diperiksa peneliti"; `--check-source` checks that every keyed name and
  text is on the page it names). `DATA/spektrum_keahlian/reference_v1/`:
  `spektrum_ti.json` (bidang 4 Teknologi Informasi: 2 programmes, 6 konsentrasi, as
  printed, with page and length), `cp_units.json` (13 units, one per CP element:
  Dasar-dasar PPLG Fase E pp. 452-457: 5; RPL Fase F pp. 855-858: 4; Pengembangan Gim
  Fase F pp. 859-863: 4; outcome text verbatim with page), `SOURCES.md`. Every row
  `verified: false`; 27 unchecked entries. The old stub is byte-identical (a test pins
  its hash); `DATA/spektrum_keahlian/README.md` carries a dated "superseded" note.
  `competency/coverage.py` coverage-v2 (switches off by default; SKKNI results identical
  to before, tested against a frozen copy). `competency/reference_coverage.py`
  (`reference-coverage-v2`) writes `<run>/coverage_spektrum_cp.json` with the hashes it
  was computed from; `profile.build` refuses a stale one and refuses a release on an
  unchecked reference. Public dashboard: one column, detail and chart per official
  reference and a view "Peta CP", all marked "usulan, belum divalidasi ahli". Registry
  129 entries after this item (132 after the span-rule row of EXP-053).
- **Answer from the document:** the Kepmen gives NAMES ONLY (decree pp. 1-3, Lampiran I
  pp. 4-9: Bidang / Program / Konsentrasi / 3 or 4 tahun; Lampiran II pp. 10-25:
  conversion from Kurikulum 2013). "deskripsi", "lulusan", "tugas", "dunia kerja",
  "okupasi" do not occur. Proposal 2.4.1 ("melengkapi tiap konsentrasi keahlian SMK
  dengan deskripsi tugas yang akan dilakukan lulusan di dunia kerja") is not supported
  by this document; the nearest is section C of Dasar-dasar PPLG in the CP (pp.
  454-455). The old stub agrees with the Kepmen on 10 of 10 bidang names, 4 of 14
  programme names and 3 of 19 konsentrasi names (programme 4.1 is "Pengembangan
  Perangkat Lunak dan Gim", not "Produk Kreatif dan Kewirausahaan").
- **Rehearsal on run `e0_pool_all_v17` (final defaults: scope RPL + Pengembangan Gim +
  the Fase E subject; Indonesian statement first; sentence parts by `segments-v2`;
  element title not compared; `capability-part-v1` on; "masukan pembaruan" only from
  "kandidat tinjauan"; thresholds 0.45 / 0.65):** working list (467) tercakup jelas 32,
  sebagian 300, belum 135, masukan 0; all 972: 39 / 546 / 387 / 0. All 32 "jelas" rest on
  an outcome sentence. Placement (proposed): 204 through a Fase E element, RPL 62,
  Pengembangan Gim 66, not placed 135. One element is reached by no competency: PG4
  "Audio editing" (p. 863). SKKNI on the same run, for comparison: 89 / 338 / 0 / 40.
- **The first rehearsal and the review:** with the implementer's first defaults the
  working list was 66 / 321 / 0 / 80, and 53 of the 66 "jelas" rested on a two-to-four
  word element TITLE alone. Reviewers (both "sound with fixes", 5 findings to fix):
  the title as a comparison part; wrong nearest elements in more cases than right in a
  judged sample of 15 (testing duties land on "menganalisis perangkat keras komputer",
  a machine-learning "model" on object-oriented programming); every working-list item
  below the bar labelled "masukan pembaruan" although all are exploratory; a stale side
  file could reach a profile; a crash on an empty scope. Fixed: title off by default,
  `capability-part-v1` ("jelas" and placement need a CP sentence that states a
  capability), `segments-v2` (cut before a clause a verb opens), "masukan" only from
  "kandidat tinjauan" (CP only; SKKNI unchanged), hashes and a staleness check, a clear
  error. Not fixed: short clauses still attract statements that share a verb.
- **Sensitivity (working list jelas / sebagian / belum / masukan; same status as default
  out of 467):** default 32/300/135/0; segments-v1 19/280/168/0 (423); title on 32/371/64/0
  (396); title on and capability rule off 76/327/64/0 (354; 51 "jelas" on a title).
  First implementation variants: element-level matching 13 "jelas"; the coverage-v1
  method 2.
- **Per element (working list, reach through a capability sentence at >= 0.45):** the
  shares are inflated by loose matches: E4 Pemrograman terstruktur 52.6% of all
  postings, E1 Wawasan dunia kerja 49.2%, PG2 Pemrograman gim 38.2% (91 of its 116
  competencies through its testing clause). Not quotable.
- **Tests:** `test_reference_spektrum` 11/11 and `test_reference_coverage` 16/16 (new);
  `test_dashboard_v3` 19/19, `test_config_registry` 6/6; the lead's full sweep after both
  items and the EXP-053 registry row: 33 suites, all passing (including
  `test_annotation_server` 23/23 under `.venv`).
- **Her decisions (with the developer's recommendation):** check and sign the keyed
  reference row by row (27 entries); keep the element title out and the capability rule
  on (yes); `segments-v2` as the CP default (yes, provisionally, until experts score a
  sample); should SKKNI also give "masukan pembaruan" only from "kandidat tinjauan" (yes,
  as its own decision: it changes 40 SKKNI items of v17); show the experts that only the
  Pengembangan Gim CP names software testing, so about 45 testing duties are placed in
  4.1.2 (yes, as a prompt, not a finding); a rule for short clauses only after experts
  have scored a sample; proposal 2.4.1 (the Kepmen has no task descriptions); confirm the
  CP edition 046/H/KR/2025.
- **Limits:** the Kepmen PDF is a third-party redistribution (its file name carries a
  website's name; each page's text ends with a stray footer fragment): the official copy
  should replace it before the reference is signed. Only section D of each subject is
  keyed; aims in sections B and C with no element are left out. The CP subjects state
  that they derive from the SKKNI programming standard and KKNI level 2, so CP coverage
  and SKKNI coverage are not independent evidence. Step 6 of the spec (the expert
  verdict queue, C-2 export) is not built. No new draft profile was made; draft 13 is
  unchanged.
- **Cost:** $0.

---

## EXP-056 — Three rules registered before the pilot (enlargement, Gate 2, hold-back), guideline addendum 6.11, and her other answers of the evening

- **Date / status:** 2026-12-03 (late evening) · DEVELOPMENT (documents only; no code,
  no data, no model call). These are decisions and registrations, not measurements; no
  number here is a result.
- **State of the data when the rules were registered (checked 22:21 local time):** the
  hosted collector (`rpl-annotation-collector`) answered `/admin/progress` with no split
  and no saved annotation; `DATA/gold_standard/annotations/` and `iaa/` are empty;
  `main_1200` is not drawn; the newest posting date in `posting_keys.parquet` is
  2026-11-15. So every rule below was fixed before any figure it reads exists.
- **Her answers (verbatim where quoted).** To the six points of the evening summary:
  "1. yes, put them as four quick multiple choice questions here now 2. i will tomorrow
  3. ir does not require an ethics note. Yes, annotators may be told. Conventional c1
  verbs add it before the pilot 4. The official kepmen is no longer there, but that copy
  is exactly the same. WHere do i check the copied spektrum/cp? 5. yes 6. ok". Item 3
  answered the three promotor questions: storing the annotators' work on the Fly.io
  server in Singapore needs no ethics note; annotators may be told "1,300 sentences,
  possibly up to 2,500"; convention C1 goes into the guideline before the pilot. Item 5
  accepted the hold-back window 1 January to 30 June 2027. Item 6 accepted finishing the
  12 informant interviews by the end of December.
  Multiple-choice answers on (f) and (c): early trigger "Pilot may, with a rescuable tag
  (Recommended)"; pool "Present pool (Recommended)"; lines "0.40 and 0.60, buat we will
  calibrate later. I cannot decide now"; middle band "Re-annotate the weakest batch"
  (NOT the developer's recommendation, which was "Met with limits, freeze"; the option
  she chose stated "re-annotated sentences are no longer independent annotations").
  Asked again how "calibrate later" is registered: "Register now; may rise, never fall
  (Recommended)"; read on "Lower end of the interval (Recommended)".
  Later the same evening: "remember, we are developing a framework/kerangka kerja, so any
  educational institution can follow our model".
- **Registered (new files; the drafts in `docs/experiments/drafts/` stay unchanged as
  the record of what was weighed; `drafts/README.md` points to the registrations):**
  1. `docs/experiments/PREREG_gold_enlargement_order.md` (`enlargement-v2`): enlarge at
     most once, to 2,400, only for a *curable* tag (projected test support 60 to 119 at
     240 test sentences); early trigger on the adjudicated pilot only when its density
     is below 1.5 AND a tag is curable; later trigger on the adjudicated train+dev of the
     main 1,200, test sealed; a tag below 60 is declared support-limited before the
     benchmark; main sample from the pool of 2026-11-16. It narrows
     `PREREG_gold_standard_size.md` §4 and `ENLARGE_R1`, and says so; a dated pointer was
     added to the evidence section (§2) of the size registration, whose registered
     sections were not edited. Registered as the developer recommended, not asked
     separately: which pilot density the early trigger reads (the adjudicated one) and
     what happens if an added 1,200 fails Gate 2 (not merged; triggering tags
     support-limited). Funding of a second 1,200 was not asked separately.
  2. `docs/experiments/PREREG_gate2_reliability.md` (`main-gate-v1`): three measures
     (PABAK relevance, PABAK `has_5tag`, token-level Fleiss' kappa), each read on the
     lower bound of its 95% bootstrap interval; MET at 0.60 on all three; below 0.40 on
     any: NOT MET; between: a recorded calibration session, then the weakest batch of 300
     is annotated again once, independently, and the rule is read a second time on the
     whole sample with that batch's second annotations; still between: MET WITH LIMITS
     (frozen, labelled reliability-limited); the first reading is always reported beside
     the second. The lines may be RAISED after the pilot's calibration session, before
     the first main sentence is saved, never lowered. 100% of sentences judged by all
     three before the gate is read. An added 1,200 is read on its own. The weakest-batch
     definition (lowest observed value on a measure whose lower bound fell below 0.60;
     tie: earlier batch) and the per-tag flag are the developer's working-out.
  3. `docs/experiments/PREREG_temporal_holdback.md` (`holdback-v1`): postings dated
     2027-01-01 to 2027-06-30 are collected and counted but their text is read by
     nothing until one logged opening in July 2027; undated postings collected inside or
     after the window are held back; compared with 2026-07 to 2026-12, per country group,
     top-K 20 and 50, no pass mark, exploratory below 200 postings, no Indonesian
     minimum.
  Each registration has a section "As a step of the framework" that separates the
  general procedure from this study's values, after her reminder that any institution
  should be able to follow the model; the enforcement code is to take the values as
  parameters. Agreed with the promotors: not yet, for all three.
- **Guideline addendum:** `docs/proposal/PDF/proposal_coworking/instruments/
  B_Adendum_1_Aturan_6.11_v3.0.docx` (local; `docs/**/*.docx` is ignored by git), two
  pages in Indonesian, dated 2026-12-03, for the briefing: rule 6.11 "Dua kata kerja atau
  lebih yang berbagi satu objek dianotasi sebagai SATU span, mulai dari kata kerja
  pertama sampai akhir objek yang dibagi bersama itu", four examples (including "creating,
  compiling, and debugging programs" from her practice note and an Indonesian one), how
  it relates to rule 6.5 (list items that stand on their own are still separate spans),
  AMBIGUOUS_BOUNDARY for doubtful cases, one added line to the checklist of section 11.
  The validated guideline v3.0 file is not changed; after calibration the rule is folded
  into the frozen guideline. Made with the Python standard library (no Word library is
  installed); rendered through a private Word instance and looked at page by page. C1 was
  already convention C1 of `labeling/skillspan_guideline.py` and in prompt v2, which she
  accepted on 2026-11-18. At her word ("yes, add a one-line mention") the short guideline
  help of the annotation page names it in one line ("Kata kerja yang berbagi satu objek
  = satu span (Adendum 1, aturan 6.11) …"); checked by a headless render against the
  local dry-run collector (no exception, line shown) and test_spans 13/13,
  test_gold_standard_pipeline 11/11, test_after_annotation 20/20, hygiene 2/2; the local
  practice stack was restarted; committed alone as `8e4cb79` and pushed, so Streamlit
  Community Cloud redeploys the hosted page from `main`. She then rewrote the line
  ("Kata kerja yang berbagi satu objek yang sama adalah satu span …"), taken verbatim
  (`81bfe6b`), and asked: "it is better to make every text in the UI more humanized, but
  formal". Every message, label, button and help line of the annotator page and of her
  overview was rewritten as full, polite Indonesian ("Anda", "Silakan", "Mohon"), without
  "->", "=", "s.d." or developer words; each flag in the two flag menus carries a short
  gloss from guideline section 9; the guideline's terms and every stored value are
  unchanged (display only). Checked by headless renders of the annotator view, the
  overview and a token-less link (no exception; every visible text listed and read);
  test_spans 13/13, test_gold_standard_pipeline 11/11, test_after_annotation 20/20,
  test_iaa 49/49, hygiene 2/2, test_annotation_server 23/23; pushed as `37c05f5`. The
  dashboards in `dashboard_v3/` are not yet reworded (a build workflow is editing them).
- **Spektrum/CP reference:** her statement about the Kepmen copy is recorded in
  `DATA/spektrum_keahlian/reference_v1/SOURCES.md`, with a pointer to the new checking
  sheet `LEMBAR_PERIKSA_spektrum-cp-v1.xlsx` (same folder): 38 lines for the 25 entries
  with `verified: false` (9 Spektrum names, 3 subject headings, 13 CP elements each with
  outcome and description), PDF page, a Ya/Tidak column and a note column. Earlier that
  evening the developer had told her "27 entries"; the count of entries is 25.
- **Not done, and why:** the enforcement code of the three registrations (none exists;
  `gold_standard/gate.py` still holds only `pilot-gate-v1`). The enlargement code is due
  before the pilot is adjudicated, the hold-back guard before the January 2027
  collection round, the main-gate code before the main sample's agreement is read.
  Config-registry rows come with that code.
- **Cost:** $0.

---

## EXP-057 — The DACUM chart, the demand-theme audit and the expert-review package: built, reviewed twice, fixed, and a rehearsal package (GLADI) made

- **Date / status:** 2026-12-03 · ENGINEERING. Every number below comes from run
  `e0_pool_all_v17` (the postings collected so far, corpus not declared valid) and is a
  rehearsal, not a finding. Nothing was sent to anyone.
- **Question:** the audit of EXP-051 listed items the approved proposal promises and
  nothing delivered: the DACUM worksheet, the demand-theme audit (proposal 3.3.4) and the
  package the experts score with instrument C v3.0 (sheets C-1 to C-4). Can they be built
  from the run's own output files, so that a package can be frozen, checked for leaks and
  handed out?
- **How:** one workflow (`wf_8b53cc1e-5e2`): a build step from the design specs in
  `DATA/competency/method_scripts_2026-11/reviews_2026-12-02/`, then two independent
  reviews (code; method against the proposal and instrument C), then a fix step. The
  workflow's full result is saved as `dacum_build_and_reviews.json` in that folder.
- **Built (new, untracked):** `competency/review_forms.py` (the instrument's items, read
  from the validated v3.0 forms), `competency/dacum.py` (the chart: okupasi → duty area →
  task), `competency/themes.py` with `competency/themes/marker_themes_v1.tsv` and
  `SOURCES.md` (the theme audit), `competency/review_package.py` (freeze → sheets →
  verify), `governance/leak_check.py` (masks employer names, posting ids, internal codes,
  links, e-mail and phone numbers, and fails closed on what it cannot mask); the admin
  page "Paket telaah ahli" in `dashboard_v3/admin.py` (read-only: it never imports the
  package builder); the invented fixture `tests/fixtures/review_run.py` and five suites.
  `tests/test_public_repo_hygiene.py` now takes its id pattern from the leak check.
- **Reviews:** code review "sound with fixes", 12 findings (8 should-fix, 4 notes);
  method review "sound with fixes", 11 findings (6 should-fix, 5 notes). Merged, 13
  distinct findings; the fix step judged all 13 real and fixed all 13. The main ones:
  (1) C-3 was not blind: its family codes ran in chart order, so the first 277 were the
  families with a working competency; now a seeded shuffle, and C-3 is its own step-2
  workbook, as instrument C sheet C-0 orders ("Sebelum C-1"). (2) 12 working
  competencies appeared twice on the reviewers' DACUM tab, once as a task and once under
  "ditahan dari daftar kerja hanya karena terlalu umum", which is false for them. (3)
  ".NET" written as "NET" escaped the tool check. (5)/(13) The package could be frozen
  from a theme audit of other inputs, or with unreadable employer groups. (7) Short links,
  bare domains and phone numbers of common shapes were neither masked nor caught.
  (8) A hard-skill unit shared by several competencies was credited to the first only.
  (10) A theme whose evidence passes both bars but that no working competency carries was
  called "not recommended from this corpus", blaming the corpus for a loss in the chain;
  a fifth verdict, `didukung_korpus_hilang_di_rantai`, now says so. (11) Verbatim phrases
  left the computer with the sentence switch off; now a phrase is shown only if it occurs
  in at least 2 employer/template groups.
- **Versions after the fixes (registered):** `dacum-chart-v2`, `theme-audit-v2`,
  `leak-check-v2`, `review-package-v2`; the registry has 153 entries, 75 of them starting
  values (`python -m governance.config_registry --check`: up to date). The new switches:
  `chain_loss_verdict`, `require_employer_groups`, `c3_name`, `min_phrase_groups`,
  `allow_unique_phrases`, `--show-system-status-c3`, `allow_verbatim_sentences`. Two
  fixes have no switch back, because the old behaviour was a defect (crediting a shared
  unit to one carrier; listing a chart task again as a general duty).
- **DACUM chart (`dacum-chart-v2`, 0.6 s):** 467 tasks in 277 duty areas under 31
  okupasi (13 official, 18 community); areas with 1/2/3/4 tasks: 148/82/33/14; 56 areas
  also sit under another okupasi; 450 tasks have a written statement, 17 do not; 367
  tasks are under a community okupasi; 259 distinct duty names, 29 areas share 11 names;
  13 working competencies are marked too general and appear once, as tasks; 118 general
  duties listed apart. Five statements name their own tool, all of them rule statements
  ("Deliver Linux", "Perform Linux Development", "Maintain Ansible playbooks", "Maintain
  NET applications", "Develop NET applications"); no written statement does (v1 had
  reported 3 written ones).
  Note on EXP-051: its "130 general duties" is the dashboard's list, which by the
  researcher's decision of 2026-11-23 also shows review candidates whose statement is
  marked too general; 130 − 12 = 118 is the same list without the tasks already on the
  chart. That EXP-051 line is correct for the dashboard and was not changed.
- **Theme audit (`theme-audit-v2`, 48 s), on the developer's rehearsal list of 9
  themes:** denominator 18,667 postings (Indonesia 5,667, ASEAN 5,000, OECD 8,000); bar
  94 postings and 10 employer groups; employer-group coverage 1.0. Verdicts: 7 supported
  as work, 2 only as a tool (Python, Kubernetes), 0 lost in the chain, 0 weak, 0 not
  detected. Python: named in 6,830 postings, in tool/knowledge phrases in 6,624, listed
  beside 89 working competencies; its hard-skill phrases (254 postings) are carried by no
  working competency (195 units outside every family, 105 in non-working competencies).
  Kubernetes: 2,663 / 2,535 / beside 33; hard-skill phrases in 156 postings, carried by 9
  competencies, none of which names it. The list is NOT the study's: the study's list
  needs sources the researcher names and must be registered before the run it audits.
- **Package `GLADI-2026-12-03c` (`review-package-v2`, local, gitignored under
  `DATA/competency/review_packages/`):** freeze 1.1 s, sheets 10.2 s, manifest hash
  `db2c59d1dd8e5108`. C-3: 317 families (277 with a working competency, 40 others); C-1/C-2:
  120 statements (C3 42, C4 8, C5 24, C6 46); C-4: 238 items for 33 okupasi (17 with the
  full 10); 585 competency codes, 277 duty-area codes. Six workbooks (step 2 and step 3
  for each of three reviewers); cells checked per reviewer: 674 (step 2), 15,937 (step
  3). Masked per reviewer: 8 employer names; 0 ids, internal codes, links, e-mail or
  phones. Employer names known for 520 of the 536 postings shown (0.9701; bar 0.90).
  Phrases withheld under the default rule, per reviewer: C-1 evidence 333 of 600 (252
  from one posting only); C-3 members 2,620 of 3,752 (2,294); C-3 names, parts withheld
  113 of 959 (41); DACUM tab 1,384 of 2,690 (999). 26 of the 317 C-3 families show no
  member; 88 of the 317 names have a part withheld. Blindness: the first 277 shuffled
  codes hold 241 chart families and the last 40 hold 36; the 16 families not "sahih" sit
  at positions 21 to 313; no family code appears in step 3. The wider link pattern masks
  links in 4,222 pool sentences.
  Earlier packages of the same day stay in that folder as written (the code writes once
  and never deletes): `GLADI-2026-12-03` (v1, C-3 not blind; manifest `46f35fbf65090093`)
  and `GLADI-2026-12-03b` (29 SKKNI codes falsely masked as phone numbers in C-2).
- **Tests (fix step, then the full sweep of the same evening, see below):**
  test_review_forms 5/5, test_leak_check 11/11, test_dacum 10/10, test_themes 14/14,
  test_review_package 22/22, test_dashboard_v3 21/21, test_competency 89/89,
  test_formulate 49/49, test_future 37/37, test_config_registry 6/6,
  test_reference_coverage 16/16, test_reference_spektrum 11/11, test_legacy_boundary 6/6,
  test_public_repo_hygiene 2/2. Full sweep afterwards (every `tests/test_*.py`;
  test_annotation_server under `.venv`; git on PATH): 38 suites, 947 tests, all passing,
  no traceback printed; the six pytest-style files print nothing, as documented.
- **Limits:** nobody has opened the six workbooks in Excel; the validated instruments
  are Word forms and the package writes Excel. Reading the filled workbooks back (design
  step 8) is not built, so nothing yet enforces that step 3 is handed out only after C-3
  comes back. Duty-area names are English and not unique. The leak check cannot find an
  employer named in another posting's sentence, a brand that is not the recorded name,
  or a person's name, so a person must read each package before it leaves; a bare
  two-part domain without a path ("rekaan.org") is not masked, because technology names
  have that shape; one common-word employer name over-masks one SKKNI title. The
  class-aware ranking for C-4 is not built (the sheets print "belum tersedia"). The new
  modules are not yet named in `docs/IMPLEMENTATION_PLAN.md`.
- **Decisions left to the researcher:** which sources the study's theme list uses;
  how a C-3 family is named (grouping label, the default, or main work); the item
  counts (C-3 working list + 40, C-1/C-2 120, C-4 top 10 per okupasi); the mapping from
  coverage status to the C-2 box; whether unique phrases or whole sentences may be shown;
  Excel or Word sheets; the line in the implementation plan; what to do with the 5 rule
  statements that name a tool; whether the two older packages are deleted.
- **Cost:** $0 (no paid model call; the chain was not run).

---

## EXP-058 — The code that enforces the three registered rules, and the dashboards reworded

- **Date / status:** 2026-12-03 night to 2026-12-04 early morning · DEVELOPMENT (code
  only; no gold-standard data exist, no figure was read, no model call). Two background
  agents, one per item, on separate folders; the lead read the diffs, checked the claims
  below independently and ran the full sweep.
- **Interruption:** the enforcement agent stopped at 23:5x on the subscription's 5-hour
  usage limit ("resets 2am (Asia/Jakarta)"); it was resumed after the reset with its
  context intact and re-checked the files it had changed before going on (the researcher:
  "auto resume whenever limit resets"). Her question whether the $100 monthly API credit
  can carry Claude Code past a limit was checked against Anthropic's documentation: it
  cannot (the subscriber-credit page lists "Doesn't cover | Claude Code").
- **Enforcement code (new):** `gold_standard/enlargement.py` (`enlargement-v2`; CLI
  `early`, `later`, `declare`, `--record`; append-only log
  `DATA/gold_standard/splits/enlargement_log.jsonl`, not created), `gold_standard/main_gate.py`
  (`main-gate-v1`; CLI `plan`, `second-reading`, `added-reading`, `merge`; log
  `DATA/gold_standard/gate2/gate2_log.jsonl`, not created), `governance/holdback.py`
  (`holdback-v1`; CLI `status`, `open --receipt`; log `DATA/holdback/open_log.jsonl`, not
  created). Changed: `gold_standard/gate.py` (a second rule beside `pilot-gate-v1`, chosen
  by split: `pilot_100` → pilot, `main_*` → main; a re-annotation split, `practice_10` and
  unknown names are refused; the pilot rule's behaviour and thresholds are unchanged),
  `gold_standard/iaa.py` (shared bootstrap intervals for PABAK and for token-level Fleiss'
  kappa resampling whole sentences, per-tag token kappa and span F1, per-batch figures,
  a `bootstrap` settings block in every report, `--batch-size` 300),
  `gold_standard/after_annotation.py` (picks the rule by split; Gate 2 NOT READY writes the
  gate file and stops before any figure is shown), `gold_standard/calibration.py`,
  `gold_standard/split.py` + `split_registry.json` (three frozen entries
  `ENLARGE_V2_EARLY`, `ENLARGE_V2_LATER`, `ENLARGE_V2_ORDER`; the five old entries' hashes
  unchanged and pinned; switch `ENLARGEMENT_RULE`, `v1` gives back `ENLARGE_R1/R2`),
  `gold_standard/__init__.py` (60 and 1.5), and the hold-back guard in
  `gold_standard/build_pool.py`, `competency/pipeline.py` (`pool_sentences`, `zone_filter`,
  the ensemble sample; count in `report.json` under `holdback`), `competency/temporal.py`,
  `competency/endtoend.py`, `competency/robustness.py` (new `window` comparison, refused
  before the opening). Every value is a parameter whose default is the registered number;
  this study's registration refuses other values, and an institution names its own
  registration to set its own (the framework rule). Gate 2 lines can be raised only by a
  dated `LineRaise` before the main annotation starts; a lower or equal line is refused.
- **Checks by the lead:** the three registration files are unchanged since 2026-12-03
  22:23–22:24 (mtime); the tests read the numbers from the registration text itself
  (`test_the_numbers_in_the_code_and_the_registration_are_identical` in test_enlargement
  and test_main_gate, `test_the_dates_in_the_code_and_the_registration_are_identical` in
  test_holdback). Hold-back on the real local data, run by the lead
  (`python -m governance.holdback status`, counts only): sentence pool 18,667 postings, 0
  withheld; posting keys 85,740, 0 withheld (1 undated, development by its collection
  date); raw registry first sightings 226,333, 0 withheld (1,836 undated, all first
  collected before 2027-01-01). So the guard changes no current output.
- **Registry:** 31 rows added (gold standard 18, a new area "Temporal hold-back" 13), 4 of
  them starting values; 184 entries in all, 79 starting values; `--check` up to date.
- **Dashboards reworded (`dashboard_v3/`, display text only):** about 190 visible strings
  in six files rewritten as natural, formal Indonesian (her rule of 2026-12-03); technical
  details in captions "Keterangan teknis: …"; the method's terms kept as printed, with a
  gloss; display-only helpers for stored codes (`code_text`, `blocker_text`); no stored
  value, key, import, data flow or test changed; "Sah untuk dirilis" still unticked by
  default (checked by the lead). One label changed meaning: the framework tab's count
  "Kandidat tinjauan" counted the whole working list and is now "Daftar kerja", which is
  what it counts under `contract-v3`. Rendered headless on the invented fixture and on
  draft `2026-0-draf13` (no exception). Pinned strings left as they are: "Bobot
  persistensi = …", "Sebelum run: …", the English "DRAFT" / "ENGINEERING RUN" notices
  (now after an Indonesian explanation), admin page names, the term-map tab name.
- **Tests:** new test_enlargement 15/15, test_main_gate 19/19, test_holdback 14/14. Full
  sweep by the lead after both items (every `tests/test_*.py`; test_annotation_server
  under `.venv`; git on PATH): 41 suites, 995 tests, all passing, no traceback; the six
  pytest-style files print nothing, as documented.
- **Limits:** the pre-approval chain (`preprocess_jobs_pipeline.py`,
  `scripts/run_full_v2_pipeline.py`) is not guarded (not touched, by rule), so it must not
  be run on postings collected from 2027-01-01 on. The pool builder's guard was tested
  only on a fixture (the pool was not rebuilt); `--holdback-window` was never used in a
  real competency run. No command draws the re-annotation batch as a collector split yet
  (`plan` gives the ids and the name). The after-annotation command no longer reads the
  practice split (it never was evidence).
- **Open points for the researcher:** (1) Gate 2 when a lower bound cannot be computed:
  the registration names no verdict; default NOT MET (a parameter; the pilot rule uses
  MIDDLE for its undefined case). (2) Hold-back details set as starting values: a
  posting counts by its date as written or its UTC date; postings dated after the window
  are withheld until the opening; an undated posting with no collection date is held
  back; an opening later than July 2027 is allowed but marked. (3) The dashboards' number
  format stays "18,667" / "0.85"; Indonesian usage would be "18.667" / "0,85". (4) The
  dashboard wording itself, eleven points listed by the rewording agent (for example
  "meragukan" for borderline, "keterpautan pernyataan pada bukti" for grounding).
  Settled by the registered text, not asked: the later enlargement reading counts only
  the adjudicated train and dev parts (§3 step 4: the test part stays sealed).
- **Cost:** $0.

---

## EXP-059 — Competency classes and the class-aware priority score: built, reviewed twice, fixed; nothing in the default order changes

- **Date / status:** 2026-12-04, 02:40 to about 03:50 · ENGINEERING. All numbers are from
  run `e0_pool_all_v17` (extractor E0, unmeasured; the postings collected so far) and are
  not findings.
- **Question:** the proposal promises "pemeringkatan sadar-golongan" (Tabel 1.2): core
  technical work, engineering process, supporting skills and other signals told apart
  BEFORE priority is set, and a priority score of seven components (§3.6.5) judged
  against instrument C sheet C-4 with NDCG@K and P@K, with ablations (Tabel 3.14). None
  of it existed (audit EXP-051). Can it be built beside today's order, from a finished
  run's files, without changing anything she has decided?
- **How:** workflow `wf_dc87c17b-cf8` (script `build-promised-item`, implementer → code
  review and method review in parallel → fix; Claude Opus 5.5 at extra-high effort, as
  she asked on 2026-12-03); full result saved as
  `DATA/competency/method_scripts_2026-11/reviews_2026-12-02/classes_ranking_build_and_reviews.json`.
  Built on the design spec's recommended defaults; the plan and the registration are her
  decisions, so the implementer wrote them as a draft only.
- **Built (new, untracked):** `competency/classes.py` (`classes-v1`: one class per
  competency, teknis_inti / proses_rekayasa / sinyal_lain, from its own hard-skill phrases
  against the DRAFT term list `competency/classes/process_terms_v1.tsv`, 115 rows, 85
  English and 30 Indonesian, sources in `SOURCES.md`; proses_rekayasa when at least half of
  its postings name an active term, a quarter to a half marked `golongan_campuran`; facets
  planning/method, review, documentation, version control, coordination ON, testing,
  deployment, maintenance OFF, each a switch whose effect is reported; two lists that are
  never competencies: "pendukung" (soft-skill and work-behaviour TERMS with postings,
  share and lift) and "sinyal lain" (held-back general duties, support-process families,
  and experience/credential requirements, empty until D1–D3 run in the chain)),
  `competency/priority.py` (`class-priority-v1`: the seven components of §3.6.5, each with
  a named basis: prevalence = share of the Indonesian postings, source support = employer
  or template groups, evidence quality, grounding, coherence, future lift, expert
  acceptance (never in the `model_only` score); percentiles inside a class × status cell;
  forms `demand_product` and `weighted_sum`, each `model_only` and `with_experts`; status
  always first, then score, then postings, then id), `competency/rank_metrics.py` and
  `competency/ranking_ablation.py` (`ranking-ablation-v1`: Jaccard@K, entries and exits,
  rank shift, Kendall's tau, NDCG@K and P@K tested on hand-made lists only; inert
  components reported as inert; reference format `c4-reference-v1` with a provenance
  block; a synthetic reference refused beside a real run), `dashboard_v3/classes_view.py`
  (public tab "Golongan & prioritas", shown only when a profile has class data, default
  order the profile's own rank; admin page "Pemeringkatan per golongan"), the draft
  `docs/experiments/drafts/PREREG_priority_score_DRAFT.md` ("DRAFT, NOT REGISTERED", 40
  settings each with a [TO DECIDE] row, a section "As a step of the framework", the
  proposed plan rows in Appendix A), suites test_classes 19, test_priority 23,
  test_ranking_ablation 13. Changed: `competency/delta.py` (`priority_order(order=…)`,
  default `"persistence"` = the old order), `competency/pipeline.py` (`--classes`, off by
  default), `competency/profile.py` (carries the class fields only when the side files
  exist and refuses a stale one), registry (199 entries, 92 starting values), README,
  `framework_methods.json` and the regenerated `docs/FRAMEWORK_METHODS.md`.
- **Reviews:** code review "sound with fixes", 6 findings (3 should-fix, 3 notes); method
  review "sound with fixes", 10 findings (5 should-fix, 5 notes). All 8 should-fix
  findings were fixed: (1) a competency without its own demand figure was scored on its
  other parts and could rank second; now it is unscored and last in its status (switch
  `missing_demand`); (2) the one flat list put all core competencies of every status
  before the process ones, so status no longer came first; now status first across
  classes (0 inversions on v17, was 1); (3) the freshness check ignored the term list,
  the evidence and the configuration; now all are checksummed; (4) the four-class reading
  was written as settled; it is now open question 1; (5) sprint-planning and Scrum
  families were shown as non-competencies although §2.7 names "perencanaan sprint"; now
  labelled as excluded by the reused cluster audit, not by the class rule (3 of 11 would
  be process); (6) the default form was called demand-led but at weight 1.0 is a plain
  product in which the other parts weigh as much as demand; renamed `demand_product` and
  described as it is; (7) the draft lacked the tie rule and several bases; completed, and
  its proposal line numbers corrected and checked by a test; (8) the term list's sources:
  only 15 of 115 rows quote a source word for word (89 are the developer's renderings, 11
  the developer's own readings); re-cited where a source did not say what it was cited
  for, and the counts are stated truly and held by a test.
- **Default order unchanged (checked by the implementer, and by the lead
  independently):** the 19 files of run v17 that existed before are byte-identical;
  `report.json` keys unchanged; a profile rebuilt in the scratchpad has the same order,
  rank and rank_v2 for all 972 recommendations; the lead's own check:
  `delta.priority_order` on v17's `competencies.json` gives exactly the rank order of
  draft `2026-0-draf13` (972 of 972). `docs/IMPLEMENTATION_PLAN.md` (mtime 2026-11-18) and
  every registered PREREG are untouched; KKNI appears in the new score code only in
  comments that say it never enters.
- **Numbers (ENGINEERING, v17, side files only):** classes (2.4 s): of 972 competencies 816
  teknis inti, 38 proses rekayasa, 118 sinyal lain, 24 mixed; of the 467 on the working
  list 449 teknis inti and 18 proses rekayasa (9 mixed); with every facet on, 113 would be
  proses rekayasa. Facet switches on the working list: testing +46, deployment +14,
  maintenance +40, planning off −4, review off −5, documentation off −9, version control
  and coordination 0. Lists: 99 supporting terms, 118 general duties, 11 support-process
  families. Priority (0.6 s): 854 scored, no missing or imputed component, prevalence on
  the Indonesian basis, future label "tidak tercantum" for all (the WEF table is
  unchecked). Ablation (1.0 s): grounding and the future lift are inert in both classes;
  source support repeats demand (Spearman 0.97); at weight 1.0 the teknis inti Top-10
  shares 2 of 10 with the demand order (Jaccard@10 0.1111, Kendall's tau 0.6644 against
  the demand order); without prevalence Jaccard@10 0.1111, tau 0.5204. No NDCG or P@K on
  real data (no C-4 answers exist).
- **Tests:** test_classes 19/19, test_priority 23/23, test_ranking_ablation 13/13,
  test_dashboard_v3 23/23 (was 21). Full sweep by the lead afterwards (every
  `tests/test_*.py`; test_annotation_server under `.venv`; git on PATH): 44 suites, 1,052
  tests, all passing, no traceback; the six pytest-style files print nothing, as
  documented.
- **Limits:** the class is assigned per competency after grouping, while §3.3.1
  classifies the evidence before grouping (a reading, stated in the draft); the term
  list is the developer's draft with one published source still to be chosen; the
  Indonesian rows are untested on real text and no second person has read a sample of
  class labels; the verb row "review" also reaches requirement and specification review
  ("Review system specifications", 10 postings), which §2.7 places in the core; the
  switch that would let a coherent process family become a competency is not built (it
  changes group statuses, so the chain); no C-1 loader for expert acceptance; the
  run-level ablations ("tanpa taxonomy linking", "P3-tanpa-persistensi") not computed;
  the C-4 packet export not built (it waits for her choice of cells).
- **Decisions left to the researcher:** 17 questions in the draft, each with the
  developer's recommendation; the ones that come first: the four-class reading (supporting
  TERMS and "other signals" as lists beside the two competency classes, in writing for the
  promotors, because sheet C-4 was validated with one column for all four); a narrow or
  wide process class and one published source for the boundary; the score's form and how
  much the other components may move demand (recommended `demand_product` at 0.5);
  equal weights until the promotors set them; register the draft before any C-4 answer is
  read. The class-aware score never becomes the default order before that.
- **Cost:** $0 (no paid model call; the chain was not run).

---

## EXP-060 — The future-relevance table checked against the WEF report: evidence for each row, and a checking sheet for the researcher

- **Date / status:** 2026-12-04, about 04:00 to 04:30 · DEVELOPMENT (reading of a
  published report; no code changed, no model call, nothing orders). The table
  `competency/future/external_prior_v1.tsv` is unchanged; no row is marked checked.
- **Question:** the 24 rows of the draft future-relevance table were carried over from the
  pre-approval `future_domains.csv` with hand-set names and scores (EXP-052). Twelve cite
  the WEF *Future of Jobs Report 2025*. What does the report itself say for each row?
- **How:** one read-only agent searched the report's text
  (`DATA/reference_sources/wef_future_of_jobs_2025.txt`, extracted from the PDF she supplied
  on 2026-12-03, 290 pages with page markers) and wrote the evidence to
  `DATA/competency/method_scripts_2026-11/reviews_2026-12-02/wef_row_evidence.json`. The
  lead checked every quote with a separate script: 47 of 47 quotes occur on the page given
  (whitespace normalised; the lead's first script reported 47 failures because its page
  split was wrong, corrected before any conclusion), and all 26 net-increase figures
  of Figure 3.4 occur on PDF page 37. The sheet was made by
  `make_wef_check_sheet.py` (same folder) as
  `competency/future/LEMBAR_PERIKSA_external_prior_v1.xlsx` (sheets Petunjuk, Periksa,
  Ukuran, Belum tercakup, Indonesia; formal Indonesian; a Ya/Tidak column, a decision list
  and a note column per row). `competency/future/SOURCES.md` points to it.
- **What the report says (to be confirmed by her in the PDF):** the report uses 26 skills
  of the WEF Global Skills Taxonomy (Table A2, p. 101); its technology skills are five (AI
  and big data; Design and user experience; Networks and cybersecurity; Programming;
  Technological literacy). Of the 12 rows citing WEF: 2 match exactly (WEF03 "Networks and
  cybersecurity", net increase 70; WEF08 "Technological literacy", 68); 6 partly (WEF01 and
  WEF02 are both "AI and big data", 87, so both would count one figure twice; WEF06 is
  "Environmental stewardship", 53, an attitude in the taxonomy; MCK04 is two skills,
  Analytical thinking 55 and Creative thinking 66; MCK05 is two, Resilience, flexibility and
  agility 66 and Curiosity and lifelong learning 61); not report skills: WEF04 (the word
  "cloud" does not occur in the 290 pages), WEF05 ("platform" does not occur; e-commerce only
  as a job role), WEF07 (human-machine collaboration is a mode of task delivery, not a
  skill), DEC01 (declining job roles only), DEC03 (no support; Programming rises, 27). Rows
  of other sources that the report could carry: ONET03 ("Design and user experience", 45),
  MCK03 (Leadership and social influence, Talent management, 58 each), partly ONET01
  (Programming, 27). Thirteen report skills are covered by no row (Systems thinking 51 …
  Manual dexterity, endurance and precision −24).
- **Which figure:** Figure 3.4 "Skills on the rise, 2025-2030" (p. 37) is the only change
  measure printed for all 26 skills globally ("Skills are ranked based on net increase,
  which is the difference between the share of employers that consider a skill category
  to be increasing in use and those that consider it to be decreasing in use."). It can be
  negative, so the registered starting rule (figure ÷ 100, kept in 0..1) would make a
  negative value 0. The share of employers expecting an increase is printed only per
  industry (Figure 3.5, top 10) and in country, region and industry profiles (top 5).
  Indonesia's profile (pp. 150–151) gives figures for its top 5 skills only (AI and big data
  100%, Creative thinking 77%, Technological literacy 71%, Networks and cybersecurity 71%,
  Analytical thinking 64%, read as shares, not net figures). Choosing the figure is hers.
- **Limits:** in the text extraction the skill names and the numbers of Figures 3.3 and 3.4
  are separate lists; they were paired by order and checked against the report's own
  sentences, but a few should be confirmed in the PDF. The report disagrees with itself
  twice (Programming net +27 in Figure 3.4 but "remains stable" on p. 43; Manual dexterity
  −24 in the figure but "24% … foreseeing a decrease" in the text). Some figures print no
  numbers in the text (2.2, 2.3, 3.6, 3.7, B3.1). Page numbers are PDF pages.
- **Cost:** $0.

## EXP-061 — The operating model, the service protocol, the user guide and the decision register (draft, switches off)

- **Date / status:** 2026-12-04 · DEVELOPMENT (code and documents; no chain run, no model
  call, no network, nothing committed). Last of the six promised items of the proposal
  audit (EXP-051). Workflow `wf_13cadd46-1bc` (build, then an independent code review and
  method review, then a fixing round), with the script `build-promised-item-wf_db416216-eb9.js`;
  full result in
  `DATA/competency/method_scripts_2026-11/reviews_2026-12-02/operating_model_build_and_reviews.json`.
- **Question:** the proposal promises an operating model for the framework as a service:
  who runs it, who decides at each human decision point (Tabel 3.3, H1–H6, each leaving an
  artefact), the release cycle (3.3.7: "misalnya per semester"), and a user guide. What can
  be built before the Define interviews have said who the operator should be?
- **What was built (all new files untracked):**
  - `governance/operating_model.json` (`operating-model-v1`): the one source of three
    Indonesian documents, generated by `governance/operating_model.py`:
    `docs/operasi/MODEL_OPERASIONAL.md` (598 lines), `PROTOKOL_LAYANAN.md` (666; SOP-1 to
    SOP-8 and a trouble table) and `PANDUAN_PENGGUNA.md` (221). Each carries the label
    "Rancangan awal, menunggu hasil wawancara". `check` fails if a document differs from the
    JSON; `figures` checks every figure against its source, and the 14 figures backed by a
    quotation against the number in the quotation.
  - `governance/decisions.py` (`decision-record-v1`): an append-only decision register
    (`DATA/governance/decisions.jsonl`, not yet created) with a checksum chain, date
    checks, and a "head" (the number of records plus the SHA-256 of the last line) so that
    a removed last line or a full rewrite is found by `verify --expect-head`.
  - Nine roles (one new: `PENELITI_DOMAIN`, Tabel 3.3's "Anotator/peneliti domain"). Who
    decides H1–H6, the expert review, Gate 1 and a new source is taken from the proposal
    ("decided" in the registry, with its source). Who decides the corpus declaration,
    stability, release and Gates 2–4 is left open with its options, and in either option an
    operator alone is refused.
  - Five switches, all off: `pipeline_reads_register` (the chain reads the three study facts
    from the register: `competency.pipeline --facts-from`, refused while off),
    `require_release_record` (publishing needs a RILIS record), `admin_register_page`
    (read-only page `dashboard_v3/register_view.py`), and two with no feature built
    (`admin_starts_free_run`, `guide_tab_in_public_dashboard`; a test fails if either is
    turned on). A switch is on only when it is set with a recorded decision. Nine settings
    (release cycle, operator seat, hosting, maintainer, where users open the dashboard,
    posting sentences shown, guide during the user tasks, rating role clarity, tasks T1/T5/T6)
    are empty.
  - Changed: `competency/profile.py` (`build(..., require_release_record=False,
    decisions_file=None)`; the register head enters a released profile's identity when the
    switch is on), `competency/pipeline.py` (`facts_for_run`), `dashboard_v3/admin.py`,
    `governance/config_registry.py`, `competency/framework_methods.json`, `.gitignore` (adds
    `docs/operasi/` while the draft label stands: the repository is public and the Define
    interviews run to the end of December 2026). Proposed plan rows:
    `docs/experiments/drafts/OPERATING_MODEL_plan_rows_DRAFT.md` (the plan itself is not edited).
  - Suites: `test_operating_model` 32, `test_decisions` 20; `test_dashboard_v3` 23.
- **Reviews:** code review 9 findings, method review 14; 13 were should-fix and all 13 were
  fixed, each with a test. Among them: the checksum chain alone could not see a removed last
  line (now the head); the switches were declared but not wired (now wired, one rule); a
  quoted figure was only checked for its quote, not its value; dates were not checked; the
  first version let the operator decide on the corpus and the release; table pages were cited
  from the section's start page (Tabel 3.3 is on p. 91, not 86); the documents could have
  been committed while informants are still being interviewed.
- **The lead's own checks:** a scratch profile built from run `e0_pool_all_v17` with every
  switch off has the same 972 ids, order, `rank` and `rank_v2` as draft `2026-0-draf13`; it
  differs only by side files written after draft 13 (classes, Spektrum/CP coverage).
  `docs/IMPLEMENTATION_PLAN.md` is unchanged (mtime 2026-11-18 22:26); no file in the
  instruments folder was added or changed. `python -m governance.operating_model check`: up
  to date; `python -m governance.config_registry --check`: up to date. All five switches are
  `false` and all nine settings empty in the JSON; no register file exists. The documents
  write every open choice as "belum diputuskan" with its options and pick none. The lead
  corrected one line of `docs/HANDOFF.md` that the build found: it said to register the
  local annotation stack in pilot mode, which would have started a second pilot collector
  beside the hosted one.
- **Numbers:** registry 227 entries: 114 starting values, 53 by design, 35 registered,
  25 decided. Full sweep: 46 suites, 1,104 of 1,104 tests pass (the six pytest-style suites
  print nothing, as documented in `CLAUDE.md` §3).
- **Decisions left to the researcher** (each with the developer's recommendation in the
  result file and in the chat of 4 December): who decides the corpus declaration, stability
  and release (recommended: the scientific lead, the operator only as recorder); who passes
  Gates 2–4 (the scientific lead, as for Gate 1); whether the scientific lead is the promotor,
  one code per promotor; whether she fills the new role "peneliti domain"; release cycle
  (recommended: monthly collection, a release every semester); operator seat (after the
  interviews); hosting (a private link with an access code, the corpus on the operator's
  computer); maintainer after the study (outside the claim, with a list of needs); where
  experts and trial users open the dashboard (an accompanied session on her computer);
  posting sentences outside accompanied sessions (short phrase and count only); the guide
  during the usability tasks (not before or during, so SUS items 4 and 10 are not biased);
  rating role clarity and workload (no new items, recorded as a limit, unless the promotors
  want the evidence); tasks T1, T5, T6 (build the three missing features before the trial
  rather than change the validated sheet C-7b); a free run from the admin page (keep the
  command line, record the difference from 3.3.7); the guide as a public tab (after the
  trial); the register kept local (codes only, its head copied into this log with each
  decision); when the three built switches go on (together, with the first real decision);
  committing the item (all of it together, after the interviews).
- **Not built:** the two switches without a feature; reading back filled workbooks (EXP-057).
  The H1 "records" cell of Lampiran A is a snapshot of 3 December (practice annotation done,
  hosted collector empty) and must be updated when the pilot starts.
- **Limits:** the documents are the developer's draft from the proposal and the instruments,
  written before the Define interviews; roles, the scientific-lead reading and every empty
  setting are design assumptions or open choices, not findings. Nobody outside the
  developer has read them. Nothing was tested with a user.
- **Cost:** $0.
- **Her answers (2026-12-04, later the same morning), recorded in
  `governance/operating_model.json` and the regenerated documents:** (1) who declares the
  corpus valid: "i'm thinking of developing an instrument that will validate the corpus,
  the validators will be three persons". Recorded as a third option of `KORPUS_VALID`
  (three validators judge the corpus with an instrument she will develop, and the scientific
  lead records the decision from their judgment), still "belum diputuskan"; stability and
  release were not answered and stay open. (2) Gates 2–4: the scientific lead, as for
  Gate 1 (now "decided", source her answer). (3) The scientific lead is the promotors "and
  me": the promotors and the researcher, each with an own code. (4) She fills
  "peneliti domain". Registry 227 entries, 111 starting values (was 114).
  `test_operating_model` 32/32, `test_decisions` 20/20, `test_config_registry` 6/6,
  `test_dashboard_v3` 23/23. Open from (1): the corpus-validation instrument is new (not in
  the validated v3.0 set) and would itself need validating before its judgment can decide.

## EXP-062 — Her answers (4) and (6) of 3 December built: a participation verb before a named activity is read on the activity's level; an adjective that names a kind of work names the object (`deterministic-v2.4`)

- **Date / status:** 2026-12-04 · DEVELOPMENT (rules and tests), then ENGINEERING (run v19
  and draft 14, below; run v18 was a fault and is superseded). Her go: "i think my RAM is
  free".
- **Question:** her answers of 3 December (EXP-049, "The researcher's answers to the six
  questions"): (4) "mendukung user acceptance testing" becomes a competency on the level of
  its activity; (6) an adjective that names a kind of work counts as naming the object, as in
  "continuous integration". In run v17, 13 rule statements were held on "Support …" only
  because the activity is on another level than the part (`support` and `mendukung` are on
  *apply* in the verb table, a developer-set row): "Support testing" (404 postings), "Support
  design" (73), "Support User Acceptance Testing" (34), "Support system design" (32),
  "Support System Integration Testing" (31), "Support root-cause analysis" (11) and seven
  smaller ones.
- **Why the rule is in the phrase reader, not in the statement:** a part is cut from its
  family by the level of each phrase's verb (`structure.split_by_level`). Changing only the
  statement's level would have made a second "Perform System Integration Testing" on C5 in
  a family whose postings already test (443 of 470). The reader already reads "perform code
  reviews" through its noun (the light verb is wording, the noun's verb sets the level);
  the general rule is that a participation verb is read the same way when the activity after
  it names what is worked on. Then the phrase counts with its family's level of that
  activity, and the grouping and the statement follow the same reading.
- **Built (`competency/statement.py`, rule method `deterministic-v2.4`):**
  - `ReadingConfig.participation_verb_reads_as_light` (on): `read_phrase` reads a phrase
    whose only verbs are participation (or light) verbs as `light+deverbal` when the noun of
    the activity names its object by `_activity_and_named_object` and both name the same
    activity noun; otherwise the phrase is read exactly as in v2.3 (the careful side). The
    statement builder no longer counts such a phrase's participation verb. Its count is in
    the run report (`reading_rules_that_acted`, "a participation verb before an activity
    that names its object is read as a light verb").
  - `ReadingConfig.kind_adjective_names_the_object` (on), word lists
    `named-object-words-v2`: an adjective right against the activity (English: just
    before it; Indonesian: just after it) names its kind, unless it is a quality word
    (`qualifiers.QUALITY_TERMS`, `_QUALITY_ID`), a vague or general modifier
    (`VAGUE_MODIFIERS`, `structure._GENERAL_MODIFIERS`, `_PLAIN_ADJECTIVES`), a manner word
    (-ly, `_NO_OBJECT_WORDS`) or one of 19 manner adjectives added in v2 (`proactive`,
    `rigorous`, `detailed`, `improved`, …). "berkelanjutan" names a kind only right after
    the activity ("integrasi berkelanjutan"). Count in the run report: "an adjective that
    names a kind of work names the object".
  - `_work_behind_participation` (the statement's fallback path) records a bare activity as
    bare before comparing levels when the first switch is on, so "Support testing" now says
    why it is held (no named object), not "another level".
  - All switches off is v2.3 (`LEGACY_READING` lists both). Registry regenerated (the
    switches are in "phrase reader settings").
- **Checked on phrases (the reader alone):** read on the activity's level: "support user
  acceptance testing" (test, C5), "Support root-cause analysis" (analyse, C4), "mendukung
  pengujian penerimaan pengguna" (menguji), "support continuous integration" and
  "mendukung integrasi berkelanjutan" (integrate), "support automated testing", "support
  functional testing". Kept on the participation verb (general duties): "support testing",
  "support deployment", "mendukung implementasi", "support timely delivery", "support
  smooth integration", "support proactive monitoring", "support detailed analysis" (first
  draft read it as a kind; "detailed" added to the manner list), "support production
  systems" (support as a service, her answer (5)), "support the implementation".
- **Known costs:** "end-to-end testing" does not count ("end-to-end" is a registered vague
  modifier); a mixed phrase with an Indonesian verb and an English noun followed by an
  Indonesian word ("mendukung deployment aplikasi") is not read as an activity by the
  reader (unchanged; its statement path of v2.2 handles it); an adjective outside the lists
  that only says how well ("successful" is listed, others may not be) would count as a kind.
- **Run v18 (`e0_pool_all_v18`, 08:42–08:54): a FAULT, superseded by v19, not to be
  cited.** Against v17: 973 competencies (972), working list 471 (467), summed demand of
  the working list 34,222 (33,761), held back as too general 171 (176). The rule acted on
  444 units (424 postings, 253 phrases); the kind-adjective rule on 17 units (17 postings,
  11 phrases). Participation report: evidence rewritten 2, read as light 0, kept 47,
  declined for naming no object 10, declined for another level 1. The intended effects
  were there: "Perform User Acceptance Testing" (C5) 4 → 34 postings, "Test integrations"
  (C5) 443 → 463, "Analyse root causes" (C4) 108 → 115; "Support testing" (391), "Support
  design" and "Support coding" stayed held, now with the note "names no object". **But the
  grouping changed too, and it should not have.** The grouping's work reader
  (`grouping.WorkReader`) uses the same phrase reader to find the one work a phrase names;
  with the new reading, the object of "support incident management" became "incident"
  instead of "incident management", so such phrases were keyed on the noun in front of the
  activity. Two families changed because of that: (a) "Perform incident management"
  (9 postings, on the working list in v17, her answer (3) example) was lost: its phrases
  moved to a work "incident" and the part of `cluster_h0389` for "management" fell below
  the split minimum; (b) the data-analysis family (`cluster_h0399`, held back in v17)
  merged into data development (`cluster_h0213`), which then gave "Analyse data" (254),
  "Monitor data quality" (206) and "Interpret data" (12) with employer text among their
  postings. Neither is what her answers asked for: (4) and (6) are about the verb and the
  level of a phrase, not about which work it names.
- **Repair (before run v19):** the grouping keeps reading a phrase's object as written.
  `WorkReader` holds a second reading setting, `_object_reading`, which is the run's
  reading with `participation_verb_reads_as_light` off, and `_object_words` uses it; the
  verb and the level still come from the full v2.4 reading. So the work keys of
  participation phrases are those of v2.3, and only their verb and level change. A test
  holds it: the work reader's object reading of "support incident management", "Support
  user acceptance testing" and "support continuous integration" equals v2.3's.
- **Run v19 (`e0_pool_all_v19`, 08:56–09:08, same command as v17:
  `python -m competency.pipeline e0 --all --tag e0_pool_all_v19 --allow-unverified-reference
  --classes`), ENGINEERING.** Same evidence as v17 (400,592 units from 18,667 postings);
  610 groups (486 sahih, 111 perlu dipecah, 13 penampung). Against v17:
  - 972 competencies (972), 971 with the same id; working list 468 (467), summed demand of
    the working list 33,802 (33,761); by level C2 1, C3 166, C4 36, C5 88 (87), C6 177;
    held back as too general 171 (176). Statements still on a participation verb: 47 (52).
  - The rule acted on the same 444 units (424 postings, 253 phrases) as in v18; the
    kind-adjective rule on 17 units (17 postings, 11 phrases).
  - **The two faults of v18 are gone:** "Perform incident management" (9, working list)
    and the other four parts of `cluster_h0389` are as in v17; the data-development family
    (`cluster_h0213`, four parts) and the data-analysis family (`cluster_h0399`, nine parts)
    are identical to v17 in statement, postings and status.
  - **What her answers changed (the intended effects):** "Perform User Acceptance Testing"
    (C5) 4 → 34 postings (its only blocker is `okupasi_unmapped`, as before; the part it
    came from, "Support User Acceptance Testing" (34) on C3, is now "Facilitate User
    Acceptance Testing" (4)); "Test integrations" (C5) 443 → 463 (from "Support System
    Integration Testing" (31) on C3, which leaves "Manage system integration testing" (8),
    now on the working list: in v17 it was held as too general); "Analyse root causes" (C4)
    108 → 115 (from "Support root-cause analysis" (11), which leaves "Perform analyses" (4));
    "Develop proposals" (C6) 41 → 45 and "Support proposal development" (5) is gone;
    "Perform data validation" (C5, 5) joined the working list (from "Implement data
    validation", 33 → 30); "Perform data migration" (31) is now "Migrate data" (29): the
    phrases "support data migration" no longer go through the participation rewrite of
    v2.2, so the statement takes the verb most phrases name. "Implement API testing" (C3)
    left the working list (5 → 4 postings, below the minimum of 5; one phrase moved to "Test
    API" on C5, 42 → 43). One new small part: "Test data migration projects" (C5, 2).
  - Still held on "support", now with the reason "names no object": "Support testing"
    (404 → 391), "Support design" (73), "Support system design" (32 → 31; "system" is a
    general noun, v2.3), "Support product development" (12), "Support engineering" (6 → 5),
    "Support research" (4), "Support coding" (3). One is still held for "another level": a
    "Support development of <a named product>" (4), where the noun names a product, not a
    kind of work.
  - Robustness against v17 (`robustness_v17_vs_v19.json`, `robustness-v2`): 970 paired;
    every v17 working-list item found, 466 of 467 still on the list (0.9979); top 25 / 50 /
    100 overlap 1.0; Spearman of shares over 466 candidate pairs 0.9997.
- **Statements (formulation v6, carried from v17):** `python -m competency.formulate --run
  DATA/competency/runs/e0_pool_all_v19 --all --out formulated --carry-from
  DATA/competency/runs/e0_pool_all_v17 --carry-refused --max-usd 0.25 --mark-max-usd 0.05
  --confirm-max-usd 0.02`. 444 carried over, 24 written again (those whose evidence
  changed); 449 of 468 accepted (v17: 450 of 467), so 19 working-list items have no
  statement (17). Newly refused: "Manage system integration testing" (8), "Deliver system
  designs" (7; accepted in v17), "Perform data validation" (5). Marked not work: 27 (27).
  Calls: writer `openai/gpt-5.4-mini` 34, marker `qwen/qwen3.8-flash` 35, confirmation 4;
  **cost $0.1189** provider-reported ($0.0940 + $0.0231 + $0.0018); not stopped by a cap.
  The rewritten statements vary in quality, as the writer does: better "Melakukan
  pengelolaan proses insiden" (was "Melakukan incident management"), "Melaksanakan pengujian
  integrasi" (was "... integrasi program"); worse "Mengintegrasikan automated tests dalam
  CI/CD" (was "Mengintegrasikan pengujian otomatis ke dalam alur CI/CD"; the English-word
  check is uneven, known), "Melaksanakan pemeliharaan basis data" (was "Memelihara basis
  data"), "Melakukan pemeliharaan automations", "Mendesain arsitektur dan desain sistem".
  Not repaired; listed for her reading of draft 14.
- **Side files of v19:** `coverage_spektrum_cp.json` (rerun after formulate,
  `--allow-unverified`), `ranking_ablation.json` (no reference: sheet C-4 not filled),
  DACUM chart (`dacum`: 116 general duties, 12 working items marked too general, 258 duty
  names), theme audit (`themes`); `classes.json`, `class_priority.json`,
  `future_relevance.json`, `by_stratum.json` from the run itself (`--classes`).
- **Draft `2026-0-draf14`** (`competency.profile.build`, previous draft 13): 972
  recommendations, 468 `eksploratif_menunggu_korpus`, 504 `eksploratif`; statement method
  `deterministic-v2.4`; built without a stale side file. Changelog against draft 13: up 1
  ("Manage system integration testing", no longer too general), down 1 ("Execute automated
  API tests", now below 5 postings), in 2 ("Perform data validation", "Test data migration
  projects"), out 2 ("Support proposal development", "Improve the verification and
  validation process", whose evidence went to the part on its activity's level). Rank:
  the top 10, 25 and 100 are the same sets as in draft 13, top 50 shares 49; 26 items moved
  5 places or more, among them "Perform User Acceptance Testing" 767 → 517 and "Perform data
  validation" 932 → 454.
- **Limits:** an ENGINEERING run on the postings collected so far, from an extractor not yet
  measured against the gold standard; nothing here is a finding. The participation and
  kind-adjective word lists are the developer's (`named-object-words-v2`), not reviewed by
  anyone else; no adversarial review of v2.4 was run. The grouping keys a participation
  phrase on its object as written (the v2.3 grouping, unchanged); only the phrase's verb and
  level follow the new reading.
- **Tests:** `test_competency` 90/90 (one new test with the reader, a family through
  `split_by_level`, the switches off and the fallback note; the test of EXP-049 now lists
  "continuous integration" and "automated deployment" as named and "proactive monitoring",
  "detailed analysis", "improved deployment" as bare); the version pins in
  `test_competency` and `test_grouping_split_merge` say v2.4. Full sweep before run v18:
  46 suites, 1,105 of 1,105. After the grouping repair the same test also holds the work
  reader's object reading (still 90 tests). Full sweep after draft 14: 1,104 of 1,105; the
  one failure was `test_operating_model.test_figures_equal_their_sources`, because the
  operating model quotes this log's spending total, which this entry raised; the two
  figures (`spend_total` 12.0590, `spend_upper` 12.6373) were updated, the documents and the
  registry regenerated, and `test_operating_model` 32/32, `test_config_registry` 6/6,
  `test_dashboard_v3` 23/23 pass. The operating model's other figures still name run v17,
  which they describe; they were not moved to v19.

## EXP-063 — Annotator AI's practice answers checked against the guideline

- **Date / status:** 2026-12-09 · CALIBRATION MATERIAL (practice split `practice_10`, the
  real collector; no model call). Practice sentences are not part of the pilot or of the
  gold standard; nothing here is evidence and no stored annotation was changed.
- **Data:** the researcher's admin export `annotations_practice_10_2026-12-09.zip`
  (`practice_10_AI.json`, `events.csv`, `progress.json`; kept in her Downloads folder,
  not in the repo). Annotator AI saved the 10 sentences on 2026-12-07 and 2026-12-08
  (first save 13:11 UTC on the 7th, last 08:37 UTC on the 8th; 29 save events).
- **Checked against:** guideline B v3.0 (AG-RPL-LIMA-v3.0) §3.1, §3.2, §4.1–4.5, §5,
  rules 6.1–6.10, §7.8, §7.15, §9, §11, §12, and Adendum 1 (rule 6.11). The developer
  read the answers; the readings marked "debatable" below are the developer's and are
  for the calibration session to settle, not an answer key.
- **Numbers:** relevance 7 RELEVANT, 3 NON_RELEVANT; has_5tag YA on 6 sentences, of
  which 4 have no span at all (sentences 3, 4, 6, 7 in sample order); 4 spans in total
  (sentence 8: SS + SH; sentence 10: SH + TT).
- **Why the four YA sentences have no spans:** the page saves once per added span. Each
  of the four was saved once before the final burst (the navigation save of relevance
  and has_5tag), while sentence 8 was saved 4 times and sentence 10 twice. The final
  burst (all 10 re-saved within 3 s at 08:37) is a new browser session re-sending what
  the server already held; it kept the spans of sentences 8 and 10. So spans were never
  added to sentences 3, 4, 6 and 7; nothing was lost by the page. The page shows a
  small grey caption ("Anda menjawab has_5tag YA. Silakan tandai span-nya …") when YA
  has no span; it did not stop the annotator.
- **Clear departures from the guideline:** (a) YA without spans, four times (§3.3:
  every entity of a YA sentence is recorded as a span). (b) Sentence 10: the tools are
  one TT span "C++, Visual Studio, or JetBrains"; rule 6.5 and §12 example 5 make each
  list item its own span, and the span stops before "IDEs" (6.4). (c) Sentence 8: the
  SS span runs from "work closely" to the end of the sentence (194 characters), so it
  takes in the SH span "deliver scalable, production-ready solutions" and two more
  actions; rule 6.1 (shortest span that keeps the meaning) and 6.5, and the overlap has
  no OVERLAP_POTENTIAL flag or parent_span_id (6.9). The SH span itself and the 6.11
  span "Creating, compiling, and debugging programs" follow the rules.
- **Agreeing with the guideline:** sentence 2 (RELEVANT, TIDAK, OUT_OF_SCHEMA for study
  programme and location; §7.8, §12 example 7), sentence 5 (benefits; NON_RELEVANT,
  §3.1), sentence 1 (company and role pitch; NON_RELEVANT is defensible).
- **Debatable, for calibration:** sentence 9 ("individu yang berkompeten dan
  bersemangat"): NON_RELEVANT, or RELEVANT with "bersemangat" as WB (§4.5); sentence 4:
  "Komunikatif" (adjective form, communication ability: SS by §5 question 4, WB by the
  §4.2 rule of thumb; AMBIGUOUS_LABEL), and whether "percaya diri" inside the appearance
  bracket is WB; sentence 3: "work autonomously" (SS "mengelola diri" or WB), "take
  initiative" (close to "proaktif", WB); sentence 6: activity and product nouns of UI/UX
  work after a general verb ("wireframes", "prototypes", "design systems"): SH, KN, or
  no tag; the guideline has no example (GUIDELINE_GAP); sentence 7: "Own the end-to-end
  development process" as SH, against "ownership mindset" as WB in §7.15.
- **Limits:** one annotator, ten sentences; the developer's reading of the debatable
  items is one reading. The annotator saved before the fuller SS/WB help went on the
  page (commit 4bba16f, 2026-12-09).

---

## EXP-064 — Warning signs that a posting may not be genuine: first counts, the faults found in them, and two repairs before the manual check

- **Date / status:** 2026-12-10 · ENGINEERING (flags only; no model call, no cost). Her
  agreement of 2026-12-09: "i agree for manual checks and flags warning signs". Nothing
  is removed and nothing downstream reads the flags (`tests/test_warning_signs.py`).
- **Rule:** `governance/warning_signs.py`, four signs, one switch each: `no_employer`
  (company field empty, a placeholder such as "Private Advertiser", or "<recruiter>
  client"), `personal_email` (gmail, yahoo, proton … in the e-mail field or the text),
  `chat_application` (a WhatsApp/Telegram link; a chat app within 6 words after an
  application word; an Indonesian mobile number), `payment_request` (a fee or deposit
  in a sentence with no negation, notice or disclaimer). Computed in
  `python -m governance.corpus_profile build` (`corpus-profile-v2`) on the text the
  hold-back guard lets a development read see (none is withheld yet).
- **Data:** all 86,302 eligible postings of ladder `20261209T165817Z` (EXP-065), all
  checked (`eligible_checked` 86,302).
- **Counts on the eligible postings (from `DATA/corpus_profile/manifest.json`):**

  | Version | no_employer | personal_email | chat_application | payment_request | any sign |
  |---|---|---|---|---|---|
  | `warning-signs-v1` | 1,518 | 56 | 219 | 166 | 1,946 |
  | `warning-signs-v1.1` | 1,518 | 56 | 51 | 25 | 1,647 |
  | `warning-signs-v1.2` (current) | 1,518 | 56 | 51 | 10 | 1,632 |

  v1.2 by stratum (Indonesia 6,280 / ASEAN 12,568 / OECD 67,454 eligible): no_employer
  356 / 197 / 965; personal_email 1 / 26 / 29; chat_application 41 / 9 / 1;
  payment_request 4 / 0 / 6; any sign 402 / 232 / 998. By code: no_employer empty 1,276,
  placeholder 115, client placeholder 127; chat_application app named 43, mobile number
  6, link 2. By portal: any sign on 1,286 of 81,755 Indeed postings, 345 of 1,903
  Jobstreet, 1 of 61 Google, and none on Glassdoor (1,021), Glints (907), LinkedIn (263),
  Kemnaker (227), Kalibrr (112) and Kitalulus (53), all of which give text and a named
  employer.
- **Faults found by reading masked matches** (`python -m governance.warning_signs probe
  14`; no address, number or company shown), repaired before any posting was drawn
  for the manual check; what a sign means did not change:
  - v1 → v1.1: "application fee" had no word end ("mobile application feel" matched;
    any "… feedback" after such a word would too); "wa" inside an address
    ("@…wa.gov") read as WhatsApp; the application word and the app could stand in
    different sentences or across a heading; a bare "applications" (a developer's
    "mobile applications (… WhatsApp)") counted as applying; notices worded "neither …
    nor … charge" and "fake application fees" read as requests; 0-prefixed office
    numbers in Dutch, Thai and Vietnamese postings read as Indonesian mobiles (a
    0-prefixed number now counts only in a posting for Indonesia; +62 anywhere). The
    repairs together took chat_application from 219 to 51 and payment_request from 166
    to 25; how much each repair contributed was not measured.
  - v1.1 → v1.2: all 25 fee matches were read. 7 are as designed (5 × visa fees "the
    responsibility of the successful candidate"; 2 × "interview fee IDR …", possibly a
    freelance interviewer's pay; for the reader to judge). 15 asked the candidate for
    nothing and were general kinds of text: 8 clauses on recruitment agencies' placement
    fees, 4 professional registration fees the employer pays, 3 fraud notices ("induce
    you to pay a fee", "apabila anda diminta membayar … agar diabaikan"). 3 stay as known
    false hits, because a rule for them would be a patch for this corpus: a
    coworking-space description (2) and a duty ("refunds, processing fees").
  - The 14 chat matches read in v1.1 were as designed (recruiters giving a WhatsApp
    number or link; one course advert with a mobile number).
- **Speed and robustness (same day):** the first v1 profile build never finished: the
  word-window pattern had overlapping character classes and backtracked exponentially
  on long descriptions. Disjoint classes plus cheap substring tests first: 10.3 s → 3.09
  s per 3,000 postings. Empty parquet cells (pandas NA) crashed the e-mail reading; now
  read as empty text. A test checks a hostile 32,000-character text in under a second.
- **Tests:** `test_warning_signs` 11/11 (with every trap case above),
  `test_corpus_profile` 15/15, `test_genuineness_check` 7/7, `test_config_registry` 6/6.
- **Limits:** the precision of each sign is unknown until the manual check
  (`PREREG_posting_genuineness_check.md`) is read; the word lists were written and
  repaired while reading masked matches of the same eligible postings from which the
  sample is drawn, so the precision the check measures for the flagged part is
  optimistic. `no_employer` counts an empty company field, which on some portals may be
  a field the adapter did not fill, not a hidden employer. A sign is not a judgement:
  recruiters often name no client, and a genuine vacancy can ask for a WhatsApp message.

---

## EXP-065 — The December collection round for Indonesia (first sessions)

- **Date / status:** 2026-12-09, 16:14 to 16:58 UTC · ENGINEERING (corpus
  accumulation; no model call, no cost). Run by `python -m acquisition.monthly run --go`
  on the sources' due date (her decision of 2026-11-29), query plan
  `monthly-roster-v1/202612`, look-back `hours_old` 794 (Indeed, Glints) and 793
  (Kemnaker, Kitalulus). Glints sessions s2 to s4 rest 24 hours between sessions and are
  run on the following days; this entry covers the first session of each platform.
- **Batches** (`DATA/corpus_raw/`, from each `manifest.json`):

  | Batch | Queries | Failed | Zero-row | Rows | Unique postings | New to the corpus | Of these eligible |
  |---|---|---|---|---|---|---|---|
  | `batch-202612-indeed-id` | 84 | 0 | 8 | 2,476 | 1,080 | 1,075 | 260 |
  | `batch-202612-glints-id-s1` | 25 | 0 | 0 | 750 | 369 | 298 | 196 |
  | `batch-202612-kemnaker-id` | 28 | 0 | 6 | 398 | 339 | 142 | 86 |
  | `batch-202612-kitalulus-id` | 84 | 0 | 56 | 197 | 82 | 76 | 20 |
  | **total** | | | | 3,821 | | 1,591 | 562 |

  "New to the corpus" = first sighting in a December batch (registry, earliest
  acquisition time); "eligible" = `eligible` in the ladder's record flags. A posting
  seen before keeps its first batch (still open, not new demand).
- **Ladder** `20261209T165817Z` (`results/corpus_audits/governance_ladder_20261209T165817Z.json`):
  N_raw 300,115; valid metadata 276,512; unique exact 205,049; unique near-exact
  177,520; unique 171,588; domain 88,607; **N_eligible 86,302** (85,018 without the
  conditional platforms). By stratum: Indonesia **6,280** (5,718 before the round; +562,
  equal to the sum of the new eligible postings above), ASEAN 12,568, OECD 67,454. Every
  country in the coverage gate passes its floor of 1,000; Indonesia remains below the
  proposal's 10,000.
- **Checks (runbook `ACQUISITION_CADENCE.md` §4 step 6):** every batch contributed
  eligible postings; no query failed; Kitalulus returned no row for 56 of its 84
  queries, against 54 of 84 in the November round (the platform lists few IT postings
  for the narrower terms; not a fault). Glints s1's `date_posted` reaches back to
  2023-02-02 (old postings still listed); the ladder's date window decides on them.
- **Limits:** Glints s2 to s4 not yet collected (due from 2026-12-10 23:02 local time).
  Counts are of the postings collected so far, not of a finished corpus.
- **Glints s2 (added 2026-12-11):** the daily run of 2026-12-11 09:07 did not fire, so
  the session was started by hand at about 18:41 local time with `acquisition.monthly
  run --go` (due since 2026-12-10 23:02; roster limits unchanged). `batch-202612-glints-id-s2`:
  25 queries, 750 raw rows, 399 unique records, 0 failed queries, finished 19:05.
  Ladder `20261211T120600Z`: N_raw 300,865; valid metadata 277,262; unique 171,824;
  domain 88,722; **N_eligible 86,417** (85,133 without the conditional platforms);
  Indonesia **6,395** (+115 since `20261209T165817Z`). Glints s3 and s4 rest until
  2026-12-12 19:05; the round's closing entry follows after s4.
- **Glints s3 (added 2026-12-12):** the researcher asked for it when it came due ("i
  believe it is time"); started at 19:23 local time with `acquisition.monthly run --go`
  (state READY since 19:05; roster limits unchanged; nothing else due).
  `batch-202612-glints-id-s3`: 25 queries, 750 raw rows, 558 unique records, 0 failed
  queries, 0 queries without rows, 0 detail failures, written 20:00 (2,128 s of
  querying). No block and no early stop. Ladder `20261212T130013Z`
  (`results/corpus_audits/governance_ladder_20261212T130013Z.json`): N_raw 301,615;
  valid metadata 278,010; unique exact 205,572; unique near-exact 177,994; unique
  172,045; domain 88,825; **N_eligible 86,519** (85,235 without the conditional
  platforms); Indonesia **6,497** (+102 since `20261211T120600Z`), ASEAN 12,568, OECD
  67,454 (both unchanged). ENGINEERING; no model call, no cost. Glints s4 (9 queries)
  rests until 2026-12-13 20:00; Jobstreet is due from 2026-12-13 23:44. The corpus
  profile and the sentence pool were not rebuilt.
- **Glints s4, Indeed ASEAN, and Jobstreet refused (added 2026-12-17):** `acquisition.monthly
  run --go`, started late on 2026-12-16 local time (the researcher: "the december collection
  needs to continue"), ended 2026-12-17 00:45. `batch-202612-glints-id-s4`: 9 queries, 270
  rows, 108 unique records, 0 failed. `batch-202612-indeed-asean`: 85 queries, 9,527 rows,
  5,871 unique records, 0 failed. **`batch-202612-jobstreet-id-s1` was not collected:** the one
  probe request was answered with HTTP 403, so the session was skipped, as built. Nothing was
  done to get round the refusal. All three Jobstreet sessions (60 queries) of the round are open.
- **Ladder `20261216T171618Z`, the first with `tabel-3.9-v1.1`** (EXP-080): N_raw 311,412;
  valid metadata 287,806; unique exact 211,450; unique near-exact 183,633; unique 177,506;
  domain 91,905; **N_eligible 89,619** (88,343 without the conditional platforms). Thailand has
  730 eligible postings, below the floor of 1,000 per country. Two things changed since
  `20261212T130013Z`, the rules and the postings, so they are separated here (record flags of
  both ladders compared; repeat sightings counted once):

  | | 12 December | Out, already collected | In, already collected | New postings | 17 December |
  |---|---|---|---|---|---|
  | Indonesia | 6,497 | 187 | 42 | 24 | **6,376** |
  | ASEAN | 12,568 | 83 | 94 | 3,585 | **16,164** |
  | OECD | 67,454 | 824 | 449 | 0 | **67,079** |

  Of the 1,094 that went out, 1,084 no longer pass the domain rule and 10 are now a duplicate of
  another posting. So Indonesia fell although the round added to it. New to the corpus: 56 from
  Glints s4 (24 eligible), 5,822 from Indeed ASEAN (3,585 eligible). The corpus profile and the
  sentence pool were not rebuilt.

## EXP-066 — What taking LinkedIn out would cost (for the draft decision K13)

- **Date / status:** 2026-12-11 · REHEARSAL (counts and two in-memory draws; nothing
  written to `DATA/`, no model call, no cost). Asked by the researcher ("yes, draft it",
  2026-12-11) after LinkedIn did not answer her request for permission. The decision is
  a DRAFT: `docs/corpus/drafts/K13_DRAF_mengeluarkan_LinkedIn.md`; nothing is excluded.
- **Question:** how much of the corpus, the pool, the pilot and the future main sample
  comes from LinkedIn, and does the main sample still meet its quotas without it?
- **Code built for it (switched off):** `governance/source_exclusions.py`
  (`source-exclusions-v1`) and its register `governance/configs/source_exclusions.json`
  (LinkedIn, K13, status `draft`). An entry acts only as `agreed` with a date and who
  agreed. It is read by `acquisition/run_batch.py` (refuses the source before any
  query), `governance/ladder.py` (governance 1.1.0: not eligible; ladder key
  `N_excluded_by_source_decision`, report block `source_exclusions`, flags column
  `source_excluded`), `governance/corpus_profile.py` (outcome `sumber_dikecualikan`)
  and `gold_standard/sample.py` (main draw only; pilot and practice never redrawn; main
  manifest block `source_exclusions`). `tests/test_source_exclusions.py` 10/10.
- **Raw batches** (`DATA/corpus_raw/*/records.parquet`): `batch-000` holds 19,491
  LinkedIn rows (Indonesia 1,832, ASEAN 1,304, OECD 16,355; collected 2025-11-29 to
  2025-12-05), none with a description; the source audit's "±10,5 ribu" is out of date.
  `batch-002c` (2026-10-29, under K1) holds 600 rows, 397 unique postings, 525 rows
  with a description.
- **Eligible** (`record_flags_20261209T165817Z.parquet`): 263 LinkedIn postings, all
  `batch-002c`, all Indonesia (238 English, 25 Indonesian): 4.2% of Indonesia's 6,280.
  Without them Indonesia has 6,017. ASEAN and OECD unchanged.
- **Pool** (`sentence_pool.parquet`, 2026-11-16): 235 LinkedIn postings, 5,974 of
  662,248 sentences (0.9%), all Indonesia. `pilot_100`: 2 LinkedIn sentences (Indonesia,
  English postings); `practice_10`: none. Glassdoor, not part of K13: 1,021 eligible
  (OECD), 128 pool postings, 6,010 sentences, 5 pilot and 2 practice sentences.
- **Main draw, simulated twice in memory** (seed and rules of `gold_standard.sample`,
  `MAIN_N` 1,200, group cap, pilot and practice groups quarantined; the on-disk pilot
  was first checked to equal today's pilot draw). Without the exclusion: 1,200 sentences,
  Indonesia/ASEAN/OECD 540/240/420, Indonesian or mixed in Indonesia 326 (60.4%, design
  minimum 60%), **15 LinkedIn sentences**, 1,146 postings. With LinkedIn excluded:
  1,200, 540/240/420, 326 (60.4%), 0 LinkedIn, 1,141 postings; 160 candidate sentences
  from 95 postings removed; 770 of the 1,200 sentences are the same as in the first draw
  (a different candidate frame reshuffles the seeded draw).
- **Found on the way, not caused by K13:** in both draws ASEAN has 0 Indonesian or
  mixed sentences against its design minimum of 30% (`MIN_LOCAL_LANG_SHARE`, a design
  value, not registered). The ASEAN pool holds 67 such sentences within the language and
  length filters; all 67 sit in leakage groups that touch a pilot or practice posting, so
  the quarantine removes every one.
- **Public exposure:** the pre-purge history (backup bundle of 2026-11-17) was searched;
  the per-row data files that were once in git name Indeed as their source, and their
  "linkedin" matches are an employer name or posting text. The three `DATA/preprocessing`
  CSVs that hold batch-000's LinkedIn rows were never committed.
- **Limits:** the main sample is not drawn; the simulation uses the pool of 2026-11-16,
  which does not hold the December round. Counts are of the postings collected so far.

---

## EXP-067 — Annotator AV's practice answers checked against the guideline

- **Date / status:** 2026-12-11 · CALIBRATION MATERIAL (practice split `practice_10`,
  the hosted collector; no model call). Practice sentences are not part of the pilot or
  of the gold standard; nothing here is evidence and no stored annotation was changed.
- **Data:** the admin export fetched by the developer from the hosted collector on
  2026-12-11 (`GET /admin/export?split=practice_10`, admin code read from the local
  token file, nothing printed), kept outside the repo in
  `D:\Downloads\annotations_practice_10_2026-12-11\` (`practice_10_AV.json`,
  `practice_10_AI.json`, `events.csv`, `progress.json`). AV saved the 10 sentences on
  2026-12-11 between 10:50:30 and 11:03:57 UTC (37 saves; sentence 10 eleven times),
  about 80 seconds a sentence. AI's record is unchanged since 2026-12-08.
- **Checked against:** guideline B v3.0 (AG-RPL-LIMA-v3.0) §3.1, §3.2, §4.1–4.5, §5,
  rules 6.1–6.10, §7.8, §7.15, the worked examples of §12, and Adendum 1 (rule 6.11),
  read from the .docx files. Sentence numbers are the sample order, as in EXP-063.
- **Numbers:** relevance 7 RELEVANT, 3 NON_RELEVANT; has_5tag YA 4 (sentences 7–10),
  TIDAK 3 (1, 2, 5), **unanswered 3 (3, 4, 6), all three with spans**; 26 spans
  (WB 7, SS 7, KN 6, SH 3, TT 3); OVERLAP_POTENTIAL on the 5 spans of sentence 10; no
  AMBIGUOUS_LABEL and no sentence-level flag anywhere. Same relevance as AI on 8 of 10
  (differ on 2 and 9); descriptive only, practice sentences are not scored.
- **Clear departures from the guideline:**
  (a) has_5tag left blank on sentences 3, 4 and 6, which have 5, 5 and 3 spans (§3.2;
  checklist "Penanda has_5tag telah diisi"). The page showed its warning "Pertanyaan
  has_5tag belum dijawab"; a blank is stored as blank and counts as "not answered" in
  the agreement step. This is the mirror of AI's fault (YA without spans).
  (b) Sentence 2 (study programme and location requirements) NON_RELEVANT; §3.1 counts
  education among requirements, and §7.8 with §12 example 7 give RELEVANT, has_5tag
  TIDAK, OUT_OF_SCHEMA.
  (c) Sentence 10: the SKILL_HARD span runs on to "…using C++, Visual Studio, or
  JetBrains IDEs"; rule 6.8, Adendum 1 ("nama teknologi tetap dipisahkan dari
  tindakan") and §12 example 6 ("Write unit tests" without "using Jest") end it at
  "programs". The three TOOL_TECHNOLOGY spans are right (6.5), and the OVERLAP_POTENTIAL
  flags with a parent are the right mechanism, but here the overlap exists only because
  the SKILL_HARD span is too long. KNOWLEDGE "programs" is not a concept to be
  understood (§5 question 3).
  (d) Sentence 8: "work closely with product managers, UX designers, and backend
  engineers" is not marked; §12 example 3 marks the near-identical "Collaborate
  effectively with product, QA, and design teams" as one SKILL_SOFT span.
  (e) Sentence 7: SKILL_HARD "end-to-end development process" drops its verb "Own"
  (rule 6.2: the verb stays when it is part of the ability); "research experiments" and
  "production code" as KNOWLEDGE are the two ends of the process, not concepts to be
  understood (§5 question 3).
  (f) Sentence 9: SKILL_SOFT "mendukung pertumbuhan perusahaan secara berkelanjutan":
  the subject of "mendukung" is "pengembangan teknologi informasi", so it says what the
  technology will do, not an ability asked of the candidate (§4.2 definition).
- **Agreeing with the guideline:** sentences 1 and 5 (company pitch, benefits:
  NON_RELEVANT, §3.1); sentence 8's SKILL_HARD "deliver scalable, production-ready
  solutions" and SKILL_SOFT "mentoring junior team members"; sentence 10's list split
  (6.5) and its start at "Creating" without "Experience and/or education must include"
  (6.3, 6.11); sentence 3's "manage multiple priorities" as SKILL_SOFT (§4.2
  "mengelola kegiatan kerjanya").
- **Debatable, for calibration:** sentence 3 "Independent" WB, "Collaborative" SS,
  "work autonomously" and "take initiative" WB (the adjective rule of thumb against §4.5's
  exception and the §5 order; see the researcher's question of 2026-12-10); sentence 4
  "handal dalam public speaking" (is "handal dalam" an opening phrase, 6.3?), "mampu
  berinteraksi dengan klien" unmarked, "rapi, profesional, percaya diri" inside the
  appearance bracket, no OUT_OF_SCHEMA for sex, marital status and appearance (the flag
  is "bila perlu"); sentence 6: KNOWLEDGE for three of the seven listed items
  ("wireframes", "high-fidelity UI", "design systems", not "prototypes", "user flow",
  "validation", "developer handoff"): the label is the GUIDELINE_GAP of EXP-063, the
  partial list is a consistency point; sentence 8 "driving engineering best practices"
  SS (leading) or SH; sentence 9 RELEVANT with "bersemangat" WB (AI: NON_RELEVANT).
- **Limits:** one annotator, ten sentences; "debatable" items are the developer's
  reading and are not an answer key. AV worked after the fuller SS/WB help went on the
  page (commit 4bba16f, 2026-12-09).
- **Reset (2026-12-11, about 19:05 local):** at the researcher's request ("clear the AV
  practice data so he can practice from scratch again"), AV's 10 practice rows were
  deleted on the hosted collector, so AV can redo the practice on the page with the span
  reminders and the illustrated guide (commit 43052a9). Nothing else changed: AI's 10
  practice rows stay, the 80 save events stay, and one event
  `practice_reset_by_researcher` records the reset (81 events after). The collector held
  no pilot or main answers. The answers analysed above are kept twice: the full database
  copy taken just before
  (`D:\Projects\_skill-extraction-ops\backups\collector_2026-12-11_before_AV_practice_reset.sqlite`,
  also on the collector's volume) and the export of the same morning
  (`D:\Downloads\annotations_practice_10_2026-12-11\`). A second AV practice, if analysed,
  is a new entry, not a change to this one.

## EXP-068 — Dictionary versions 4 and 5: O*NET 31.0 and ESCO v1.2.1 from the local downloads

- **Date / status:** 2026-12-11 · DEVELOPMENT. Free: no model, no network.
- **Why:** the researcher's taxonomy downloads (`docs/skill-taxonomy/`, local only) showed
  that the dictionaries in use rest on O*NET 30.2 (v2) and on an ESCO version that was
  never recorded, because v3 read ESCO through its web service on one day (EXP-021). She
  agreed on 2026-12-11 to build new versions from her files. Nothing old was changed: v1,
  v2 and v3 keep their hashes (a test pins all five).
- **Sources:** O*NET 31.0 Database, August 2026 release, file *Software Skills*
  (`software_skills.csv`, 31,821 rows; SHA-256 `6aabb96b…`), USDOL/ETA, CC BY 4.0. ESCO
  v1.2.1, download "classification - en - csv" (`skills_en.csv` SHA-256 `d03b10ef…`,
  `broaderRelationsSkillPillar_en.csv` `56b70f48…`, `skillGroups_en.csv` `644b68a1…`),
  European Commission. The full hashes are in each version's `SOURCES.md`.
- **Method:**
  - `v4` = v1 + O*NET 31.0 (`fivetag/build_lexicon_v4.py`). Same filter and same rewriting
    rules as v2: the builder imports v2's rule functions, it does not copy them. Only the
    reader is new, because 31.0 names the file and its columns differently ("Workplace
    Example", "Element Name" in place of "Example", "Commodity Title").
  - `v5` = v4 + the ICT branch of ESCO v1.2.1 (`fivetag/build_lexicon_v5.py`): every
    concept directly under a group of ISCED-F 061, sorted by v3's rule functions
    (imported), plus three added rules, each a switch (see "First trial").
  - Each pair was compared with `python -m fivetag.compare_lexicons` under E0 rules
    `e0-rules-v3`: on the three development sets, and on the pool sample of seed 7 (20,021
    sentences of 581 postings, read through the hold-back guard: 18,667 postings read,
    none withheld).
- **What the sources changed:**
  - O*NET: 199 names pass the filter in 31.0 (194 in 30.2); 170 entries added to v1 (165
    in v2). Technology entries: 416 in v2, 421 in v4. Three entries of v2 are gone
    (InVision, Magellan Firmware, React Redux); eight are new (Microsoft Power Platform,
    Power Platform, Microsoft Playwright, Google Looker Analytics, Looker Analytics, REST
    Assured, Autodesk Navisworks, NavisWorks Jetstream).
  - ESCO: 355 concepts (50 computer use, 126 database and network, 163 software
    development, 16 residual) against the 295 of the November reading; 292 are in both, 63
    are new, 3 are gone. 182 technology entries and 203 knowledge terms added (v3: 232 and
    150). The alternative labels differ a great deal between the two readings: 72
    technology entries of v3 are not in v5, almost all old version names from
    alternative labels ("Php 5.3", "SQL Server 2008", "Adobe Photoshop CS4").
- **First trial, with v3's rules only, and what it showed** (built in a scratch folder,
  never in the repo): 203 technology entries and 206 knowledge terms. The development
  sets changed (conformance 132 to 133 spans, SkillSpan batch 2 121 to 122): both new
  spans were the knowledge term "web services" matched inside "Amazon Web Services". On
  the pool sample 17 of the 228 new spans were that term (at least 3 of them inside the
  product name); "adobe creative suite", which v1.2.1 writes in lower case, was sorted as
  knowledge (4 hits); and v1.2.1 carries alternative labels that describe a use of a
  product ("COBOL applications", "coding in Angular", "MATLAB algorithms": 24 such entries;
  the November reading had none among its 163), one of which took the place of "COBOL" in a
  sentence. Three rules were added to `build_lexicon_v5.py`, each a field of `Rules`; all
  off gives v3's rules back (a test holds it):
  - `alt_label_must_be_a_name`: an alternative label is taken only when it starts with its
    name and does not end in a common word (24 entries dropped);
  - `vendor_led_title_is_product`: a common-noun title that starts with a vendor name of
    v2's list is a technology (2 entries moved: adobe creative suite, Oracle Application
    Development Framework);
  - `stoplist_bars_knowledge_terms`: v2's stoplist also bars knowledge terms (1 entry:
    "web services").
- **Result, v2 against v4:** no change on the three development sets (same spans: 132,
  61, 121). Pool sample: technology spans 5,495 and 5,499; sentences with a technology
  2,641 and 2,646; the other four tags identical. Six spans only under v4 ("power
  platform" 5, "microsoft power platform" 1), two only under v2 ("invision").
- **Result, v3 against v5:** no change on the three development sets. Pool sample:
  knowledge spans 1,181 and 1,376 (+195, 16.5%), sentences with a knowledge span 1,022 and
  1,172; technology spans 5,513 and 5,526 (+13); hard skill, soft skill and work behaviour
  identical (4,457; 1,913; 925). 210 spans only under v5, 2 only under v3. Most frequent
  new spans: machine learning 84, data engineering 34, computer vision 19, operating
  systems 18, deep learning 13, data analytics 12, power platform 5, knowledge base 5,
  adobe creative suite 4, quantum computing 4, VB.NET 3.
- **Versions:** v4 SHA-256 `117b1d8f5e6251c2…`, v5 `ce520a6849bf6f2c…` (both in
  `docs/CONFIG_REGISTRY.md`). No default moved: `fivetag` loads v1, the competency chain
  v2, the time analysis and the future weight v3. Run v19 and profile draft 14 stay on v2
  and v3. The readers of v3's tables can read v5's (`temporal.esco_parents("v5")`,
  `future.category_index("v5")`; a test holds it).
- **Files:** `fivetag/lexicons/v4/`, `fivetag/lexicons/v5/` (with `SOURCES.md`,
  `ONET_DERIVATION.tsv`, `ESCO_DERIVATION.tsv`, `ESCO_ICT.tsv`);
  `DATA/fivetag/lexicon_compare/v2_v4.json`, `v3_v5.json` (local);
  `tests/test_lexicon_versions.py` (18 tests).
- **Limits:**
  - The new hits were read by the developer only (about 40 contexts); there is no
    precision estimate. "Data Engineering" is sometimes a team's name ("partner with Data
    Engineering"), not a field of knowledge.
  - The three added rules and the sorting rule are the developer's; no expert has read
    `ESCO_DERIVATION.tsv`. The first trial was read on the same pool sample the result is
    reported on, so the result is optimistic for v5 in the way EXP-021 was for v3.
  - v4 and v5 change nothing until a run is started with them. Whether the next run and
    the confirmatory runs use them is the researcher's decision; a run on v5 will find
    more knowledge terms than run v19 did, so its figures are not comparable with v19's
    without saying so.
  - In v4 and v5 the column `onet_commodity_title` of `ONET_DERIVATION.tsv` holds the
    O*NET 31.0 element name; `competency/grouping.py` and `competency/structure.py` still
    read v2's table by a fixed path and were not changed.
  - `docs/FRAMEWORK_METHODS.md` still describes v1 to v3 only.
- **Decision (2026-12-11, late evening):** after reading the result above and an
  explanation of what the versions would change, the researcher decided to use them:
  "alright lets use the dictionary". Built the same evening:
  - One value, `competency.CHAIN_LEXICON = "v5"`, is now read by every step of the chain
    that names a dictionary: the rule extractor of a run (`pipeline --lexicon`, `endtoend`,
    `temporal.run_pool`), the O*NET classes of the tools (`grouping`, `structure`), the
    technology names the phrase reader treats as names (`structure._tool_words`, until now
    the union of v2 and v3), the ESCO parent groups (`temporal.esco_parents`) and the
    category links of the future weight (`future`). Before, three places named v2 and two
    named v3. `--lexicon v2` still reproduces the old extractor for one run.
  - At that point `fivetag`'s own default was still v1 and the dictionary of the
    benchmark's E0 condition was open. **Second decision, the same night:** asked which
    dictionary the rule-based baseline uses when the models are compared on the gold
    standard, she answered "let's use version 5 there too". `fivetag.lexicon.DEFAULT_VERSION`
    is now `v5`, and `competency.CHAIN_LEXICON` is that same value (imported, not a second
    constant), so E0, D1, D2, the router and the competency chain read one dictionary. The
    decision was taken before any gold-standard annotation of the pilot or main set
    existed and before any test label was opened. Consequence for the numbers above this
    entry: every earlier figure that names no dictionary version was made with v1 (E0, D1,
    D2 and the router on the development sets), and the chain's runs up to v19 with v2 and
    v3; each is reproduced by naming its version. The registry row "default lexicon of
    fivetag" changed from v1 to v5 with this note.
  - The O*NET class of every tool both releases list is the same in v2's and v5's tables
    (291 names compared, 0 differ; the class names are identical), and every class the
    structure step leaves out exists in both, so the rules that read a tool's area read as
    before. Five names are only in v2's table (InVision, Jest, Magellan Firmware, React
    Redux and one spelling), thirteen only in v5's (among them LangChain, Hugging Face,
    Playwright, Prometheus, Power Platform).
  - Registry: new row "lexicon of the competency chain" = v5, decided. Method description
    (`competency/framework_methods.json`, `docs/FRAMEWORK_METHODS.md`) updated.
  - **Not yet done: no run has been made with v5.** Run v19 and draft 14 were made with v2
    and v3 and stay the current run and profile until a run v20 exists. Run v20 on the same
    sentence pool as v19 will show what the dictionary alone changes (same 18,667
    postings, same rules); it needs free memory on this computer and a small paid step
    for the statements whose evidence changes (within the $9 approved on 2026-11-22, of
    which $4.30 is used).

## EXP-069 — The taxonomy's measures for the January–June 2027 hold-back, registered

- **Date / status:** 2026-12-11 (evening) · DEVELOPMENT (documents only; no code, no
  model call). A registration, not a measurement; no number here is a result.
- **Why:** the taxonomy article (local manuscript C, rewritten on 2026-12-11 as a
  framework for a living skills taxonomy) tests a release against the held-back window
  of `holdback-v1`. That registration (EXP-056) names only the competency measures, so
  the taxonomy's three measures were fixed nowhere with a date, and the article's
  held-back result would have been exploratory.
- **What was registered:** `docs/experiments/PREREG_taxonomy_holdback.md`
  (`taxonomy-holdback-v1`), from the draft `drafts/DRAFT_PREREG_taxonomy_holdback.md`
  (kept unchanged). At the single opening of `holdback-v1`: M1 alias coverage (share of
  posting–form pairs whose normalized form belongs to a concept of the release; interval
  from a bootstrap over employer or template groups, 2,000 resamples, fixed seed);
  M2 concepts the held-back postings form that match no concept of the release
  (Equation 5 of the article, frozen τ and μ), with the share of postings naming one;
  M3 the share of emerging concepts still meeting the floors of Equation 2, beside the
  same share for established concepts. Each is read beside the same measure one window
  ahead in the back-tested releases; no pass mark. The release compared is the automated
  one before human review, built only from postings and reference files available on
  2026-12-31. Confirmatory only if the taxonomy configuration and the release are frozen,
  with hashes named in the selection receipt, before the opening; the opening is not
  delayed for the taxonomy.
- **Her answers:** "yes to Q1, Q3, Q4, Q2" (all four with the developer's
  recommendation).
- **State of the data at registration (22:53 WIB):** `python -m governance.holdback
  status`: window not opened; 0 postings withheld of 18,667 (sentence pool), 85,740
  (posting keys) and 228,187 (raw registry, first sighting). No posting dated inside the
  window has been collected.
- **Cost:** $0.
- **Limits:** the registration's date becomes checkable when the file is committed (not
  yet: she says when). Not agreed with the promotors yet. No code computes M1–M3, and the
  taxonomy stages are not in `docs/IMPLEMENTATION_PLAN.md`: building them needs her
  decision. `holdback-v1` is unchanged.

## EXP-070 — Run v20: the chain with dictionary v5, and what a 0.2% change of the evidence does to the list

- **Date / status:** 2026-12-11 23:34 to 2026-12-12 00:13 · ENGINEERING (free; no model
  call). Written by the code session; EXP-071 below was written earlier the same night by
  the manuscript session, which is why the numbers are out of time order.
- **Question:** the researcher decided on 2026-12-11 that the project reads dictionary v5
  (EXP-068). What does the dictionary alone change in the competency list, on the same
  postings as run v19?
- **Data:** the sentence pool as it stood for run v19 (662,248 sentences, 18,667 postings;
  the postings collected so far; nothing held back yet). Not rebuilt after the December
  round.
- **Runs:**
  - `e0_pool_all_v20`: `python -m competency.pipeline e0 --all --tag e0_pool_all_v20
    --allow-unverified-reference --classes` (the command of v19; the dictionary is now the
    default `CHAIN_LEXICON` = v5). 23:34:46 to 23:54:17; the chain itself 685 s.
  - `e0_pool_all_v20_lexv2` (diagnostic): the same command with `--lexicon v2`, so today's
    code with the extractor dictionary of v19. 23:56:36 to 00:13:39.
  - Versions: E0 rules `e0-rules-v3`, `zoning-v2`, `grouping-v2.4`, statement
    `deterministic-v2.4`, `contract-v3`, `robustness-v2`; dictionary v5
    (`ce520a68…9760a`) against v2 (`e026212f…6c808`).
- **Check first: is the difference the dictionary and nothing else?** Yes.
  `e0_pool_all_v20_lexv2` equals v19 in every competency: 972 of 972 with the same id,
  statement, level, number of postings and status; the same evidence counts per tag; 610
  groups. So the chain is deterministic, and nothing changed since v19 except the extractor's
  dictionary. In particular the chain's own use of the dictionary (the O*NET classes in the
  grouping and the structure, the tool words) changed nothing: with the extractor on v2 and
  those tables on v5, the list is v19's.
- **What the dictionary changed in the evidence** (v19 → v20, evidence units after the
  sentence filter):
  | Tag | v19 | v20 | gained | lost |
  |---|---|---|---|---|
  | SKILL_HARD | 128,117 | 127,873 | 2 | 246 |
  | KNOWLEDGE | 31,607 | 41,701 | 10,097 | 3 |
  | TOOLS_TECH | 166,365 | 167,725 | 1,648 | 288 |
  | SKILL_SOFT | 55,224 | 55,220 | 0 | 4 |
  | WORK_BEHAVIOR | 19,279 | 19,279 | 0 | 0 |
  - KNOWLEDGE gained most: "machine learning" 2,389, "data engineering" 1,424, "data
    analytics" 747, "agile development" 617, "operating systems" 565, "data models" 506,
    "data warehouse" 440, "cloud technologies" 413, "deep learning" 388, "computer vision"
    341 (ESCO v1.2.1 concepts).
  - SKILL_HARD lost 246 units in 61 distinct phrases, 0.19% of the units: phrases that are
    now a knowledge term as a whole ("agile development" 85, "computer programming" 39,
    "iterative development" 31, "web programming" 13; which rule of the extractor
    hands them over was not traced). Postings with hard-skill evidence: 17,312 → 17,308.
  - TOOLS_TECH: longer names win ("ms sql server" 117 gained, "sql server" 115 lost) and
    new names enter ("power platform" 321, "abap" 156, "vb" 92, "ldap" 85).
- **What that did to the list.** Competencies are built from SKILL_HARD only, so the
  grouping received 99.8% the same input (3,973 against 3,981 distinct items into the
  clusterer). The list changed far more than that:
  | | v19 | v20 |
  |---|---|---|
  | groups | 610 (486 sahih) | 593 (468 sahih) |
  | competencies | 972 | 929 |
  | working list (`eksploratif_menunggu_korpus`) | 468 | 460 |
  | summed demand of the working list | 33,802 | 34,425 |
  | by level, working list | C2 1, C3 166, C4 36, C5 88, C6 177 | C2 2, C3 155, C4 36, C5 88, C6 179 |
  - By statement and level, 368 of the 465 distinct working-list statements of v19 are on
    v20's working list too; they carry 93.5% of v19's working-list demand. 97 are not (12
    of them exist in v20 off the list), and 88 of v20's 456 are new (16 existed in v19 off
    the list).
  - The top of the list by postings: same statements in the top 10 / 25 / 50 / 100: 8 /
    23 / 44 / 92.
  - `robustness_v19_vs_v20.json` (pairing by the phrases a competency is made of, or a
    unique statement): 778 paired; 85.5% of v19's working-list items found, 81.8% found
    on the working list; top 25 / 50 / 100 overlap 0.92 / 0.88 / 0.93; Spearman of shares
    over 383 candidate pairs 0.967. Pairing by evidence sentences: 81.2% found. For
    comparison, v17 → v19 (identical evidence, one statement rule changed): 99.8% found,
    top overlaps 1.0, Spearman 0.9997 (EXP-062).
  - Direct effects, as expected: "Perform agile development" (131 postings) and "Perform
    computer programming" (36) left, because their phrases are knowledge now.
  - Regrouping, not caused by any dictionary entry: "Define requirements" (769) and "Build
    APIs" (583) are new and enter the top 10; "Develop models" 1,071 → 437, "Deploy models"
    611 → 323, "Deploy applications" 224 → 9, "Build systems" 304 → 5 (now off the list),
    "Perform automated testing" 1,454 → 1,691. Two new working-list statements are faulty:
    "Write unit" (33; the object is cut) and "Melakukan troubleshooting" (42; an Indonesian
    statement among English ones). Neither exists in v19.
- **Reading.** The dictionary's own effect on the competency evidence is small and
  explainable. The grouping step turns a 0.19% change of its input into a change of about
  a fifth of the working list's statements, while the bulk of the demand (93.5%) stays on
  identical statements. This is a first measurement of what every competency's blocker
  `stability_not_validated` stands for: the membership of the list below its top is not
  stable under a very small change of the evidence. It was not caused by a code fault (the
  diagnostic run reproduces v19 exactly).
- **Not done, on purpose:** no statements were written for v20 (`competency.formulate`,
  paid) and no profile draft 15 was built. Draft `2026-0-draf14` from v19 stays the
  profile the dashboards show, until the researcher decides. Reasons: about 88 statements
  would have to be written for a list that the next run on the rebuilt December pool will
  regroup again; and a draft whose list differs by a fifth for a reason that is not a
  finding about the market would mislead a reader of the dashboard.
- **Cost:** $0.
- **Files (local):** `DATA/competency/runs/e0_pool_all_v20/` (with
  `robustness_v19_vs_v20.json`), `DATA/competency/runs/e0_pool_all_v20_lexv2/`.
- **Limits.** Engineering runs on an extractor that has not been measured against the gold
  standard; none of the competencies is a finding. One perturbation is one observation: it
  shows that the list can move this much, not how much it moves on average. Which part of
  the grouping amplifies the change (the density clustering of the first stage, the
  attachment of the tail, the split and merge rules) was not separated. The comparison by
  statement is stricter than the pairing of `robustness-v2`; both are given.
- **Proposed next (not started, hers to decide):** a stability check of the grouping as its
  own experiment: leave out a random small share of the hard-skill phrases, several times
  with fixed seeds, and report how much of the working list and of its demand returns
  (Jaccard of the top K, as Tabel 3.14 names it), stage by stage. It is free (about 12 to
  20 minutes a run) and belongs before the confirmatory run, because "siap ditelaah formal"
  needs the stability fact.

## EXP-071 — A unitizing agreement coefficient beside the span measures, registered; NERSkill.Id as an external test only

- **Date / status:** 2026-12-11 (near midnight) · DEVELOPMENT (documents only; no code, no
  model call). A registration, not a measurement; no number here is a result.
- **Why:** the registered agreement plan (local manuscript B, Section 5.5; `gold_standard/iaa.py`)
  gives span agreement as pairwise F1 without a chance correction, and token agreement over
  labels that count every token outside a span. Klie, Eckart de Castilho & Gurevych (2024,
  *Computational Linguistics* 50(3), 817–866) recommend Krippendorff's unitizing alpha for span
  annotation, "at least additionally" (p. 847; checked in the scouting check of the same night).
- **What was registered:** `docs/experiments/PREREG_unitizing_agreement.md`
  (`unitizing-agreement-v1`):
  - Krippendorff's unitizing alpha on character offsets after `span-trim-v2`;
  - one coefficient per type and one type-blind;
  - the sentences joined in sample order into one continuum, with a gap between sentences;
  - all annotators together;
  - a 95% percentile bootstrap over sentences with `iaa.py`'s settings (2,000 resamples, seed 42);
  - reported for the pilot (descriptively) and for the main set before adjudication.

  No pass mark, and no gate may read it: the pilot gate, Gate 2 and the enlargement rule are
  unchanged. The choice of coefficient and its settings are the manuscript session's, following
  Klie et al. They may be changed, or replaced by Mathet et al.'s gamma (2015), only before the
  first computation on real annotations, recorded with a date.
- **Her answers:** "yes, add it" (to adding a span-aware coefficient as a reported figure, not a
  pass mark, decided before the pilot results are computed). The same night, on NERSkill.Id: "yes
  to testing our best system on it, not now to training a model on it". Manuscript B now says the
  best system, chosen on the development split, is run on NERSkill.Id without further training and
  scored on token labels under its Section 3.9 mapping (data CC BY 4.0, record version 3,
  10.17632/5s8r9ndfvc.3).
- **State of the data at registration (23:40 WIB):**
  - `DATA/gold_standard/iaa/` is empty: no agreement report exists for any split;
  - `DATA/gold_standard/annotations/` is empty;
  - the pilot annotations on the hosted collector were not counted.
- **Cost:** $0.
- **Limits:**
  - The registration's date becomes checkable only when the file is committed and pushed (not
    yet: she says when).
  - The promotors have not agreed to it yet.
  - The code, its tests (including one that no gate reads the coefficient) and a registry row are
    the code session's, not built, at her word.
  - The NERSkill.Id test is not in `docs/IMPLEMENTATION_PLAN.md`; when built it goes through
    `gold_standard/metrics.py`.

## EXP-072 — Stability of the grouping: how much of the list returns when a small random part of the evidence is left out

- **Date / status:** 2026-12-12, 03:33 to 08:32 (21 runs of the chain, one at a time, 12
  to 14 minutes each) · ENGINEERING (free; no model call). Written by the code
  session. The researcher approved the check on 2026-12-12 ("2. Yes").
- **Question:** EXP-070 found that a 0.19% change of the hard-skill evidence (the
  dictionary) changed about a fifth of the working list. Is that the dictionary, or does
  the list move that much under ANY change of that size? The proposal names the measure
  (Tabel 3.14, "Jaccard stability: kemiripan dua daftar Top-K pada dua kali proses") and
  says "stabilitas minimum ditetapkan dahulu".
- **Method (`stability-v1`, `competency/stability.py`, new):** take the evidence table
  of a finished run (`<run>/evidence.parquet`, after the sentence filter); leave a random
  part out by a fixed seed; run the same chain on the rest with the settings of
  `competency.pipeline e0 --all` (grouping `core_min_postings=3`, attach threshold
  default, merge 0.90; contract defaults; mapping on; the same sentence pool, so the
  denominators do not change); compare with the base run. Kinds: `units` (a share of the
  SKILL_HARD units only; every other tag stays), `postings` (every unit and sentence of
  a share of the postings), `none` (the self-check), and two that touch one stage only
  (`tail_units`, `core_phrases`; series 3). The draw is made over the sorted ids with a
  text seed `stability-v1|kind|share|seed`.
  Measures. Grouping, over the hard-skill units present in both runs: the share that is
  grouped in both or in neither; the adjusted Rand index over the units grouped in both;
  the share of those that stay with the largest part of their old group. List, where a
  line is a statement with its cognitive level on the working list
  (`WORKING_STATUSES`) and its demand the summed postings: the share of the base's lines
  that return, the share of the base's demand they carry, the Jaccard of the two lists,
  and for K = 10, 25, 50, 100 the number of shared lines among the K most demanded and
  their Jaccard; `robustness-v2` beside it. The module sets no pass mark and no study
  fact; a test reads its source for that.
- **Base run:** `e0_pool_all_v20` (EXP-070; dictionary v5; 411,798 evidence units, of
  which 127,873 SKILL_HARD; 929 competencies; 456 distinct lines on the working list).
- **Self-check (`--kind none`):** the chain run from the stored evidence table with
  nothing left out gave run v20 back exactly: 929 of 929 competencies the same (id,
  statement, level, postings, status), every one of the 127,873 units in the same group
  or ungrouped as before (adjusted Rand 1.0). 831 s. So what follows is the effect of
  the leave-out and of nothing else in the harness.
- **Series 1: 0.2% of the hard-skill units left out (256 of 127,873), seeds 1 to 5.**
  `python -m competency.stability series --base e0_pool_all_v20 --kind units --share 0.002 --seeds 1 2 3 4 5`
  (741 to 761 s a run).

  | seed | groups (base 524) | competencies (base 929) | lines (base 456) | lines that return | demand they carry | Jaccard of the lists | top 10 / 25 / 50 / 100 shared | units that stay with most of their old group | adjusted Rand |
  |---|---|---|---|---|---|---|---|---|---|
  | 1 | 528 | 956 | 464 | 386 (84.6%) | 94.2% | 0.723 | 8 / 23 / 44 / 90 | 89.9% | 0.904 |
  | 2 | 541 | 968 | 480 | 368 (80.7%) | 89.9% | 0.648 | 8 / 20 / 39 / 78 | 89.2% | 0.880 |
  | 3 | 538 | 1,014 | 499 | 366 (80.3%) | 92.7% | 0.621 | 8 / 22 / 42 / 81 | 86.7% | 0.875 |
  | 4 | 542 | 979 | 478 | 371 (81.4%) | 95.2% | 0.659 | 9 / 24 / 45 / 88 | 88.4% | 0.885 |
  | 5 | 524 | 936 | 442 | 380 (83.3%) | 94.9% | 0.734 | 8 / 23 / 43 / 90 | 89.8% | 0.911 |
  | mean (range) | | | | 82.1% (80.3 to 84.6) | 93.4% (89.9 to 95.2) | 0.677 (0.621 to 0.734) | Jaccard 0.70 / 0.82 / 0.74 / 0.75 | 88.8% (86.7 to 89.9) | 0.891 (0.875 to 0.911) |

  The share of units that keep their state (grouped in both runs or in neither) is 94.1%
  to 95.5%. Spearman of the demand of the lines on both lists: 0.949 to 0.971.
  `robustness-v2`, pairing by evidence sentences: 82.8% to 85.7% of the base's working
  items found; top-25 / 50 / 100 overlap 0.84 to 0.92 / 0.78 to 0.88 / 0.76 to 0.90.
  **Across the five runs:** 296 of the 456 lines of the base list (64.9%) return in
  every run, and they carry 85.4% of the base's demand; 17 lines (0.4% of the demand)
  return in none.
- **Series 2: other sizes of the leave-out (04:53 to 07:26; three seeds each; 708 to
  771 s a run).** Mean and range over the three seeds; series 1 repeated for comparison.

  | what is left out | hard-skill units left out | lines that return | demand they carry | Jaccard of the lists | top 10 / 25 / 50 / 100 shared | units that stay with most of their old group | adjusted Rand | lines in every run of the row (demand) |
  |---|---|---|---|---|---|---|---|---|
  | 0.002% of the units | 3 | 99.9% (99.8 to 100) | 100.0% (99.9 to 100) | 0.999 (0.996 to 1) | 10 / 25 / 50 / 100 in all three | 100% | 1.000 | 455 of 456 (99.9%) |
  | 0.2% of the units (5 seeds) | 256 | 82.1% (80.3 to 84.6) | 93.4% (89.9 to 95.2) | 0.677 (0.621 to 0.734) | 8-9 / 20-24 / 39-45 / 78-90 | 88.8% (86.7 to 89.9) | 0.891 (0.875 to 0.911) | 296 of 456 (85.4%) |
  | 1% of the units | 1,279 | 76.3% (75.7 to 77.0) | 90.0% (87.6 to 93.2) | 0.610 (0.602 to 0.618) | 8-9 / 21-23 / 39-41 / 82-86 | 87.5% (86.7 to 88.7) | 0.876 (0.866 to 0.881) | 268 of 456 (80.9%) |
  | 5% of the units | 6,394 | 64.8% (63.8 to 65.6) | 83.9% (80.6 to 86.9) | 0.487 (0.464 to 0.512) | 7-8 / 19-23 / 33-41 / 74-79 | 83.6% (82.8 to 84.3) | 0.842 (0.839 to 0.849) | 210 of 456 (71.2%) |
  | 1% of the postings (183 of 18,667, with their sentences) | 1,134 / 1,394 / 1,275 | 74.9% (73.0 to 77.4) | 90.2% (88.2 to 91.4) | 0.593 (0.574 to 0.624) | 8 / 22 / 42-43 / 83-87 | 87.6% (87.3 to 88.0) | 0.886 (0.876 to 0.892) | 264 of 456 (80.6%) |

  (The rows with three seeds and the row with five are not comparable in their last
  column: a line has more chances to drop out in five runs than in three.)
  **The change does not grow in proportion to what is left out.** Three units change
  nothing in the grouping (one line of the list changes in one of three runs). 256
  units already move 18% of the lines; five times as many (1%) move 24%; twenty-five
  times as many (5%) move 35%. Leaving out whole postings behaves like leaving out the
  same number of units.
- **Where the first step is (a count on the same runs, no new run).** The grouping
  clusters only the phrases seen in at least 3 postings (3,975 distinct phrases of
  83,706; they hold 41,270 of the 127,873 units) and attaches the rest afterwards. In
  the three runs that left out 3 units, no phrase fell below 3 postings, and the
  grouping stayed identical. In the five runs at 0.2%, 7 to 11 of the 3,975 clustered
  phrases fell out of the clustering (0.2% to 0.3% of its input), and 10% to 13% of the
  grouped units left the largest part of their old group. At 1%: 43 to 63 phrases; at
  5%: 250 to 275; whole postings at 1%: 45 to 63. This is consistent with the density
  clustering of the core phrases (minimum cluster size 3) answering a handful of
  missing points with a different cut; it does not prove it, since the same runs also
  removed units of other phrases. Series 3 is the direct check.
- **Series 3: where the list is sensitive (07:42 to 08:32; two seeds each).** Two
  leave-outs that touch one stage of the grouping only.
  `tail_units`: 256 units (the number of series 1) drawn only from the phrases seen in
  fewer than 3 postings, so the 3,975 clustered phrases stay exactly as they were.
  `core_phrases`: 10 of the 3,975 clustered phrases (share 0.0025) left out whole, that
  is 289 and 70 units.

  | what is left out | units | lines that return | demand they carry | top 10 / 25 / 50 / 100 shared | units that stay with most of their old group | adjusted Rand |
  |---|---|---|---|---|---|---|
  | 256 units of rare phrases only, seed 1 | 256 | 454 of 456 (99.6%) | 99.9% | 10 / 25 / 50 / 100 | 100% | 0.99999 |
  | the same, seed 2 | 256 | 454 of 456 (99.6%) | 100.0% | 10 / 25 / 50 / 100 | 99.98% | 0.99999 |
  | 10 clustered phrases, seed 1 | 289 | 359 of 456 (78.7%) | 92.4% | 8 / 22 / 44 / 86 | 88.9% | 0.796 |
  | 10 clustered phrases, seed 2 | 70 | 356 of 456 (78.1%) | 90.1% | 8 / 22 / 41 / 88 | 88.7% | 0.906 |

  **The instability starts in the first stage.** Leaving out as many units as series 1
  did, but none from a clustered phrase, leaves the list almost untouched (the lines
  that go have 5 to 10 postings). Leaving out 10 of the 3,975 points the clustering
  works on moves more than a fifth of the lines; with seed 2 that was 70 units, 0.05% of
  the hard-skill evidence, and "Define requirements" (769 postings), "Analyse
  requirements" (274) and "Design tests" (205) left the working list; with seed 1
  "Develop frontend applications" (568). So the attaching of rare phrases is not the
  cause; the cause is in how the clustered phrases are cut into families (the density
  clustering, and the merging and cutting of families that work on its clusters; these
  three were not separated from each other). The first attempt at series 3 (07:28)
  stopped with a network error while a model file was being checked; it wrote no
  result and was run again with the model read from the local cache
  (`HF_HUB_OFFLINE=1`), which is the same file.
- **The dictionary change of EXP-070 in the same measures (v19 against v20):** 368 of
  465 lines return (79.1%), carrying 93.6% of the demand (0.9355; EXP-070 printed 93.5%); Jaccard 0.665; top
  10 / 25 / 50 / 100 share 8 / 23 / 44 / 92; of the 127,861 hard-skill units in both
  runs 94.7% keep their state, 90.5% of those grouped in both stay with most of their
  old group, adjusted Rand 0.905. **Every one of these figures lies inside or at the
  edge of what a random leave-out of the same size gives** (lines that return: 79.1%
  against 80.3% to 84.6%; demand 93.6% against 89.9% to 95.2%; adjusted Rand 0.905
  against 0.875 to 0.911; the share that stays with most of its old group, 90.5%, is
  slightly ABOVE the random range of 86.7% to 89.9%). So the
  difference between the lists of v19 and v20 cannot be told apart from the movement of
  the list itself; it is not evidence of an effect of the dictionary on the list.
- **What goes and what comes (statements; number of the five runs).** Gone from the
  working list: "Improve workflows" C5 (236 postings in the base; 4 runs), "Design
  tests" C6 (205; 4), "Develop infrastructure as code" C6 (112; 4), "Develop websites"
  C6 (195; 3), "Design infrastructure" C6 (120; 3), "Maintain infrastructure as code"
  C3 (118; 2); once each "Develop models" C6 (437), "Deploy models" C3 (323), "Optimize
  models" C5 (178), "Maintain infrastructure" C3 (139). New on it: "Build systems" C6
  (4 runs), "Build infrastructure" C6 (4), "Maintain systems" C3 (4), "Perform hands-on
  development" C6 (2), "Develop API" C6 (2), "Analyse data" C4 (2). These are the same
  kind of exchange EXP-070 reported ("Build systems" 304 in v19, 5 in v20): the families
  around systems, infrastructure, models and tests are cut differently from run to run.
- **Reading.** (1) The list has a core that survives: about two thirds of the lines,
  carrying about 85% of the demand, return in every run. (2) Around it, one line in five
  changes when 2 of every 1,000 phrases are left out, and one or two of the ten most
  demanded lines change. (3) The movement is already in the grouping: about 11% of the
  grouped units leave the largest part of their old group. It starts in the first
  stage, the cutting of the 3,975 clustered phrases into families (series 3), and it is
  a jump, not a slope: nothing happens until a clustered phrase changes, then a
  handful of changed points moves a fifth of the list, and twenty-five times as much
  change moves a third (series 2). Within the first stage, the density clustering
  (minimum cluster size 3), the merging of families and the cutting of catch-all
  families were NOT separated; the stage-1 clusters are not stored by a run. (4) Consequence for every comparison of two runs: a difference
  below about a fifth of the lines, or of one or two places in the top ten, is inside
  the noise and must not be read as the effect of the setting that was changed.
  (5) Consequence for the method: as the chain stands, the Jaccard of the top K under
  a 0.2% change is 0.70 (top 10), 0.82 (top 25), 0.74 (top 50) and 0.75 (top 100) on
  average. Either the minimum is registered with these figures in view, or the first
  stage is made steadier before the confirmatory run (for
  example by keeping the families that return in most of several leave-out runs); that
  would be a new grouping version with its own switch. Neither was decided or built.
- **Files:** `DATA/competency/stability/e0_pool_all_v20/` (gitignored): per run
  `measures.json`, `list.json` (the whole list), `partition.parquet` (unit to group),
  `left_out.json`, `report.json`; `summary.json`. The run folders themselves (70 MB
  each) are removed after measuring. Code `competency/stability.py`; tests
  `tests/test_stability.py` (17/17); three rows in the configuration registry (version
  by design; kind, share, seed and the top-K sizes as starting values).
- **Cost:** $0.
- **Limits:** five, three or two seeds a row: the ranges describe these draws and are
  not intervals.
  One base run, on the sentence pool as it stood before the December round; the E0
  extractor has not been measured, so this is the stability of the chain on its
  present evidence and not a property of the labour market. Only hard-skill units were
  left out; the dictionary change of EXP-070 also changed 1,936 tool units, which this
  series does not imitate. The top-K here is ordered by demand; the profile's own order
  also reads persistence. Lines are compared by their wording, so a statement that
  returns with one word changed counts as gone ("Develop API" and "Build APIs" are two
  lines); pairing by evidence sentences (`robustness-v2`) gives 83% to 86%, about the
  same. **No minimum is set: "stabilitas minimum ditetapkan dahulu" is the researcher's
  decision, to be registered before the confirmatory run, and
  `StudyFacts.stability_validated` stays unset.**

---

## EXP-073 — A steadier first grouping stage (`grouping-v2.5`, a switch): the cause of the unstable list located, the stage rebuilt, measured before and after, and read blind

- **Date / status:** 2026-12-12 evening (diagnosis, code, trial run 21:27 to 21:40) to
  2026-12-13 00:10 (17 stability runs, one at a time, 6 to 12 minutes each), then the
  blind reading · ENGINEERING (free; no paid model call). Written by the code session.
- **Her decision (2026-12-12, on the two questions EXP-072 left):** "set it after the
  grouping has been made steadier / built it now". So (1) the minimum stability is set
  by her AFTER the grouping is steadier, still before the confirmatory run, and its
  registration is to say that engineering runs informed it; (2) the steadier grouping is
  built now, as a new grouping version with its own switch, measured with the same
  stability check before and after, on the same postings.
- **Question:** EXP-072 placed the instability in the first stage of the grouping (10 of
  3,975 clustered phrases left out moved a fifth of the list) but did not separate the
  steps inside that stage. Which step is it, and can it be replaced by a general rule?
- **Diagnosis** (scratch scripts on the 3,975 frequent phrases of run v20 and their
  embeddings; ten draws that leave 10 phrases out; adjusted Rand of the families against
  the full set, over the phrases present in both):

  | after this step of the first stage | adjusted Rand (mean of 10 draws) |
  |---|---|
  | density clustering (HDBSCAN, minimum cluster size 3) | 0.9945 |
  | recovery pass over the phrases it left over | 0.9749 |
  | oversize split (a cluster of more than 25 phrases cut into size/25 pieces) | 0.8649 (lowest draw 0.849) |

  The density clustering is steady, but it clusters only about half of the frequent
  phrases (2,031 in 322 clusters) and leaves 1,944 over (the script's counts; the trial
  run below reports 314 density families and 1,933 leftover phrases). The recovery pass then put
  1,943 of those leftover phrases into ONE cluster: its cohesion passes the floor of
  0.55 because the embedding prefix raises every cosine. The oversize split cut that
  cluster into about 141 pieces by a COUNT. That cut moves whenever the pool changes,
  the centres of the pieces move with it, and the rare phrases are attached to those
  centres (27,594 rare phrases in run v20). The limit of 25 phrases came from the
  prompt budget of the pre-approval LLM generator, not from meaning.
  Alternatives tried on the same embeddings and dropped: an average-linkage cut at a
  fixed distance equal to 1 minus the median cohesion of the density clusters kept the
  adjusted Rand at 0.994 but clustered only 37 more phrases; cuts at distance 0.20 to
  0.30 gave chained clusters of 213 to 822 phrases and an adjusted Rand of 0.81 to
  0.88. The leftover phrases do not sit near the density clusters either: under the
  attach rule 1 of 1,944 would join one (median cosine to the nearest centre 0.903
  against bars of 0.96 to 0.99). The most frequent leftover phrases are works of their
  own ("shell scripting" 244 postings, "api development" 194, "pair programming" 123,
  "full stack development" 104).
- **The rule (general, switched, off by default):** in the first stage nothing is cut
  by a count. Each frequent phrase the density clustering leaves over becomes a family
  of its own, and a density-found family is not cut by its size. What belongs together
  is then decided by the rules that read one family at a time and already existed: the
  merge of similar centres (0.90), the attaching of rare phrases, the split of catch-alls
  and the merge by the WORK the phrases name. A family of one phrase takes the median
  cohesion of the run's density families (its own is undefined); that value sets the bar
  a rare phrase must pass to join it.
  Code: `ClusteringConfig.leftover_as_single_families` (`clustering/cluster_schema.py`,
  `clustering/skill_clusterer.py`: the first change to the pre-approval clusterer; with
  the switch off its path is unchanged, a test holds it), `GroupingConfig.steady_first_stage`
  (`competency/grouping.py`), the label `grouping-v2.5` (`GROUPING_VERSION_STEADY`,
  `version_of`: a run names v2.5 only with the switch on, otherwise v2.4), the report
  block `grouping.clusterer.first_stage`, the flag
  `python -m competency.pipeline e0 --all --steady-first-stage`, and
  `python -m competency.stability rerun --base <run> --tag <tag> --first-stage steady`
  (a whole run from a finished run's own evidence table with the other first stage).
  The stability check reads the first stage of its base run from the run's report, so a
  base and its leave-out runs always use the same stage.
- **Trial run:** `python -m competency.stability rerun --base e0_pool_all_v20 --tag e0_pool_all_v20_steady --first-stage steady`
  (750 s). Same evidence table, same sentence pool, same settings as run v20; only the
  switch differs. Its report still says `grouping-v2.4` with `first_stage.steady: true`,
  because the label was added after it was made.

  | | run v20 (old first stage) | trial run (steady first stage) |
  |---|---|---|
  | families out of the first stage | 466 | 2,247 (314 density, 1,933 of one phrase) |
  | after the merge of similar centres | 415 | 2,005 |
  | rare phrases attached (units) | 27,594 (30,912) | 4,854 (5,762) |
  | hard-skill units in a family, of 127,873 | 72,157 (56.4%) | 47,010 (36.8%) |
  | groups in the run's group file | 524 | 1,425 (716 of one phrase) |
  | group statuses | sahih 468, perlu dipecah 110, penampung 14, di luar bidang 1 | sahih 1,427, perlu dipecah 29, penampung 13 |
  | competencies | 929 | 1,790 |
  | on the working list (distinct lines) | 460 (456) | 556 (555) |
  | summed demand of the working list (postings) | 34,425 | 25,350 |
  | hard-skill units inside working-list competencies | 33,130 | 24,825 |
  | postings with at least one working-list competency, of 17,308 with a hard-skill unit | 12,499 (72.2%) | 10,569 (61.1%) |
  | held back for fewer than 5 postings | 191 | 774 |
  | held back as too general / names no work / fragment | 173 / 30 / 16 | 353 / 70 / 55 |
  | median demand of a working-list line (postings) | 18.5 | 11 |
  | working-list lines with 100 postings or more | 66 | 42 |

  Trial run against run v20, same measures as EXP-072: 260 of v20's 456 lines are in the
  trial list (57.0%), carrying 83.4% of v20's demand; Jaccard 0.346; top 10 / 25 / 50 /
  100 shared 7 / 18 / 30 / 70. The ten most demanded lines of the trial run, with their
  demand in v20: review code 2,506 (2,646); perform automated testing 1,142 (1,691);
  develop backend services 986 (1,174); write code 751 (1,529); develop web
  applications 708 (1,017); perform unit testing 615 (619); develop mobile applications
  603 (634); develop frontend applications 514 (568); test integrations 463 (463);
  develop full-stack applications 457 (444). Lines of v20's top 25 that shrink or go:
  "define requirements" 769 to 89, "build apis" 583 to 45 (while "develop api" appears
  with 303), "develop models" 437 to 123, "design databases" 396 to 74, "monitor
  performance" 498 gone ("monitor system performance" 346 appears), "build user
  interfaces" 346 gone ("design user interfaces" 157 appears). One traced case: v20's
  "Define requirements" was built from 533 phrases, among them "building systems" and a
  fragment of employer text; in the trial run it is 13 phrases that all say it.
- **Stability, same check, same kinds, shares and seeds as EXP-072**
  (`python -m competency.stability series --base e0_pool_all_v20_steady ...`; self-check
  `--kind none`: identical, 1,790 of 1,790 competencies, 697 s):

  | what is left out | draws | lines that return, old stage (base 456) | lines that return, steady stage (base 555) | demand they carry, old / steady | top 10 shared, old / steady | adjusted Rand of the grouping, old / steady |
  |---|---|---|---|---|---|---|
  | 0.2% of the hard-skill units (256) | 5 | 82.1% (80.3 to 84.6) | 97.4% (96.8 to 98.7) | 93.4% / 98.8% | 8, 8, 8, 9, 8 / 10, 9, 10, 10, 10 | 0.891 / 0.9975 |
  | 10 of the frequent phrases (289 and 70 units) | 2 | 78.7%, 78.1% | 97.5%, 97.3% | not copied / 96.7%, 97.9% | 8, 8 / 9, 9 | 0.796, 0.906 / 0.9946 to 0.9989 |
  | 1% of the hard-skill units (1,279) | 3 | 76.3% (75.7 to 77.0) | 95.1% (94.1 to 96.2) | not copied / 97.6% | not copied / 10, 10, 10 | 0.876 / 0.996 |
  | 5% of the hard-skill units (6,394) | 3 | 64.8% (63.8 to 65.6) | 88.0% (87.0 to 88.8) | not copied / 94.3% | not copied / 10, 9, 9 | 0.842 / 0.989 |
  | 1% of the postings (1,134 to 1,394 units) | 3 | 74.9% (73.0 to 77.4) | 95.5% (94.6 to 96.0) | not copied / 97.7% | not copied / 9, 10, 10 | 0.886 / 0.998 |

  ("not copied": the figure is in `DATA/competency/stability/e0_pool_all_v20/summary.json`
  and was not written into EXP-072.) Steady stage, 0.2% series in full, seeds 1 to 5:
  lines that return 548, 537, 539, 539, 541 of 555; demand they carry 99.3%, 98.6%,
  98.5%, 98.4%, 99.2%; Jaccard of the lists 0.979, 0.947, 0.959, 0.954, 0.958; top 10 /
  25 / 50 / 100 shared 10/25/49/98, 9/25/49/97, 10/25/49/97, 10/25/47/97, 10/25/49/97;
  units that stay with most of their old group 99.5% to 99.8%. Mean Jaccard of the top
  10 / 25 / 50 / 100 at 0.2%: 0.96 / 1.00 / 0.95 / 0.95 (old stage: 0.70 / 0.82 / 0.74 /
  0.75). Lines that return in all five runs: 517 of 555 (93.2%), carrying 97.3% of the
  demand; in none: 0 (old stage: 296 of 456, 64.9%, carrying 85.4%; in none: 17). The
  jump is gone: the loss now grows with the size of the change (2.6%, 4.9%, 12.0% of the
  lines at 0.2%, 1%, 5%).
- **Blind reading by two independent readers** (Claude subagents, not experts; neither
  was told that the sheets came from two versions of a method, nor which line or list
  came from which). Sheet 1: 40 working-list lines of each run (20 drawn
  from the 60 most demanded, 20 from the rest; seed 73), mixed, each with its statement,
  its five most frequent phrases and up to ten more drawn at random; per item the number
  of shown phrases that name the statement's work and one verdict. Sheet 2: the 100 most
  demanded lines of each run as lists A and B. The two readers gave the same verdict on
  78 of 80 items.

  | sheet 1 (40 lines a run) | run v20, reader 1 / reader 2 | trial run, reader 1 / reader 2 |
  |---|---|---|
  | one work | 16 / 17 | 27 / 27 |
  | mostly (a clear main work, some phrases do not belong) | 15 / 14 | 8 / 7 |
  | mixed | 8 / 8 | 3 / 4 |
  | not work | 1 / 1 | 2 / 2 |
  | shown phrases that fit the statement | 327 of 467 (70.0%) / 323 (69.2%) | 304 of 382 (79.6%) / 298 (78.0%) |
  | statement too general | 5 / 7 | 5 / 5 |
  | among the 20 from the top 60: one work; mixed | 10 / 10; 7 / 7 | 11 / 11; 3 / 4 |
  | among the 20 from the rest: one work; mostly | 6 / 7; 12 / 11 | 16 / 16; 2 / 2 |

  | sheet 2 (the 100 most demanded lines) | run v20, reader 1 / reader 2 | trial run, reader 1 / reader 2 |
  |---|---|---|
  | pairs of lines that name the same work in other words | 4 / 6 | 10 / 10 (the same ten) |
  | lines too general to be a competency | 6 / 5 | 12 / 10 |
  | lines that name no work | 0 / 0 | 0 / 0 |

  What both readers named, in both runs: a statement more specific than its phrases
  ("Perform automated testing" over phrases that say testing in general; "Infrastructure
  as Code" over plain infrastructure; "AI-assisted development" over building AI
  applications), level C3 "maintain" lines that also hold deploy, integrate or execute
  phrases, and "Perform <fragment> development" lines that name no work. Those are
  faults of the statement and level steps, which the switch does not touch.
- **Reading.** (1) The cause was one step: a cut by a count over the leftover pool. It
  is a property of that step and not of this corpus, so the repair is a general rule.
  (2) With the rule the list is steady under the same changes: 97% of the lines return
  where 82% did, and nine or ten of the top ten where eight did. (3) The families are
  purer by two blind readings (one work in 27 of 40 lines against 16 or 17). (4) The
  price is real and has three parts. Coverage: the working list reaches 61% of the
  postings that have a hard-skill unit, against 72%, and carries 25,350 postings of
  demand against 34,425; part of the old demand came from loosely attached phrases, but
  the readings do not say how large that part is. Fragmentation: one work stands as
  several lines more often (10 same-work pairs in the top 100 against 4 to 6), because
  the merge by work asks for a shared verb when the object has no modifier. Small
  lines: 774 competencies are held back for fewer than 5 postings (191 before), and
  more of the top 100 is too general. (5) Every demand figure changes with the switch,
  so run v20, the trial run and any later run with the switch on are not comparable
  line by line, and the dashboards (draft 14, run v19) are unaffected.
- **Not decided, not done:** whether the next run (on the pool rebuilt after the
  December round) uses the switch: hers, because it changes the demand figures; the
  switch stays off until she says. The minimum stability: hers, after this. A possible
  further step, neither decided nor built: let a rare phrase join a family by the WORK
  it names (verb and object) instead of by embedding distance, and let the merge by
  work join same-object lines whose verbs are synonyms on one level; both would act on
  the coverage and the fragmentation and would each be a rule with its own switch,
  measured the same way.
- **Tests and registry:** `tests/test_steady_first_stage.py` 7/7 (invented phrases,
  fixed vectors: the old stage unchanged with the switch off; a leftover phrase becomes
  a family of its own; leaving one phrase out changes no other family; the version a run
  names; the switch is off by default in both configurations and reachable from the
  pipeline's command line); `test_grouping_split_merge` 37/37, `test_competency` 90/90,
  `test_stability` 17/17, `test_config_registry` 6/6. Registry: one new row (the v2.5
  label, by design); 247 entries, 117 starting values. Method documentation:
  `competency/framework_methods.json` (`framework-methods-v2.2`): the steady first stage
  in the grouping step and the stability check in the checks step; 122 components.
- **Files:** `DATA/competency/runs/e0_pool_all_v20_steady/` (the trial run),
  `DATA/competency/stability/e0_pool_all_v20_steady/` (17 measured runs, `summary.json`,
  and `reading/`: both sheets, the key, both readers' answers, the scripts that built
  and scored them, `scores.txt`); all gitignored. The diagnostic scripts are in the
  session's scratch folder and were not kept.
- **Cost:** $0 (no paid model call; the two readers ran on the subscription).
- **Limits:** one base run, on the sentence pool as it stood before the December round;
  the E0 extractor has not been measured. Five, three or two draws a row: ranges of
  those draws, not intervals. The readers are models, not experts, and read 40 lines a
  run with at most 15 phrases a line: enough to see a direction, not to estimate a
  rate. Lines are compared by their wording. The purity and the fragmentation were not
  measured on the whole list. The switch was tested with the other grouping settings of
  `e0 --all` only. **No minimum stability is set and `StudyFacts.stability_validated`
  stays unset.**

---

## EXP-074 — The minimum stability of the competency list, registered before any confirmatory run (`minimum-stability-v1`)

- **Date / status:** 2026-12-13 · REGISTRATION (no new run; the engineering figures it
  cites are those of EXP-073). Written by the code session.
- **Why:** the proposal's Tabel 3.14 names the measure ("Jaccard stability: kemiripan dua
  daftar Top-K pada dua kali proses") and the duty ("stabilitas minimum ditetapkan
  dahulu"). EXP-072 measured how much the list moves by itself and EXP-073 made the first
  grouping stage steadier; her decision of 2026-12-12 was to set the minimum after that,
  before the confirmatory run, saying that engineering runs informed it.
- **Her words:** asked for the three open decisions on 2026-12-13 she answered "1. yes /
  2. yes / 3. I'm not sure, i need your recommendation" (1: the next full run uses the
  steadier grouping; 2: build the follow-up rules first; 3: the minimum). The developer
  wrote a draft (`docs/experiments/drafts/DRAFT_PREREG_minimum_stability.md`); she read
  it and answered "ok i agree docs/experiments/drafts/DRAFT_PREREG_minimum_stability.md".
  It was registered as drafted: `docs/experiments/PREREG_minimum_stability.md`.
- **The rule (general procedure):** rerun the chain on the run's own evidence with a
  small random part of the POSTINGS left out, several draws; compare each draw's top-K
  list with the base run's by Jaccard; a leave-out of nothing must first give the base
  run back identically, else there is no verdict.
- **This study's values:** 1% of the postings; 10 draws (seeds 1 to 10); K = 25, 50 and
  100; the mean Jaccard over the draws must be at least 0.75 at EACH K, and no single
  draw may fall under 0.60 at any K. The top 10 is reported, not judged. The two lines
  are the conventional readings of cluster-wise Jaccard stability (Hennig 2007: 0.75
  "valid, stable", under 0.60 "should not be trusted"), taken as given in the
  documentation of `fpc::clusterboot`; the paper itself was not read for this.
- **What an outcome triggers:** MET says the researcher MAY set
  `StudyFacts.stability_validated`; the code never sets it. NOT MET: the fact stays
  unset, nothing reaches "siap ditelaah formal", the figures are reported as they are,
  and the bar is not lowered. A higher bar, or a second size of change judged beside the
  first, is a dated amendment before the confirmatory run.
- **Engineering figures known when it was written** (three draws each, EXP-073, 1% of
  the postings; mean Jaccard at top 25 / 50 / 100, lowest draw in brackets): old first
  stage 0.79 (0.79) / 0.73 (0.72) / 0.74 (0.71); steady first stage 1.00 (1.00) /
  0.88 (0.82) / 0.88 (0.83). So the old stage would not have met the rule at top 50 and
  top 100 and the steady stage would have, on three draws. The registration says this
  openly: the values were chosen knowing these figures; what protects the rule is that
  it comes from a published convention and was fixed before the two further grouping
  rules (EXP-075) were measured and before any confirmatory run.
- **Code:** `competency/stability_gate.py` (`RULE_ID`, `MinimumStability`, `judge`,
  `python -m competency.stability_gate --base <run>`): reads the measures of a finished
  series, answers MET / NOT MET / NOT READY (self-check missing or failed, a registered
  draw missing) and writes `DATA/competency/stability/<base>/minimum_stability.json`.
  `tests/test_stability_gate.py` (8 tests): one keeps the values identical to section 3
  of the registration, one reads the source so that the gate never sets the study fact.
  Registry rows added (status "registered").
- **Not done:** the promotors have not seen the registration; no confirmatory judgment
  exists. Rehearsals of the rule on engineering runs go in the registration's section 7
  ("Evidence") and in the entries of the runs they judge.

## EXP-075 — Two work rules for the steadier grouping (`attach_rare_by_work`, `verbs_of_one_process_are_one_word`; `grouping-v2.6`): built as switches, measured on trial runs, read blind, and checked against the registered minimum

- **Date / status:** 2026-12-13 · ENGINEERING (free; no paid model call). Four trial
  runs built from run v20's own evidence table, three registered-check rehearsals, one
  blind reading. Written by the code session.
- **Why:** EXP-073 left two prices of the steadier first stage: few rare phrases join a
  family (5,762 units against 30,912), so the working list reaches fewer postings; and
  one work stands as several lines more often (ten same-work pairs in the top 100). Her
  answer of 2026-12-13 to "build the follow-up rules first?": "2. yes". Each rule a
  switch of its own, measured the same way, on the same evidence.
- **The two rules** (`competency/grouping.py`, both off by default):
  - `attach_rare_by_work` ("join by the work named"): a hard-skill phrase that is in no
    family joins the family whose main work it names itself, read as the split and the
    merge read it (`WorkReader.unit_key`). Conditions: the family is technical, valid,
    not a catch-all, and names one work in at least half of its postings
    (`merge_min_share` 0.5); the phrase asks for a cognitive level the family asks for
    (`merge_min_level_share` 0.2); where the family's work has a leading modifier the
    phrase writes it; where it has none and is an object, the phrase's verb is one the
    family's postings write with that work. Among several such families the one with the
    most postings takes it. It reads one phrase and one family at a time (a test holds
    that where a phrase joins does not depend on the other phrases).
  - `verbs_of_one_process_are_one_word` ("same work, another verb"): where the same-work
    merge asks two families of an object without a leading modifier for a verb in
    common, two verbs that the verb table reads as the same cognitive process on the
    same level count as one ("develop APIs" and "build APIs": create / producing;
    "design APIs" is create / planning and stays apart). The table is
    `competency/verbs/bloom_verbs_v2.tsv`.
  - A run reports what it ran with: `report.json` → `grouping.later_switches`; all three
    later switches on is named `grouping-v2.6`, a partial set is named by its switches
    (`grouping-v2.4+steady-first-stage+verbs-of-one-process`). Command flags:
    `--attach-rare-by-work`, `--verbs-of-one-process` on `competency.pipeline e0` and on
    `competency.stability rerun`. `tests/test_work_rules.py` (9 tests).
- **A crash found by the first trial run, and its repair:** the first run with
  `attach_rare_by_work` (01:29) stopped in `structure.shared_objects` with `TypeError:
  can only concatenate tuple (not "NoneType") to tuple`: a joined phrase whose object
  chunk is only a joining word, or only a complement ("of issues"), has no head word.
  Such a row is now skipped (it names no object). No version was raised: no earlier run
  can have held such a row, or it would have stopped the same way; the self-check of the
  steady trial run with the patched code gave it back identically (1,790 of 1,790
  competencies, 02:12 to 02:20). A test was added.
- **Data and runs:** the evidence table of run `e0_pool_all_v20` (dictionary v5; 18,667
  postings collected so far; 127,873 hard-skill units), steady first stage in all four:

  | | steady (EXP-073) | + verbs rule | + join rule | + both (`grouping-v2.6`) |
  |---|---|---|---|---|
  | run tag `e0_pool_all_v20_…` | `steady` | `steady_verbs` | `steady_attach` | `steady_work` |
  | made | 12 Dec | 01:36 to 01:44 | 02:01 to 02:11 | 01:44 to 01:54 |
  | rare units that joined a family by work | 0 | 0 | 25,178 | 30,224 |
  | families that grew | 0 | 0 | 828 | 811 |
  | sets joined by verbs of one process | 0 | 52 | 0 | 52 |
  | hard-skill units in a family (of 127,873) | 47,010 | 47,010 | 72,188 | 77,234 |
  | competencies | 1,790 | 1,740 | 2,024 | 2,006 |
  | working list: lines | 555 | 539 | 847 | 867 |
  | demand the working list carries (postings, summed over lines) | 25,350 | 25,520 | 46,584 | 51,522 |
  | postings with a working-list competency (of 18,667 read) | 10,569 (56.6%) | 10,626 (56.9%) | 13,952 (74.7%) | 14,510 (77.7%) |
  | hard-skill units in the working list | 24,825 | 25,038 | 44,230 | 49,024 |
  | competencies held back for fewer than 5 postings | 774 | 745 | 650 | 631 |
  | lines of the steady list that return (demand they carry) | 555 | 533 (98.7%) | 433 (81.3%) | 409 (79.6%) |
  | top 10 / 25 / 50 / 100 shared with the steady list | all | 10 / 24 / 49 / 97 | 7 / 15 / 27 / 62 | 7 / 15 / 23 / 55 |
  | the ten same-work pairs of EXP-073 still in the top 100 | 10 | 9 | 3 | 2 |

  Why a rare unit did not join (run with both rules; 80,863 units in no family): a
  family names that work, but on another level or with another modifier or verb 22,464;
  no family names that work 20,623; the phrase names only a general noun 5,445; no work
  1,720; only a tool 387. The five largest growths of one family: 873, 659, 514, 455,
  454 units. The fifteen most demanded lines with both rules: review code 2,749; build
  apis 1,507; perform automated testing 1,482; develop backend services 1,470; write
  code 1,388; develop web applications 1,242; maintain integrations 942; integrate apis
  852; develop mobile applications 780; develop frontend applications 730; perform unit
  testing 639; optimize performance 608; deploy applications 592; maintain
  infrastructure 586; build infrastructure 543.
- **Blind reading by two independent readers** (Claude subagents, not experts; four
  agents, two per sheet set; none was told that the sheets came from versions of a
  method, nor which line, list or phrase came from which; reading rules as in EXP-073).
  - *Sheet 1, does a line say what its phrases say:* 40 working-list lines of the steady
    run and 40 of the run with both rules (20 from the 60 most demanded, 20 from the
    rest; seed 75; a new draw, so the steady figures are not those of EXP-073's sample).
    The readers gave the same verdict on 76 of 80 items.

    | 40 lines a run | steady, reader 1 / reader 2 | both rules, reader 1 / reader 2 |
    |---|---|---|
    | one work | 32 / 31 | 16 / 16 |
    | mostly (a clear main work, some phrases do not belong) | 5 / 6 | 14 / 15 |
    | mixed | 2 / 2 | 8 / 7 |
    | not work | 1 / 1 | 2 / 2 |
    | shown phrases that fit the statement | 331 of 374 (88.5%) / 331 (88.5%) | 364 of 502 (72.5%) / 391 (77.9%) |
    | statement too general | 6 / 6 | 4 / 4 |
    | among the 20 from the top 60: one work; mixed | 16 / 15; 1 / 1 | 8 / 8; 6 / 5 |
    | among the 20 from the rest: one work; mostly | 16 / 16; 2 / 2 | 8 / 8; 8 / 8 |
    | share of the sampled lines' demand in lines read as one work | 80.7% / 79.0% | 51.5% / 51.4% |

  - *Sheet 2, the 100 most demanded lines of each of the four runs as lists A to D:*

    | | steady | + verbs rule | + join rule | + both |
    |---|---|---|---|---|
    | same-work pairs, reader 1 / reader 2 (named by both) | 8 / 14 (8) | 7 / 12 (7) | 4 / 5 (4) | 5 / 6 (5) |
    | lines too general, reader 1 / reader 2 | 11 / 10 | 11 / 10 | 9 / 7 | 9 / 11 |
    | lines that name no work, reader 1 / reader 2 | 0 / 0 | 0 / 0 | 1 / 1 | 4 / 2 |

    The verbs rule took one pair away ("develop api" with "build apis"). The join rule
    took most of the old pairs away and brought new ones (with both rules: "design
    architectures" with "build architecture", "build user interfaces" with "develop ui",
    "develop automation" with "build automation", "define strategy" with "develop
    strategies") and lines that name no work ("develop business", "develop
    understanding", "deliver data", "write best practices"). Reader 2 also counted
    "design X" with "develop X" as one work (six more pairs in the steady list); reader 1
    did not.
  - *Sheet 3, do the joined phrases name the work of their line:* 40 working-list lines
    of the run with both rules, drawn with a chance in proportion to their joined units
    (28,146 joined units stand in 714 of its 869 working lines), from each up to six
    joined and six old phrases, shuffled, origin hidden: 418 phrases (237 joined, 181
    old). The readers agreed on 412 of 418.

    | | reader 1 | reader 2 | both say it fits |
    |---|---|---|---|
    | joined phrases that name the statement's work | 169 of 237 (71.3%) | 171 (72.2%) | 167 (70.5%) |
    | old phrases that name the statement's work | 154 of 181 (85.1%) | 154 (85.1%) | 154 (85.1%) |
    | lines where under half of the joined phrases fit | 9 of 40 | 9 of 40 | |
    | joined phrases that fit, lines among the 60 most demanded (17 lines) | 73 of 102 (71.6%) | 74 (72.5%) | |

    Where the joined phrases did not fit, both readers named the same three causes. The
    statement is narrower than the work its family names ("Perform automated testing",
    third in the list with 1,482 postings: none of six joined phrases says automated;
    "Execute testing strategies" over strategies of every kind; "Configure modules").
    The statement of a level names one verb and the level holds others ("Integrate APIs",
    eighth with 852 postings, over phrases that build or maintain APIs; "Maintain
    automation scripts"; "Deploy models"). And the statement names no work or is too
    general ("Develop understanding", "Define direction", "Develop strategies").
  - *A rough look afterwards (the developer's, on the same 418 phrases, English words
    only, so not a test):* of the joined phrases that write both the object and the verb
    of their statement 55 of 57 fit by both readers (96%); with the object but another
    verb 67 of 105 (64%); with neither 28 of 51 (55%). Old phrases: 74 of 75, 54 of 63,
    15 of 29. So the loss sits where a phrase reaches a line through another verb of the
    same level. By the same rough test on the whole run with both rules: of its 28,146
    joined units in the working list 10,110 (36%) write both the verb and the object of
    their line; the steady list together with those units alone would reach about 12,500
    of the 18,667 postings (67%), between the steady list (10,569; 56.6%) and the rule
    as built (14,510; 77.7%). An indication of what a stricter rule could keep, not a
    measurement: no such rule was built or run.
- **Registered minimum (`minimum-stability-v1`, EXP-074), rehearsals; 1% of the postings
  left out, seeds 1 to 10; engineering runs, not confirmatory judgments:**

  | run | self-check gives the run back | top 25: mean (lowest draw) | top 50 | top 100 | top 10, not judged | lines that return | demand they carry | verdict | made |
  |---|---|---|---|---|---|---|---|---|---|
  | steady (EXP-074's rehearsal) | 1,790 of 1,790 | 0.9923 (0.9231) | 0.8732 (0.8182) | 0.8894 (0.8349) | 0.8909 | 95.3% | 97.5% | **MET** | 12 Dec 23:50 to 13 Dec 01:28 |
  | + verbs rule | 1,740 of 1,740 | 0.9923 (0.9231) | 0.8907 (0.8519) | 0.8856 (0.8349) | 0.9091 | 94.9% | 97.5% | **MET** | 05:14 to 06:21 |
  | + join rule | 2,024 of 2,024 | 0.9039 (0.7857) | 0.8877 (0.8182) | 0.9034 (0.8519) | 0.8424 | 96.3% | 97.0% | **MET** | 03:58 to 05:14 |
  | + both | 2,006 of 2,006 | 0.9182 (0.7857) | 0.9238 (0.8519) | 0.9180 (0.8692) | 0.9333 | 96.2% | 97.4% | **MET** | 02:20 to 03:58 |

  The lines of the rule: a mean of at least 0.75 at each K and no draw under 0.60. All
  four runs meet it. The lowest single draw anywhere is 0.7857 (top 25: seeds 6
  and 7 with the join rule, seed 6 with both rules). No study fact was set, and none may be set from an engineering
  run; the ten draws of each run are in the registration's Evidence section.
- **Reading:**
  1. **Both rules are steady.** Neither brings the jump back: with either or both, the
     list meets the registered minimum by a wide margin on this evidence, as the steady
     stage alone does.
  2. **The join rule buys reach and pays for it with purity.** With it the working list
     reaches 77.7% of the postings read instead of 56.6%, carries twice the demand, and
     loses most of the old same-work pairs. But the lines that read as one work fall
     from 32 (31) of 40 to 16 of 40, the mixed lines rise from 2 to 8 (7), about three in
     ten joined phrases do not name the work of their line (71% fit, against 85% of the
     phrases a family already had), and lines that name no work enter the top 100. On
     purity that is back where the old first stage stood in EXP-073 (16 or 17 of 40 on
     its sample), now with a steady list.
  3. **Where the loss comes from** is not the reading of the work: it is that a phrase
     joins a FAMILY, while a line is a family on one cognitive level with one verb in
     its statement, and that a statement can be narrower than the work its family
     names. A stricter rule (the phrase must write the verb of the line it lands on, or
     one of the same process) is the next candidate; the rough look above says such
     phrases fit as well as the old ones and would keep about half of the gain in
     reach. Not built: a new rule is a new switch, measured this way, at her word.
  4. **The verbs rule is small and harmless on these measures:** 52 sets of families
     joined (the largest on code, backend, web, mobile, frontend and API work), 16 lines
     fewer, 98.7% of the steady list's demand in unchanged lines, one same-work pair of
     eight gone from the top 100, the same stability. What it joined was not read as
     lines of its own (sheet 1 held the steady run and the run with both rules).
  5. **The developer's recommendation to her** (hers to decide): the next full run uses
     the steady first stage (decided 2026-12-13) with the verbs rule on and the join
     rule OFF; the join rule stays a switch for a stricter second version. In code all
     three stay off by default; a run takes them by flag and reports them.
- **Her decision, 2026-12-13, after reading the result:** "1. i go with your
  recommendation". The next full run uses the steady first stage and the verbs rule,
  without the join rule (`--steady-first-stage --verbs-of-one-process`). On a stricter
  join rule she asked for the developer's view ("2. i'm not sure, what do you think?").
- **Files (local, not in git):** `DATA/competency/runs/e0_pool_all_v20_steady_verbs/`,
  `…_steady_attach/`, `…_steady_work/`; `DATA/competency/stability/<each of them>/`
  (the ten draws, `summary.json`, `minimum_stability.json`);
  `DATA/competency/stability/e0_pool_all_v20_steady_work/reading/` (the three sheets,
  the key, the four readers' answers, the scripts that built and scored them,
  `scores.txt`).
- **Limits:** one base (the evidence of run v20, the postings collected so far); the
  extractor is not measured, so every figure describes the method, not the labour
  market. The readers are models, not experts, and read 40 lines a run and 418 phrases;
  the sample of sheet 1 is drawn anew, and its steady figures (32 or 31 of 40 one work)
  are higher than those of EXP-073's sample (27 of 40), which shows how much such a
  sample moves. The ten draws describe those draws, they are not intervals. Statements
  here are the rule statements; no paid statement was written for any trial run. No
  trial run is a current run: the dashboards still show draft 14 from run v19.
- **Cost:** $0.

## EXP-076 — Where the postings outside the list stop: the report `outside-the-list-v1` and the page "Di luar daftar"

- **Date / status:** 2026-12-13 · ENGINEERING (free; no paid model call; nothing in the
  chain changed). Written by the code session.
- **Why:** her request of 2026-12-12: a dashboard page of its own for the postings that
  reach no recommended competency, "with some reasoning/explnanations and statistics to
  make everything clear". EXP-073 had left the figure "the working list reaches 61% of
  the postings" without saying where the other postings stop.
- **What was built:** `competency/outside.py` (`outside-the-list-v1`) follows every
  hard-skill unit of a finished run to the furthest step it reached: in a working-list
  competency; in a competency that is held back (with the blockers); in a family that
  gave no competency (with the family's status); or in no family (rare wording). A
  posting takes the furthest step any of its units reached; a posting with no hard-skill
  unit is counted as "other evidence only" or "no evidence after the sentence filter".
  Side files beside the run: `outside_the_list.json`, `outside_units.parquet`,
  `outside_postings.parquet`. With `--trace-filter` the extraction and the sentence
  filter are repeated to say whether a posting had hard-skill units before the filter;
  the trace is refused unless it gives the run's evidence ids back exactly. The page
  `dashboard_v3/outside_view.py` ("Di luar daftar", six tabs, an "ⓘ Penjelasan" beside
  every result) only reads these files. Nothing in the chain reads them and the module
  decides nothing (`tests/test_outside.py`, 11 tests, two of them read the sources).
- **Data:** the trial run `e0_pool_all_v20_steady` (EXP-073: the evidence table of run
  v20, dictionary v5, steady first stage): 18,667 postings collected so far, 127,873
  hard-skill units. Command: `python -m competency.outside build --run
  e0_pool_all_v20_steady --trace-filter` (01:54 to 02:00). The trace reproduced the
  run's evidence exactly (463,810 units before the filter, 411,798 kept).
- **Postings, by the furthest step any of their hard-skill units reached:**

  | step | postings | share of 18,667 |
  |---|---|---|
  | in a working-list competency | 10,569 | 56.6% |
  | in a competency that is held back | 3,606 | 19.3% |
  | in a family that gave no competency | 116 | 0.6% |
  | rare wording, in no family | 3,017 | 16.2% |
  | no hard-skill unit, other evidence only | 980 | 5.2% |
  | no evidence after the sentence filter | 379 | 2.0% |
  | outside the list (all but the first row) | 8,098 | 43.4% |

  Two denominators are in use and both are right: 10,569 is 56.6% of the 18,667 postings
  read and 61.1% of the 17,308 postings that have a hard-skill unit (the "61%" of
  EXP-073).
- **Hard-skill units:** in the working list 24,825 (19.4%); in a held-back competency
  21,058 (16.5%); in a family without a competency 1,127 (0.9%: family to be split 986,
  support-process family 82, level asked by too few postings of the family 59); in no
  family 80,863 (63.2%). 3,752 units are credited to more than one competency.
- **Why a competency is held back** (a unit can carry several blockers; rows do not add
  up): statement too general 10,771 units in 7,171 postings (2,419 of them outside the
  list); okupasi not mapped 8,583 / 5,942 (1,620); fewer than five postings 2,244 /
  1,722 (495); grounding under 0.80 766 / 695 (270); statement names no work 772 / 659
  (198); statement is a fragment 351 / 338 (82). 1,116 competencies are held back; the
  largest: "Perform programming" (C6, 2,413 postings, 949 outside the list), "Develop
  software" (1,808, 473), "Perform debugging" (C4, 1,696, 352; okupasi not mapped).
- **The rare wording (80,863 units in no family), read with the grouping's own reader:**
  67,875 name an object, 5,436 a work, 5,445 only a general noun, 387 only a tool, 1,720
  nothing. 5,913 different works are named, 1,458 of them in at least five postings. The
  most named: code (1,074 postings), pipeline (998), model (929), data (923), integrate
  (907), workflow (840), infrastructure (784), architecture (738). So most of what lies
  outside the list is work the list could carry if the wording were grouped: this is the
  measurement behind the rule "a rare phrase joins the family that names its work"
  (EXP-075).
- **Postings without a hard-skill unit (1,359):** the extractor found none in 1,022; in
  337 every sentence that had one was dropped by the sentence filter. 7,890 of the
  17,308 other postings lost some units to the filter.
- **Who is outside (share of the postings that reach the working list):** by country
  group: OECD 54.7% of 8,000, Indonesia 57.8% of 5,667, ASEAN 58.4% of 5,000. By the
  language of the posting: English 60.4% of 16,317; Indonesian 44.2% of 1,419; French
  17.3% of 300; German 4.5% of 222; Dutch 3.9% of 181; Vietnamese 9.7% of 155; Thai 6.8%
  of 73. By source: Indeed 56.4% of 15,418; Jobstreet 56.8% of 1,880; Glints 54.9% of
  711; the smaller sources between 37.5% and 76.6% on 9 to 235 postings each.
- **Reading:** (1) Most postings outside the list are not postings that ask for nothing:
  more than four in five of them (6,739 of 8,098) have hard-skill units the method read, and
  stop at a held-back competency or in rare wording. (2) The extractor's rules read
  English and Indonesian only: of the 931 postings in five other languages 89 reach
  the list (9.6%; French 17.3%), and they are more than half of the 980 postings with
  no hard-skill unit (534). Whether those postings belong in the pool is a corpus question
  for her, not a repair of the grouping. (3) Indonesian-language postings reach the list
  less often than English ones (44% against 60%).
- **The same report on two trial runs of EXP-075** (built 06:21 to 06:31, after their
  stability checks; the run with the verbs rule with the filter trace, the run with both
  rules without it):

  | step a posting reached | steady | + verbs rule (`…_steady_verbs`) | + both rules (`…_steady_work`) |
  |---|---|---|---|
  | in a working-list competency | 10,569 (56.6%) | 10,626 (56.9%) | 14,510 (77.7%) |
  | in a competency that is held back | 3,606 (19.3%) | 3,549 (19.0%) | 1,807 (9.7%) |
  | in a family that gave no competency | 116 (0.6%) | 116 (0.6%) | 35 (0.2%) |
  | rare wording, in no family | 3,017 (16.2%) | 3,017 (16.2%) | 956 (5.1%) |
  | no hard-skill unit / no evidence after the filter | 980 / 379 | 980 / 379 | 980 / 379 |
  | hard-skill units in the working list | 24,825 (19.4%) | 25,038 (19.6%) | 49,024 (38.3%) |
  | hard-skill units in no family | 80,863 (63.2%) | 80,863 (63.2%) | 50,639 (39.6%) |
  | English / Indonesian postings that reach the list | 60.4% / 44.2% | 60.7% / 44.7% | 82.4% / 67.0% |
  | OECD / Indonesia / ASEAN | 54.7% / 57.8% / 58.4% | 55.0% / 58.1% / 58.7% | 77.3% / 77.1% / 79.1% |

  What the join rule adds is reach, not a judgment that those lines are good: EXP-075's
  blind reading found half of its lines no longer one work.
- **A label corrected the same morning:** the first build wrote the steady trial run's
  grouping as "grouping-v2.4", copied from that run's own report, which was made before a
  run reported its later switches. The report now reads the switches through
  `stability.later_switches_of` and says "grouping-v2.5"; the figures did not change (the
  steady run's report was built again, 06:26 to 06:30, same counts). A test that forbade
  every module of the chain to import the report module now lets the configuration
  registry read its version constant.
- **Files:** `DATA/competency/runs/e0_pool_all_v20_steady/outside_the_list.json`,
  `outside_units.parquet`, `outside_postings.parquet` (local, not in git).
- **Her decisions, 2026-12-13:** the postings in other languages "stay in the pool for
  now"; the admin dashboard may be started ("4. yes"). It was found not running (nothing
  listened on port 8502) and was started on 127.0.0.1:8502. The report was also built,
  without the filter trace, for run v19 (the run behind draft 14: 12,277 of 18,667
  postings in the working list, 65.8%) and run v20 (12,499; 67.0%).
- **Limits:** an engineering run on the postings collected so far, read by an extractor
  whose accuracy is not measured; the counts describe how the method placed the wording,
  they are not findings about the labour market. "Outside the list" depends on every
  setting of the grouping and the contract, so the figures change with the grouping
  switches (EXP-075). The works named in rare wording were read by rule; nobody has read
  those phrases as groups. The running admin dashboard was not restarted, so the page
  shows only after its next start. Nothing is committed.
- **Cost:** $0.

## EXP-077 — A stricter join rule: a rare phrase joins the LINE whose verb and object it writes (`rare_phrase_joins_its_line`, a switch); the pass mark written before any trial run

- **Date / status:** 2026-12-13 · ENGINEERING (free; no paid model call). Written by the
  code session. **IN PROGRESS: this first part (design and pass mark) was written at about
  11:45, before the switch was built and before any trial run with it (the trial run started at about 11:51).** The results are
  added below it when they exist.
- **Why:** EXP-075 measured the join rule `attach_rare_by_work`: reach rose from 56.6% to
  77.7% of the postings read, but two blind readers called 16 of 40 lines one work against
  32 and 31 without it, and about three in ten joined phrases did not name the work of
  their line (71% and 72% fit against 85% for the phrases a family already had). She
  decided on 2026-12-13 that the next full run uses the steady first stage and the verbs
  rule and NOT that join rule. Asked whether a stricter form should be built she answered
  "i'm not sure, what do you think?". The code session's answer: yes, once, on one
  condition: the pass mark is written down first, and if the rule misses it, it is dropped
  and no further grouping rule is added from this line of work. Nothing about the next
  full run changes unless she decides so after seeing the result.
- **Where the old rule lost (EXP-075, reading sheet 3 and the rough look after it):**
  1. A phrase joined a FAMILY, but a line is the part of a family on ONE cognitive level,
     and its statement takes the leading verb of that level. A phrase is put on every
     level its verbs sit on, so "build and maintain X" also landed under the line of the
     apply level whose statement says another verb.
  2. A statement can be narrower than its family's work ("Perform automated testing" over
     testing in general): a phrase that named the family's work did not name the line's.
  In the rough look, joined phrases that wrote both the verb and the object of their
  statement fitted in 55 of 57 cases; those that wrote the object with another verb in 67
  of 105; those that wrote neither in 28 of 51. That look was made AFTER the reading and
  on an English word test; it is the reason for the design below and no evidence for it.
- **The rule (general, bilingual, a switch that is off by default):** after the families
  are cut into lines and each line has its rule statement, a hard-skill phrase that is in
  no family joins a line when all of this holds:
  1. the line's family is one the old rule would also accept: technical, valid, not a
     catch-all and not the remainder of one, naming ONE work in at least half of its
     postings (`merge_min_share`), and the phrase names that same work (the reading the
     split and the merge use, `WorkReader.unit_key`);
  2. the phrase writes the statement's VERB itself, on the line's level (the verb as the
     postings wrote it; where the statement's verb is only the method's wording, such as
     "perform" before a noun made from a verb, no verb is asked and the object decides);
     *(made exact while building, about 11:50, before any run: in that second case the
     phrase must name its work on that level with a noun too, not with another verb, so
     "automate unit testing" does not join "Perform unit testing"; and a line without a
     level, or whose statement has a default verb or is a phrase as written, takes no
     join.)*
  3. the phrase writes every word of the statement's OBJECT (compared without case,
     plural endings, joining words, and with Indonesian nouns read as their English
     word, as the grouping reads them).
  The phrase then counts ONLY on the lines it matched, not on every level its verbs sit
  on. Where it matches lines in several families, the family with the most postings takes
  it. A join may not change a statement: if a line's rule statement differs after its
  joined phrases are counted, that line's joins are undone and the line stays as it was
  (the number of such lines is reported). A phrase cannot make a new line. The rule reads
  one phrase and one line at a time; where a phrase goes does not depend on any other
  loose phrase. It cannot be on together with `attach_rare_by_work` (the code refuses).
  It is narrower than the old rule on purpose and will reach fewer postings.
- **Trial run planned:** from run v20's own evidence, like the trial runs of EXP-075:
  `python -m competency.stability rerun --base e0_pool_all_v20 --tag
  e0_pool_all_v20_steady_line --first-stage steady --verbs-of-one-process
  --rare-joins-its-line`. The comparator is `e0_pool_all_v20_steady_verbs` (steady first
  stage and the verbs rule: the settings she chose for the next full run).
- **PASS MARK (written before the switch exists; not to be lowered afterwards):**
  - **A. Stability.** The registered check `minimum-stability-v1`, as a rehearsal on the
    trial run: the self-check gives the trial run back line for line, and the answer is
    MET (mean Jaccard of at least 0.75 at the top 25, 50 and 100 over ten draws with 1% of
    the postings left out, no draw under 0.60).
  - **B. The joined phrases name the work of their line.** Reading sheet 3 as in EXP-075
    (40 lines of the trial run drawn with a chance in proportion to their joined units; up
    to 6 joined and 6 earlier phrases of each, shuffled, origin hidden; a new seed, 773):
    for EACH of two readers, the share of joined phrases that fit is not more than 5
    percentage points below the share of the earlier phrases that fit on the same sheet.
    (EXP-075: 71% and 72% against 85%.)
  - **C. The lines stay one work.** Reading sheet 1 as in EXP-075 (40 working-list lines
    of the comparator and 40 of the trial run, mixed and unnamed; 20 from the 60 most
    demanded and 20 from the rest; a new seed, 77): for EACH reader, the lines called
    "one work" in the trial run are not more than 5 fewer than in the comparator, and the
    lines called "mixed" or "not work" not more than 3 more. (EXP-075: 16 against 32 and
    31; mixed or not work 10 and 9 against 3 and 3.) Five lines is about what two samples
    of 40 differ by chance.
  - **D. The top of the list.** Reading sheet 2 (the 100 most demanded lines of the two
    runs as unnamed lists): for EACH reader, the lines called "not work" in the trial
    run's list are not more than 1 above the comparator's. (EXP-075: 4 and 2 against 0.)
  - **E. It must be worth a switch.** The working list of the trial run reaches at least
    3 percentage points more of the 18,667 postings read than the comparator's (10,626
    postings, 56.9%). The rough estimate beforehand was about 67%; it is an estimate and
    sets nothing.
  - **What follows.** A to E all met: the code session recommends that she decide whether
    the next full run uses the switch; the decision is hers and the default stays off.
    Any of A to D missed: the recommendation is NOT to use it, the switch stays in the
    code switched off as a recorded trial, and no further grouping rule is built from this
    line of work. Only E missed: not worth a switch; same consequence.
  - **Limits known beforehand.** The readers are Claude subagents, not experts, as in
    EXP-073 and EXP-075. The design drew on the readers' answers of EXP-075; the test
    uses a new draw and new readers. A MET in A says nothing about purity, and a pass
    here is an engineering result on a trial run, not a finding.

## EXP-079 — OpenRouter's batch service as a switch for the paid calls (`batch-v1`)

- **Date / status:** 2026-12-16 · ENGINEERING (free; no paid call was made). Written by the
  code session, at her word ("yeah use this cheap option called batch service").
- **What it is:** many requests go out in one call, are answered in the background (within 24
  hours on most providers) and cost about half the price per token
  (https://openrouter.ai/docs/guides/features/batch-api, read 2026-12-16). `labeling/batch.py`,
  used by `labeling.run --batch` and by `fivetag.llm.run_llm(batch=True)`. Off by default.
- **Availability on 2026-12-16 (OpenRouter's public model list):** a batch price exists for
  `openai/gpt-5.4-mini` ($0.375 / $2.25 per million tokens, half of $0.75 / $4.50) and
  `anthropic/claude-haiku-5.5` ($0.05 / $0.25, half of $0.10 / $0.50). There is none for
  `qwen/qwen3.8-flash`: that model is asked one call at a time, and the log says so. For
  `gpt-5.4-mini` the list gives the price but the page of its batch providers was empty when
  read, so whether it runs is known only at the first real batch.
- **What it guards:** the cap is checked at FULL price before anything is sent; a batch is
  recorded before it is sent and a stopped run collects the same batch instead of paying again;
  a submission without a clear answer is never repeated by itself; the answers are stored
  verbatim before they are read, and the copy at OpenRouter is then deleted (it would otherwise
  stay 30 days).
- **Where it does not fit:** the statement writer (`competency.formulate`): each call depends
  on the answer before it. For that writer OpenRouter lists a second half-price route for
  `gpt-5.4-mini`, the slower "flex" tier; it is not built or tried.
- **Verified:** `tests/test_batch.py` 14/14 with a fake service; no real batch has been sent.
- **Limit:** it lowers the cost of paid model calls only, not of Claude Code itself.

## EXP-080 — An independent audit of the pipeline (by a Gemini model), checked finding by finding, and what was changed

- **Date / status:** 2026-12-16 · ENGINEERING (free). The researcher asked another assistant to
  audit the repository; its report is local (`docs/independet-audit/Gemini/`). The code session
  read it, ran its proposed code in its own copy, and took over what held, in its own form.
  Nothing of the audit's copy was merged. Her answers the same day decided each point.
- **Changed, with the measured effect:**

| Point | What was wrong | What stands now | Effect measured |
|---|---|---|---|
| Hold-back | The theme audit read the sentence pool directly, so postings of January to June 2027 would not have been withheld | It reads through `governance.holdback.read_pool` | none yet: no such postings exist |
| KKNI confidence | The threshold was read AFTER the prefer-lower tie-break | Read on the best similarity, as the labeller does | run v19: 7 → 10 of 972 confident; KKNI still decides nothing |
| Agreement report | A seeded interval depended on the order of a Python set; an annotator who answered only "has a tag" was dropped; contradictions inside one annotator's answer were not named | Fixed order; counted as present; the annotator is named in `guideline_conflicts` | no threshold, measure or registered value changed |
| Corpus filter | A title such as "Business Developer" or "Quality Assurance (F&B)" counted as software work by itself | `tabel-3.9-v1.1`: a weak title is decided by the description | below |
| Duplicate texts | Letters outside a to z were ignored when descriptions are compared | v1.1 compares the letters of every script | 33 of 98,365 records no longer called a duplicate |
| Curriculum advice | "Menambah" was proposed from a competency whose corpus is not declared valid | `delta-v2`: "menambah" and "memperdalam" only from "kandidat tinjauan" on; otherwise "pemantauan", with the action that would follow shown apart | all additions are "pemantauan" until she declares the corpus valid |
| Occupation match | A competency without a matching okupasi was held back from the working list; Tabel 3.8 asks for the mapping only at the formal step | `contract-v4` | on v19, 126 competencies would join the 468 (for example "Perform debugging", 1,714 postings; "Troubleshoot issues", 873), and some noise with them ("Maintain high bar", "Create clarity") |
| D1/D2 conflicts | No competency can be "kandidat tinjauan" before the corpus is declared valid, so the high-risk group was empty | `d3-routing-v2` (dated amendment of the registration): the working list counts as high risk; a phrase takes its highest status; unusable LLM answers always reach a person | on v19: 3,257 conflicts in 400,592 units, 316 high risk (108 different phrases), 466 for a person (150 before) |
| Sealed test | The code allowed one opening and nothing said for which models | `test-opening-v1`, registered 2026-12-16: one opening for the selected configuration and the comparators declared beforehand | two new tests |

- **The corpus filter, three versions on the 301,615 collected records (repeat sightings
  included; titles and descriptions only, before removal of duplicates):**

| | Kept | Taken out | Brought in | Indonesia: out / in |
|---|---|---|---|---|
| v1.0 | 167,225 | | | 37,662 kept |
| The audit's proposal | 163,511 | 3,923 | 209 | 1,052 / 30 |
| **v1.1 (built)** | **166,508** | **1,739** | **1,022** | **501 / 283 (37,444 kept)** |

  The narrower rule was her choice. It takes effect at the next rebuild of the ladder and the
  pool. The pilot and practice samples are not drawn again.
- **Not taken over, and why:** an extra completeness check in the main gate (it would change a
  registered rule); counting unusable LLM answers as wrong in the audit accuracy (they are never
  applied, so their number is shown beside it); a flag for each disagreement BETWEEN annotators
  (that is what the agreement measures are for); the wider filter.
- **Known and left as decided before:** no minimum of Indonesian postings per competency (her
  decision of 2026-12-03); items marked "not work" or "mixed" stay on the list, marked (her
  decision of 2026-11-21); the cost of P3 leaves out answers already paid for in P2, so the costs
  of P1 to P3 cannot be compared yet.
- **The pilot is under way** (she reports about half done on 2026-12-16): no pilot threshold,
  sentence or page was touched.
- **Not changed by this:** run v19 and draft 14 were made with the earlier rules and say so.
- **Open:** the amendment of the routing rule and `test-opening-v1` have not been shown to the
  promotors. A comparison of two models on the same test sentences is not built into the sealed
  module.
- **Addition of 2026-12-17: this entry was incomplete.** It listed what was changed and not every
  finding that was confirmed and left as it was. Checked again in the code, these stay OPEN: the
  span verifier accepts part of a word and calls an answer with only rejected spans valid; the E5
  example search refuses test rows only; the E6 router's triggers; the order of duplicate removal
  and eligibility in the ladder; the hold-back guard after its one opening; strong titles over the
  non-job filter; volatility and `recommend_at` in the time analysis; cohesion after attaching and
  splitting; the sentence filter after a "Job Type" line; and smaller ones. The full table, with the step
  before which each must be settled, is in `docs/AUDIT_TRAIL.md`, section 3.3. Nothing was changed
  in the code by this addition.

## EXP-081 — The first answer behind every written statement, and the forms for the rating study

- **Date / status:** 2026-12-16 · ENGINEERING (free; nothing new was generated). For the draft
  study `docs/experiments/drafts/DRAFT_PREREG_statement_rating.md` (not registered).
- **Question:** can the writer's first raw answer be found again for each of the 468 statements
  of run `e0_pool_all_v19`, so that "the writer alone" needs no new paid call?
- **Result: yes, for all 468.** 458 belong to exactly one call; 7 to two rounds with the same
  line; 3 to two rounds with different lines (the last round counts: its result is the one
  stored). One model (`openai/gpt-5.4-mini`), one system prompt. A call is accepted only when
  rule statement, number of postings, level and candidate units agree AND what followed is what
  the statement stores. Command: `python -m competency.statement_rating check`.
- **What is left for the study after the exclusions:** 326 of 468. Out: 137 because their
  evidence was read in one of the five development checks (same object and at least half of
  their phrases), 5 with fewer than three example sentences.

| Among the 326 | Number |
|---|---|
| First answer refused by the checker, for any reason | 138 |
| ... for its content (standard, quality, tool, number, object, verb or level) | 83 |
| Refused twice (the rule statement stands) | 17 |
| First answer and kept statement are the same text | 178 |
| In SKKNI wording: first answer / kept statement | 49 / 4 |
| Marked "not work" or "mixed" | 43 |
| Rule statement in English / Indonesian | 321 / 5 |
| Level C3 / C4 / C5 / C6 | 130 / 4 / 53 / 139 |

- **Two things the draft design did not foresee:**
  1. The rule statements are nearly all English and the other two Indonesian, so a rater would
     see at once which one is the rule's, and language and assessability could not be compared.
     The builder refuses a real package until a person has put the drawn rule statements into
     Indonesian (`rules` writes the sheet).
  2. In more than half of the competencies two of the three statements are the same text. Such a
     text is shown once and its rating counts for both; shown twice, a rater who is not
     consistent would create a difference between methods that does not exist.
- **Built:** `competency/statement_rating.py` (draw, evidence cards, two workbooks per rater,
  the key in another folder, read-back), `tests/test_statement_rating.py` 15/15. A rehearsal
  package of the proposed size (120 competencies, 10 for training, seed 1) is local in
  `DATA/competency/rating_forms/gladi1/`: 315 statements per rater. It says GLADI on every sheet
  and is not for raters.
- **Limits:** the overlap rule and every size are proposals. Cases read in later reviews (EXP-047
  to EXP-062) are not excluded, because no list of their ids was kept. Employer names are masked
  when written as recorded; a short form of a name cannot be recognised, so the forms stay
  confidential. The hypothesis tests are not built.

## EXP-082 — The future weight moved to the Future of Jobs Report 2027

- **Date / status:** 2026-12-17 · ENGINEERING (free; no model call). No row is checked by a
  person, so nothing orders yet. The researcher's decision of 2026-12-17; reasons and the change
  from the proposal: `docs/proposal/CATATAN_PENYIMPANGAN_2026-12-13_FoJR2027.md`.
- **Source:** the PDF the researcher supplied (345 pages, SHA-256 `cc11124e453ed6ef...`),
  Figure 3.6, p. 43, global net increase.
- **Copying checked by a program:** 34 of 34 net figures and 102 of 102 shares equal the text of
  the page; each net figure equals increase minus decrease within one point.
- **Built:** `competency/build_future_v2.py` writes `external_prior_v2.tsv` (32 rows of the report;
  two skills have a net increase of 0 and get none; 12 rows of other reports as in version 1),
  `concordance_v2.tsv`, `edition_match_v1.tsv` and the sheet
  `LEMBAR_PERIKSA_external_prior_v2.xlsx`. `future-v2`: source of the order
  `WEF_FutureOfJobs_2027`; new switch `editions_must_agree` (off). Version 1 is unchanged.
- **What it would reach if every row were checked as it stands** (an exercise on run
  `e0_pool_all_v19`, working list 468; files `future_relevance_unchecked_rows_foj2027.json` and
  `..._v1.json` beside the run; the run's own side file is unchanged):

| | Version 1 (2025, hand-set scores) | Version 2 (2027) | 2027, both editions must agree |
|---|---|---|---|
| Competencies with a lift | 48 | 19 | 18 |
| Top 20 shared with the demand order | 3 | 14 | 14 |
| Top 50 shared with the demand order | 36 | 46 | 46 |
| Spearman with the demand order | 0.9694 | 0.9931 | 0.9931 |

- **Why fewer:** 33 of the 48 lifts of version 1 came from one row, cloud computing, which is no
  skill in either report. Of the 19 of version 2, 14 rest on "AI, automation and data
  application", 2 on "Programming" (0.12).
- **Limits:** the links from terms to skills are unreviewed and decide what is reached; the
  extractor is unmeasured. The comparison mixes two changes (other figures, other links), so it
  says nothing about the editions alone.
- **Tests:** `test_future` 39/39, `test_dashboard_v3` 23/23, `test_config_registry` 6/6.

## EXP-083 — The audit findings that were still open, repaired and measured

- **Date / status:** 2026-12-17 · DEVELOPMENT (free; no model call). The researcher's word the same
  day: "fix all the open findings". What each finding was and what stands now:
  `docs/AUDIT_TRAIL.md`, section 3.3. The manuscript session was closed, so the number is claimed
  here.
- **Question:** what do the repairs change on the data already collected?
- **Versions after it:** labelling 0.2.0, `retriever-v2`, `router-v2`, `typing-v2`, governance
  1.2.0 with `tabel-3.9-v1.2`, `zoning-v3`, `temporal-v3`, `delta-v3`, `capability-part-v2`. Each
  rule has a switch that gives the old reading back. **No finished run, draft or stored figure was
  changed**; run v19 and draft 14 keep the old rules.

| Part | Data | Result |
|---|---|---|
| Span verifier, alignment | 14 stored ensemble runs, 2,493 answers, 4,945 spans kept | 0 half-word spans had been returned; 32 answers had lost every span; conflicts 105 to 96, accepted 1,080 to 1,083 |
| E6 router | 3,000 sentences sampled from the pool | sent to the model 67.6% to 40.5%. By trigger: (a) 654 to 0, (c) 953 to 915, (d) 1,364 to 449; (b) 22 and (e) 68 after the change |
| E5 example search | 209 development sentences | best example: median similarity 0.41; fourth: 0.27; 7% have a fourth under 0.15; 2 near copies (0.90 or more) |
| Training offers in titles | 234,327 distinct records | 80 have such a word, 8 had been kept by the title alone |
| Corpus ladder | all records collected | 311,412 records. Unique 177,506 to 172,040; domain 91,905 to 92,548; eligible 89,619 to 90,259 (without the conditional platforms 88,343 to 89,632); Indonesia 6,376 to 6,395, ASEAN 16,164 to 16,268, OECD 67,079 to 67,596 |
| Sentence filter | 662,248 sentences of the pool | kept 429,890 to 436,884: 11,549 more sentences in 6,605 postings, 4,555 fewer |
| The filter's agreement with the headers (held-out postings) | 48,576 / 48,295 sentences | 0.8303 as reported for v20 (words had seen the held-out part); 0.8205 without that leak; 0.8290 for `zoning-v3`, drop precision 0.317, recall 0.765 |
| Volatility, sample deviation | run v20, 349 competencies in 4 windows | tinggi 187 to 216, sedang 90 to 90, rendah 72 to 43 |
| Minimum decline for "mengurangi" | run v20 | 22 competencies fall in every window, before and after |
| Advice at a broader level | run v20, 169 tools analysed | 26 volatile; 4 have a parent group and are recommended there (ABAP, Groovy, Drupal, Solidity) |
| Cohesion of the competency's own phrases | run v20, 846 competencies with two or more phrases | median 0.81, the family's figure 0.88; Spearman 0.39; 20 seconds |
| Indonesian passives in the coverage match | 446 SKKNI parts, 19 parts of the national CP | no part changes |

- **Files:** `results/corpus_audits/governance_ladder_20261216T190601Z.json` against
  `..._20261216T171618Z.json`. Both ladders are local. Two changes act together in the second one:
  the title rule of v1.2 and the order of the duplicate step. The unique count falls because
  copies are now searched among all 183,633 texts; the eligible count rises because an eligible
  copy is no longer lost with an ineligible one. The corpus profile and the pool still rest on the
  earlier ladder and are rebuilt after the December round.
- **Self-check:** with the old sentence rule the filter gave the decisions stored in run v20
  exactly (429,890 kept, the same seven counts).
- **Found while repairing:** `zone_filter` never called the rule that keeps the evidence before a
  merged employer tail (`cut_at_trigger`, described since EXP-040; 869 lines in the pool of run
  v20). Connected now. A small end-to-end run (6,000 sentences, deleted afterwards) also found a
  missing import that no unit test reached; a test now covers that path.
- **Tests:** 1,328 of 1,328 in 65 suites (`test_repair_sprint` has no runner that reports).
- **Limits:** these figures say that the rules act as described, not that they are right: nothing
  here was compared with people's judgement. The two lists of 25 filter changes the developer
  read are mixed on both sides: duties came back, and so did some employer text. The drop
  precision against the headers stays low. The new thresholds are the developer's starting values.
- **Next:** the pool rebuilt after the December round and the next full run use these rules.

## EXP-084 — Does the trend guess the next window better than "the same as the last"? A rehearsal on past windows (2026-12-17)

- **Status:** REHEARSAL on development data. Not the registered test; that is the one opening of July 2027.
- **Question:** the reading `trend-check-v1` was registered today (`PREREG_temporal_holdback.md`,
  "Addition of 2026-12-17"). Does its code work, and what does it say one window back?
- **Data:** the time analysis of 2026-11-19, `DATA/competency/temporal/pool_all_20261119b/temporal_TT.json`:
  281 tools and technologies, rule extractor E0 with dictionary v2, `temporal-v1`. Windows that count:
  2025-01 to 2025-06 (354 postings), 2025-07 to 2025-12 (4,336), 2026-01 to 2026-06 (6,911), 2026-07 to
  2026-12 (6,919, collected up to mid November). The last one is guessed from the three before it.
- **Command:** `python -m competency.trend_check rehearse --temporal <file>`. Free, local.

| Guess for the last window | Mean absolute error (percentage points of the postings) | Against the simplest guess |
|---|---|---|
| same as the last window (simplest) | 0.669 | 1 |
| last window plus the fitted change (trend) | 0.810 | **1.21** (95% interval 1.15 to 1.28) |
| mean of the last three windows | 0.659 | 0.98 (no interval computed) |

| Direction | Moved that way | All 281 tools |
|---|---|---|
| labelled "naik" (148) | 52 (35%) | 121 rose (43%) |
| labelled "turun" (101) | 48 (48%) | 156 fell (56%) |

- **Reading:** on these windows the trend was worse than the simplest guess, and tools labelled "naik"
  rose less often than tools in general.
- **Limits:** the first window has only 354 postings and weighs as much in the fitted line as the later
  ones; the mix of platforms and countries differs between the windows, so part of each "change" is a
  change in what was collected; one look at one past window; extractor not measured. The rehearsal takes
  its items from all four windows, the registered test from the development windows only.
- **What it changed:** nothing in the rule, which was written before this was run. The trend weight
  (0.25) stays a starting value. The public profile's trend labels deserve a caution until July 2027.

## EXP-085 — What is inside NERSkill.Id, and does it overlap with our sentences? (2026-12-17)

- **Status:** DEVELOPMENT (a reading of an external dataset; no model was trained).
- **Data:** NERSkill.Id version 2 (Tentua et al. 2024, DOI 10.17632/5s8r9ndfvc.2, CC BY 4.0), downloaded by
  the researcher; SHA-256 equals the publisher's (`5506d596a885e93d...`). Compared with the 506,146
  distinct sentences of `sentence_pool.parquet`, `pilot_100` and `practice_10`.
- **Script:** `DATA/fivetag/external/nerskill_id/check_nerskill.py` (local). Free.

| Measure | Value |
|---|---|
| Units (called sentences; by their content, whole postings) | 4,301, of which 4,139 distinct texts; 418,868 words; median 84 words |
| Language (rough, by function words) | 4,138 Indonesian, 48 mixed, 37 English, 78 not told |
| Mentions | hard skill 17,009; technology 17,300; soft skill 10,891 |
| Mentions whose text carries another label than its usual one | 662 of 45,200 (1.5%); "sql" 251 hard skill, 52 technology |
| Frequent words often left without a label | "tim" 41%, "team" 33%, "komunikasi" 16%; "php" 3%, "mysql" 0% |
| Inside-tags without a beginning | 308 |
| Same text as one of our sentences | 0 |
| Eight words in a row shared | 282 of our pool sentences, 417 of its units; none with the pilot or practice sentences |

- **Reading:** the technology label is close to our TECH_TOOL and is applied evenly. The hard-skill label
  is not our SKILL_HARD: its most frequent mentions are nouns ("pemrograman", "software", "jaringan",
  "database"), which our guideline calls knowledge, where ours is a verb with its object. The soft-skill
  label holds bare words such as "tim" and "individu".
- **What follows (plan, section 5, item v):** its labels are not translated into our five tags. The
  encoder first learns its three labels on a layer of their own, that layer is thrown away, and training
  on our own data starts from the encoder. Units that share eight words in a row with a dev or test
  sentence are removed first.
- **Limits:** the language count and the overlap are mechanical; nobody read the labels one by one. The
  article reports no agreement between annotators.

## EXP-086 — December round: Jobstreet refused again (2026-12-17, morning)

- **Status:** ENGINEERING. No money spent.
- **What was run:** `python -m acquisition.monthly run --go`, once, at 09:37 local time, for the only session
  that was due: Jobstreet s1 (`batch-202612-jobstreet-id-s1`, 25 queries).
- **Result:** the one probe request was answered with HTTP 403. The session was skipped, as built: 0
  batches written, 0 postings fetched, 0 kept. It is the second refusal of this round (the first is in
  EXP-065, the night before). Nothing was done to get round it.
- **Ladder:** not recomputed, because nothing was collected. The latest stays `20261216T190601Z`:
  N_eligible 90,259, Indonesia 6,395, ASEAN 16,268, OECD 67,596.
- **Still open in the round:** Jobstreet s1 to s3 (60 queries); Indeed OECD is due from 2026-12-28.

## EXP-087 (2026-12-18): the manual genuineness check, first scoring of the researcher's answers

- **Status:** registered check (`PREREG_posting_genuineness_check.md`, `genuineness-check-v1`). SCORED; may be
  quoted with its limits since the researcher answered both open points the same day. No money spent.
- **Question:** what share of the eligible postings is a genuine vacancy, and how often is a posting with a
  warning sign in fact doubtful?
- **Data:** the 100 postings drawn on 2026-12-10 (80 random, 20 with a sign); one reader, the researcher.
  All 100 rows answered: 99 "asli", 1 "tidak dapat dinilai" (note: the advertisement was removed by its owner).
- **What was run:** `python -m governance.genuineness_check score`.
- **Numbers (random part, 95% Wilson):** genuine in Indonesia 39 of 39 (91.0% to 100%), ASEAN 20 of 20 (83.9% to
  100%), OECD 20 of 20 (83.9% to 100%); together 79 of 79 (95.4% to 100%). Judged doubtful or not genuine among
  postings with a sign: no employer 0 of 7, personal e-mail 0 of 5, chat application 0 of 6, fee 0 of 6; among the
  unflagged random postings 0 of 75. Employer found: "ya" on 99 of 99 checked.
- **Open points:** (1) six of the 99 rows marked "employer found: ya" have no company name in the sheet, so what was
  looked up there is not clear; (2) the session's timestamps put the reading at under one hour, against about
  four hours planned in the registration, with an employer search recorded for 99 postings. Also: the one "tidak
  dapat dinilai" was given because the link was gone, although the sheet holds that posting's text (the rubric
  keeps this answer for missing text or an unreadable language).
- **Answer to point 1 (the researcher, 2026-12-18):** "the page has a link to the companies". The reader opened the
  posting's page and found the employer through the company link there, also for the six rows without a name in
  the sheet. So "ya" means "the posting's page leads to a company page", which is weaker than the registered
  wording (the employer's own site or a professional profile); report it in those words. It also suggests that
  the sign "no employer named" can come from a name our collection did not capture, not from the advertisement;
  in our records the name is empty
  for these six, so the gap is in what was collected; the live pages were not read by the code.
  Eligible postings without a name in the corpus profile: Indeed 1,174 of 81,755, Jobstreet 343 of 1,903, Google 1 of 61.
- **Answer to point 2 (the researcher, 2026-12-18):** "i read the descriptions, it match whetever it says in the page.
  Although most of them are expired but the description is still there". The answers stand; none was changed.
- **Limits:** one reader, no agreement figure; every answer but one is the same, so the check cannot separate
  postings with a sign from postings without one. The answers as first given are kept in an untouched copy;
  any later change is reported beside them, as made after this scoring.
- **Files (local):** `DATA/corpus_checks/genuineness_v1/`: the sheet, its copy `..._answers_2026-12-18.xlsx`
  (SHA-256 starting `4f64ef67d73b44f6`), `sample.json`, `results.json`.

## EXP-088 (2026-12-18): a language model as an extra, blind reader of the genuineness sample

- **Status:** EXPLORATORY; not part of the registered check and no change to its result (EXP-087). Planned after
  the researcher's answers were scored, at her request ("can't you assign some agents to do that?"). Paid, with
  her yes to at most $3.50.
- **Question:** does a second reader, here a model, judge the same 100 postings differently from the researcher?
- **Settings:** `claude-opus-5-5`, effort medium, Anthropic's batch service, one posting per request, the sheet's
  Indonesian rubric word for word, the same four answers plus a short reason. It saw title, company, portal, country, location,
  date and description; it did not see the link, the researcher's answers, the warning signs or the part.
- **Numbers:** model: 98 "asli", 2 "meragukan", 0 "tidak asli". Same answer as the researcher on 97 of 100. The three
  differences: the two doubtful ones (the researcher: "asli") and the one the researcher could not judge (the model: "asli").
  Random part: 79 of 80 genuine (98.75%; 95% Wilson 93.3% to 99.8%). Postings with a sign: 1 of 24 doubtful (personal e-mail 1 of
  5; no employer 0 of 7, chat application 0 of 6, fee 0 of 6).
- **The two doubtful ones, checked in the text:** row 46: applications go to a free e-mail address that carries
  another company's name; row 79: the description never mentions the product in the job title and lists a very broad set
  of systems. Both facts are in the text; whether the postings are genuine is not known.
- **Limits:** agreement between one person and one model, not between two people. With nearly every answer
  "asli", the raw agreement is high almost by construction, so no kappa is quoted. The model judged the text only.
- **Cost:** $0.5093 (213,458 tokens in, 8,236 out, batch price), computed from the tokens reported and the list price.
- **Files (local):** `DATA/corpus_checks/genuineness_v1/model_reader/` (`read_blind.py`, `answers.json`).

## EXP-089 — December round: Jobstreet refused a third time (2026-12-18)

- **Status:** ENGINEERING. No money spent.
- **What was run:** `python -m acquisition.monthly run --go`, once, at 12:18 local time, for the only session
  that was due: Jobstreet s1 (`batch-202612-jobstreet-id-s1`, 25 queries). The daily check did not run at
  its usual hour because the session was not awake; this was the one try of the day.
- **Result:** the one probe request was answered with HTTP 403. The session was skipped, as built: 0
  batches written, 0 postings fetched, 0 kept. It is the third refusal of this round (EXP-065, EXP-086).
  Nothing was done to get round it.
- **Ladder:** not recomputed, because nothing was collected. The latest stays `20261216T190601Z`:
  N_eligible 90,259, Indonesia 6,395, ASEAN 16,268, OECD 67,596.
- **Still open in the round:** Jobstreet s1 to s3 (60 queries); Indeed OECD is due from 2026-12-28.
- **Limit:** three refusals on two days do not say whether the source has closed to this kind of
  request for good. If it stays closed, the December round has no Jobstreet postings (1,903 eligible
  postings in the corpus profile came from it so far); whether to keep trying is the researcher's call.
- **Files:** `D:\Projects\_skill-extraction-ops\acquisition\batch-202612-jobstreet-id-s1.log`.

## EXP-090 — December round: Jobstreet refused a fourth time (2026-12-23)

- **Status:** ENGINEERING. No money spent.
- **What was run:** `python -m acquisition.monthly run --go`, once, at 11:27 local time, for the only session
  that was due: Jobstreet s1 (`batch-202612-jobstreet-id-s1`, 25 queries). No try was made from 19 to 22
  December: the session that holds the daily check was not awake on those days.
- **Result:** the one probe request was answered with HTTP 403. The session was skipped, as built: 0
  batches written, 0 postings fetched, 0 kept. It is the fourth refusal of this round on three days
  (EXP-065, EXP-086, EXP-089). Nothing was done to get round it.
- **Ladder:** not recomputed, because nothing was collected. The latest stays `20261216T190601Z`:
  N_eligible 90,259, Indonesia 6,395, ASEAN 16,268, OECD 67,596.
- **Still open in the round:** Jobstreet s1 to s3 (60 queries); Indeed OECD is due from 2026-12-28.
- **Limit:** four refusals over six days make it likely that the source now refuses this kind of
  request as a rule, but they do not prove it. Whether to keep trying, or to close the December round
  without Jobstreet, is the researcher's decision.
- **Decision, the same day (her words: "close the december round without it"):** the December round is
  closed without Jobstreet. `acquisition/configs/monthly_roster.json` holds the source back with
  `paused_until` 2027-01-01 07:00 local time and the reason; `acquisition.monthly` shows its three
  sessions as "paused by decision" and fetches nothing for them (new field, two tests; 13 of 13 pass).
  From that moment the source is planned again as before, as part of the January 2027 round. The
  December round therefore has no Jobstreet postings; say so wherever the round is described.
- **Files:** `D:\Projects\_skill-extraction-ops\acquisition\batch-202612-jobstreet-id-s1.log`.

## EXP-092 — December round: Indeed OECD collected, the round is complete (2026-12-30)

- **Status:** ENGINEERING. No money spent.
- **What was run:** `python -m acquisition.monthly run --go`, once, started about 20:20 local time, for
  the only session that was due: Indeed OECD (`batch-202612-indeed-oecd`, 253 queries; due since
  2026-12-28, not tried on 28 and 29 December because the session that holds the daily check was not
  awake).
- **Result:** 253 of 253 queries answered, 0 failed, nothing stopped early. 28,468 raw rows, 19,810
  unique records. By country: US 4,204, CA 3,084, GB 2,925, DE 2,639, ES 2,406, FR 2,304, NL 1,967,
  AU 1,774, IT 1,626, MX 1,486, IE 1,412, NZ 1,235, JP 883, KR 523.
- **Ladder** (`governance_ladder_20261230T142248Z.json`, governance 1.2.0): N_raw 339,880;
  N_valid_metadata 316,274; N_unique 190,392; N_domain 105,950; **N_eligible 102,371** (101,745
  without the conditional platforms). By group: Indonesia 6,395, ASEAN 16,268, OECD 79,708. Against
  the ladder of 2026-12-16 (N_eligible 90,259; OECD 67,596): 12,112 more eligible postings, all OECD.
- **The December round is complete:** every session of the roster is collected except Jobstreet,
  which she closed the round without (EXP-090; paused until 2027-01-01). The round therefore has no
  Jobstreet postings.
- **Corpus profile rebuilt the same night, at her word ("yeah, rebuild the corpus profile now"):**
  `python -m governance.corpus_profile build` (`corpus-profile-v2`, 464 s), on ladder
  `20261230T142248Z`. 254,092 postings (it was 227,924 on 2026-12-09); outcomes: lolos 102,371, bukan
  domain RPL 84,426, duplikat persis 28,536, metadata atau periode 22,876, duplikat mirip 12,288,
  bahasa di luar aturan 3,579, bukan lowongan 16. No posting of the held-back window yet (0 texts
  withheld). Warning signs (`warning-signs-v1.2`, flags only) on 1,683 of the 102,371 eligible: no
  employer 1,542, personal e-mail 73, chat application 57, payment request 14.
- **The sentence pool was NOT rebuilt, and must not be yet.** The pool on disk is the one the pilot
  was drawn from (built 2026-11-16; fingerprint `9061b3b07b7d971c`, checked before and after the
  profile build, which only reads it). `PREREG_gold_enlargement_order.md` section 6 and
  `split_spec_v1.md` Part 2 item 1 keep it as it is until `main_1200` is drawn. The competency chain
  reads the same file, so "the next full run on the pool rebuilt after the December round" cannot be
  done by rebuilding that file: either the run waits for the main draw, or the chain gets a pool file
  of its own. The developer had first proposed the rebuild and withdrew it after checking the
  registrations. No chain run was started.
- **Her decision, 2026-12-31 ("yeah wait for the main sample draw"):** the next full run waits until
  `main_1200` is drawn; the pool is rebuilt after that draw and no separate pool file is built for the
  chain. Until then run v19 with draft 14 stays what the dashboards show.
- **Limit:** engineering counts of the postings collected so far, not findings; the corpus is not
  declared valid.
- **Files:** `D:\Projects\_skill-extraction-ops\acquisition\batch-202612-indeed-oecd.log`;
  `results/corpus_audits/governance_ladder_20261230T142248Z.json` (local).

## Spending on paid model calls

| Entries | Charged |
|---|---|
| EXP-002 to EXP-007 (ensemble runs, 18–19 November) | $2.0732 |
| EXP-018 (adjudicator trial) | $0.0040 |
| EXP-019 (statement writer trial) | $0.0261 |
| EXP-020 (adjudicator comparison) | $0.0678 |
| EXP-025 (end-to-end rehearsal, two runs) | $0.1845 |
| EXP-026 (earlier generator, 15 groups) | not metered: at most $0.5783, estimated $0.07 |
| EXP-028 (earlier generator, 30 groups; read from the account) | $0.1627 |
| EXP-029 (earlier generator, 110 families; read from the account) | $0.6073 |
| EXP-031 (unit writer, two trials of 5; read from the account) | $0.0693 |
| EXP-032 (statement formulation, try 1 to v4.3, both samples; provider-reported per call) | $1.0225 |
| EXP-034 (formulation v5: dry runs, check of 40, full run of 559; provider-reported, one dry run estimated) | $2.7152 |
| EXP-035 (statements for run v9 after the extractor repair: 175 written, 393 carried over; provider-reported) | $0.8276 |
| EXP-043 (formulation v6 on run v10: three checks of 40; provider-reported) | $0.6407 |
| EXP-044 (formulation v6 on run v11: one check of 40; provider-reported) | $0.2252 |
| EXP-045 (formulation v6 on run v13: one check of 40; provider-reported) | $0.2111 |
| EXP-046 (formulation v6: statements for 496 review candidates of run v13; provider-reported) | $2.7221 |
| EXP-047 (formulation v6: 37 refused statements of run v13 written again; provider-reported) | $0.2621 |
| EXP-049 (formulation v6: 20 statements of run v16 written, 448 carried over; provider-reported) | $0.1105 |
| EXP-051 (formulation v6: 1 statement of run v17 written, 466 carried over; provider-reported) | $0.0082 |
| EXP-062 (formulation v6: 24 statements of run v19 written, 444 carried over; provider-reported) | $0.1189 |
| EXP-088 (a model as extra reader of 100 postings; Anthropic key, batch price; computed from reported tokens) | $0.5093 |
| **Total recorded (metered runs)** | **$12.5683** |
| **Upper bound including EXP-026** | **$13.1466** |

"Charged" is an upper estimate (see the shared settings). The provider's own
balance is the authority.
