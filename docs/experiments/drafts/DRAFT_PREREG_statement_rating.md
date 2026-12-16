# DRAFT PROPOSAL — NOT REGISTERED — expert rating of written competency statements

**THIS IS A DRAFT PROPOSAL. NOTHING IN THIS FILE IS REGISTERED, AGREED OR IN FORCE.**

**Status: DRAFT, written by the manuscript session on 2026-12-16** for a conference
paper (local draft, not in the repository). No code mirrors it. Every value marked **[[DECIDE]]** is the researcher's to set; the
value printed beside it is a recommendation only.

**Proposed rule name:** `statement-rating-v1`.

**Must be registered before:** the sample is drawn and the first rating form is opened by any
rater. The statements of conditions W and F already exist, and some of them were read during
development; that is stated openly. What is registered before anything new is seen is the
sample, the forms, the questions and the analysis.

**Revised 2026-12-16 (evening)** after the code session checked this draft against the code and the v19 files: where W is stored, the match status, "refused for its content", the writer-rule hashes, the honest header, and the cost line. Its figures are design counts, not logged results; none may be quoted in a paper until the match is run and logged.

**Her decisions of 2026-12-16 that this draft follows:**
- "go for it": aim for the paper deadline, with the rating done in January 2027.
- "yes": the rating may use statements from an engineering run.

**Not yet decided:**
- the raters;
- the values marked [[DECIDE]].

**State of the data on 2026-12-16:**
- No rating of any statement by any person exists.
- The current engineering run is `e0_pool_all_v19` (profile draft 14). Its working list holds
  468 competencies: 449 accepted statements and 19 refused.
- In that run, 290 of the 468 competencies (62%) passed the grounding checker on the writer's
  first answer.

These figures were read from the run's files by the code session (read only), not computed for
this draft.

**Design points from the code session (2026-12-16)** are folded in below:
- the run, and W from the first raw answers;
- the discordant-pair power;
- H2 made descriptive;
- the 19 refused competencies;
- exclusions matched on evidence;
- the rater rules;
- the local materials.

---

## 1. Why this is written down in advance

The study asks whether three safeguards make an LLM's competency statements more faithful to
their evidence without making them less useful. If the conditions, the sample, the questions or
the bar for "supported" were chosen after ratings were seen, the comparison could be steered.
So all of them are fixed here first.

**What the study can and cannot claim.** The statements are written from an ENGINEERING run on
the postings collected so far. The extractor behind it has not been measured against a gold
standard, and the list is not a finding about the labour market.

The rating does not depend on either fact. Each statement is judged against an evidence card
built from the competency's stored evidence, not against the labour market, so a faithful
statement of weak evidence counts as faithful. The card holds MORE than the writer saw: the
writer received phrases and counts; the card adds example sentences and tools (EXP-081). Content
the writer could not have seen but the card supports is therefore rated as supported; the
measure is support by the competency's evidence, not by the writer's prompt.

The findings are therefore about **the writing method**:
- whether it stays within its evidence;
- how often standard wording is judged not to fit (descriptive only);
- whether the marks point to the items that need a person.

They are **not** about which competencies the market demands, and no number from this study may
be quoted as a labour-market result.

---

## 2. General procedure (any institution can follow it)

1. Take a finished run of a competency chain that stores, for every competency, the evidence
   given to the writer (verbs and level, qualifier offers with their shares, tools, example
   sentences).
2. Draw a seeded, stratified random sample of competencies, excluding every competency used in
   developing the prompts or the checker.
3. Produce each sampled competency's statement in three conditions from the same evidence:
   - a rule template;
   - the writer's first answer, before its safeguards acted;
   - the full method.
4. Build one evidence card per competency from the same stored evidence.
5. Raters with complementary expertise, trained on items that are not rated, rate the
   statements blind to condition, in an order randomised per rater with a registered seed.
6. Compute agreement per dimension. Test the registered hypotheses on the registered tests,
   correct for multiplicity, and report every hypothesis, whether supported or not.
7. Report every deviation with its date and reason.

Sections 3 to 9 give this study's values.

---

## 3. Conditions

| Code | Condition | How it is produced |
|---|---|---|
| R | Rule statement | The deterministic statement of the chain (`structure.deterministic_statement`): the competency's verb on its level and its shared object. No model call |
| W | Writer alone | The writer's FIRST raw answer for the competency, as stored in the `formulated_llm_log.jsonl` of the run that WROTE the statement (found through `carried_from`; for v19 these are runs v13, v16 and v19): same prompt, model and evidence as F, taken before any checker, retry, second-model confirmation or marker. Standard wording stands wherever the writer said "same" |
| F | Full method | The statement the run kept (`competency/formulate.py` at the writer-rule hash `aturan_penulis` stored with each statement; F is therefore not one fixed checker: v19's statements carry four rule hashes [[CHECK: counts, from a logged match]]. [[DECIDE: report the hash per statement, or restrict the sample to the largest hash group]]): grounding checker with retry, cross-family confirmation of standard wording, separate marking call |

**Why W is read from the log, not regenerated.** Most of v19's statements were carried over
from earlier runs, which stored every raw writer answer. The first raw answer of each is in the log. This gives W
without a new call, and with exactly F's prompt and model.

The code has no single switch that turns the checker off as a whole, so the paper does NOT
claim that every safeguard is a switch. It says that W is the writer's first answer before the
safeguards acted.

**Precondition (checked free of charge, before registration):**
1. every sampled competency can be matched to its first answer in the log;
2. the prompt hash is the same across the runs those answers come from.

The result of the check goes in the Evidence section, with the hashes. **Status: both
conditions MET (EXP-081, 2026-12-16):** the first raw answer was found for all 468 written
statements of run v19, from one model and one system prompt. No paid call is needed for W.

(Had it failed, W would have needed about 120 new calls, roughly USD 0.42; this no longer
applies.)

A W pilot to set the effect size (section 7) is not needed: the log already shows how often the
first answer failed the checker.

**Where W and F are the same.** When the first answer passed the checker, W equals F unless
the confirmation step changed the standard wording. These pairs stay in the sample: they are
the method's ordinary case.

**The 19 refused competencies.** The method falls back to the rule statement for them, so F
equals R. They are rated like the others if drawn, and enter every analysis with F = R. The
paper reports how often the method fell back, beside H1 and H3.

[[DECIDE: alternatively, exclude them from H3 and report them separately. Recommendation: keep
them in, since a reader of the method's output meets them.]]

---

## 4. Materials

| Item | Value | Status |
|---|---|---|
| Run | `e0_pool_all_v19`, an ENGINEERING run on the postings collected so far, not a confirmatory run | Code session's recommendation; F statements and the first raw answers already exist |
| Population | The 468 competencies of that run's working list (449 accepted statements, 19 refused with F = R) | |
| Exclusions | Every competency used in development: the five 40-item checks on runs v10, v11 and v13 (EXP-042), and nothing else: the cases read in later reviews (EXP-047 to EXP-062) can NOT be excluded,
because no list of their ids was kept (EXP-081). This is a stated limitation. These are matched **on evidence** (shared hard-skill phrases and object), not on id only, because ids change between runs. Also excluded: competencies with fewer than [[DECIDE: 3]] example sentences | The matching rule and its threshold are written here before the draw: [[DECIDE: e.g. same object and at least half of the phrases shared]] |
| Strata | Cognitive level C3–C6 × demand above or below the run's median number of postings (8 cells); and, under option B of section 7, first answer refused yes / no | Levels outside C3–C6 are too few to stratify |
| Sample size | 120 competencies, 360 statements ([[DECIDE]] after section 7) | |
| Seed | [[DECIDE: one integer, written here before the draw]] | |
| Evidence card | Verbs and level; qualifier offers with their shares; tools; up to 12 example sentences drawn by the same seed. No posting id, employer name, link or date | Built by a script from the stored evidence |
| Blinding | Statements shown without condition labels or marks; order of competencies and of the three statements within each randomised per rater with the registered seed | |
| Language | Statements in Indonesian, as the chain writes them; the card's sentences as written (Indonesian or English) | |
| Storage | The forms contain posting sentences, so they stay local and are never committed. The key that links a form's position to its condition is kept in a separate file, away from the forms, until the ratings are in | |
| Build | One new script with tests builds the cards, the forms and the key from the run's stored files. It is written by the code session at her word | Not yet built |

---

## 5. Raters

| Item | Value | Status |
|---|---|---|
| Number | 3 | [[DECIDE: three or more]] |
| Profiles | One SMK software-engineering (RPL) teacher; one curriculum developer or assessor familiar with SKKNI; one software-industry practitioner | [[DECIDE]] |
| Recruitment, inclusion, compensation | | [[DECIDE]] |
| Overlap with other roles | Whether the instrument validators or the gold-standard annotators may serve | [[DECIDE]] |
| Independence | No rater took part in development or knows which condition is which | |
| Define informants | No Define informant sees any statement before their own interview (interviews run to the end of December 2026). An informant may rate only after their interview | Standing rule of the study |
| Later roles | A rater has seen system output, so should preferably not later serve as an expert reviewer (C-2) or Delphi member | [[DECIDE]] |
| Training | 10 competencies from the development samples, rated and discussed, not analysed | |
| Consent and ethics | Under the study's protocol for expert reviewers (`docs/etik/04_Informasi_dan_Persetujuan_Penelaah_Ahli.md`); whether it covers this rating | [[DECIDE / CHECK]] |
| Timing | January 2027, so that results exist before the paper deadline | Her decision of 2026-12-16 |

---

## 6. Rating questions

**Before seeing any statement**, per competency, from the card alone:
- **Q1.** Is this work that could be taught and assessed? (yes / no)
- **Q2.** Does the evidence describe one work or several? (one / several)

**Per statement:**

| Dimension | Question | Scale |
|---|---|---|
| Unsupported content | Does the statement say anything the card does not support? If yes, which kind: tool, standard, quality, outcome, object, level | yes / no + kind |
| Object | Is the written object the work the card describes? | correct / partly / wrong |
| Assessability | Could a teacher design an assessment task from this statement alone? | 1–4 |
| Language | Is the statement natural, formal Indonesian? | 1–4 |
| Standard wording | Only where the statement is in SKKNI wording (the unit is shown): does the unit describe the same competency at the same level? | yes / no |

**Majority judgement:** a binary judgement counts as "yes" for a statement when at least two of
three raters say yes. With more than three raters it takes a strict majority, with ties
reported and counted as "no".

---

## 7. Hypotheses, tests and sample size

| | Hypothesis | Test | Supported when |
|---|---|---|---|
| H1 | The share of statements with unsupported content is lower in F than in W | Exact one-sided McNemar test on the paired majority judgements; robustness: mixed-effects logistic model, random intercepts for competency and rater | p < α after Holm correction (family H1–H4, α = 0.05) |
| E2 (descriptive, not a hypothesis) | Among statements in standard wording (few: of the competencies whose writer called a unit "same", only some end in standard wording in F [[CHECK: count, from a logged match]]), how often raters judge the unit "not the same competency", in F and in W | Counts and shares with exact binomial intervals; no test. Only 12 working-list items of v19 carry the relation "sama", too few for a confirmatory test | — |
| H3 | Assessability is higher in F than in R | Cumulative link mixed model on the ordinal ratings, random intercepts for competency and rater | p < α after Holm |
| H4 | Assessability in F is not lower than in W by more than a margin | Same model; one-sided 95% interval of W − F | Upper bound below the margin, [[DECIDE: e.g. 0.25 scale points]] |
| H5 | The marker finds the items that need a person | Sensitivity and precision of the marks against the raters' majority on Q1 or Q2, with Wilson 95% intervals | Sensitivity at least [[DECIDE: e.g. 0.60]] and precision at least [[DECIDE: e.g. 0.75]], read on the point estimates and reported with intervals |

The Holm family is H1, H3 and H4. H5 is read against its thresholds and is not part of the
family.

**Sample size.** It is set by the power of H1. The McNemar test uses only **discordant pairs**:
competencies where W and F differ in the raters' judgement of unsupported content.

In v19, 290 of 468 first answers (62%) passed the checker. There W equals F unless the
confirmation changed the wording, so those pairs can almost never be discordant. In a simple
random sample of 120, at most about 46 competencies could differ through the checker, and fewer
where the first answer was refused only for the standard-unit code or its fields (section 7).
The power depends on how many of those the raters judge differently.

Two options:

- **Option A: simple random sample, power on the expected discordant pairs.** Draw 120 at
  random within the level × demand strata, and compute the power on the expected number of
  competencies whose first answer was refused for its content. This keeps the sample representative of the method's output. If too few
  pairs differ, n must rise to about [[DECIDE: e.g. 200]] to keep 0.80, which costs raters'
  time.
- **Option B: stratify by "first answer refused FOR ITS CONTENT: yes / no" and oversample that stratum**
  (for example 80 refused and 40 passed). The test runs on the paired sample. Shares for the
  method's whole output are reported as weighted estimates, with weights equal to each stratum's
  share of the population after exclusions.

**What counts as refused for its content** is fixed before the draw from the checker's stated
reasons, as a list of kinds: a standard, tool, number or quality the evidence did not offer;
mixed English; a verb the postings do not use [[DECIDE: final list]]. A refusal only for the
standard-unit code or its fields (no criticism of the statement) does NOT count: on the code
session's rough reading this was the only problem in a sizeable share of first refusals, so the
content stratum is smaller than all refused-first items. Count the population after the
exclusions, and the size of this stratum, before fixing n.

**Recommendation: B. Her choice of 2026-12-16 ("i go with all your recommendation"): B**, with n and
n_content still to be fixed against the ceiling of 83 content-refused competencies. It puts the raters' time where the method acts, and keeps the run-level
estimate honest by weighting. [[DECIDE: A or B, and n.]]

**Power figures.** These come from a simulation the manuscript session ran on 2026-12-16
(20,000 draws, exact one-sided McNemar test, α = 0.05). They are pair counts with assumed
discordance shares. Under option A only the content-refused share of 120 pairs can differ, so the effective
number of pairs is much smaller than 120 and the powers below are optimistic for A. They must
be recomputed on the design chosen.

| Pairs | Share with unsupported content in W only | Share in F only | Power |
|---|---|---|---|
| 120 | 0.20 | 0.05 | 0.95 |
| 120 | 0.12 | 0.04 | 0.66 |
| 80 | 0.12 | 0.04 | 0.46 |
| 120 | 0.10 | 0.05 | 0.34 |

The discordance shares are assumptions. The run's log gives the share of first answers the
checker refused, but not how often raters would judge those answers unsupported.

**Recommendation:**
- assume that rater judgement follows the checker in [[DECIDE: share]] of the pairs refused for
  their content (the earlier 60% was set for all refused-first pairs and is too high for them);
- recompute the power on the chosen option;
- fix n for at least 0.80, written here before the draw;
- if that n is out of reach in January, the paper states the lower power.

[[DECIDE: the assumed shares and the final n.]]

**Secondary, descriptive only:**
- the kinds of unsupported content by condition;
- the share of statements the checker refused twice, and the raters' view of their rule
  statements;
- agreement of the writer's relation (same, partial, none) with the raters;
- cost per statement.

---

## 8. Agreement

Agreement is reported per dimension as Krippendorff's alpha: nominal for the binary and
categorical judgements, ordinal for the 1–4 scales. It is computed on all rated statements,
before the hypotheses are tested.

Agreement is **reported, not gated**:
- a low alpha does not stop the analysis, but the paper names the dimension and reads its
  hypothesis with that caution;
- [[DECIDE: whether to adopt the reading of draft (e), `DRAFT_PREREG_rater_agreement.md`, for
  this rating; that draft is itself not yet registered]].

---

## 9. Exclusions and missing data

- A statement with a missing rating keeps the ratings it has: the majority is taken over the
  raters who rated it, and alpha handles the gap.
- A competency is excluded from H1–H4 only when a condition failed to produce a statement. This
  is reported with its cause, for example an API error after the registered retries.
- A rater who completes fewer than [[DECIDE: 80%]] of the items is reported, and their ratings
  enter alpha but not the majority.
- No statement is re-generated after the draw. A W or F call that fails is retried under the
  run's own retry rule only.

---

## 10. Deviations

- Any change after registration is dated, says why, and is reported in the paper.
- No threshold, margin, test or hypothesis is changed after the first rating form is opened.
- A change to the run, the sample size or the seed after the draw makes this a new
  registration.

---

## 11. Questions for the researcher

1. Which run (section 4)?
2. Who are the raters, how are they recruited and compensated, and does the expert-reviewer
   consent cover this? Should a rater be kept out of the later expert review and Delphi?
3. W is read free of charge from the run's log, if the precondition in section 3 holds. If it
   fails, do you approve about 120 new calls (about USD 0.42)?
4. Option A or B, the assumed shares and the final n (section 7); the matching rule for the
   development exclusions (section 4); how the 19 refused competencies enter (section 3).
5. The H4 margin and the H5 thresholds.
6. Where it is registered (OSF, or in this repository) and the date. It must precede the first
   rating.

---

## Evidence

(Left empty until the registration date. Rehearsals on development items are recorded here,
never in the decision sections.)


## 2026-12-16 (late): facts from the rehearsal build (EXP-081)

The code session built the forms as a REHEARSAL (`competency/statement_rating.py`). Facts that
bind this design:

- **Population after exclusions: 326** of 468 (137 out because their evidence was read in a
  development check, 5 with fewer than three example sentences). Among the 326: first answer
  refused for any reason 138, **refused for its content 83**, refused twice 17; first answer and
  kept statement identical 178; SKKNI wording in 49 first answers and 4 kept statements; marked
  "not work" or "mixed" 43. With 83 in the content stratum, option B can draw at most 83 from it:
  the sample size must be fixed with that ceiling [[DECIDE: n and n_content]].
- **Language of condition R.** 321 of the 326 rule statements are English; W and F are
  Indonesian. A rater would recognise R at once, which breaks blinding. The builder refuses a
  real package until a person has written Indonesian text for the drawn rule statements
  (`python -m competency.statement_rating rules` writes the sheet). Her choice of 2026-12-17: a PERSON writes them, under a written rule that adds nothing (word for word
  where possible; no tool, standard, quality or number that the English rule statement does not have).
  **[[DECIDE: who]]**
- **Identical texts** (W = F, or any two conditions the same) are shown once, and the rating
  counts for every condition that has that text. The analysis treats such a pair as concordant
  by construction.
- **H2 is too thin to test:** only 4 kept statements in standard wording among the 326.
- **Rehearsal size:** 120 competencies plus 10 for training, seed 1: 315 statements per rater,
  three raters, two workbooks each. A real package needs `docs/experiments/PREREG_statement_rating.md`
  with a line starting `**Status: REGISTERED` and a line `seed = …; n = …; n_content = …`; only she
  registers it.
- **Not built:** the hypothesis tests. `read` returns the ratings joined to the key.
- Rules changed on 2026-12-16 (EXP-080: contract-v4, delta-v2, d3-routing-v2, tabel-3.9-v1.1,
  test-opening-v1) after run v19 was made; v19's logged numbers stand, and the rated statements
  are v19's.
