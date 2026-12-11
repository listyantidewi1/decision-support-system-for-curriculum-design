# Pre-registration — the agreement the main sample must reach for Gate 2 (`main-gate-v1`)

**Status: REGISTERED 2026-12-03.** Values chosen by the researcher on
2026-12-03 (evening), before any pilot annotation existed (section 6). Agreed
with the promotors: not yet (an agreement is recorded with its date; no
signature is needed, her decision of 2026-12-03). The pilot rule
(`pilot-gate-v1`, `PREREG_pilot_gate.md`) is not changed by anything here.

**Status at registration (checked 2026-12-03, 22:21 local time):** no pilot
sentence has been saved, on the hosted collector (`/admin/progress` returned no
split) or locally (`DATA/gold_standard/annotations/` and
`DATA/gold_standard/iaa/` are empty); no agreement figure exists for real
annotators; `main_1200` is not drawn.

**Why it is fixed now, before the pilot.** The pilot is annotated by the same
three annotators under the same guideline, which is then frozen, so its
agreement predicts the main figure closely. "If the bar for "good enough" is
chosen after the pilot numbers are known, it is no longer a bar"
(`PREREG_pilot_gate.md` §1); the proposal asks for decision rules "ditetapkan
sebelum analisis (a priori)" (line 1367). The record of what was weighed is
`drafts/DRAFT_PREREG_gate2_reliability.md`, kept unchanged.

---

## 1. What the proposal requires

Proposal §3.2 (line 822 of the text extraction, SHA-256 `b47baf9d8cdc20da…`):

> "Gerbang 2 terpenuhi apabila data acuan telah dibekukan dengan reliabilitas
> antar-anotator yang memenuhi ambang, instrumen dinyatakan valid, dan rancangan
> awal siap dibangun."

Proposal §3.6.2 (line 1452): "Untuk tiga anotator, kesepakatan pada kategori
relevansi dan kategori lima-tag dianalisis menggunakan Fleiss' Kappa (Fleiss,
1971) atau Krippendorff's Alpha (Krippendorff, 2019) apabila terdapat data
hilang. Ketepatan batas span tidak dinilai hanya menggunakan Kappa, tetapi juga
exact span agreement dan pairwise span-F1."

Proposal §3.4.2 (line 1236): "Setiap instance dianotasi secara independen oleh
sekurang-kurangnya tiga anotator", and "Kesepakatan antar anotator dilaporkan
melalui exact span agreement, agreement per tag, dan koefisien reliabilitas yang
sesuai."

The proposal names the coefficients and gives no value for "ambang". This
document fixes it. It covers only the reliability part of Gerbang 2; "instrumen
dinyatakan valid" and "rancangan awal siap dibangun" are outside it.

## 2. What is read, and when

**When.** Once, on the independent annotations of all three annotators for the
whole main sample, before adjudication. A second time only in the two cases this
document names: after the re-annotation of section 3, and on an added 1,200 if
`PREREG_gold_enlargement_order.md` enlarges the sample after the main 1,200 are
adjudicated (section 4).

**What.** The same three measures as the pilot rule:

| Measure | Level |
|---|---|
| relevance — PABAK | sentence |
| `has_5tag` — PABAK | sentence |
| spans — token-level Fleiss' kappa | span |

Each is read by the **lower bound of its 95% bootstrap interval** (2,000
resamples of sentences, as `gold_standard/iaa.py` already does for kappa), not by
the observed value.

**Always reported beside the verdict, whatever it is:** Fleiss' kappa and
Krippendorff's alpha for relevance and `has_5tag`, each with its interval and
the share of each category; exact and overlap (IoU ≥ 0.5) pairwise span F1,
overall and per tag; token-level kappa per tag; the number of sentences behind
every figure. These are the coefficients the proposal names, so they are never
left out although they do not decide.

## 3. The two lines and the verdicts

| Line | Registered value | Read on |
|---|---|---|
| **Lower line** — below it the work stops | **0.40** | lower bound of the 95% interval |
| **Upper line** — below it the work goes on with a stated limitation | **0.60** | lower bound of the 95% interval |

| Verdict | Condition | Gerbang 2 (line 822) | What happens |
|---|---|---|---|
| NOT READY | any sentence lacks a judgement from one of the three annotators | not read | finish the annotation; read no figure (guideline B v3.0 §10.7: "tidak ada penilaian yang kosong") |
| **MET** | all three lower bounds at 0.60 or more | **met** | adjudicate; apply `PREREG_gold_enlargement_order.md`; freeze |
| **MIDDLE** | none below 0.40, at least one below 0.60 | **not yet met** | the re-annotation below, once |
| **NOT MET** | any lower bound below 0.40 | **not met** | the data are not frozen and no benchmark starts; the guideline or the training is reworked with the promotors; a new annotation is a new gold-standard version |

**The middle band: re-annotate the weakest batch (the researcher's choice).**

1. A calibration session is held and recorded. The guideline stays frozen; the
   session recalls it and does not revise it.
2. The **weakest batch** is annotated again. The main sample is annotated in
   batches of 300 sentences (guideline §10.3: "Kesepakatan antaranotator
   dipantau pada setiap gelombang"). The weakest batch is the one with the lowest
   observed value on any measure whose lower bound fell below 0.60 on the whole
   sample; on a tie, the earlier batch.
3. All three annotators annotate that batch again, each on their own, without
   seeing their own or anyone else's earlier annotations of it.
4. The rule is read a second time, on the whole sample, with the second
   annotations of that batch in place of the first:
   - all three lower bounds at 0.60 or more: **MET, after re-annotation**;
   - none below 0.40, at least one below 0.60: **MET WITH LIMITS** — Gerbang 2
     counts as met; the data are adjudicated and frozen; the verdict, and every
     tag whose own token-level kappa (observed) is below 0.60, are reported as
     *reliability-limited* wherever a score of that tag is shown;
   - any below 0.40: **NOT MET**.
5. There is no second re-annotation.
6. The batch is adjudicated on its second annotations, because the verdict was
   read on them. The first annotations are kept, never overwritten or deleted.
7. **The first reading is always reported beside the second and never replaced
   by it.** The re-annotated sentences are no longer independent of the first
   round: the annotators label sentences they have already seen, after a
   calibration session about them. The researcher chose this knowing it (the
   option she chose said: "re-annotated sentences are no longer independent
   annotations"), and it is stated beside the second figure wherever it is
   reported.

**What the "ambang" of line 822 is under this rule.** On the first reading, Gerbang
2 is met only at 0.60 on every lower bound. After the one re-annotation, the
data may be frozen as MET WITH LIMITS with every lower bound at 0.40 or more. So
the lowest agreement with which Gerbang 2 can ever be met is a lower bound of
0.40 on each of the three measures, reached only after the re-annotation and
always labelled. A lower bound of 0.40, with an interval about 0.087 wide at
1,200 sentences, needs an observed value of about 0.44: the bottom of
"moderate" in the conventional bands. That is stated here so that nobody has to
discover it.

**The lines may rise, never fall (the researcher's choice).** She wants to
calibrate the lines once the guideline has been tried. After the pilot's
calibration session she may **raise** either line (make it stricter). She may
never lower either. A raise is dated, recorded with its reason in the evidence
section of this document, and made **before the first sentence of the main
sample is saved**. The lower line never exceeds the upper. A line that is
raised is raised everywhere this document uses it, including the per-tag flag.

| Value | Registered | Status |
|---|---|---|
| Lower line | 0.40 | decided by the researcher, 2026-12-03; may rise, never fall |
| Upper line | 0.60 | decided by the researcher, 2026-12-03; may rise, never fall |
| Read on | lower bound of the 95% interval | decided by the researcher, 2026-12-03 |
| Middle band | re-annotate the weakest batch once, then read again | decided by the researcher, 2026-12-03 |
| The three deciding measures | as in the pilot rule (PABAK, PABAK, token-level kappa) | developer's recommendation, registered with her choices; to be raised with the promotors (section 5) |
| Sentences judged by all three before the gate is read | 100% | developer's recommendation (guideline §10.7) |
| Per-tag *reliability-limited* flag | a tag's own token-level kappa, observed value, below the upper line | developer's recommendation |
| Weakest batch | lowest observed value on a measure that fell below 0.60; tie → earlier | developer's working-out of her choice |
| Batch warning | a batch's observed value below 0.40 on any of the three measures | developer's recommendation |

**Per batch (monitoring, never a verdict).** The same figures are computed for
each batch as it is finished. If a batch's observed value of any of the three
measures is below 0.40, a calibration session is held and recorded before the
next batch starts. The guideline stays frozen; annotations already saved are not
changed. A batch figure warns and does not decide: a batch of 300 has an
interval about twice as wide as the whole sample.

## 4. If the sample is enlarged

- If the early trigger of `PREREG_gold_enlargement_order.md` fired, the main
  sample is 2,400 sentences from the start, and this rule is read once on all of
  them (eight batches; the middle band re-annotates the weakest one).
- If its later trigger fires after the main 1,200 are adjudicated, the added
  1,200 are read **on their own**, on their own independent annotations, before
  their adjudication; the figure on all 2,400 is printed beside it and does not
  decide. The middle-band procedure applies to the added 1,200 as to the first
  (the weakest of its batches, once).
- If the added 1,200 end MET or MET WITH LIMITS, they are adjudicated and merged,
  and the 2,400 are frozen as a new gold-standard version that carries the
  **lower** of the two verdicts. If they end NOT MET, they are not merged; the
  first 1,200 are frozen as they are, and the tags that triggered the
  enlargement are declared support-limited.
- The added sentences are annotated after the adjudication sessions of the first
  1,200, which the annotators attended together. Their annotations are
  independent of one another but not of what was discussed there; that is stated
  beside their figure.
- No outcome of this rule enlarges the sample (`PREREG_gold_standard_size.md`
  §2: "Reliability is over-served by the registered design and is NOT a reason
  to enlarge").

## 5. What the sources give, and what is to be verified

- The proposal's sources give the coefficients, not a cut-off: Fleiss (1971),
  Krippendorff (2019) and Cohen (1960) (lines 977 and 1452). None states a
  value.
- 0.60 and 0.40 are the values the researcher approved for the pilot on
  2026-11-19; `PREREG_pilot_gate.md` §4 anchors them on the conventional Landis
  and Koch bands. **Landis and Koch (1977) is not in the approved proposal's
  reference list** (0 hits in its text); it must be added to the dissertation's
  references and checked against the source before it is cited.
- **PABAK is not in the proposal** (0 hits). It decides here for the two
  sentence-level judgements because kappa falls when one category dominates even
  when the annotators are equally accurate. The two coefficients the proposal
  names are always printed beside it. Whether the promotors accept PABAK as the
  deciding figure is to be raised with them.
- SkillSpan's token-level kappa (0.70–0.75, two categories) is quoted from the
  registered pilot rule, not from the paper; to be verified before it is cited.

## 6. The researcher's choices (2026-12-03, evening)

Asked as multiple-choice questions in this session; her answers verbatim:

| Question | Her answer |
|---|---|
| Where are the two lines? | "0.40 and 0.60, buat we will calibrate later. I cannot decide now" |
| Given "calibrate later": how is that registered? | "Register now; may rise, never fall (Recommended)" |
| Lower end of the interval or the measured value? | "Lower end of the interval (Recommended)" |
| If agreement lands between the two lines? | "Re-annotate the weakest batch" (the developer had recommended "Met with limits, freeze") |

## 7. As a step of the framework

The study's contribution is a framework (kerangka kerja) that any educational
institution can follow (the researcher, 2026-12-03). This rule is one step of
it:

| The general procedure (part of the framework) | This study's value |
|---|---|
| Read reliability once, on the independent annotations of the whole sample, before adjudication; batches are monitoring only | batches of 300 |
| Decide on measures that do not fall merely because one category dominates; always print the coefficients the institution's own protocol names | PABAK ×2, token-level kappa; Fleiss' kappa and Krippendorff's alpha printed |
| Read each measure on the lower bound of its interval, not its observed value | 95%, 2,000 resamples |
| Two lines: below the lower the work stops; between the two a single recorded re-annotation of the weakest batch, then a second reading; whatever is frozen in the middle band is labelled *reliability-limited* | 0.40 and 0.60 |
| Lines fixed before the pilot; afterwards they may only be raised, before the main annotation starts | — |
| The first reading is never replaced by the second | — |

An institution that adopts the framework sets its own two lines and registers
them, dated, before its own pilot is annotated. The values here are this
study's: three expert annotators of different backgrounds, a five-tag scheme and
1,200 sentences.

## 8. What may and may not change

- The lines may be raised as section 3 says, and only so. Nothing else in this
  rule changes after the first pilot agreement figure is computed; until then a
  change is made only by the researcher, dated, in the evidence section.
- If the rule is ever overridden, the override, the reason and who decided are
  recorded in the evidence section, dated.

## 9. How it is enforced (to be built before the main sample's agreement is read; nothing exists yet)

- A second rule set in `gold_standard/gate.py` with its own version name and
  constants, and `evaluate(report, rule='pilot' | 'main')`. The pilot rule and
  its test stay as they are. The lines are parameters with this study's values
  as defaults, so an institution adopting the framework runs the same code with
  its own registered lines.
- `gold_standard/after_annotation.py` chooses the rule by split. Today it applies
  the pilot rule to any split (it calls `gate.evaluate`), so a run on the main
  sample would print a pilot GO / STOP verdict; that must be refused.
- `gold_standard/iaa.py` writes a bootstrap interval for PABAK and for the
  token-level kappa, a per-tag token-level kappa, and per-batch figures.
- The collector saves one row per annotator, split and sentence and overwrites
  it on a new save. A re-annotation is therefore given **its own split name**,
  so the first annotations are never overwritten.
- Rows in `governance/config_registry.py`, then
  `python -m governance.config_registry`.
- Tests (plain scripts): the verdict at lower bounds of 0.60, 0.5999, 0.40,
  0.3999 and undefined; at most one re-annotation; the first reading kept beside
  the second; the pilot rule unchanged; the main split never receives the pilot
  verdict; an added 1,200 is read on its own sentences and the merged version
  carries the lower verdict; a raised line is accepted and a lowered line is
  refused; the numbers in the code and in this document are identical.
- Rehearsals on synthetic annotators write to a quarantined directory with
  `--out-dir`, never to `DATA/gold_standard/iaa/`.

---

## Evidence (amend this section only)

2026-12-03 — checked at registration: `gold_standard/gate.py` holds
`RULE_VERSION = "pilot-gate-v1"`, `GO_AT = 0.60`, `STOP_BELOW = 0.40`,
`MIN_COMPLETE_SHARE = 0.95` and no rule for the main sample;
`gold_standard/iaa.py` uses 2,000 bootstrap resamples; no agreement figure of any
kind exists for real annotators. At 1,200 sentences the expected width of the
95% interval is about 0.087 (`PREREG_gold_standard_size.md` §2), so a lower
bound of 0.60 needs an observed value of about 0.64.

## Approval

| | |
|---|---|
| Values chosen by the researcher | 2026-12-03 (evening), section 6 |
| Changes to the developer's recommendations | middle band: re-annotate the weakest batch instead of freezing as "met with limits"; the lines may rise after calibration, never fall |
| Agreed with the promotors | not yet |
| Lines raised after calibration | — |
| Enforcement code built | not yet (section 9) |
