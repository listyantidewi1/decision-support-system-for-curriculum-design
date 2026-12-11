# Pre-registration — when the gold standard is enlarged, and in what order (`enlargement-v2`)

**Status: REGISTERED 2026-12-03.** The rule was chosen by the researcher on
2026-12-03 (evening; experiment log EXP-049, item 7). The open points of the
draft were answered by her later the same evening (section 7). Agreed with the
promotors: not yet (an agreement is recorded with its date; no signature is
needed, her decision of 2026-12-03).

**Status at registration (checked 2026-12-03, 22:21 local time):** `pilot_100`
and `practice_10` drawn (pool fingerprint `9061b3b07b7d971c`, pool built
2026-11-16); `main_1200` not drawn; `DATA/gold_standard/annotations/` and
`DATA/gold_standard/iaa/` empty; the hosted collector holds no saved
annotation of any split (`/admin/progress` returned no split); no agreement
figure of any kind exists for real annotators. So no number this rule reads
exists yet.

**This document narrows two registered rules and says so.** It narrows §4 of
`PREREG_gold_standard_size.md` (the density trigger) and the split registry
entry `ENLARGE_R1` (any tag below 120 test spans). Neither registered text is
edited: a dated pointer to this document is added to the evidence section (§2)
of `PREREG_gold_standard_size.md`, as the house rule requires. The record of
what was weighed before her decision is the draft,
`drafts/DRAFT_PREREG_gold_enlargement_order.md`, kept unchanged.

---

## 1. What the proposal requires

Proposal §3.4.2 (line 1233 of the text extraction, SHA-256 `b47baf9d8cdc20da…`):

> "Apabila setelah stratifikasi terdapat salah satu label lima-tag dengan jumlah
> support yang terlalu kecil untuk dievaluasi secara bermakna pada held-out test
> set, jumlah sampel gold standard ditambah sebelum test set dibekukan.
> Penambahan dilakukan berdasarkan aturan yang ditetapkan sebelum benchmark final
> dan didokumentasikan dalam version log."

The same paragraph: "Oversampling kategori langka hanya diperbolehkan pada
train/development set, sedangkan held-out test set dipertahankan sedekat mungkin
dengan distribusi alamiah data." A rare tag is therefore never lifted by picking
sentences that contain it for the test part.

## 2. Why a new registration was needed

The two rules registered on 2026-11-16 give opposite answers for any pilot
density from 1.5 to at least 2.5 spans per sentence: the density rule says the
1,200 design "stands unchanged", while `ENLARGE_R1` (five tags × 120 test spans
= 600 spans on 240 test sentences) says enlarge. As written, `ENLARGE_R1` would
also double the annotation for a tag that even the doubling cannot bring to 120
(`split_spec_v1.md` already expects WORK_BEHAVIOR to stay below). The full
arithmetic is in the draft, section 2.

## 3. The registered rule

The researcher's decision (EXP-049, item 7):

> "enlarge, once at most, only for a tag the enlargement can lift to 120 test
> spans; a tag too rare for that (probably WORK_BEHAVIOR) is declared
> support-limited in advance and reported as it is."

1. **Once at most, to 2,400.** The gold standard is enlarged at most once, to
   2,400 sentences (1,440 train / 480 dev / 480 test), nested, three annotators
   per sentence, unchanged from `PREREG_gold_standard_size.md` §4 and
   `ENLARGE_R2`. Sentences already annotated are kept; 1,200 are added, not
   redrawn; no sentence changes its part. No second enlargement exists under any
   reading.
2. **What is counted.** For each of the five tags its *projected test support*:
   its spans in adjudicated sentences, scaled to the 240 sentences of the test
   part. A tag is **curable** when its projected test support is **60 to 119**:
   doubling the test part to 480 sentences lifts it to 120 or more. Only a
   curable tag can cause an enlargement.
3. **Early trigger (the registered density rule, narrowed).** When the pilot is
   adjudicated, its span density is computed (all five-tag spans of the
   adjudicated pilot divided by its 100 sentences) and each tag is projected
   from it (its pilot spans × 240 / 100). The 2,400 are drawn at once, before the
   main annotation starts, **only if the density is below 1.5 and at least one
   tag is curable** on this projection. A density below 1.5 with no curable tag
   enlarges nothing, and the later trigger still applies.
4. **Later trigger (the proposal's per-tag rule, narrowed).** When the main 1,200
   are adjudicated, and before anything is frozen, each tag is projected from the
   adjudicated train and dev parts only (its spans in those 960 sentences,
   divided by 4); the test part stays sealed. The gold standard is enlarged if at
   least one tag is curable.
5. **A tag that cannot be cured.** A tag whose projected test support on the
   reading of step 4 is **below 60** never triggers. It is declared
   *support-limited* before the benchmark starts, in the split manifest and in
   every table that shows its score, and reported as it is. If the sample was
   enlarged, the same is done for any tag still below 120 test spans, read from
   the adjudicated train and dev parts of the 2,400.
6. A tag that projects to 120 or more needs nothing.
7. If step 3 enlarged the sample, step 4 is not applied again.
8. The outcome of the reliability gate (`PREREG_gate2_reliability.md`) never
   triggers an enlargement: "Reliability is over-served by the registered design
   and is NOT a reason to enlarge" (`PREREG_gold_standard_size.md` §2).

| Value | Registered | Status |
|---|---|---|
| Which rule governs | per tag, only for a tag the enlargement can lift to 120 | decided by the researcher, 2026-12-03 |
| A tag too rare to be cured | declared support-limited in advance, reported as it is | decided by the researcher, 2026-12-03 |
| Early trigger | kept, in the narrowed form of step 3 | decided by the researcher, 2026-12-03 (section 7) |
| Cap | 2,400, once | registered 2026-11-16, unchanged |
| Support at which a tag is evaluable | 120 test spans | registered 2026-11-16 (`ENLARGE_R1`), unchanged |
| Lowest projected support that still triggers | 60 test spans | follows from her decision by arithmetic (120 × 240 / 480) |
| Pilot density below which the early trigger may fire | 1.5 spans per sentence | registered 2026-11-16, unchanged |
| Which pilot density the early trigger reads | the **adjudicated** pilot | developer's recommendation, registered with the rule (section 7) |

**Where this rule departs from the registered texts:**

- From `ENLARGE_R1`: that entry fires for any tag below 120. Here only a curable
  tag (60 to 119) fires.
- From `PREREG_gold_standard_size.md` §4, in two ways. Below a density of 1.5
  the registered rule always enlarges; here it enlarges only when a tag is also
  curable (a narrowing). At 1.5 or more the registered text says the 1,200
  design "stands unchanged"; here the later trigger can still enlarge (a
  widening). The widening is what making the proposal's per-tag rule the one
  that governs means, which is what the researcher chose.

**What to expect.** A tag is curable when it has between 0.25 and 0.50 spans per
sentence (60 / 240 and 120 / 240). With five tags sharing one to two spans per
sentence, at least one tag is likely to sit in that band, so an enlargement is
**probable**. A projection is not a certainty: a tag may still end a little
short of 120 test spans at 480 sentences, and is then reported as
support-limited all the same. A tag as central as KNOWLEDGE could end
support-limited; this consequence was stated in the draft before registration.

## 4. Which pilot density is read

`PREREG_gold_standard_size.md` §4 calls the density "The pilot's first computed
output, before any agreement coefficient" and reads it on "the adjudicated
pilot". Both cannot hold, because adjudication follows the agreement report
(guideline B v3.0 §10.4: "Adjudikasi dilakukan setelah anotasi independen
selesai"; `gold_standard/after_annotation.py` computes the agreement report in
its step 1 and writes the adjudication worksheet in its step 4).

Registered: **the adjudicated pilot**, computed after adjudication. Both
triggers then count the same kind of span. This rule is registered before any
agreement figure exists, so knowing the agreement first cannot steer it. The raw
mean of each annotator's own spans per sentence is printed as the first line of
the agreement report, for information only; it decides nothing.

## 5. An enlargement is a new gold-standard version

The proposal freezes the reference data after adjudication (line 977: "Setelah
proses adjudication, data acuan dibekukan menjadi versi tertentu"; line 1236:
"Hasil adjudication kemudian dibekukan sebagai gold-standard version") and
enlarges "sebelum test set dibekukan" (line 1233). So:

- After the main 1,200 are adjudicated, the later trigger is applied **before**
  anything is frozen and before the test part is sealed.
- If it does not fire, the 1,200 are frozen as the first gold-standard version.
- If it fires, the added 1,200 are drawn, annotated independently by the same
  three annotators, and read by the Gate 2 rule (`PREREG_gate2_reliability.md`)
  on their own annotations, before their adjudication. If that rule lets the
  data be frozen, they are adjudicated and merged, and the 2,400 are frozen as a
  **new gold-standard version**, entered in the version log with the reason
  (which tag triggered, and its projection). If it does not, the added sentences
  are not merged, the 1,200 are frozen as they are, and the tags that triggered
  are declared support-limited.
- If the early trigger fired, the main sample is 2,400 sentences from the start,
  Gate 2 is read on all of it, and there is one version.

## 6. The sentence pool

The main sample is drawn from the **sentence pool as it stands** (built
2026-11-16, fingerprint `9061b3b07b7d971c`, the pool the pilot was drawn from).
This contradicts neither `PREREG_gold_standard_size.md` §5 nor
`split_spec_v1.md` Part 2 item 1 ("Do not rebuild `sentence_pool.parquet` before
`main_1200` is drawn"), and it keeps every posting dated after the pool's build
out of the gold standard, which keeps the held-back window of
`PREREG_temporal_holdback.md` clean. An added 1,200, if the rule fires, is drawn
from the same pool.

## 7. The researcher's answers to the open points (2026-12-03, evening)

| Open point of the draft | Her answer |
|---|---|
| May the pilot already trigger the enlargement? | "Pilot may, with a rescuable tag (Recommended)": only when its density is below 1.5 **and** some tag can be lifted to 120 |
| Is the main sample drawn from the present pool? | "Present pool (Recommended)" |
| May the annotators be told at recruitment "1,300 sentences, possibly up to 2,500"? | "Yes, annotators may be told" |
| Does storing the annotators' work on a server in Singapore need an ethics note? | "it does not require an ethics note" |

Not put to her as separate questions, and registered as the developer
recommended in the draft: which pilot density the early trigger reads
(section 4), and what happens if an added 1,200 does not pass Gate 2
(section 5). Whether a second 1,200 can be paid for was not asked separately;
her answer that the annotators may be told "possibly up to 2,500" is read as
accepting that workload. Both may still be changed by her, dated, until the
first pilot agreement figure is computed.

**What the annotators are told.** The validated guideline B v3.0 §4 recruits
annotators to annotate "1.300 kalimat". At recruitment they are told: 1,300
sentences, possibly up to 2,500 if a rule registered before the pilot requires
it. If an annotator cannot take on an added 1,200, that is raised at
recruitment, not after the trigger has fired.

## 8. As a step of the framework

The study's contribution is a framework (kerangka kerja) that any educational
institution can follow (the researcher, 2026-12-03). This rule is one step of
it, and it separates into a procedure that every institution follows and values
that each one sets for itself:

| The general procedure (part of the framework) | This study's value |
|---|---|
| Fix a minimum test support per tag below which a tag cannot be evaluated | 120 test spans |
| Fix one allowed enlargement and its size | once, to 2,400 (doubling) |
| A tag is *curable* when the one allowed enlargement can lift its projected test support to the minimum; only a curable tag triggers | 60 to 119 at 240 test sentences |
| An early reading on the adjudicated pilot may trigger, but only with a curable tag and a low span density | density below 1.5 |
| A later reading on the adjudicated train and dev parts, test sealed, before anything is frozen | — |
| A tag that cannot be cured is declared support-limited before the benchmark and reported as it is | — |
| Enlargement is never triggered by the reliability gate; it makes a new gold-standard version | — |
| The sentence pool is not rebuilt between the pilot and the main sample | pool of 2026-11-16 |

An institution that adopts the framework writes its own values into a
registration of its own, dated before its pilot is annotated, as this document
is. The values of this study are not a recommendation to others: they follow
from this study's five-tag scheme, its sample of 1,200 and its learning curve.

## 9. What may and may not change

- From this date the rule does not change after the first pilot agreement
  figure is computed. Until then, a change is made only by the researcher,
  dated and recorded in the evidence section.
- If the rule is ever overridden, the override, the reason and who decided are
  recorded in the evidence section, dated.

## 10. How it is enforced (to be built; nothing exists yet)

Must exist before the pilot is adjudicated:

- New entries in `gold_standard/split_registry.json`, written through the
  registry's own hashing, for the narrowed triggers and their order. The five
  existing entries stay frozen with their content hashes unchanged (a test
  checks it).
- Named constants in `gold_standard/__init__.py` for 60 and 1.5, and a switch
  `enlargement_rule = 'v1' | 'v2'` in the splitter, set to `'v2'` from this
  registration. The function takes the values of section 8 as parameters, so an
  institution adopting the framework runs the same code with its own registered
  values.
- A function that reads the manifest written by
  `python -m gold_standard.adjudicate finalise` (`n_sentences`,
  `n_gold_spans_by_tag`) and gives the trigger's verdict.
- The raw mean density, for information only, as the first line of the agreement
  report.
- Rows in `governance/config_registry.py`, then
  `python -m governance.config_registry`.
- Tests (plain scripts): the later trigger fires at a projection of 60 and of
  119, not at 59, not at 120; the early trigger fires at a density of 1.49 with a
  curable tag, not at 1.49 without one, not at 1.50 with one; never a second
  enlargement; the numbers in the code and in this document are identical.

---

## Evidence (amend this section only)

2026-12-03 — facts checked at registration:

- Her decision is quoted from `docs/experiments/EXPERIMENT_LOG.md`, EXP-049,
  item 7. Her answers to the open points were given in this session on
  2026-12-03 and are recorded in the experiment log the same day.
- `gold_standard/__init__.py`: `MIN_TEST_SUPPORT_SPANS_PER_TAG = 120`,
  `ENLARGE_MAX_GOLD_N = 2400`, `ASSUMED_SPANS_PER_SENTENCE = 1.6`.
- `gold_standard/adjudicate.py` (`finalise`) writes `n_sentences` and
  `n_gold_spans_by_tag` into the manifest of an adjudicated split.
- The pilot and the main sample are drawn by the same procedure
  (`gold_standard/sample.py`), so a projection from the pilot carries noise but
  no design difference. A tag with 40 pilot spans projects to 96 test spans, but
  a count of 40 is uncertain by about ±12.6 (2 × √40), so the projection runs
  from about 66 to 126; the early trigger can therefore enlarge for a tag that
  the main 1,200 would have shown reaching 120 on its own. She chose the early
  trigger knowing this (it was in the question she answered).
- Guideline B v3.0 text extraction: §4 criterion (2) on line 101, §10.3 heading
  on line 392, Formulir C item 1 on line 608.
- Every entry of the split registry records `registered_git_commit`
  `40fa4297…`, a commit that no longer exists after the history rewrite of
  2026-11-17; the `content_sha256` values still protect the entries.

## Approval

| | |
|---|---|
| Rule chosen by the researcher | 2026-12-03 (evening), EXP-049 item 7 |
| Open points answered by the researcher | 2026-12-03 (evening), section 7 |
| Agreed with the promotors | not yet |
| Pointer added to `PREREG_gold_standard_size.md` §2 | 2026-12-03 |
| Enforcement code built | not yet (section 10) |
