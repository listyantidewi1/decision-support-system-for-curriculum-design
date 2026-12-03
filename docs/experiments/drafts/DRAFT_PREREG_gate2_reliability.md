# DRAFT PROPOSAL — NOT REGISTERED — the agreement the main 1,200 must reach (Gate 2)

**THIS IS A DRAFT PROPOSAL. NOTHING IN THIS FILE IS REGISTERED, AGREED OR IN FORCE.**

**Status: DRAFT, written by the developer on 2026-12-03 for the researcher and
the promotors to decide.** No code mirrors it. Every value marked
**[TO DECIDE]** is theirs to set; the value printed beside it is the developer's
recommendation only. The pilot rule (`pilot-gate-v1`,
`PREREG_pilot_gate.md`) is not changed by anything here.

**Proposed rule name:** `main-gate-v1`.
**Draft (c) of six.** See `README.md` in this folder for the order and the dates.

**Must be registered before:** the first pilot agreement figure is computed,
the same deadline as draft (f). The simple safe moment is before the first
expert saves a pilot sentence. The pilot is annotated by the same three
annotators under the same guideline, which is then frozen, so its agreement
predicts the main figure closely. A bar chosen with that number in hand would be
a post-hoc choice: "If the bar for "good enough" is chosen after the pilot
numbers are known, it is no longer a bar" (`PREREG_pilot_gate.md` §1), and the
proposal asks for decision rules "ditetapkan sebelum analisis (a priori)" (line
1367). (Revised 2026-12-03 after review; the first version of this draft gave
"before the first main sentence is annotated", which was too late.)

**State of the data on 2026-12-03 (checked):** no pilot sentence has been
annotated and no agreement figure exists; `main_1200` is not drawn; no annotator
is recruited; `DATA/gold_standard/annotations/` and `DATA/gold_standard/iaa/`
are empty.

---

## 1. What the proposal requires

Proposal §3.2 (line 822 of the text extraction):

> "Gerbang 2 terpenuhi apabila data acuan telah dibekukan dengan reliabilitas
> antar-anotator yang memenuhi ambang, instrumen dinyatakan valid, dan rancangan
> awal siap dibangun."

Proposal §3.6.2 (line 1452):

> "Untuk tiga anotator, kesepakatan pada kategori relevansi dan kategori
> lima-tag dianalisis menggunakan Fleiss' Kappa (Fleiss, 1971) atau
> Krippendorff's Alpha (Krippendorff, 2019) apabila terdapat data hilang.
> Ketepatan batas span tidak dinilai hanya menggunakan Kappa, tetapi juga exact
> span agreement dan pairwise span-F1."

Proposal §3.4.2 (line 1236): "Kesepakatan antar anotator dilaporkan melalui
exact span agreement, agreement per tag, dan koefisien reliabilitas yang
sesuai."

The proposal names the coefficients. It gives **no value** for "ambang". That
value is what this draft proposes.

## 2. What is already registered and stays unchanged

- `PREREG_pilot_gate.md` §3: "**The pilot therefore supports no reliability
  claim.** … The reliability figure the dissertation reports comes from the
  main 1,200." Its thresholds (0.60 and 0.40, read as point estimates) apply to
  the pilot of 100 sentences only.
- `PREREG_gold_standard_size.md` §2: at 1,200 sentences the expected width of
  the 95% interval is about 0.087, and "Reliability is over-served by the
  registered design and is NOT a reason to enlarge." So no outcome of this gate
  enlarges the sample (see draft (f)).
- The validated annotation guideline (package B v3.0, code `AG-RPL-LIMA-v3.0`),
  §10.3: "Kesepakatan antaranotator dipantau pada setiap gelombang", with four
  batches of 300 sentences as its example; §10.7: the reference data are fixed
  "setelah seluruh anotator menyelesaikan sampel yang sama, tidak ada penilaian
  yang kosong".

## 3. The proposed rule (`main-gate-v1`)

**When it is read.** Once, on the independent annotations of all three
annotators for the whole main sample, before adjudication; and once more, on
the added sentences alone, only if draft (f) enlarges the sample after the main
1,200 are adjudicated (see "Freezing, and an added 1,200" below).

**What is read.** The same three measures as the pilot rule:

| Measure | Level |
|---|---|
| relevance — PABAK | sentence |
| `has_5tag` — PABAK | sentence |
| spans — token-level Fleiss' kappa | span |

Each is read by the **lower bound of its 95% bootstrap interval** (2,000
resamples of sentences, as `gold_standard/iaa.py` already does for kappa), not
by the observed value.

| Verdict | Condition | Gerbang 2 on this point (line 822) | What happens |
|---|---|---|---|
| NOT READY | any sentence lacks a judgement from one of the three annotators | not read yet | finish the annotation; read no figure |
| **MET** | all three lower bounds at **0.60** or more | **terpenuhi** | adjudicate; apply the enlargement rule of draft (f); freeze the reference data |
| **MET WITH LIMITS** | none below 0.40, at least one below 0.60 | **terpenuhi, with a stated limitation** | adjudicate; apply draft (f); freeze; the verdict and every tag whose own agreement is below 0.60 are reported as *reliability-limited* wherever a score of that tag is shown |
| **NOT MET** | any lower bound below **0.40** | **not terpenuhi** | the data are not frozen and no benchmark starts; the guideline or the training is reworked with the promotors; a re-annotation is a new gold-standard version |

**What this means for the proposal's "ambang".** Line 822 makes Gerbang 2 a
yes-or-no condition: the reference data are frozen "dengan reliabilitas
antar-anotator yang memenuhi ambang". Under this draft both MET and MET WITH
LIMITS freeze the data and let the benchmark start, so **the "ambang" of line
822 is the lower line: a lower bound of 0.40 on each of the three measures.**
0.60 is not the gate. It is the line below which the frozen data carry a stated
limitation in every result that uses them. The two lines are therefore two
separate choices, and both are the researcher's and the promotors' to make
knowingly:

- **the line below which the work stops** (Gerbang 2 not met): recommended 0.40
  on the lower bound **[TO DECIDE]**;
- **the line below which results carry a limitation**: recommended 0.60 on the
  lower bound, or the stricter 0.667 **[TO DECIDE]**.

A lower bound of 0.40 with an interval about 0.087 wide needs an observed value
of about 0.44: in the conventional bands, agreement at the bottom of "moderate".
That is a low bar for a gate, and it is stated as such. The stricter
alternative is to make 0.60 the gate itself: then MET WITH LIMITS does not pass
Gerbang 2, and the only way on from the middle band is the re-annotation
described under "Alternative for the middle outcome" below, with the
independence problem stated there.

Always reported beside the verdict, whatever it is: Fleiss' kappa and
Krippendorff's alpha for relevance and `has_5tag`, each with its interval and
the share of each category; exact and overlap (IoU ≥ 0.5) pairwise span F1,
overall and per tag; the number of sentences behind every figure. These are the
coefficients the proposal names, so they are never left out even though they do
not decide.

**Per batch.** The same figures are computed for each batch of 300 as it is
finished (guideline §10.3). A batch figure **warns and does not decide**: if a
batch's observed value of any of the three measures is below 0.40, a calibration
session is held and recorded before the next batch starts. The guideline stays
frozen, as the pilot rule requires before the main sample starts; the session
recalls it and does not revise it. Annotations already saved are not changed.

| Value | Recommended | Status | Why |
|---|---|---|---|
| The three deciding measures | as in the pilot rule | **[TO DECIDE]** | one convention for the whole study; PABAK does not fall merely because one category dominates. Note: PABAK is not named in the proposal (section 4) |
| Read by | lower bound of the 95% interval | **[TO DECIDE]** | with 1,200 sentences the interval is narrow enough to be asked to clear the bar; the promotor already agreed to this style for the adjudicator rule (`d3-acceptance-v1`) |
| The line below which results carry a limitation (MET at) | 0.60 | **[TO DECIDE]** | section 4 |
| The line below which the work stops: Gerbang 2's "ambang" (NOT MET below) | 0.40 | **[TO DECIDE]** | section 4; the paragraph on the proposal's "ambang" above |
| Whether MET WITH LIMITS counts as Gerbang 2 met | yes | **[TO DECIDE]** | if no, 0.60 becomes the gate and the middle band needs the alternative below |
| Sentences judged by all three before the gate is read | 100% | **[TO DECIDE]** | guideline §10.7: "tidak ada penilaian yang kosong". The design note proposed 98%; a lower figure than the validated guideline's has no purpose, because the data cannot be fixed with gaps anyway |
| The outcome between 0.40 and 0.60 | frozen as MET WITH LIMITS, no re-annotation | **[TO DECIDE]** | see the alternative below |
| A tag's own agreement, for the *reliability-limited* flag | below 0.60, token-level kappa of that tag against everything else, observed value | **[TO DECIDE]** | a rare tag has few spans even in 1,200 sentences, so its interval is too wide to decide on; the flag is a label, not a verdict |
| Batch warning | observed value below 0.40 | **[TO DECIDE]** | a batch of 300 has an interval about twice as wide as the whole; it can only warn |

**Alternative for the middle outcome (from the design note).** The batch with
the lowest agreement is annotated again after a recorded calibration session
and the rule is applied once more; if the result is still between the two
values, the data are frozen as MET WITH LIMITS. The developer does not
recommend it: the annotators would label sentences they have already seen and
discussed, so the second figure is no longer agreement between *independent*
annotations, which is what the proposal asks for (line 1236: "Setiap instance
dianotasi secara independen oleh sekurang-kurangnya tiga anotator"). If this
alternative is chosen, the first reading must always be reported beside the
second and must never be replaced by it.

**Freezing, and an added 1,200 if the sample is enlarged.** The verdict is read
before adjudication. The reference data are frozen only after adjudication
(line 977: "Setelah proses adjudication, data acuan dibekukan menjadi versi
tertentu") and after the enlargement rule of draft (f) has been applied, because
the proposal enlarges "sebelum test set dibekukan" (line 1233). Recommended
**[TO DECIDE]**, together with draft (f):

- If draft (f)'s early trigger fired, the main sample is 2,400 sentences from
  the start, and this rule is read once on all of them.
- If draft (f)'s later trigger fires after the main 1,200 are adjudicated, the
  added 1,200 are a new batch. **This same rule is read on the added 1,200
  alone**, on their own independent annotations, before their adjudication; the
  figure on all 2,400 is printed beside it and does not decide. Reading the added
  batch alone keeps a good first half from carrying a weak second one.
- If the added batch is MET or MET WITH LIMITS, it is adjudicated and merged,
  and the 2,400 are frozen as a new gold-standard version that carries the
  **lower** of the two verdicts. If it is NOT MET, it is not merged; the first
  1,200 are frozen as they are, and the tags that triggered the enlargement are
  declared support-limited (draft (f), section 5).
- The added batch is annotated after the adjudication sessions of the first
  1,200, which the annotators attended together. Its annotations are still
  independent of one another, but not of what was discussed there. That is
  stated beside its figure.

## 4. Why 0.60 and 0.40, and what the cited literature does and does not give

- **The proposal's own sources give the coefficients, not a cut-off.** The
  proposal cites Fleiss (1971), Krippendorff (2019) and Cohen (1960) for the
  coefficients (lines 977 and 1452; reference list lines 1770, 1781, 1801). None
  of its sentences states a value.
- **0.60 and 0.40 are the values the researcher approved for the pilot** on
  2026-11-19. `PREREG_pilot_gate.md` §4 anchors them on "the conventional Landis
  and Koch bands (0.41–0.60 moderate, 0.61–0.80 substantial)". A search of the
  approved proposal's text finds no "Landis" (0 hits): that source is not in its
  reference list. If 0.60 / 0.40 is kept, Landis and Koch (1977) has to be added
  to the dissertation's references. **[TO VERIFY by the researcher against the
  source before it is cited.]**
- **The stricter alternative comes from a source the proposal does cite.**
  `PREREG_d3_conflict_routing.md` uses 0.80 and 0.667, "the levels Krippendorff
  gives for drawing conclusions and for tentative conclusions in content
  analysis", with the note that the citation is to be verified by the researcher.
  The alternative for this gate is therefore: MET at a lower bound of **0.667**.
  **[TO VERIFY as above.]**
- **What each value asks in practice.** With an interval about 0.087 wide, a
  lower bound of 0.60 needs an observed value of about 0.64; a lower bound of
  0.667 needs about 0.71. `PREREG_pilot_gate.md` §2 records SkillSpan's published
  token-level kappa as 0.70–0.75, for a scheme with two categories; the proposal
  takes SkillSpan as its methodological comparison (line 482). Asking a five-tag
  scheme annotated by three experts of different backgrounds for the level a
  two-category scheme reached is the argument against 0.667 and for 0.60. The
  SkillSpan figure is quoted from the registered pilot rule. **[TO VERIFY against
  the paper before it is cited.]**
- **PABAK is not in the proposal.** A search of its text finds no "PABAK" (0
  hits). The pilot rule decides on PABAK for the two sentence-level judgements
  because kappa falls when one category dominates. That reasoning holds for the
  main sample too, but here the gate is one the proposal itself defines, with
  Fleiss' kappa or Krippendorff's alpha named. This is why the two named
  coefficients are always printed beside the verdict, and why the choice of the
  deciding measure is marked [TO DECIDE] and should be raised with the
  promotors.

## 5. What the promotors should see before they agree

The values may turn out not to be reached. Five tags and three experts of
different backgrounds may land between 0.40 and 0.60. The registered
consequence is then "MET WITH LIMITS": Gerbang 2 counts as met, the gold
standard is frozen, and the dissertation reports the agreement as limited and
names the tags concerned. Only if any measure is below 0.40 does the benchmark
not start. So the line that stops the work is 0.40, not 0.60. These
consequences, not only the two numbers, are what is being agreed.

## 6. What may and may not change

- This draft may be changed freely until it is registered.
- Once registered, the rule does not change after the first pilot agreement
  figure is computed. Evidence may be added; an override is recorded with its
  reason, its date and who decided.
- The verdict is read once on the main sample, and once more only on an added
  1,200 if draft (f) enlarges the sample. Batch figures are monitoring.

## 7. How it will be enforced (to be built after registration; nothing exists yet)

- A second rule set in `gold_standard/gate.py` (its own version name and
  constants) and `evaluate(report, rule='pilot' | 'main')`. The pilot rule and
  its test stay as they are.
- `gold_standard/after_annotation.py` must choose the rule by split. Today it
  applies the pilot rule to whatever split it is given (line 60 calls
  `gate.evaluate`), so a run on the main sample would print a pilot GO / STOP
  verdict. That must be refused.
- `gold_standard/iaa.py` must write a bootstrap interval for PABAK and for the
  token-level kappa (today the report carries intervals for the sentence-level
  Fleiss' kappa, for alpha and for pairwise span F1), a per-tag token-level
  kappa, and the per-batch figures.
- Rows in `governance/config_registry.py`, then
  `python -m governance.config_registry`.
- Tests (plain scripts): the verdict at lower bounds of 0.60, 0.5999, 0.40,
  0.3999 and undefined; the pilot rule unchanged; the main split never receives
  the pilot verdict; an added batch is read on its own sentences only and the
  merged version carries the lower verdict; the numbers in the code and in the
  registered document are identical.
- Rehearsals on synthetic annotators write to a quarantined directory with
  `--out-dir`, never to `DATA/gold_standard/iaa/`.

## 8. Questions for the researcher

This rule must be fixed before the first pilot agreement figure is computed.

1. Two numbers. Below which agreement does the work stop, so that Gate 2 is not
   met: 0.40 (recommended)? And below which does the work go on, but with every
   affected result labelled "reliability-limited": 0.60 (recommended) or the
   stricter 0.667? Are both read on the lower end of the 95% interval
   (recommended) or on the observed value?
2. If the agreement lands between the two numbers, does Gate 2 count as met and
   the data are frozen as "met with limits" (recommended), or is the middle band
   a failure that needs the weakest batch annotated again first?
3. Are you and the promotors content that the deciding figure for the two
   sentence-level judgements is PABAK, with Fleiss' kappa and Krippendorff's
   alpha printed beside it, although the proposal names only the latter two?
4. If the sample is enlarged (draft (f)), is the added 1,200 read on its own by
   the same rule (recommended)?

---

## Evidence (amend this section only)

2026-12-03 — checked while this draft was written: `gold_standard/gate.py` holds
`RULE_VERSION = "pilot-gate-v1"`, `GO_AT = 0.60`, `STOP_BELOW = 0.40`,
`MIN_COMPLETE_SHARE = 0.95` and no rule for the main sample;
`gold_standard/iaa.py` uses 2,000 bootstrap resamples and labels results with
Landis and Koch bands; no agreement figure of any kind exists for real
annotators.

2026-12-03, revision after review: the deadline was moved from "before the first
main sentence is annotated" to "before the first pilot agreement figure is
computed"; the draft now states that MET WITH LIMITS counts as Gerbang 2 met, so
the proposal's "ambang" is the lower line (0.40); and it says how an added 1,200
from draft (f) is read. Guideline B v3.0 §10.4 (line 395 of its text
extraction): "Adjudikasi dilakukan setelah anotasi independen selesai, dipandu
oleh peneliti, dan dihadiri ketiga anotator."

## Approval

| | |
|---|---|
| Values chosen by the researcher | not yet |
| Agreed with the promotors | not yet (an agreement is recorded with its date; no signature is needed, her decision of 2026-12-03) |
| Changes to the recommended values | — |
| Registered as `docs/experiments/PREREG_gate2_reliability.md` | not yet |
