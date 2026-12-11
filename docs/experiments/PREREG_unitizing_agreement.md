# PREREG: a unitizing agreement coefficient, reported beside the registered span measures

- **Registration id:** `unitizing-agreement-v1`
- **Status:** REGISTERED 2026-12-11, before any agreement figure on pilot or main annotations was computed.
- **Decision by:** the researcher, 2026-12-11 ("yes, add it"), answering the manuscript session's
  suggestion to add a span-aware coefficient as an extra reported figure, not as a pass mark,
  decided before the pilot results are computed.
- **The choice of coefficient and its settings (Section 2)** is the manuscript session's,
  following Klie et al. (2024); she may change it before the first computation.
- **Promotors' agreement:** not yet.
- **Code:** not yet built (Section 5).

**Status at registration (2026-12-11, 23:40 WIB).**
- `DATA/gold_standard/iaa/` is empty: no agreement report exists for any split.
- `DATA/gold_standard/annotations/` is empty.
- Pilot annotations are collected on the hosted collector. Their number was not read for this
  registration.

## 1. Why

The registered agreement plan (manuscript B, Section 5.5; `gold_standard/iaa.py`) reports span
agreement as pairwise F1 under exact and partial matching, and token agreement as κ and α over
token labels. Klie, Eckart de Castilho and Gurevych (2024, *Computational Linguistics* 50(3),
817–866, doi:10.1162/coli_a_00516) review annotation practice. They recommend Krippendorff's
unitizing α for span annotation, "if not as the only measure, then at least additionally" (p. 847).
They also advise against reading agreement against fixed thresholds from the literature
(pp. 831–832, 849–850).

The per-token criticism itself is from Brandsen et al. (2020), cited there. Token-level
coefficients count every token outside a span. Pairwise F1 has no correction for chance. A
unitizing coefficient addresses both: it compares where annotators place units on the text
and how they label them, and it corrects for chance.

## 2. What is added

- **Coefficient.** Krippendorff's unitizing α, in its form for units on a continuum with
  categories (Krippendorff, 1995; Krippendorff, 2019, chapter on unitizing). The unit is the
  character.
- **The continuum.** The sentences of the set are joined in their sample order into one
  continuum, with a gap between consecutive sentences, so that no unit crosses a sentence. A
  sentence's offsets are those the annotators marked, after the span trimming the page and
  `iaa.py` already apply (`span-trim-v2`).
- **Reported figures:**
  1. per type: one coefficient for each of the five types, where the categories are "a span of
     this type" and "no span of this type";
  2. type-blind: a span of any type against no span. A character inside two nested spans of
     different types counts once.
- **Annotators.** All annotators of the set together, as for Fleiss' κ. No pairwise version.
- **Interval.** 95% percentile bootstrap. Sentences are resampled as the unit, the continuum is
  rebuilt from each sample, and the resampling count and seed are those `iaa.py` uses for its
  other coefficients (`BOOTSTRAP_SEED = 42`, 2,000 resamples).
- **Where reported.**
  - The pilot (`pilot_100`): descriptively, beside the gate figures.
  - The main set: before adjudication, as agreement among the three annotators, with the other
    span measures, by type and by language (English; Indonesian or code-mixed).

## 3. What it does not do

- **No pass mark, and no gate reads it.** The pilot gate (`PREREG_pilot_gate.md`,
  `gold_standard/gate.py`), Gate 2 (`gold_standard/main_gate.py`) and the enlargement rule
  (`gold_standard/enlargement.py`) are unchanged, and none of them may come to read this
  coefficient. The conventional bands are not applied to it.
- **It changes no other measure**, sample or annotation rule.

## 4. What may and may not change

- **May change, but only before the first computation on real annotations, recorded here with a
  date:**
  - the coefficient's settings (for example, the gap between sentences, or the treatment of nested
    spans);
  - replacing it with Mathet et al.'s γ (2015), if she so decides.
- **May not change after it has been computed on real annotations:** any of the above. A
  variant tried afterwards is exploratory and is reported as such.

## 5. How it is enforced (to be built, by the code session, at her word)

- **Computation.** `gold_standard/iaa.py` computes the coefficient for each report, records
  `unitizing-agreement-v1` in the report's provenance block, and refuses to compute any setting
  other than the registered one under that id.
- **Tests.**
  - The implementation is checked against worked examples with known values: those of
    Krippendorff (1995), or an independent implementation such as the unitizing α of DKPro
    Agreement (Meyer et al., 2014).
  - A test keeps the gates free of the coefficient.
- **Registry.** A row in the configuration registry (`governance/config_registry.py`) with status
  "registered".

## Evidence

(Amend this section only; never the registration above.)

- 2026-12-11: registered. No agreement figure exists on real annotations.

## Approval

| Who | What | When |
|---|---|---|
| Researcher | Adding the coefficient ("yes, add it") | 2026-12-11 |
| Promotors | Informed | not yet |
| Code session | Implementation and tests | not yet |
