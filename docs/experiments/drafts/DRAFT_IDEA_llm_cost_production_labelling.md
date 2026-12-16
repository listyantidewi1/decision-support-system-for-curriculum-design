# DRAFT IDEA — NOT DECIDED — keeping the LLM cost down without shrinking the corpus

**THIS IS AN IDEA FOR THE RESEARCHER TO DECIDE. NOTHING IN THIS FILE IS REGISTERED, AGREED OR IN FORCE.**
No code, run plan or configuration has been changed because of it.

**Written:** 2026-12-13 by the manuscript session, at the researcher's request ("draft this as an idea").
**Why:** she raised on 2026-12-13 that the study will spend a lot of LLM API credit, and that the
dissertation develops a pipeline, so the amount of data pushed through the paid steps can be smaller
as long as the pipeline stays valid.
**Status of every number below:** planning estimates built from logged figures, not results.

---

## 1. What the proposal commits to (read in the approved `.docx`, 2026-12-13)

| Commitment | Where | Cost in API credit |
|---|---|---|
| Corpus: Indonesia 10,000–20,000 unique postings; at least 5,000 from ASEAN outside Indonesia; at least 5,000 from OECD countries; about 20,000 in all, called minimum adequacy targets | Tabel 3.1; §3.4.1 | none: collection uses no LLM |
| Total enumeration: every eligible posting is kept, no sampling | §3.2 / Tabel 3.1 | none |
| Gold standard of human-annotated sentences (registered at 1,300, up to 2,500) | §3.4.2; `PREREG_gold_standard_size.md` | none for the humans |
| Benchmark E0–E6, D1–D3 on the gold standard; E4/E5 are LLM conditions | §3.3 | small: runs on the gold sentences only |
| **Production labelling: every candidate sentence outside the gold standard is labelled by at least three LLMs, "tidak dilakukan sampling tambahan"** | **§3.4.3** | **the large item: 3 calls per sentence** |
| Competency statements written by an LLM | §3.4.4–3.4.5 | small: $2.72 for 532 statements (EXP-046) |
| Choosing a configuration weighs "biaya/waktu pemrosesan" | §3.3.3; draft `DRAFT_PREREG_configuration_selection.md` | — |

The proposal itself says there is no methodological reason to use an LLM in every case, because the
cost is high (Tabel 2.4), and its own framework E6 is "NLP extraction + conditional LLM router +
verifier".

## 2. What the validation needs, and what it does not

- **Gold standard and sealed test set:** fixed size (1,300 sentences), independent of the corpus.
- **Hold-back January–June 2027:** a floor of 200 postings in the window, all country groups together;
  no minimum for the Indonesian figure (`PREREG_temporal_holdback.md`, `PREREG_taxonomy_holdback.md`).
- **Taxonomy update rounds and the stability check:** enough postings per time window (the time
  analysis floor is 200 per window); they run on the free extractor E0.

None of these needs every sentence of the corpus to be labelled by LLMs. A smaller corpus would still
be sound statistically, but it would depart from Tabel 3.1 and from total enumeration and would save no
credit, because collecting costs nothing. **The idea is therefore: keep the corpus whole; limit what
the LLMs read.**

## 3. Rough cost (planning estimate)

Base figures from the log: the three-model ensemble cost **$0.2029 for the 100 pilot sentences**
(EXP-007, prompt v0, about $2 per 1,000 sentences; later prompts with examples are longer, so this is a
floor). The sentence pool held **662,248 sentences from 18,667 postings** (about 35 per posting).

| What the LLMs label | Sentences | Estimated cost |
|---|---|---|
| §3.4.3 as written, the pool as it stood | 662,000 | about $1,350 |
| §3.4.3 as written, at the proposal's target (about 20,000–25,000 postings) | 0.7–0.9 million | about $1,400–1,800 |
| The same after relevance screening drops about half | half of the above | about $700–900 |
| Full ensemble on a stratified sample only | 20,000 | about $40 |
| E6 router: the ensemble reads only the 10–20% of sentences the extractor is unsure of | 10–20% of the corpus | about $150–350 at target size |

To replace these estimates with measured numbers before deciding (all free): the share of pool
sentences that pass relevance screening, the share left after removing repeated sentence text, and
the token length of the current prompt pack.

## 4. The idea, in order of effect

1. **Production labelling by the configuration the E0–E6 comparison selects.** If E6 wins or ties,
   the free extractor labels every sentence and the three-LLM ensemble reads only uncertain ones.
   This is the proposal's own hypothesis turned into the production design.
2. **The full three-LLM ensemble on a stratified sample** (by source, country group, year, job type,
   language): silver training labels for the encoder (E1/E2) and the agreement measures of §3.4.3.
   The trained encoder labels the rest.
3. **Remove repeated sentence text before any paid call** (employer boilerplate), then the free
   relevance filter.
4. **Batch modes and prompt caching** where the provider offers them: the guideline and examples are
   the same in every call. (2026-12-16: OpenRouter's batch service is built as a switch,
   `labeling/batch.py`, EXP-079: half price for two of the three models, none for Qwen.)
5. **Cheaper models for filtering; stronger ones only where models disagree.**

## 4a. How small can the paid sample be? (added 2026-12-13, at her follow-up)

Her point: the pipeline does not need every sentence to show that it works, so the paid steps can
use the smallest number that is still scientifically defensible. "Minimum" has to be tied to what
each number is used for:

| Use | What sets the minimum | Size |
|---|---|---|
| Gold standard (human) | Registered learning curve (knee at 1,440; 1,300 registered) | 1,300 sentences, unchanged |
| LLM conditions E4/E5 in the benchmark | They are scored on the gold standard only | the gold sentences |
| Agreement and consensus rates of the multi-LLM ensemble (§3.4.3) | Precision of a proportion: n = 1.96² · p(1−p) / d², with p = 0.5 (worst case) | ±3 points: 1,067; ±2 points: 2,401 per group reported |
| ...reported for the three country groups of Tabel 3.1 (Indonesia, ASEAN, OECD) | the same, per group | about 3,200 (±3) to 7,200 (±2) |
| Silver training labels for the encoder | To be measured: a learning curve on silver labels, like the one that fixed the gold size | starting guess 5,000–10,000 |

Sentences are drawn **one per posting** where possible, so that sentences of one posting do not count
as independent (with several per posting the sample must be enlarged by the design effect).

So a stratified sample of roughly **5,000–10,000 sentences** would carry every measurement the
ensemble is used for. At the EXP-007 rate (a floor) that is about **$10–20**, perhaps $30–60 with
longer prompts, against about $1,400–1,800 for labelling every sentence. The sample size should be
fixed and dated before the sample is drawn, the way the gold-standard size was registered.

What does NOT need to shrink: the corpus of postings. Collecting costs no credit, and every step that
reads all postings (relevance filter, E0 or the trained encoder, competency chain, stability check,
taxonomy rounds, hold-back) runs without paid calls. Shrinking the corpus would only weaken the
time windows, the country comparison and the hold-back (floor 200 postings) and would depart from
Tabel 3.1, for no saving.

## 5. The change it would need

**Her position (2026-12-13):** the proposal is a proposal; it can be changed according to later
improvements, conditions and constraints. So this is a planned change to the method, not a breach.
What keeps it scientifically clean is that it is written down, dated and reasoned before production
labelling starts, and reported as a change from the approved proposal in the dissertation and
articles. (Registered decisions in `PREREG_*.md` are a different matter: those are not changed once
the data they govern exist.)

Only §3.4.3 changes; the corpus targets and total enumeration stay. Draft wording (English; to be
adapted in Indonesian):

> Production labelling uses the configuration selected in the E0–E6 comparison. The multi-LLM
> ensemble labels a stratified sample of candidate sentences, which serves as silver training data
> and as the measure of agreement between models. Sentences outside the sample are labelled by the
> selected extractor, and only uncertain cases are passed to the ensemble (E6). This replaces the
> labelling of every candidate sentence by three LLMs (§3.4.3), for the reason of cost that the
> proposal itself gives (Tabel 2.4). The gold standard and its sealed test set are unchanged.

It should be written down, dated, before production labelling starts, ideally after a word with the
promotors, and logged as a change from the proposal.

## 6. Open questions for the researcher

1. Is this direction acceptable at all, and should the promotors hear it first?
2. Sample size and strata for the full-ensemble sample (to be set before it is drawn).
3. What counts as "uncertain" for the router: the `RouterConfig` thresholds must be fixed on the dev
   split before the test split is opened (as CLAUDE.md already requires).
4. Whether the selection rule (`DRAFT_PREREG_configuration_selection.md`) should name a cost budget
   for one full production run, which would make this choice part of the registered rule.

## 7. One caution

"The results don't matter" holds for the competency list as a finding, not for the pipeline's
demonstration: the experts in validation judge real output, and the taxonomy article needs real
releases built on real postings. That is a reason to keep the corpus whole, not to label all of it
with LLMs.
