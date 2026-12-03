# DRAFT PROPOSAL — NOT REGISTERED — agreement between expert reviewers, and the two raters of groundedness

**THIS IS A DRAFT PROPOSAL. NOTHING IN THIS FILE IS REGISTERED, AGREED OR IN FORCE.**

**Status: DRAFT, written by the developer on 2026-12-03 for the researcher and
the promotors to decide.** No code mirrors it. Every value marked
**[TO DECIDE]** is theirs to set; the value printed beside it is the developer's
recommendation only. Nothing here changes an instrument the validators
approved.

**Proposed rule name:** `rater-agreement-v1`.
**Draft (e) of six.** See `README.md` in this folder for the order and the dates.

**Must be registered before:** the first rating by a second person of any system
output (a groundedness rating or an expert review sheet). If the small blind
rating of draft (a), section 3.5, is chosen, that rating comes first, so this
registration is needed together with draft (a).

**State of the data on 2026-12-03 (checked):** no expert has reviewed any output;
no groundedness rating by two raters exists; no competency has the status
"kandidat tinjauan" (the working list of run `e0_pool_all_v17` holds 467
competencies with the status `eksploratif_menunggu_korpus` and 505
`eksploratif`; an engineering run on the postings collected so far, not a
result).

---

## 1. What the proposal requires

Tabel 3.14 of the proposal (lines 1425–1428 of the text extraction):

| Metrik | Aspek yang diukur | Acuan | Ambang / aturan keputusan |
|---|---|---|---|
| "Cohen's/Fleiss' Kappa" | "Kesepakatan antar-penilai setelah mengoreksi kesepakatan kebetulan" | "Penilaian ahli" | "Ambang penafsiran ditetapkan dahulu" |

Tabel 3.14 (lines 1401–1404):

| Metrik | Aspek yang diukur | Acuan | Ambang / aturan keputusan |
|---|---|---|---|
| "Groundedness (keterpautan bukti)" | "Proporsi kompetensi yang setiap unsurnya dapat ditemukan kembali pada kalimat sumber" | "Penilaian dua penilai (Kappa dilaporkan)" | "Syarat naik ke "kandidat tinjauan"" |

Proposal §3.6.6 (line 1467): "Keandalan antar-penilai dihitung dengan Cohen's
Kappa atau Fleiss' Kappa sesuai jumlah penilai, dengan ambang penafsiran
ditetapkan sebelum analisis akhir."

Proposal §3.3.2 (line 977), on missing values: "atau Krippendorff's Alpha
apabila struktur data dan kondisi missing value memerlukannya."

Tabel 3.3 of the proposal ("Desain Human-in-the-Loop"), row H3 (lines 945–950)
already says who decides when grounding is unclear:

| Gate | Tahap | Pemicu pelibatan manusia | Aktor | Keputusan manusia | Artefak yang disimpan |
|---|---|---|---|---|---|
| "H3" | "Pemrosesan dari cluster ke competency statement" | "cluster bercampur, tindakan/objek ambigu, grounding kurang jelas" | "praktisi RPL + ahli kurikulum" | "split/ merge cluster; accept/ revise/ reject competency statement" | "evidence package + review record" |

The proposal promises the bands "ditetapkan dahulu" and gives none. It also
promises a judgement of groundedness by two raters as a condition of "kandidat
tinjauan", and no instrument collects that judgement. Those two gaps are what
this draft proposes to close.

## 2. What exists today and stays unchanged

- **Instrument C v3.0 (validated).** Its general instructions say: "Penelaah
  bekerja secara independen pada C-1 sampai C-4. Kesepakatan antarpenelaah
  dihitung oleh peneliti dan dilaporkan sebelum produk direvisi." It names no
  coefficient and no cut-off for the review sheets. Its formats:
  - C-1, C-2, C-3: items scored 1 to 5. C-1 states the scale: "5 berarti sangat
    setuju, 4 setuju, 3 ragu-ragu, 2 tidak setuju, dan 1 sangat tidak setuju.
    Tuliskan TD apabila butir tidak dapat dinilai dari bukti yang ditampilkan."
    In C-2 reviewer R2 fills only items M2 and M5, so that sheet has gaps by
    design.
  - C-2 also has a reviewer's decision with three choices; C-3 a group status
    with four codes (S sahih, P perlu dipecah, G perlu digabung, T tidak
    direkomendasikan dari korpus).
  - C-4: relevance 0 to 3 ("3 berarti sangat relevan dan prioritas, 2 relevan,
    1 relevan secara marginal, dan 0 tidak relevan untuk okupasi ini") and a
    yes/no column.
  - At least three reviewers per sheet.
- **The Delphi criteria** are already fixed in instrument C and are not touched:
  for "Persentase kesepakatan (skor 4 atau 5)" the criterion "Minimal 75%
  panelis"; "Median minimal 4 dan IQR tidak lebih dari 1"; "W minimal 0,70
  berarti kesepakatan kuat".
- **The contract** (`competency/contract.py`, `contract-v3`). A competency meets
  the grounding condition by an automatic word-overlap check
  (`min_grounding = 0.80`, a starting value). By the researcher's decision of
  2026-12-03 nothing becomes "kandidat tinjauan" until she declares the corpus
  valid. KKNI decides nothing and orders nothing; this draft does not change
  that.
- `PREREG_d3_conflict_routing.md`: the precedent for judging a sample by the
  lower bound of a 95% interval, agreed by the promotor.

## 3. The proposed rule (`rater-agreement-v1`)

### Part 1 — how the expert review sheets are read

| Value | Recommended | Status | Why |
|---|---|---|---|
| Items scored 1–5 (C-1, C-2, C-3) | read as *accepted* (4 or 5) or *not accepted* (1 to 3); TD is a missing value | **[TO DECIDE]** | the same reading the validated Delphi criterion uses ("skor 4 atau 5"); kappa over five unordered categories would treat a 4 against a 5 as full disagreement |
| Coefficient on that reading | Fleiss' kappa where every reviewer scored the item; Krippendorff's alpha where TD or the design of C-2 leaves gaps | from the proposal | lines 1467 and 977 |
| Reported beside it, per sheet | Krippendorff's alpha for ordered scores on the raw 1–5 values; PABAK; the share of each score; the number of TD | **[TO DECIDE]** | so that a low kappa can be read (section 4) |
| The categorical decisions (C-2 decision, C-3 status) | Fleiss' kappa over the categories as printed | **[TO DECIDE]** | they are nominal |
| C-4 relevance (0–3) | Krippendorff's alpha for ordered scores; kappa on *relevant* (2 or 3) against *not* (0 or 1) | **[TO DECIDE]** | |
| Every coefficient | printed with a 95% bootstrap interval and the number of items and reviewers | — | |

### Part 2 — groundedness judged by two raters

| Value | Recommended | Status | Why |
|---|---|---|---|
| The question, per competency | "Can every element of the statement be found again in its source sentences?" — yes / no / cannot judge | **[TO DECIDE]** | Tabel 3.14's own definition |
| The raters | **the two roles of Tabel 3.3, row H3: one RPL practitioner and one curriculum expert**, neither of whom took part in development; they rate independently and do not see each other's answers | **[TO DECIDE]** | a competency on which they disagree, or which one of them cannot judge, is exactly the case H3 names ("grounding kurang jelas") and assigns to "praktisi RPL + ahli kurikulum"; using the same two roles keeps the rating and the H3 decision with the people the proposal names. Alternative: the researcher and one person outside development rate, and every disagreement goes to the H3 pair. It costs the experts less, but the researcher's rating is not independent of the development (section 5) |
| How many competencies | a random sample of 150, drawn with a recorded seed from the competencies that meet every other condition of "kandidat tinjauan" | **[TO DECIDE]** | with 150, a share near 90% is known to about ±5 points; the same reasoning as the 150 of the registered adjudicator audit. The sample is drawn from the competencies the rating could let rise, because those are the ones the automatic check is trusted for |
| Coefficient | Cohen's kappa with its interval; PABAK and the share of each answer beside it | from the proposal ("Kappa dilaporkan") | |
| A disagreement, or "cannot judge" | settled by the H3 pair together, as Tabel 3.3 provides (accept, revise or reject the statement), with the review record kept beside the evidence package | **[TO DECIDE]** | Tabel 3.3, H3: decision "accept/ revise/ reject competency statement", artefact "evidence package + review record". Under the alternative above, the H3 pair is the third voice that decides |
| The sheet | one page, treated as a research protocol under Tabel 3.14, not as a new expert instrument | **[TO DECIDE]**, with the promotors | if it is judged a new instrument it goes to the validators |

**How the rating counts towards "kandidat tinjauan" [TO DECIDE].** Tabel 3.14
defines groundedness as a *proportion* of competencies and makes it a condition
of the status. Two readings are possible:

| Reading | What it means | Cost |
|---|---|---|
| **A (recommended): the sample checks the automatic rule** | The share of sampled competencies rated grounded is read by the lower bound of its Wilson 95% interval. **At least 0.80** (130 or more of 150): the automatic check is accepted as the grounding condition for every competency. **0.667 up to 0.80** (112 to 129 of 150): a second sample of 150 is rated and the rule applied once more to the 300. **Below 0.667**: the automatic check is not accepted; no competency rises on it; it is repaired and a fresh sample is rated. A sampled competency rated *not grounded* stays "eksploratif" itself, whatever the share. | 150 judgements by each of two raters |
| B: every competency is rated | Only a competency that both raters judge grounded (or, where they disagree, that the H3 pair accepts) may rise. | two judgements for every competency that could rise (467 in today's engineering run) |

The numbers of reading A (0.80, 0.667, and the counts for 150) are those of the
registered adjudicator rule `d3-acceptance-v1`, reused so that the study has one
convention for "a sample is good enough to trust the automatic step".

A rating round counts only if its agreement is *adequate* by the bands below, or
after its disagreements were settled as row H3 provides.

### Part 3 — the bands for every coefficient in parts 1 and 2

| Observed value | Band | What happens | Status |
|---|---|---|---|
| **0.60** or more | adequate | the ratings are used as they are | **[TO DECIDE]** |
| **0.40** up to 0.60 | moderate | the disagreements are discussed; for groundedness the open items are settled as in Part 2 (row H3); the figure is reported as moderate | **[TO DECIDE]** |
| below **0.40** | low | the rubric or the briefing is revised and a fresh sample is rated; the first figure is still reported | **[TO DECIDE]** |

The bands are read on the observed value, with its interval printed: the samples
are too small for the interval itself to clear a bar.

## 4. Why these values, and what the cited literature does and does not give

- **The proposal's own sources give the coefficients, not the bands.** Cohen
  (1960), Fleiss (1971) and Krippendorff (2019) are in its reference list (lines
  1770, 1781, 1801); no sentence of the proposal states a band.
- **0.60 and 0.40 are the two values the researcher approved for the pilot
  gate**, anchored there on Landis and Koch. Using them here keeps one
  convention in the study. Landis and Koch are not in the proposal's reference
  list (a search of its text finds 0 hits), so the reference must be added if
  the values are kept. **[TO VERIFY by the researcher against the source.]**
- **The stricter alternative** is the pair used in `PREREG_d3_conflict_routing.md`
  from a source the proposal does cite: 0.80 for conclusions and 0.667 for
  tentative ones (Krippendorff). **[TO VERIFY as that registration asks.]**
- **Why PABAK must stand beside kappa.** Groundedness will be heavily one-sided:
  most statements will be rated "yes". Kappa then falls although the raters
  agree. An illustration by arithmetic, not data: two raters, 150 items, both
  "yes" on 138, both "no" on 2, split on 10. They agree on 93% of the items, yet
  Cohen's kappa is 0.25, while PABAK is 0.87. Without PABAK and the shares, such
  a round would be read as "low" for a reason that has nothing to do with the
  raters. PABAK is not named in the proposal (0 hits); it is added as a reading
  aid and the kappa the proposal names is always printed. Which of the two the
  band is read on is therefore a real choice: recommended **[TO DECIDE]** is the
  rule of the pilot gate, PABAK for a two-answer judgement with one answer far
  more frequent, kappa otherwise, both always shown.

## 5. Limits to state in advance

- The reading of the 1–5 sheets as accepted / not accepted and the short
  groundedness sheet both touch material that three validators approved. The
  first is a way of analysing answers and changes no item. The second adds a
  sheet. If the promotors judge either a change of instrument, it goes back to
  the validators, which costs weeks.
- Under the recommendation the researcher is not a rater. If the alternative is
  chosen and she is one of the two, her rating is not independent of the
  development. That is stated with the result; the second rater must be
  outside development.
- If the RPL practitioner and the curriculum expert who rate groundedness also
  sit on the review panel of instrument C, their later review of the same
  competencies is not independent of their rating. Either other people sit on
  the panel, or this is stated with both results.
- Reading A trusts an automatic check on the strength of a sample. A competency
  outside the sample can still be badly grounded; the expert review (sheet C-1,
  item "Pernyataan terpaut pada bukti") is the later, separate check.

## 6. What may and may not change

- This draft may be changed freely until it is registered.
- Once registered, the reading of the scales, the bands and the reading A or B
  do not change after the first rating by a second person exists.
- A rating never raises a competency above what the rest of the contract
  allows: the corpus condition of 2026-12-03 stays, and KKNI plays no part.

## 7. How it will be enforced (to be built after registration; nothing exists yet)

- `competency/rater_agreement.py`: the version name, the bands and the accepted
  scores as named constants, and the calculator (it reuses the kappa and alpha
  code of `gold_standard/iaa.py`).
- A switch in the contract, `candidate_needs_rated_grounding`, **off** by
  default until this draft is registered, and a fact that only a person can set
  (as `StudyFacts.corpus_valid_for_indonesian_claim` is today).
- Rows in `governance/config_registry.py`, then
  `python -m governance.config_registry`.
- Tests (plain scripts): known kappa and alpha values on small hand-made tables;
  TD handled as missing; a one-sided table shows low kappa with high PABAK; the
  band boundaries; with the switch off the contract is unchanged; with it on no
  competency reaches "kandidat tinjauan" without the fact; KKNI still decides
  nothing; the numbers in the code and in the registered document are identical.
- Rating sheets and their results are kept outside `DATA/gold_standard/`.

## 8. Questions for the researcher

1. Which bands apply to agreement between reviewers and between the two
   groundedness raters: 0.60 / 0.40 as in the pilot gate (recommended), or the
   stricter 0.80 / 0.667?
2. Who are the two raters of groundedness: an RPL practitioner and a curriculum
   expert, the two roles the proposal's Tabel 3.3 (row H3) names for unclear
   grounding (recommended), or you and one person outside development? And do
   they rate a sample of 150 that checks the automatic rule (recommended) or
   every competency that could become "kandidat tinjauan"?
3. May the one-page groundedness sheet be used as a research protocol, or do the
   promotors want it sent to the validators as an addition to package C?

---

## Evidence (amend this section only)

2026-12-03 — checked while this draft was written: the quotations of instrument
C are from the text of
`docs/proposal/PDF/proposal_coworking/instruments/C_Paket_Develop_Telaah_Ahli_Delphi_Uji_Pengguna_v3.0.docx`;
a search of that text finds no "kappa"; `competency/contract.py` holds
`min_grounding = 0.80` and `candidate_needs_a_valid_corpus = True` and has no
slot for a rated judgement; the status counts are those of
`DATA/competency/runs/e0_pool_all_v17/report.json` (972 competencies).

2026-12-03, revision after review: the first version did not cite Tabel 3.3 and
proposed the researcher and an outsider as raters, with an unnamed third rater
for disagreements. Row H3 (lines 945–950 of the text extraction) already names
the actors for unclear grounding; the raters and the settling of disagreements
now follow it.

## Approval

| | |
|---|---|
| Values chosen by the researcher | not yet |
| Agreed with the promotors | not yet (an agreement is recorded with its date; no signature is needed, her decision of 2026-12-03) |
| Changes to the recommended values | — |
| Registered as `docs/experiments/PREREG_rater_agreement.md` | not yet |
