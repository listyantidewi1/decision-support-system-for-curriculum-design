# DRAFT PROPOSALS — six rules the proposal promises to fix in advance

**EVERY FILE IN THIS FOLDER IS A DRAFT PROPOSAL. NOTHING HERE IS IN FORCE.**
(The three registered rules below now have enforcement code, EXP-058; it follows
the registrations, not these drafts. The seventh draft, added 2026-12-04, has
code that computes its starting values beside the default order and never
changes that order, EXP-059.)

**Registered on 2026-12-03 (evening), from drafts (f), (c) and (b) with the
researcher's answers:** `../PREREG_gold_enlargement_order.md`
(`enlargement-v2`), `../PREREG_gate2_reliability.md` (`main-gate-v1`) and
`../PREREG_temporal_holdback.md` (`holdback-v1`). Those three drafts stay here
unchanged as the record of what was proposed and weighed; the registrations
govern. Drafts (a), (d) and (e) are still drafts.

**Registered on 2026-12-13 from an eighth draft** (`DRAFT_PREREG_minimum_stability.md`,
written that day at the researcher's request and approved by her as drafted):
`../PREREG_minimum_stability.md` (`minimum-stability-v1`). The draft stays here unchanged.

**An idea, not a registration draft** (`DRAFT_IDEA_llm_cost_production_labelling.md`,
2026-12-13, written by the manuscript session at her word "draft this as an idea"): how to
keep the LLM cost down without shrinking the corpus (production labelling by the
configuration the E0–E6 comparison selects, the full ensemble on a stratified sample only).
It would need a dated deviation note for proposal §3.4.3. NOT decided; nothing in the code,
the run plan or the configuration follows it.

**A draft for a conference paper** (`DRAFT_PREREG_statement_rating.md`, `statement-rating-v1`,
2026-12-16, written by the manuscript session after her "go for it" and "yes" of that day): the
blind expert rating of written competency statements in three conditions (rule, writer's first
answer, full method) on the engineering run `e0_pool_all_v19`. It is about the writing method,
not about labour-market results. Must be registered before the first rating form is opened.
NOT registered.

Written by the developer on 2026-12-03, after the check of the build against
the approved proposal (experiment log, EXP-051) found six places where the
proposal says a rule or a value is "ditetapkan dahulu" or "a priori" and none
exists yet. Each draft proposes that rule. Every value that is the researcher's
or the promotors' to set is marked **[TO DECIDE]**, with the developer's
recommended value and its reason beside it.

The registered rules of this study stay where they are and are not changed by
this folder: `../PREREG_pilot_gate.md`, `../PREREG_gold_standard_size.md`,
`../PREREG_test_scoring_rule.md`, `../PREREG_d3_conflict_routing.md` and
`../split_spec_v1.md`.

A registration is only worth something if it is dated **before** the data it
governs exist. On 2026-12-03 none of those data exist: no annotation, no
agreement figure, no split, no model score against a gold standard, no posting
dated December 2026 or later. All six can still be registered in time.

---

## The six drafts

| | File | Rule name | What it fixes |
|---|---|---|---|
| (a) | `DRAFT_PREREG_configuration_selection.md` | `selection-v1` | how the best extraction condition and the best pipeline are chosen: who may be chosen, what is removed as dominated, the weights and scales of the decision matrix, a tie, the receipt |
| (b) | `DRAFT_PREREG_temporal_holdback.md` | `holdback-v1` | the dates of the time window that no development may read, and its single opening |
| (c) | `DRAFT_PREREG_gate2_reliability.md` | `main-gate-v1` | the agreement the three annotators must reach on the main 1,200 for Gate 2 |
| (d) | `DRAFT_PREREG_min_f1_per_tag.md` | `min-f1-v1` | the minimum F1 per tag, what happens to a tag below it, and how "Model terpilih ≥ baseline terbaik" is read |
| (e) | `DRAFT_PREREG_rater_agreement.md` | `rater-agreement-v1` | how agreement between expert reviewers is read, and the two-rater judgement of groundedness that "kandidat tinjauan" needs |
| (g) | `PREREG_priority_score_DRAFT.md` (2026-12-04) | `classes-v1`, `class-priority-v1`, `ranking-ablation-v1` | the competency classes, the seven-component priority score of §3.6.5 (form, weights, bases, missing-component rule, ties), the K values, NDCG gain and P@K cut against sheet C-4, and the rule that no weight is tuned on C-4; 17 questions, plus the proposed rows for `docs/IMPLEMENTATION_PLAN.md` in Appendix A |
| (f) | `DRAFT_PREREG_gold_enlargement_order.md` | `enlargement-v2` | the enlargement rule the researcher chose on 2026-12-03 (per tag, only for a tag the enlargement can lift to 120 test spans), written out against the two registered rules, with the points she has not yet settled |
| (h) | `DRAFT_PREREG_taxonomy_holdback.md` (2026-12-11) | `taxonomy-holdback-v1` | the three measures of the taxonomy (alias coverage, concepts the release lacks, emerging concepts that last) computed at the single opening of `holdback-v1`; **registered 2026-12-11** as `../PREREG_taxonomy_holdback.md` with her answers (yes to all four; EXP-069); this draft stays as the record |

## The order, and by when

All six must be registered **before the first score of any model against the
gold standard**, which the proposal's schedule puts in month 5 (Tabel 3.15:
"Eksperimen E0–E6 dan D1–D3", months 5–6). Month 1 is October 2026, so month 5
is February 2027. Some must be earlier, because their data come earlier:

| Order | Draft | Must be registered before | In the calendar |
|---|---|---|---|
| 1 | **(f)** enlargement | the first pilot agreement figure is computed. That comes before the pilot is adjudicated; the simple safe moment is before the first expert saves a pilot sentence | before the pilot starts (Tabel 3.15 puts the pilot in months 3–4, December 2026 to January 2027) |
| 2 | **(c)** Gate 2 | the first pilot agreement figure is computed, as (f); the simple safe moment is before the first expert saves a pilot sentence | before the pilot starts, together with (f) |
| 3 | **(b)** hold-back | the first posting dated inside the held-back window is collected | **before 1 January 2027** with the recommended dates; before the next collection round of December 2026 if the window is to start on 1 December |
| 4 | **(d)** minimum F1 | the first model score on the dev part exists | by month 5, February 2027 |
| 5 | **(a)** selection | the first model score on the dev part exists; it uses (d) in its first step and the windows of (b) | by month 5, February 2027, together with (d) |
| 6 | **(e)** rater agreement | the first rating by a second person of any system output | with (a), if the small blind rating before the choice is chosen; otherwise before the expert review of months 8–9 |

Why (f) and (c) come first, before any pilot agreement figure exists:

- **(f):** the size registration voids itself on "Any change to these numbers
  made after pilot agreement results are known" (`PREREG_gold_standard_size.md`
  §5), and the agreement report is computed before adjudication. So the
  researcher's words, "before the pilot is adjudicated", are met only by the
  stricter date.
- **(c):** the pilot is annotated by the same three annotators under the same
  guideline, which is then frozen, so its agreement predicts the main figure
  closely. Choosing the main bar with that number in hand would make it a
  post-hoc choice: "If the bar for "good enough" is chosen after the pilot
  numbers are known, it is no longer a bar" (`PREREG_pilot_gate.md` §1). The
  proposal asks for decision rules "ditetapkan sebelum analisis (a priori)"
  (line 1367).

## The questions the researcher must answer

One or two per draft, in plain words. Each draft repeats them in its section
"Questions for the researcher" and adds, where there are any, smaller ones.

**(f) Enlargement — answer first.** You already decided the rule on 2026-12-03:
enlarge once at most, and only for a tag that the enlargement can lift to 120
test spans; a tag too rare for that is declared support-limited in advance. The
draft writes this out. Two of its points are still open:
1. **May the pilot trigger the enlargement early?** The registered rule enlarges
   at once when the pilot shows fewer than 1.5 marked phrases per sentence. Under
   your decision that early trigger fires only if, in addition, the pilot shows a
   tag that 2,400 sentences can lift to 120 (recommended). Or should only the
   main 1,200 decide? The early reading lets the annotators know their full
   workload before the main annotation; it rests on 100 sentences, so it can
   enlarge when the main sample would have shown no need.
2. **Can a second 1,200 sentences be paid for, and may the annotators be told at
   recruitment "1,300 sentences, possibly up to 2,500"?** The validated
   guideline recruits them for 1,300; ask the promotors whether that sentence
   changes the instrument. Under your rule an enlargement is likely.

**(c) Gate 2 — answer with (f), before the pilot starts.**
1. Two numbers, chosen knowingly. **Below which agreement does the work stop**
   (Gate 2 not met): 0.40 (recommended)? **Below which does the work go on but
   with every affected result marked "reliability-limited"**: 0.60
   (recommended) or the stricter 0.667? Both are read on the lower end of the
   95% interval (recommended) or on the observed value. Under the
   recommendation, the line that stops the work is 0.40, not 0.60.
2. If the agreement lands between the two numbers, does Gate 2 count as met,
   with the data frozen as "met with limits" (recommended), or is the middle
   band a failure that needs the weakest batch annotated again first?

**(b) Held-back window — by 31 December 2026.**
1. Which dates are kept away from all development: 1 January to 30 June 2027
   (recommended), or 1 December 2026 to 31 May 2027?
2. Do you accept that for those six months the newest postings are collected and
   counted but appear in no profile, draft or dashboard until one opening in
   July 2027?

**(d) Minimum F1 per tag.**
1. What is the lowest strict F1 a tag may have before its results are labelled
   exploratory: 0.30 (recommended), 0.40, or a share of the experts' own
   agreement on that tag?
2. If the hard-skill tag itself stays below it, are competencies only barred
   from "siap ditelaah formal" (recommended, as Tabel 3.8 reads), or do they all
   stay "eksploratif"?

**(a) Choice of configuration.**
1. Who sets the weights of the decision matrix: the two promotors, or the
   promotors with two or three experts, as the proposal's "bersama pembimbing
   dan ahli" says? The draft gives starting weights for them to change.
2. Is expert acceptance measured before the choice, by a small blind rating of
   the remaining pipelines (recommended), or only afterwards?

**(e) Agreement between raters.**
1. Which bands apply to agreement between reviewers and between the two raters
   of groundedness: 0.60 / 0.40 as in the pilot gate (recommended), or the
   stricter 0.80 / 0.667?
2. Who are the two raters of groundedness: an RPL practitioner and a curriculum
   expert, the two people the proposal's Tabel 3.3 (row H3) names for unclear
   grounding (recommended), or you and one person outside development? And do
   they rate a sample of 150 that checks the automatic rule (recommended), or
   every competency that could become "kandidat tinjauan"?

## How a draft becomes a registration

1. The researcher answers its questions and sets every [TO DECIDE] value; where
   the proposal says so (the weights of (a)), with the promotors and experts.
   The agreement is recorded with its date. No signature is needed (her decision
   of 2026-12-03). For (f) she has already chosen the rule; only its open points
   remain.
2. The draft is rewritten as `docs/experiments/PREREG_<topic>.md` with the
   status line "REGISTERED <date>", the state of the data on that date, and the
   approval table filled in. The draft file stays here as the record of what
   was proposed.
3. The code named in the draft's section "How it will be enforced" is built,
   with a test that keeps the numbers in the code and in the document identical,
   and with rows in `governance/config_registry.py`
   (then `python -m governance.config_registry`).
4. The registration is entered in the experiment log and the hand-over document
   by the lead.

Until step 2 a draft binds nothing, and every switch a draft names stays off.

## How the proposal is quoted

Quotations are copied from the plain-text extraction of the approved proposal
(`docs/proposal/PDF/proposal_coworking/Proposal_Disertasi_04102026_4D_final.docx`)
that was made for the check of 2026-12-03: 1,860 lines, one paragraph or table
cell per line, SHA-256 beginning `b47baf9d8cdc20da`. "Line 1095" means line
1,095 of that file as `grep -n` counts it. Older documents of this project cite
the same sentences from an earlier extraction with other numbers ("PROP:1431"
is line 1233 here; "PROP:1264" is line 1095 here).

Quotations of the instruments are from the text of the validated v3.0 files in
`docs/proposal/PDF/proposal_coworking/instruments/`, cited by section; where a
line is given (draft (f), section 8), it is the line of the text extraction of
guideline B v3.0 made for the same check (631 lines).

## Checked against what is already registered

| Text checked against | Draft | Result |
|---|---|---|
| `PREREG_gold_standard_size.md` §4 (density below 1.5: once to 2,400; "ELSE … stands unchanged") and `ENLARGE_R1` (any tag under 120 test spans) | (f) | The two registered rules contradict each other for any density from 1.5 to 2.5. The rule she chose departs from **both** in stated places (draft section 3): it narrows `ENLARGE_R1` and the density trigger, and its per-tag trigger can enlarge where the density rule alone would not. It is admissible only as a new registration made before pilot agreement results are known. Until then both old rules stand as written |
| The researcher's decision of 2026-12-03 on enlargement (EXP-049, item 7: "enlarge, once at most, only for a tag the enlargement can lift to 120 test spans") | (f) | Written out as the rule; the reading options are kept only as a record. The registered density rule's early trigger is kept only in a narrowed form that also needs a curable tag, so no trigger enlarges unless some tag's projection says the enlargement can lift it to 120 (keeping the early trigger at all is still her choice). The amendment the log asks for ("it narrows a registered rule (`PREREG_gold_standard_size.md`), so the amendment is dated and says so") is carried out as a new registration plus a dated pointer in the evidence section of `PREREG_gold_standard_size.md`, because registered decisions are never edited |
| `PREREG_gold_standard_size.md` §4: the density is "The pilot's first computed output, before any agreement coefficient" and is read on "the adjudicated pilot" | (f) | The two cannot both hold, because adjudication follows the agreement report. The draft names the density it reads (the adjudicated pilot, recommended) and leaves the registered text as it is |
| Guideline B v3.0 §4 (annotators recruited to annotate "1.300 kalimat") and Formulir C item 1 ("1.200 kalimat") | (f) | An enlargement asks 2,500 sentences of each annotator. Not changed by the draft; raised as a question for the promotors (draft section 8) |
| Proposal line 822 (Gerbang 2 met when reliability "memenuhi ambang") | (c) | The draft now says that MET WITH LIMITS counts as Gerbang 2 met, so the "ambang" is the lower line (0.40 on the lower bound), and asks for the two lines separately |
| `PREREG_pilot_gate.md` §1 ("If the bar for "good enough" is chosen after the pilot numbers are known, it is no longer a bar") and proposal line 1367 ("a priori") | (c) | Deadline moved to before the first pilot agreement figure |
| Proposal lines 977, 1233 and 1236 (freeze after adjudication; enlarge before the test is frozen) | (c), (f) | An added 1,200 is read by the Gate 2 rule on its own before it is adjudicated and merged; the 2,400 are a new gold-standard version |
| `PREREG_gold_standard_size.md` §5 and `split_spec_v1.md` Part 2 item 1 (do not rebuild the sentence pool before the main sample is drawn) | (f) | The design note proposed allowing a rebuild with a recorded version. The draft recommends **no rebuild**, which contradicts neither text |
| `PREREG_gold_standard_size.md` §2 ("Reliability … is NOT a reason to enlarge") | (c), (f) | Kept: no outcome of Gate 2 enlarges the sample |
| `PREREG_pilot_gate.md` §3–4 | (c) | The pilot rule is untouched. The main rule has its own name, reads the same three measures, and reads them by the lower bound of the interval |
| Guideline B v3.0 §10.7 ("tidak ada penilaian yang kosong") | (c) | The design note proposed reading the gate at 98% complete; the draft recommends 100%, as the validated guideline requires before the data are fixed |
| `PREREG_test_scoring_rule.md` (strict micro span-F1 is primary; one opening per configuration) | (d), (a) | The floor is read on the primary strict figure and on the per-tag figures of the same single opening |
| `PREREG_gold_standard_size.md` §3 (conditions compared as paired differences on the sealed test items) against the proposal's "test set … hanya dibuka satu kali untuk konfigurasi terpilih" | (a) | A tension between the proposal's wording and a registered rule. Draft (a) section 3.7 proposes a reading (receipt first, then each frozen configuration scored once) and asks the researcher |
| `split_spec_v1.md` §6.9 (temporal regime of the annotated sample) and Part 2 item 15 (regimes are never pooled) | (b), (a) | Different level; both stand. Robustness figures are not a dimension of the decision matrix |
| `PREREG_d3_conflict_routing.md` | (e) | Unchanged. Its convention (150 items, lower bound of the Wilson interval, 0.80 / 0.667) is reused for the groundedness sample |
| Tabel 3.8 of the proposal and the researcher's decision of 2026-12-03 (statuses follow Tabel 3.8; nothing is "kandidat tinjauan" until she declares the corpus valid) | (d), (e) | Kept. Draft (d) recommends the consequence Tabel 3.8 itself names; the design note's stricter one is given as the alternative |
| Instrument C v3.0 (validated) | (e) | No item is changed. Reading scores 4–5 as accepted matches the instrument's own Delphi criterion. The one-page groundedness sheet is new and is a question for the promotors |
| Proposal Tabel 3.3, row H3 (unclear grounding goes to "praktisi RPL + ahli kurikulum") | (e) | The recommended raters of groundedness are those two roles, and a disagreement is settled as H3 provides |
| Proposal lines 920 and 822 (D1, D2 and D3 are compared and one is chosen) | (a) | Section 3.9 adds the choice among D1–D3, with the proposal's grounds (classification quality, auditability). `PREREG_d3_conflict_routing.md` registers only where a D3 conflict goes and is unaffected |
| Proposal line 978 (the domain-adapted encoder is also a "baseline"; the main candidate must prove itself "terhadap baseline lain") | (d) | The baseline set is now a choice (E0, E1 and E2 recommended), and the case where the chosen configuration is itself a baseline is stated |
| The researcher's decision of 2026-12-03: separate Indonesian figures, no minimum (`competency/strata.py`) | (b) | No minimum for the held-back Indonesian figure; the existing per-window floor on all postings (200) is the only volume condition |

## To verify before anything here is cited in the dissertation

- **Landis and Koch (1977)**, the source of the 0.60 / 0.40 bands used in the
  registered pilot gate and proposed in (c) and (e), is **not in the approved
  proposal's reference list** (0 hits in its text). Neither is PABAK.
- **Krippendorff's 0.80 / 0.667**, quoted here from
  `PREREG_d3_conflict_routing.md`, which itself asks for the citation to be
  verified.
- **SkillSpan's figures** (token-level kappa 0.70–0.75; published F1
  0.577–0.648; 1.08 spans per sentence), quoted here from the registered
  documents, not from the paper.
- No weight, scale or tie rule in (a) has a source in the literature the
  proposal cites; the proposal assigns the weights to the promotors and experts.
