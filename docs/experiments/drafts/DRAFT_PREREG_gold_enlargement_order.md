# DRAFT PROPOSAL — NOT REGISTERED — which rule enlarges the gold standard, and in what order

**THIS IS A DRAFT PROPOSAL. NOTHING IN THIS FILE IS REGISTERED, AGREED OR IN FORCE.**

**Status: DRAFT, written by the developer on 2026-12-03 and revised the same day
after review.** No code mirrors it. **The rule itself is the researcher's
decision of 2026-12-03 (evening)**, quoted in section 3; this draft writes it
out so that it can be registered. Every point her decision leaves open is marked
**[TO DECIDE]**, with the developer's recommendation beside it. The two rules
already registered (section 2) stay in force, unchanged, until this draft is
registered.

**Proposed rule name:** `enlargement-v2`.
**Draft (f) of six.** See `README.md` in this folder for the order and the dates.

**Must be registered before:** the first pilot agreement figure is computed. The
simple safe moment is before the first expert saves a pilot sentence. Her words
were "before the pilot is adjudicated"; the size registration is stricter by its
own words, so the stricter reading is used here (section 6).

**Form of the registration.** Her decision is recorded with the words "it
narrows a registered rule (`PREREG_gold_standard_size.md`), so the amendment is
dated and says so" (experiment log, EXP-049, item 7). The house rule allows a registered document to
be amended in its evidence section only (CLAUDE.md §8: "Amend the **evidence**
section, never the registered decision"), and that document voids itself on
"Any change to these numbers made after pilot agreement results are known" (its
§5). Her amendment is therefore carried out in three dated pieces: (1) this
document, registered as `docs/experiments/PREREG_gold_enlargement_order.md`,
saying that it narrows §4 of the size registration and the split registry entry
`ENLARGE_R1`; (2) one dated pointer line in the evidence section (§2) of
`PREREG_gold_standard_size.md`; (3) new entries in
`gold_standard/split_registry.json` beside the frozen ones.

**State of the data on 2026-12-03 (checked, not assumed):**
`DATA/gold_standard/annotations/` and `DATA/gold_standard/iaa/` are empty;
`DATA/gold_standard/splits/` does not exist; `pilot_100` and `practice_10` are
drawn (pool fingerprint `9061b3b07b7d971c`, pool file dated 2026-11-16);
`main_1200` is not drawn; no annotator has saved a sentence. So the rule can
still be registered before any number depends on it.

---

## 1. What the proposal requires

Proposal §3.4.2 (line 1233 of the text extraction):

> "Apabila setelah stratifikasi terdapat salah satu label lima-tag dengan jumlah
> support yang terlalu kecil untuk dievaluasi secara bermakna pada held-out test
> set, jumlah sampel gold standard ditambah sebelum test set dibekukan.
> Penambahan dilakukan berdasarkan aturan yang ditetapkan sebelum benchmark final
> dan didokumentasikan dalam version log."

The same paragraph also says: "Oversampling kategori langka hanya diperbolehkan
pada train/development set, sedangkan held-out test set dipertahankan sedekat
mungkin dengan distribusi alamiah data." So a rare tag cannot be lifted by
picking sentences that contain it for the test part.

The proposal gives no number for "too small" and no size for the enlargement.

## 2. What is already registered, and why a third document is needed

Two rules were registered on the same day, 2026-11-16, and both are still in
force:

| | Where | Trigger | Result |
|---|---|---|---|
| Density rule | `PREREG_gold_standard_size.md` §4 ("single trigger") | span density of the adjudicated pilot **below 1.5** spans per sentence | enlarge once to 2,400 (1,440 / 480 / 480); "**ELSE** the registered 1,200-sentence design stands unchanged" |
| Per-tag rule `ENLARGE_R1` | `gold_standard/split_registry.json`, `split_spec_v1.md` D3 | **any** of the five tags with projected test support **below 120** spans, projected from the adjudicated train+dev, test unopened | enlarge under `ENLARGE_R2`: 60/20/20, capped at 2,400, nested |

They give opposite answers over a wide range, by arithmetic:

- The per-tag rule needs 120 test spans for each of five tags. That is
  5 × 120 = **600** spans on 240 test sentences, **2.5 spans per sentence**, and
  only if the spans were spread evenly over the five tags, which they will not
  be.
- The density rule allows no enlargement at 1.5 spans per sentence or more.
- So for any measured density from 1.5 up to at least 2.5 the density rule says
  the 1,200 design "stands unchanged" and the per-tag rule says: enlarge.
- At the code's own working assumption (`ASSUMED_SPANS_PER_SENTENCE = 1.6`) the
  test part has about 1.6 × 240 = 384 spans, so the per-tag rule fires whatever
  the pilot shows.
- `split_spec_v1.md` (residual limitations) already expects the rarest tag not
  to be cured by the enlargement: "at ~8% prevalence WB needs ~1,500 natural
  test sentences to reach 120 spans", and "WB and probably SS will publish as
  `support_limited: true, claimable: false` even under `CONFIG_B`". As written,
  then, the per-tag rule would double the annotation (3,900 to 7,500 annotation
  passes) because of a tag that the doubling cannot bring to 120.

Only the per-tag idea is in the proposal. Only the density rule calls itself the
single trigger. Neither registered text may be edited to settle this (that would
void it by its own terms), so the order between them has to be a new, dated
registration. The researcher's decision of 2026-12-03 settles the order; this
draft writes it out.

## 3. The rule the researcher chose (`enlargement-v2`)

Her decision, recorded in the experiment log (EXP-049, her answers of
2026-12-03 in the evening, item 7, lines 4081–4086 of
`docs/experiments/EXPERIMENT_LOG.md`):

> "enlarge, once at most, only for a tag the enlargement can lift to 120 test
> spans; a tag too rare for that (probably WORK_BEHAVIOR) is declared
> support-limited in advance and reported as it is."

**The rule in full.**

1. The gold standard is enlarged **at most once**, to **2,400** sentences
   (1,440 train / 480 dev / 480 test), nested, three annotators per sentence.
   This is unchanged from `PREREG_gold_standard_size.md` §4 and `ENLARGE_R2`.
   Sentences already annotated are kept; 1,200 are added, not redrawn; no
   sentence changes its part.
2. **What is counted.** For each of the five tags, its *projected test support*:
   the spans of that tag in adjudicated sentences, scaled to the 240 sentences
   of the test part. A tag is **curable** when its projected test support is
   **60 to 119**: doubling the test part to 480 sentences doubles it, to 120 or
   more. Only a curable tag can cause an enlargement.
3. **Early trigger: the registered density rule, narrowed [TO DECIDE: keep or
   drop, section 4].** When the pilot is adjudicated, its span density is
   computed (all five-tag spans of the adjudicated pilot divided by its 100
   sentences) and each tag is projected from it (its pilot spans × 240 / 100).
   The 2,400 are drawn at once, before the main annotation starts, **only if the
   density is below 1.5 and at least one tag is curable** on this projection. A
   density below 1.5 with no curable tag enlarges nothing; the later trigger
   still applies.
4. **Later trigger: the proposal's per-tag rule, narrowed.** When the main
   1,200 are adjudicated, and before anything is frozen, each tag is projected
   from the adjudicated train and dev parts only (its spans in those 960
   sentences, divided by 4); the test part stays sealed. The gold standard is
   enlarged if at least one tag is curable.
5. **A tag that cannot be cured.** A tag whose projected test support on the
   reading of step 4 is **below 60** never triggers. It is declared
   *support-limited* before the benchmark starts, in the split manifest and in
   every table that shows its score, and reported as it is (her words). If the
   sample was enlarged, the same is done for any tag still under 120 test spans,
   read from the adjudicated train and dev parts of the 2,400.
6. A tag that projects to 120 or more needs nothing.
7. If step 3 enlarged the sample, step 4 is not applied again. No second
   enlargement exists under any reading.
8. An enlargement makes a new gold-standard version (section 5).

| Value | Recommended | Status | Where it comes from |
|---|---|---|---|
| Which rule governs | per tag, and only for a tag the enlargement can lift to 120 | **decided by the researcher, 2026-12-03** | EXP-049, her answers, item 7 |
| A tag too rare to be cured | declared support-limited in advance, reported as it is | **decided by the researcher, 2026-12-03** | as above |
| Cap of the enlarged sample | 2,400, once | registered (unchanged) | `PREREG_gold_standard_size.md` §4, `ENLARGE_R2` |
| Support at which a tag is evaluable | 120 test spans | registered (unchanged) | `ENLARGE_R1`, `MIN_TEST_SUPPORT_SPANS_PER_TAG` |
| Lowest projected support that still triggers | 60 test spans | follows from her decision by arithmetic | 120 × 240 / 480: 60 is the smallest support the one allowed doubling can lift to 120 |
| Pilot density below which the early trigger may fire | 1.5 spans per sentence | registered (unchanged) | `PREREG_gold_standard_size.md` §4 |
| Keep the early trigger, in the narrowed form of step 3 | keep | **[TO DECIDE]** | section 4 |
| Which pilot density the early trigger reads | the adjudicated pilot | **[TO DECIDE]** | section 4 |

**Where the rule departs from the registered texts** (stated so that nobody has
to discover it):

- From `ENLARGE_R1`: that entry fires for *any* tag under 120. Here only a
  curable tag (60 to 119) fires. This is the narrowing her decision names.
- From `PREREG_gold_standard_size.md` §4, in two ways. Below a density of 1.5
  the registered rule always enlarges; here it enlarges only when a tag is also
  curable (a narrowing; if the early trigger is dropped, the density decides
  nothing at all). At 1.5 or more the registered text says the 1,200
  design "stands unchanged"; here the later trigger can still enlarge (a
  widening). The widening is the consequence of making the proposal's per-tag
  rule the one that governs, which is what she chose.

### 3.1 What was weighed before her decision (record only)

Before 2026-12-03 the draft offered three readings. She chose the first. The
other two are kept here as the record of what was weighed; they are not open.

| Reading | What decides | Why it was not chosen |
|---|---|---|
| **Per tag, curable tags only (chosen)** | the proposal's per-tag rule, only for a tag the enlargement can lift to 120 | — |
| Density alone | `PREREG_gold_standard_size.md` §4 as written; the per-tag rule only labels tags | weakest against the proposal's own sentence in section 1 |
| `ENLARGE_R1` as registered | any tag under 120 | doubles the work for a tag that stays under 120 afterwards |

## 4. The two open points, and the developer's recommendation

**Keep the early trigger in the narrowed form of step 3 (recommended), or drop
it [TO DECIDE].**

- *Keep.* It is the registered density rule, narrowed in exactly the way her
  decision says. It decides before the main sample is drawn, so the annotators
  know their full workload before the main annotation (see section 8), and the
  2,400 are drawn as one nested sample.
- *Its price.* The projection rests on 100 sentences. A tag with 40 spans in the
  pilot projects to 96 test spans, but a count of 40 is itself uncertain by
  about ±12.6 (two standard deviations of a Poisson count, 2 × √40), which puts
  the projection anywhere from about 66 to 126 (27.4 × 2.4 and 52.6 × 2.4). The early trigger can therefore
  enlarge for a tag that the main 1,200 would have shown reaching 120 on its own.
- *Drop.* Only the later trigger decides, on 960 sentences: about three times
  more precise (√(960 / 100) ≈ 3.1). Its price: the decision comes after the
  main 1,200 are annotated and adjudicated, so an enlargement means a second
  annotation round months later, with the same three people.

**Which pilot density the early trigger reads [TO DECIDE].** The registered text
(§4) says two things that cannot both hold: "The pilot's first computed output,
before any agreement coefficient, is the **measured span density** of the
adjudicated pilot". Adjudication comes after the agreement report: the validated
guideline B v3.0 §10.4 says "Adjudikasi dilakukan setelah anotasi independen
selesai", and `gold_standard/after_annotation.py` computes the agreement report
in its step 1 and writes the adjudication worksheet in its step 4.

- *Recommended: the adjudicated pilot*, computed after adjudication. Both
  triggers then count the same kind of span (adjudicated labels). The rule is
  registered before any agreement figure exists, so knowing the agreement first
  cannot steer it, and `PREREG_gold_standard_size.md` §2 already says
  "Reliability is over-served by the registered design and is NOT a reason to
  enlarge."
- *The alternative*: the mean, over the three annotators, of each annotator's
  own spans per sentence, which can be computed before any agreement
  coefficient. It and the adjudicated density can fall on different sides of
  1.5, because adjudication removes spans that one annotator added and keeps
  spans that one annotator missed.
- Under the recommendation the raw mean is still printed as the first line of
  the agreement report, for information. It decides nothing.

**What the researcher should expect under her rule.** A tag is curable when it
has between 0.25 and 0.50 spans per sentence (60 / 240 and 120 / 240). With five
tags sharing one to two spans per sentence, at least one tag is likely to sit in
that band, so an enlargement is *probable*, not unlikely. Under both triggers an
enlargement needs a tag that the projection says 2,400 sentences can lift to
120. A projection is not a certainty: the tag may still end a little short of
120 test spans at 480 sentences, and is then reported as support-limited all the
same.

An example by arithmetic, not data: the adjudicated pilot has a density of 1.4,
which projects to 336 test spans, spread as SKILL_HARD 150, TOOL_TECH 125,
KNOWLEDGE 40, SKILL_SOFT 15, WORK_BEHAVIOR 6. No tag is curable, so nothing is
enlarged at the pilot (the registered density rule alone would have doubled the
annotation here). If the main 1,200 show the same, nothing is enlarged at all,
and KNOWLEDGE, SKILL_SOFT and WORK_BEHAVIOR are declared support-limited before
the benchmark. That a tag as central as KNOWLEDGE could end support-limited is a
consequence of her rule that should be seen before it is registered.

**What the literature gives.** The proposal cites SkillSpan as its methodological
comparison (§2, line 482: "Posisi SkillSpan dalam penelitian ini adalah sebagai
pembanding metodologis untuk span-level skill extraction"). The size
registration records SkillSpan's density as 1.08 spans per sentence and this
project's density as unknown until the pilot. No source the proposal cites gives
a minimum support per tag; the 120 is derived in the split registry from the
project's own interval-width convention (`CI_WIDTH_CLAIMABLE = 0.20`), and the
registry itself labels that number "code-origin".

## 5. An enlargement is a new gold-standard version

The proposal freezes the reference data as a version after adjudication (line
977: "Setelah proses adjudication, data acuan dibekukan menjadi versi tertentu";
line 1236: "Hasil adjudication kemudian dibekukan sebagai gold-standard
version") and enlarges "sebelum test set dibekukan" (line 1233). So:

- After the main 1,200 are adjudicated, the later trigger is applied **before**
  anything is frozen and before the test part is sealed.
- If it does not fire, the 1,200 are frozen as the first gold-standard version.
- If it fires, the added 1,200 are drawn, annotated independently by the same
  three annotators, and read by the agreement rule of draft (c) on their own
  annotations, before their adjudication. If the verdict lets the data be
  frozen (MET or MET WITH LIMITS in draft (c)), they are adjudicated and merged,
  and the 2,400 are frozen as a **new gold-standard version**, entered in the
  version log with the reason (which tag triggered, and its projection). If the
  verdict is NOT MET, the added sentences are not merged, the 1,200 are frozen
  as they are, and the tags that triggered are declared support-limited. These
  last two consequences are **[TO DECIDE]**, together with draft (c).
- If the early trigger fired, the main sample is 2,400 sentences from the start;
  draft (c) is read once on all of it, and there is one version.

## 6. What may and may not change

- This draft may be changed freely until it is registered.
- It can only be registered while `PREREG_gold_standard_size.md` §5 still
  allows it. That section voids the size registration on "Any change to these
  numbers made after pilot agreement results are known." The agreement report is
  computed on the independent annotations, before adjudication. So the last safe
  moment is **before the first pilot agreement figure is computed**; the simple
  safe moment is before the first expert saves a pilot sentence.
- Once registered, the rule does not change. If it is ever overridden, the
  override, the reason and who decided are recorded in the evidence section,
  dated.
- The outcome of the reliability gate (draft (c)) never triggers an
  enlargement. `PREREG_gold_standard_size.md` §2 already says so: "Reliability
  is over-served by the registered design and is NOT a reason to enlarge."

## 7. One connected question: may the sentence pool be rebuilt before the main sample is drawn?

Two registered texts speak about this, and they do not say the same thing:

- `PREREG_gold_standard_size.md` §5 voids the registration if the main sample is
  drawn from a pool whose fingerprint differs from the recorded one "without
  recording a new gold-standard version". Read alone, this allows a rebuild if a
  new version is recorded.
- `split_spec_v1.md`, Part 2 ("What must not be built"), item 1, says: "**Do not rebuild
  `sentence_pool.parquet`** before `main_1200` is drawn."

Recommendation **[TO DECIDE]**: draw the main sample from the pool as it stands
(built 2026-11-16, the pool the pilot was drawn from). This contradicts neither
text, and it keeps every posting dated after the pool's build out of the gold
standard, which also keeps draft (b) simple. If the researcher wants the
December 2026 postings in the gold standard, that needs a new version of the
split specification and a new gold-standard version, both recorded before the
pool is rebuilt; the pilot and practice samples must then stay exactly as drawn.

## 8. What the annotators are told: the validated guideline says 1,300 sentences

Package B v3.0, §4 "Anotator Ahli" (line 101 of its text extraction):

> "Anotator dipilih dengan tiga kriteria: (1) memiliki pengalaman yang relevan
> minimal 5 tahun pada bidangnya; (2) bersedia mengikuti sesi kalibrasi,
> menganotasi 1.300 kalimat, dan mengikuti sesi adjudikasi; serta (3) tidak
> terlibat dalam pengembangan model yang dievaluasi."

The same guideline heads §10.3 "Anotasi utama (1.200 kalimat)" (line 392), and
item 1 of Formulir C reads "Seluruh anotator telah menyelesaikan sampel yang
sama, yaitu 1.200 kalimat." (line 608). It mentions no enlargement.

An enlargement asks each annotator for 2,500 sentences (100 pilot and 2,400
main), nearly twice what they are recruited for. Under her rule that is probable
(section 4).

Recommendation **[TO DECIDE, with the promotors]**: tell the annotators at
recruitment "1,300 sentences, and up to 2,500 if a rule registered before the
pilot requires it", and ask the promotors whether that sentence, and the number
on Formulir C, count as a change to the validated instrument. The developer's
reading: the proposal itself provides for an enlargement (line 1233), and what
an annotator is asked to do, and how, is unchanged, so a dated note to the
instrument agreed with the promotors should be enough. If the promotors judge it
a change, the validators are asked before recruitment, which costs weeks. If an
annotator cannot take on the added 1,200, the added sentences cannot be
annotated by the same three people; that risk is raised at recruitment, not
after the trigger has fired.

## 9. How it will be enforced (to be built after registration; nothing exists yet)

- New entries in `gold_standard/split_registry.json`, written through the
  registry's own hashing: the narrowed triggers and their order. The five
  existing entries stay frozen and their content hashes unchanged (a test must
  check that).
- Named constants in `gold_standard/__init__.py` for 60 and 1.5, and a switch
  `enlargement_rule = 'v1' | 'v2'` in the splitter that stays on `'v1'` until
  this draft is registered.
- A function that reads the manifest written by
  `python -m gold_standard.adjudicate finalise` and gives the trigger's verdict.
  The two counts it needs already exist there: `n_sentences` and
  `n_gold_spans_by_tag` (checked in `gold_standard/adjudicate.py`, 2026-12-03).
- The raw mean density, for information only, as the first line of the
  agreement report (`gold_standard/after_annotation.py`). Today no code computes
  any density: a search for "density" in `gold_standard/*.py` finds nothing
  (checked 2026-12-03).
- Rows in `governance/config_registry.py` for both triggers and the cap, then
  `python -m governance.config_registry`.
- Tests (plain scripts): the later trigger fires at a projection of 60 and of
  119, not at 59, not at 120; the early trigger fires at a density of 1.49 with
  a curable tag, not at 1.49 without one, not at 1.50 with one; never a second
  enlargement; switch `'v1'` reproduces today's behaviour; the numbers in the
  code and in the registered document are identical.
- At registration, one dated pointer line is added to the **evidence** part of
  `PREREG_gold_standard_size.md` (its section 2). Its registered sections are
  not touched.

## 10. Questions for the researcher

Her decision of 2026-12-03 settled which rule governs and what happens to a tag
too rare to be cured. Still open:

1. May the pilot already trigger the enlargement (only when its density is below
   1.5 **and** some tag can be lifted to 120; recommended), or should only the
   main 1,200 decide?
2. Can a second 1,200 sentences be paid for, and may the annotators be told at
   recruitment "1,300 sentences, possibly up to 2,500"? Ask the promotors
   whether that changes the validated guideline.
3. Is the main sample drawn from the present pool (recommended), or do you want
   the December postings in it?

---

## Evidence (amend this section only)

2026-12-03 — facts checked while this draft was written:

- Her decision is quoted from `docs/experiments/EXPERIMENT_LOG.md`, EXP-049,
  "The researcher's answers to the six questions (2026-12-03, evening)",
  item 7 (lines 4081–4086).
- The two registered rules and their texts are as quoted in section 2
  (`PREREG_gold_standard_size.md` §4; `gold_standard/split_registry.json`,
  entries `ENLARGE_R1` and `ENLARGE_R2`; `gold_standard/__init__.py`:
  `MIN_TEST_SUPPORT_SPANS_PER_TAG = 120`, `ENLARGE_MAX_GOLD_N = 2400`,
  `ASSUMED_SPANS_PER_SENTENCE = 1.6`).
- The registered §4 of `PREREG_gold_standard_size.md` calls the density "The
  pilot's first computed output, before any agreement coefficient" and reads it
  on "the adjudicated pilot". The two cannot both hold, because adjudication
  follows the agreement report (guideline B v3.0 §10.4;
  `gold_standard/after_annotation.py`, steps 1 and 4). Section 4 of this draft
  resolves it for the new rule; the registered text is not changed.
- `gold_standard/adjudicate.py` (`finalise`) writes `n_sentences` and
  `n_gold_spans_by_tag` into the manifest of an adjudicated split.
- The pilot and the main sample are drawn by the same procedure
  (`gold_standard/sample.py`: the same stratum quotas, language minimum and
  borderline share), so a projection from the pilot carries noise but no design
  difference.
- Guideline B v3.0 text extraction: §4 criterion (2) on line 101, §10.3 heading
  on line 392, Formulir C item 1 on line 608.
- The two records quote different learning-curve evidence. The split registry
  (`CONFIG_B`, `ENLARGE_R2`) and `split_spec_v1.md` D3 give the first, two-seed
  run: +0.045 from 720 to 1,440, +0.0035 from 1,440 to 2,880, seed spread 0.030.
  `PREREG_gold_standard_size.md` §2 was amended the same day to three seeds:
  +0.044, +0.011, spread 0.034, and a 4,800 point at 0.536. The conclusion (one
  doubling at most) is the same in both.
- Every entry of the split registry records `registered_git_commit`
  `40fa4297…`. That commit no longer exists in the repository
  (`git cat-file -t` fails; all commit ids changed in the history rewrite of
  2026-11-17). The `content_sha256` values still protect the entries.
- Neither enlargement rule, the 120, nor the 2,400 cap has a row in
  `governance/config_registry.py` today.

## Approval

| | |
|---|---|
| Rule chosen by the researcher | yes, 2026-12-03 (evening): per tag, curable tags only, once at most; a tag too rare declared support-limited in advance (EXP-049, item 7) |
| Open points answered (early trigger; which pilot density; payment and recruitment; pool) | not yet |
| Agreed with the promotors | not yet (an agreement is recorded with its date; no signature is needed, her decision of 2026-12-03) |
| Registered as `docs/experiments/PREREG_gold_enlargement_order.md`, with the pointer line in `PREREG_gold_standard_size.md` §2 | not yet |
