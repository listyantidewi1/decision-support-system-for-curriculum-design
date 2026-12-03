# DRAFT PROPOSAL — NOT REGISTERED — the minimum F1 per tag, and the comparison with the best baseline

**THIS IS A DRAFT PROPOSAL. NOTHING IN THIS FILE IS REGISTERED, AGREED OR IN FORCE.**

**Status: DRAFT, written by the developer on 2026-12-03 for the researcher and
the promotors to decide.** No code mirrors it. Every value marked
**[TO DECIDE]** is theirs to set; the value printed beside it is the developer's
recommendation only.

**Proposed rule name:** `min-f1-v1`.
**Draft (d) of six.** See `README.md` in this folder for the order and the dates.

**Must be registered before:** the first score of any model against the gold
standard exists, on the dev part or anywhere else (month 5 of the proposal's
schedule, February 2027).

**State of the data on 2026-12-03 (checked):** no gold standard exists; no split
directory exists; the sealed test has never been opened; every F1 printed in
this project so far comes from synthetic sentences, the guideline conformance
set or SkillSpan and is not a result.

---

## 1. What the proposal requires

Proposal §3.6 (line 1367 of the text extraction): every layer of evaluation
states "(4) ambang keberhasilan atau aturan keputusan yang ditetapkan sebelum
analisis (a priori)".

Tabel 3.14 of the proposal, three rows (lines 1385–1396):

| Metrik | Ambang / aturan keputusan |
|---|---|
| "Strict span-F1" | "Model terpilih ≥ baseline terbaik" |
| "Partial span-F1" | "Dilaporkan berdampingan dengan strict" |
| "Macro-F1 per tag" | "Tidak ada tag < ambang minimum" |

Proposal §3.8 (line 1479): "Kedua, model ekstraksi menunjukkan kinerja yang
memadai dibanding baseline dan kesalahannya dianalisis."

Proposal §3.6.2 (line 1451): "selisih F1 tidak ditafsirkan langsung sebagai
keunggulan, melainkan diuji ketidakpastiannya (misalnya melalui selang
kepercayaan bootstrap dan uji berpasangan McNemar)."

The proposal names a minimum per tag and a comparison with the best baseline.
It gives **no number** for the minimum and does not say how "≥" is read when the
difference is inside the noise. Those two things are what this draft proposes.

## 2. What is already registered and stays unchanged

- `PREREG_test_scoring_rule.md`: the primary metric is strict micro span-F1
  (exact span and tag, over all sealed test sentences); the challenge-neutral
  figure is secondary and is always reported with it; the primary may not be
  switched afterwards. The test is opened once per configuration, with a
  receipt.
- `PREREG_gold_standard_size.md` §3: comparisons are "paired differences on the
  identical sealed test items, with a paired bootstrap confidence interval on
  the difference"; overlap of two separate intervals is not a test.
- `gold_standard/split_registry.json` (`ENLARGE_R1`): a tag needs 120 test spans
  to be evaluated; `gold_standard/seal.py` already lists tags below that as
  support-limited.

This draft adds a floor and a reading of "≥". It changes none of the above: the
floor is read on the **primary strict** figure, never on the challenge-neutral
one, and the test reading uses the per-tag figures of the same single opening,
not a second one.

## 3. The proposed rule (`min-f1-v1`)

**Part 1 — the floor per tag.**

| Value | Recommended | Status | Why |
|---|---|---|---|
| Metric the floor is read on | strict span-F1 of each of the five tags, under the registered matching rule | **[TO DECIDE]** | it is the registered primary metric; overlap F1 is printed beside it, as Tabel 3.14 asks, and does not decide |
| Floor | **0.30** for every tag | **[TO DECIDE]** | section 4 |
| One floor for all tags, or one per tag | one for all | **[TO DECIDE]** | a floor per tag would have to be invented five times; the tags' different difficulty is reported, not negotiated |
| Read on the dev part | as a condition for entering the choice of configuration (draft (a), step 1) | **[TO DECIDE]** | Tabel 3.14: "Tidak ada tag < ambang minimum" |
| Read on the sealed test | once, for confirmation, from the single opening | **[TO DECIDE]** | |
| "Met" | the observed F1 is at or above the floor | **[TO DECIDE]** | |
| "Established" | the lower bound of the 95% bootstrap interval is at or above the floor | **[TO DECIDE]** | the same style as the adjudicator rule the promotor agreed (`d3-acceptance-v1`) |
| Support-limited tag | fewer than 120 gold spans of that tag in the part being read: it can be *met*, never *established* | registered number, new use | `ENLARGE_R1`; draft (f) |

**The floor is never lowered.** If no configuration reaches it for some tag on
the dev part, that tag is declared *below the floor* for this study, the
condition is dropped for that tag only (it can no longer separate the
configurations), and the consequences below apply whichever configuration is
chosen.

**Consequences for a tag that is below the floor** (on dev for every
configuration, or on test for the chosen one):

| Tag | Consequence | Status |
|---|---|---|
| TOOL_TECH, KNOWLEDGE, SKILL_SOFT, WORK_BEHAVIOR | every list built from that tag (the tools, knowledge terms, soft skills or work behaviours shown beside a competency) is labelled exploratory in every profile | **[TO DECIDE]** |
| SKILL_HARD, the tag competencies are built from | **recommended:** no competency may reach "siap ditelaah formal". **Stricter alternative** (the design note's): no competency may rise above "eksploratif" | **[TO DECIDE]** |

The recommended reading follows Tabel 3.8 of the proposal, which the researcher
decided on 2026-12-03 to follow for statuses: passing the audit of extraction
is a condition of "Siap ditelaah formal" ("Lolos audit korpus, ekstraksi,
grounding, pemetaan, validasi ahli/Delphi, serta stabilitas hasil", line 1132),
while "Kandidat tinjauan" asks for "Korpus valid, evidence package lengkap,
cluster koheren, grounding memadai, dan tidak ada klaim tanpa bukti" (line
1128). The stricter
alternative is defensible too: at a strict F1 below 0.30 most extracted phrases
are not exactly what an expert would mark, and the competencies rest on them.

**Part 2 — "Model terpilih ≥ baseline terbaik".**

| Value | Recommended | Status | Why |
|---|---|---|---|
| The baselines | **E0, E1 and E2** | **[TO DECIDE]** | see below |
| "The best baseline" | the baseline with the highest strict micro span-F1 **on the dev part** | **[TO DECIDE]** | fixed before the test is opened, so the comparison partner cannot be picked afterwards |
| When the chosen configuration is itself a baseline | it is compared with the best of the **other** baselines, chosen on dev in the same way; the dissertation states that a baseline was chosen | **[TO DECIDE]** | without this the criterion compares a configuration with itself and is met by definition |
| How "≥" is read | *not reliably worse*: the 95% paired-bootstrap interval of (chosen − best baseline) on the sealed test does not lie wholly below zero | **[TO DECIDE]** | section 4 |
| Always printed | the plain difference, its interval, and both F1 values | — | |

**Which conditions are the baselines.** The proposal uses the word in two
places, and they do not name the same set:

- Tabel 3.6 calls E0 "baseline paling transparan dan berbiaya rendah" and E1
  "baseline supervised utama" (lines 1051, 1054).
- Line 978 also positions the domain-adapted encoder as a baseline, and makes
  the main candidate prove itself against every other approach: "JobBERT atau
  encoder sejenis diposisikan sebagai baseline domain-adapted encoder untuk
  sequence labeling. … Pendekatan retrieval-verified schema-constrained LLM
  menjadi kandidat pipeline utama, tetapi statusnya tetap harus dibuktikan
  melalui perbandingan empiris terhadap baseline lain." In Tabel 3.6 the
  domain-adapted encoder is E2, "Multilingual encoder + domain-adaptive
  pretraining" (line 1056).

| Option | Baselines | What it does to the criterion |
|---|---|---|
| **Recommended** | E0, E1 and E2: every condition the proposal calls a baseline somewhere | the criterion cannot be made easier by leaving out a stronger encoder |
| E0 and E1 only | the two Tabel 3.6 names "baseline" | easier to meet if E2 is the strongest of the three |
| Every condition other than the chosen one | the widest reading of "baseline lain" (line 978) | the chosen configuration must not be reliably worse than any other condition; strictest, and it turns criterion 2 of §3.8 into a second choice of the best configuration on test, which the choice on dev (draft (a)) is meant to make |

If the interval lies wholly below zero, the criterion is **not met** and is
reported as not met; the choice of configuration (made on dev by the rule of
draft (a)) is not revised after the test has been seen.

## 4. Why these values, and what the cited literature does and does not give

**The floor.** No source the proposal cites is quoted there for a minimum F1 per
tag, and a search of the proposal's text finds no F1 value stated for any
system. The recommendation
rests on the project's own registered evidence:

- `PREREG_gold_standard_size.md` §2 measured a learning curve on SkillSpan, the
  corpus the proposal takes as its methodological comparison (line 482): exact-
  match F1 of **0.424** at 720 training sentences, the size of this study's
  training part. The same section records that the phrasal type trails the
  concrete one at every size, by 0.181 at 180 sentences and 0.087 at 4,800.
- So about 0.30 is what a working model should still reach on its hardest tag
  with 720 training sentences. It is a floor, not the target. The target in
  Tabel 3.14 is the comparison with the best baseline.
- Below 0.30, roughly two of three spans are not exactly right; counts built on
  such a tag cannot carry a recommendation.
- The same registration (§6) warns that its absolute levels "sit below published
  SkillSpan (0.577–0.648) by design and are not claimed as attainable targets".
  The floor is therefore set from the shape of the curve, with that warning
  attached. **[TO VERIFY by the researcher: the published SkillSpan figures,
  before they are cited.]**

Alternatives to weigh with the promotors: **0.40** (stricter; close to the
overall 0.424 the learning curve reached at 720 sentences, so a hard tag would
probably miss it); or a floor tied to the experts themselves, for example 60% of the
annotators' own pairwise strict F1 for that tag. The second is attractive
because it asks no model to beat a number the humans did not reach, but it
cannot be given as a number today and it makes the floor depend on data; if it
is chosen, the *formula* is what is registered.

**"Not reliably worse".** With 240 test sentences, `split_spec_v1.md` (residual
limitations) states that "nothing below 0.05 F1 is claimable". A literal "≥"
would let a difference of 0.01 in either direction decide criterion 2 of §3.8 by
chance. The proposal itself says a difference in F1 is not read directly but
tested (line 1451), names the paired bootstrap in Tabel 3.7 (line 1092:
"paired bootstrap confidence interval dan/atau McNemar untuk prediksi
berpasangan yang sesuai"), and the paired bootstrap is already the registered
comparison (`PREREG_gold_standard_size.md` §3).

## 5. Limits to state in advance

- The dev part has 240 sentences. Most tags will have fewer than 120 spans
  there, so the floor decides who enters the choice of configuration on a noisy
  figure: at 60 spans and an F1 near 0.30 the 95% interval is roughly ±0.12
  (binomial approximation). This is why "met" and "established" are kept apart,
  and why a support-limited tag can never be "established".
- The values may turn out not to be reached. SKILL_HARD may stay below 0.30
  strict with 720 training sentences. The registered consequence is then what
  the dissertation reports. The promotors should see the consequences in
  section 3, not only the number, before they agree.
- A tag that draft (c) flags as *reliability-limited* (the annotators themselves
  agreed poorly on it) keeps that flag beside its F1; a floor "met" on such a
  tag is reported with both labels.

## 6. What may and may not change

- This draft may be changed freely until it is registered.
- Once registered, the floor, the metric it is read on and the reading of "≥" do
  not change after the first model score against the gold standard exists.
- The floor cannot be passed as an argument at scoring time.

## 7. How it will be enforced (to be built after registration; nothing exists yet)

- `gold_standard/floors.py`: the version name, the floor as a named constant,
  and `floor_verdict(per_tag)`.
- `gold_standard/seal.py` writes the floor verdict and the baseline comparison
  into the single-open receipt; `fivetag/benchmark.py` carries an eligibility
  column for draft (a).
- Rows in `governance/config_registry.py`, then
  `python -m governance.config_registry`.
- Tests (plain scripts): verdicts at 0.30 and 0.2999; the support-limited flag
  at 119 and 120 spans; "established" needs the lower bound; the receipt carries
  the verdict; the numbers in the code and in the registered document are
  identical.

## 8. Questions for the researcher

1. What is the lowest strict F1 a tag may have before its results are labelled
   exploratory: 0.30 (recommended), 0.40, or a share of the experts' own
   agreement on that tag?
2. If the hard-skill tag itself stays below that floor, are competencies only
   barred from "siap ditelaah formal" (recommended, as Tabel 3.8 reads), or do
   they all stay "eksploratif"?
3. Is "the chosen model is at least as good as the best baseline" read as "not
   reliably worse" (recommended), or by the plain numbers? And which conditions
   are the baselines: E0, E1 and E2 (recommended), only E0 and E1, or every
   other condition?

---

## Evidence (amend this section only)

2026-12-03 — checked while this draft was written: `gold_standard/seal.py`
publishes `support_limited_tags` and holds no F1 floor; `fivetag/benchmark.py`
has no eligibility column; the learning-curve figures quoted in section 4 are
those of `PREREG_gold_standard_size.md` §2 as amended on 2026-11-16.

2026-12-03, revision after review: the first version gave "E0 and E1, from the
proposal" as the baselines, without a [TO DECIDE] mark. Line 978 of the
proposal also calls the domain-adapted encoder a baseline, so the set is now a
choice, with E0, E1 and E2 recommended, and the case where the chosen
configuration is itself a baseline is stated.

## Approval

| | |
|---|---|
| Values chosen by the researcher | not yet |
| Agreed with the promotors | not yet (an agreement is recorded with its date; no signature is needed, her decision of 2026-12-03) |
| Changes to the recommended values | — |
| Registered as `docs/experiments/PREREG_min_f1_per_tag.md` | not yet |
