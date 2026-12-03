# DRAFT PROPOSAL — NOT REGISTERED — how the best configuration is chosen

**THIS IS A DRAFT PROPOSAL. NOTHING IN THIS FILE IS REGISTERED, AGREED OR IN FORCE.**

**Status: DRAFT, written by the developer on 2026-12-03 for the researcher, the
promotors and the experts to decide.** No code mirrors it. Every value marked
**[TO DECIDE]** is theirs to set; the value printed beside it is the developer's
recommendation only. The weights in particular are a judgement the proposal
gives to the promotors and experts, not to the developer.

**Proposed rule name:** `selection-v1`.
**Draft (a) of six.** See `README.md` in this folder for the order and the dates.

**Must be registered before:** the first score of any configuration on the dev
part of the gold standard exists (month 5 of the proposal's schedule, February
2027).

**State of the data on 2026-12-03 (checked):** no gold standard, no dev part, no
benchmark score of any condition E0–E6, D1–D3 or P1–P3 on real annotations.

---

## 1. What the proposal requires

Proposal §3.3.3 (line 1095 of the text extraction):

> "Pemilihan konfigurasi terbaik mengikuti aturan keputusan yang ditetapkan
> sebelum eksperimen. Seleksi dilakukan pada development set dan jendela waktu
> pengembangan; konfigurasi yang didominasi pada seluruh dimensi disingkirkan;
> kandidat pada Pareto front dibandingkan melalui matriks keputusan berbobot
> yang bobotnya ditetapkan a priori bersama pembimbing dan ahli; dan test set
> serta jendela hold-out temporal hanya dibuka satu kali untuk konfigurasi
> terpilih. Seluruh konfigurasi, versi model, prompt, kamus, dan ambang
> didokumentasikan dalam registri konfigurasi agar setiap hasil dapat
> direproduksi dan setiap klaim keterbaikan dapat diaudit."

Proposal §3.3.3 (line 1043): "Tidak satu pun konfigurasi dipilih sebagai model
final sebelum seluruh kondisi benchmark selesai. Pemilihan menggunakan hasil
pada development set, sementara test set hanya dibuka untuk evaluasi final
konfigurasi yang telah ditetapkan."

Proposal §3.3.2 (line 1039), the criteria: "Pemilihan konfigurasi terbaik tidak
hanya didasarkan pada F1-score, tetapi juga pada kualitas grounding, kepatuhan
skema, kelengkapan dokumen, stabilitas hasil, biaya/waktu pemrosesan, dan
penerimaan ahli."

Proposal §3.3.3 (line 1094), at pipeline level: "Stabilitas temporal diposisikan
sebagai metrik kelas utama".

Proposal §3.3.3 (line 1093), two levels: "Tingkat pertama adalah perbandingan
komponen sebagaimana kondisi E0 sampai E6 … Tingkat kedua adalah perbandingan
konfigurasi pipeline ujung-ke-ujung".

Proposal §3.2 (line 823): "Gerbang 3 terpenuhi apabila konfigurasi terbaik telah
ditetapkan menurut aturan keputusan a priori".

The proposal fixes the *procedure* (dominance, then a weighted matrix, weights
set beforehand with promotors and experts). It gives no weights, no scales and
no rule for a tie. Those are what this draft proposes.

## 2. What is already registered and stays unchanged

- `PREREG_gold_standard_size.md` §1: "model and configuration selection happens
  on dev only". §3: comparisons among E0–E6, D1–D3 and P1–P3 "are reported as
  paired differences on the identical sealed test items, with a paired bootstrap
  confidence interval on the difference".
- `PREREG_test_scoring_rule.md`: strict micro span-F1 is the primary metric.
- `split_spec_v1.md` §10: the sealed test is opened once per configuration, with
  a receipt; a second opening is refused. Part 2, item 15: the scores of the
  three split regimes are never averaged or pooled.
- `PREREG_d3_conflict_routing.md`: unaffected.

## 3. The proposed rule (`selection-v1`)

The rule is applied twice: once to the extraction conditions E0–E6 (level 1),
then to the pipelines P1–P3 (level 2). Its input is one table per level, one row
per configuration, one column per dimension, all measured on the dev part and
on the development time windows of draft (b). The classifiers D1–D3 are chosen
between by a sub-rule of their own (section 3.9), at level 1, with the criteria
the proposal names for them.

**Step 1 — who may be chosen.** A configuration enters only if:

1. every benchmark condition of its level has finished (line 1043);
2. it meets the per-tag floor of draft (d) on the dev part;
3. processing the planned corpus once with it costs no more than the budget set
   aside for that (the upper cost anchor below);
4. if it has a generative component, two runs on the same input agree at least
   as much as the stability floor below.

The two ablation variants of P3 (without the deterministic verifier; without the
persistence and volatility module) are diagnostics. They are never candidates.

**Step 2 — remove what is dominated.** Configuration B is removed when some
configuration A is reliably better than B on at least one dimension and B is
reliably better than A on none. "Reliably" means:

- for a dimension measured on the same dev items for both (the F1 figures,
  grounding, schema conformance, repeated-run agreement): the 95% paired-
  bootstrap interval of the difference excludes zero;
- for cost and time: a difference of more than 10% **[TO DECIDE]**;
- for stability between two time windows: a difference of more than 0.05
  **[TO DECIDE]**.

**Step 3 — the weighted matrix.** Each remaining configuration gets, per
dimension, a score from 0 to 1 on a **fixed scale** (table below), never a scale
stretched between the best and the worst candidate. The total is the weighted
sum. Because the scales are fixed, adding or removing a candidate cannot change
the order of the others.

**Step 4 — a tie.** If the two best totals differ by less than 0.02
**[TO DECIDE]**, the cheaper one is chosen; if they cost the same, the one whose
repeated runs agree more.

**Step 5 — the receipt.** The table, the weights, the scales, the totals, the
winner and a hash of all of it are written to a selection receipt. Only then may
the sealed test and the held-back window be opened.

### 3.1 Weights — level 1, extraction condition (dev part)

| Dimension | Proposal's word for it | Recommended weight | Status |
|---|---|---|---|
| Strict micro span-F1 | "F1-score" | 0.30 | **[TO DECIDE]** |
| Strict macro-F1 over the five tags | "macro-F1 per tag" (Tabel 3.7) | 0.15 | **[TO DECIDE]** |
| Overlap micro span-F1 | "partial span-F1" (Tabel 3.7) | 0.10 | **[TO DECIDE]** |
| Share of output spans found in their sentence | "kualitas grounding" | 0.15 | **[TO DECIDE]** |
| Schema conformance | "kepatuhan skema" | 0.05 | **[TO DECIDE]** |
| Agreement between repeated runs | "stabilitas hasil" | 0.10 | **[TO DECIDE]** |
| Cost and time | "biaya/waktu pemrosesan" | 0.15 | **[TO DECIDE]** |
| | | **1.00** | |

### 3.2 Weights — level 2, pipeline P1–P3 (dev part and development windows)

| Dimension | Proposal's word for it | Recommended weight | Status |
|---|---|---|---|
| Extraction accuracy of the pipeline's extractor | "F1-score" | 0.20 | **[TO DECIDE]** |
| Groundedness of the competencies, judged by two raters | "kualitas grounding" | 0.20 | **[TO DECIDE]** |
| Stability of the top list between two development windows | "stabilitas hasil"; "metrik kelas utama" | 0.20 | **[TO DECIDE]** |
| Experts' acceptance of classification and level, on a blind sample | "penerimaan ahli" | 0.15 | **[TO DECIDE]** |
| Agreement between repeated runs | "stabilitas hasil" | 0.10 | **[TO DECIDE]** |
| Cost and time | "biaya/waktu pemrosesan" | 0.10 | **[TO DECIDE]** |
| Completeness of the evidence package | "kelengkapan dokumen" | 0.05 | **[TO DECIDE]** |
| | | **1.00** | |

Why these starting values: the proposal names exactly these criteria (line
1039) and calls temporal stability "metrik kelas utama" (line 1094), so at
pipeline level it should not weigh less than accuracy. Beyond that the values
are a judgement, which is why the proposal assigns them to "pembimbing dan ahli"
and why the developer's figures are only a place to start.

**How the weights are set [TO DECIDE].** Recommended: each promotor, and two or
three experts if they can be asked, divides 100 points over the dimensions of
each level independently; the sheets are averaged and kept. The agreement is
recorded here with its date (no signature is needed, the researcher's decision
of 2026-12-03). The proposal's words are "bersama pembimbing dan ahli": whether
the promotors alone suffice is the researcher's and the promotors' call.

### 3.3 Fixed scales

| Dimension | Score from 0 to 1 | Status |
|---|---|---|
| Every F1, the grounded share, schema conformance, repeated-run agreement, stability between windows, the rated shares | the value itself | **[TO DECIDE]** |
| Completeness of the evidence package | share of competencies whose package has every required part | **[TO DECIDE]** |
| Cost | 1 at or below the lower anchor, 0 at the upper anchor, in between on a logarithmic scale | **[TO DECIDE]** |
| Time | the same, with its own two anchors | **[TO DECIDE]** |
| "Cost and time" as one dimension | the mean of the cost score and the time score | **[TO DECIDE]** |

| Anchor | Recommended | Status |
|---|---|---|
| Unit of cost and time | per 1,000 postings | **[TO DECIDE]**; the proposal uses two units (Tabel 3.7, line 1088: "waktu per 1.000 lowongan, token/API cost per 1.000 lowongan"; line 1094: "biaya dan waktu per seribu kalimat lowongan pekerjaan"), and `competency/endtoend.py` measures per 1,000 sentences today. One unit decides; the other is printed beside it |
| Planned corpus, for the cost of one full run | 30,000 postings | **[TO DECIDE]**; the proposal's targets: Indonesia "10.000–20.000 OJP unik" (line 743) plus at least 5,000 ASEAN and 5,000 OECD (line 1180) |
| Upper cost anchor | the budget for one full run, divided by the planned corpus in thousands | **[TO DECIDE]**: the budget figure is the researcher's |
| Lower cost anchor | US$0.01 per 1,000 postings; a configuration with no paid call scores 1 | **[TO DECIDE]** |
| Upper time anchor | the time per 1,000 postings at which one full run takes seven days | **[TO DECIDE]** |
| Lower time anchor | one minute per 1,000 postings | **[TO DECIDE]** |

### 3.4 The stability floor of Tabel 3.14

Tabel 3.14 (lines 1441–1444): "Jaccard stability | Kemiripan dua daftar Top-K
pada dua kali proses; makin tinggi makin stabil | Antar-jalankan | Stabilitas
minimum ditetapkan dahulu".

| Value | Recommended | Status |
|---|---|---|
| What the floor applies to | two runs of the same configuration on the same input | **[TO DECIDE]** |
| Floor | at least 0.80 of the top 50 of one run found again in the other, which is a Jaccard index of 0.667 for two lists of 50 | **[TO DECIDE]** |
| A floor on stability between time windows | none; it enters through its weight | **[TO DECIDE]**, see draft (b) section 5 |

Why: two runs on identical input should agree, so a difference there is the
method's own noise (the rehearsal of EXP-025 found that repeated paid calls at
temperature 0 were not identical). Between time windows part of the change is the market,
and a floor would punish a configuration for a true change. A deterministic
configuration passes this floor by construction. The value 0.80 is a starting
value with no source behind it.

### 3.5 Expert acceptance before the choice

The proposal lists "penerimaan ahli" among the criteria of the choice (line
1039), but schedules the expert review after it (Tabel 3.15: "Eksperimen E0–E6
dan D1–D3" in months 5–6, line 1611; "Uji ahli, Delphi, dan revisi" in months
8–9, line 1653). Without a decision the matrix has a dimension with no value at
the moment it is applied. The same holds for groundedness judged by two raters.

| Option | What happens | Status |
|---|---|---|
| **Small blind rating before the choice (recommended)** | only for the pipelines left after step 2: 30 competencies each, two raters who do not know which pipeline produced which, the groundedness question and the fit of classification and level, under the rule of draft (e) | **[TO DECIDE]** |
| No rating before the choice | groundedness is taken from the automatic check; the 0.15 of expert acceptance is split equally between groundedness and stability between windows (0.275 each), and the registration says so | |

### 3.6 What is not in the matrix, and why

- **Robustness** (Tabel 3.7, line 1082: "temporal F1, cross-country F1,
  performance drop").
  It is measured on the chosen configuration only, after the choice (Tabel 3.15,
  line 1681, months 9–10): the test parts of those regimes are opened once, and
  the registered split specification forbids pooling the regimes' scores.
- **Human-in-the-loop figures** (correction rate, review time, acceptance after
  review). They exist only after the choice: "hasil model pada data uji
  dibekukan sebelum intervensi manusia" (line 823).
- **Conflict and abstention rates.** Reported for every configuration; Tabel 3.14
  says of the abstention rate "Dilaporkan; bukan kegagalan" (line 1420).
- **The confusion matrix.** Qualitative error analysis (Tabel 3.14); its
  information enters through the macro-F1.
- **Significance** is not a dimension; it is how step 2 reads a difference.
- **The classifiers D1–D3** are not in the two weight tables. The proposal
  compares them with criteria of their own and chooses one of them; section 3.9
  proposes that choice. (Revised 2026-12-03 after review: the first version of
  this draft said they were not chosen between and that D1 and D2 run together,
  which presupposed that D3 had already been chosen.)

### 3.7 Which configurations are scored on the sealed test

The proposal's sentence opens the test "untuk konfigurasi terpilih" (line 1095).
Two things already registered or promised need more than the chosen
configuration's score: Tabel 3.14 compares it with the best baseline (draft
(d)), and `PREREG_gold_standard_size.md` §3 registers that the conditions are
compared as paired differences on the sealed test items.

Recommended reading **[TO DECIDE]**: the selection receipt is written first and
every configuration is frozen with it. Then each frozen configuration is scored
on the sealed test exactly once, which is what `gold_standard/seal.py` already
enforces per configuration. The choice is never revised after a test score has
been seen, whatever the scores show. The held-back time window of draft (b) is
opened for the chosen pipeline only.

### 3.8 A sensitivity table

With the receipt, a table is produced in which each weight in turn is halved and
then raised by half, the others rescaled to sum to 1, and the winner recomputed.
It is reported and does not decide. If it shows another winner under other
weights, the dissertation says so; the registered winner stands.

### 3.9 Choosing among the classifiers D1, D2 and D3

The proposal describes three conditions: D1, "Lexicon–Regex–Priority Classifier
(LRP)" (line 912); D2, "Taxonomy-Anchored Context Decision Classifier (TACD)"
(line 913); and D3, "Deterministic Consensus. Kondisi ketiga merupakan
kombinasi D1 dan D2" (line 919). It then promises a comparison and a choice
(line 920):

> "Ketiga kondisi tersebut lalu dibandingkan pada gold-standard test set
> menggunakan macro-F1 per kelas, class-specific precision/recall, conflict
> rate, abstention rate, processing time, dan error taxonomy. Konfigurasi final
> dipilih berdasarkan kombinasi kualitas klasifikasi dan auditability, bukan
> semata-mata berdasarkan jumlah entitas yang berhasil diklasifikasikan."

So D3 is a candidate, not a given, and line 822 lists "penggolong deterministik
D1–D3" among the candidates to be compared. `PREREG_d3_conflict_routing.md`
registers where a D3 conflict goes if D3 runs; it does not choose D3.

Proposed sub-rule, with the proposal's two named grounds of choice
(classification quality and auditability):

| Step | Recommended | Status | Why |
|---|---|---|---|
| Where the choice is made | on the dev part. Afterwards all three are scored once on the sealed test, as in section 3.7, and the choice is not revised | **[TO DECIDE]** | line 920 says "dibandingkan pada gold-standard test set", while line 1043 ("Pemilihan menggunakan hasil pada development set") and `PREREG_gold_standard_size.md` §1 put every choice on dev. Read together: the test comparison is the report, the dev comparison the choice |
| Entry condition: auditability | every class a classifier assigns can be traced to the rule, dictionary entry or decision-table row that assigned it, and no disagreement between rules is settled without a record | **[TO DECIDE]** | line 919: "adanya konflik tidak ditutupi melalui proses pemilihan otomatis yang tidak dapat dijelaskan/dipertanggungjawabkan". Auditability is judged as a condition, not scored: no source the proposal cites gives a scale for it |
| What decides among those that enter | strict macro-F1 per class; one classifier is preferred to another only if the 95% paired-bootstrap interval of the difference excludes zero | **[TO DECIDE]** | "kualitas klasifikasi" (line 920); the same reading of a difference as step 2 above and line 1451 |
| A tie (the difference is inside the noise) | D3 if it is among the tied; otherwise the one with fewer rules and dictionary entries | **[TO DECIDE]** | D3 is the condition the proposal describes as hiding no conflict (line 919); a smaller rule set is the easier one to audit |
| Always reported, never weighted | class-specific precision and recall, conflict rate, abstention rate, processing time, error taxonomy | — | line 920; Tabel 3.14 on the abstention rate: "Dilaporkan; bukan kegagalan" (line 1420) |

The choice among D1–D3 is made before the pipelines of level 2 are compared,
and the chosen classifier is the one every pipeline uses, so that the pipeline
comparison is not also a comparison of classifiers.

## 4. What the cited literature does and does not give

The proposal's own text fixes the procedure in line 1095 and cites no source for
weights or scales; the nearest mention is Małachowski (2024), cited in §2 (line
423) for "multi-criteria decision analysis" in a different context (evaluating
programmers' skills). No weight in this draft can therefore be justified from
the literature. What can be justified from the proposal is the *shape*: the
dimensions (line 1039 and Tabel 3.7), the order dominance-then-matrix (line
1095), temporal stability as a first-class dimension (line 1094), paired
comparison instead of reading a raw difference (line 1451 and Tabel 3.7, line
1092), and choosing on dev only (line 1043).

## 5. Limits to state in advance

- A weighted matrix can be steered by its scales as easily as by its weights.
  That is why the scales are registered too. The cost anchors depend on a budget
  decision that has not been made.
- The downstream rules of the pipeline were developed for three months on the
  output of the rule extractor (E0). P1 therefore has a home advantage in the
  pipeline comparison. Every pipeline is run through the same downstream chain,
  and the advantage is stated with the result.
- The dev part has 240 sentences; step 2 will remove few configurations, and
  most of the choice will be made by the matrix.

## 6. What may and may not change

- This draft may be changed freely until it is registered.
- Once registered, the dimensions, weights, scales, margins and the tie rule do
  not change after the first dev score exists. A change after that is a new
  version, reported as a post-hoc analysis beside the registered result.
- No configuration is called the final one before every condition of its level
  has finished.

## 7. How it will be enforced (to be built after registration; nothing exists yet)

- `governance/selection.py`: the version name, the dimensions, both weight
  tables, the scales, the margins, the D1–D3 sub-rule, and functions for
  eligibility, dominance, the weighted totals and the receipt.
- `gold_standard/seal.py` requires a selection receipt before any opening,
  behind a switch that stays off until this draft is registered. Today it opens
  the test for whichever configuration asks first.
- `fivetag/benchmark.py` and `competency/endtoend.py` write their metric tables
  in the registered shape and unit.
- Rows in `governance/config_registry.py`, then
  `python -m governance.config_registry`.
- Tests (plain scripts): each weight table sums to 1; a dominated row is removed
  and a row inside the noise is not; the winner does not change when a losing
  candidate is added or removed; the tie order, for the matrix and for D1–D3; a
  classifier that fails the auditability condition is refused; the receipt's hash changes with
  any weight; an ablation row is refused as a candidate; the seal refuses
  without a receipt when the switch is on; the tables in the registered document
  equal the constants.

## 8. Questions for the researcher

1. Who sets the weights: the two promotors, or the promotors together with two
   or three experts, as the proposal's "bersama pembimbing dan ahli" says? And
   do the recommended starting weights look right to you as the sheet they
   start from?
2. Is expert acceptance measured before the choice, by a small blind rating of
   the remaining pipelines (recommended), or only afterwards on the chosen one?
3. After the choice is fixed, may the baselines and the other conditions also be
   scored once on the sealed test, so that the comparisons the proposal and the
   size registration promise can be reported?
4. Is the classifier chosen among D1, D2 and D3 on the dev part, by strict
   macro-F1 per class among those that pass the auditability condition, with D3
   preferred in a tie (recommended, section 3.9)?

---

## Evidence (amend this section only)

2026-12-03 — checked while this draft was written: each recommended weight table
sums to 1.00; `competency/endtoend.py` reports `seconds_per_1000_sentences` and
lists temporal stability and stability between repeated runs under what it does
not measure; `gold_standard/seal.py` refuses a second opening per configuration
and has no notion of a chosen configuration; no weight, scale or tie rule is in
`governance/config_registry.py`.

2026-12-03, revision after review: section 3.9 added. The first version said the
classifiers D1–D3 were not chosen between, against line 920 of the proposal.
The D1–D3 descriptions are quoted from lines 912, 913 and 919 of the text
extraction.

## Approval

| | |
|---|---|
| Weights and values chosen | not yet |
| Agreed with the promotors (and experts, if the researcher so decides) | not yet (an agreement is recorded with its date; no signature is needed, her decision of 2026-12-03) |
| Changes to the recommended values | — |
| Registered as `docs/experiments/PREREG_configuration_selection.md` | not yet |
