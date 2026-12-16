# DRAFT PROPOSAL — NOT REGISTERED — the classes, the priority score per class, and its ablation

**Status: DRAFT, NOT REGISTERED, written by the developer's agent on 2026-12-04 for the
researcher to decide, and revised the same day after an independent review.** Nothing in this
file is agreed or in force. Every value below is a **starting value** that no researcher,
promotor or expert has seen; every value of the block in section 3 has a **[TO DECIDE]** row in
the table under it, with the developer's recommendation beside it, and the reading of the four
classes itself (section 2, step 1) is **[TO DECIDE]** too. The code that carries these values
(`competency/classes.py`, `competency/priority.py`, `competency/ranking_ablation.py`) writes
side files only; it changes no status, no `rank` of a profile and no default order of a
dashboard.

**Proposed rule names:** `classes-v1` (the class of a competency), `class-priority-v1` (the
score per class), `ranking-ablation-v1` (the ablation and its measures).

**Must be registered before:** (1) any answer on sheet C-4 is read, because the weights must
not be chosen with the reviewers' relevance in view; and (2) the ablation of the frozen
candidate release is run, because that ablation is the confirmatory one.

**State of the data on 2026-12-04 (checked):** no C-4 sheet has been filled (the review
packages frozen so far are GLADI packages, not sent to reviewers); no C-1 rating exists, so the
component "penerimaan ahli" has no value for any competency; the study corpus is not declared
valid, so every competency of the working list has the status `eksploratif_menunggu_korpus`.
The only run the code has been applied to is `e0_pool_all_v17`, an ENGINEERING run on the
postings collected so far.

---

## 1. What the proposal requires

Quotations are from the plain-text extraction of the approved proposal
(`docs/proposal/PDF/proposal_coworking/Proposal_Disertasi_04102026_4D_final.docx`; extraction
SHA-256 beginning `b47baf9d8cdc20da`, the same file the drafts in this folder cite). "Line" is
the line of that file counted the way a text editor and Python count it (the file begins with a
lone carriage return, so `grep -n` gives one less); the page is the page on which the section or
table begins by the proposal's own table of contents. `tests/test_priority.py` checks every
block quotation of this section against the line it gives.

Tabel 1.2, "Pemeringkatan cluster-aware atau sadar-golongan" (p. 24; lines 335-336):

> "Pemeringkatan cluster-aware atau sadar-golongan | Pemeringkatan kompetensi yang tidak
> mencampur semua jenis keterampilan dalam satu daftar tunggal, tetapi membedakan kompetensi
> teknis inti, proses rekayasa, keterampilan pendukung, dan sinyal lain sebelum menetapkan
> prioritas."

Tabel 1.2, the row before it (p. 24; lines 331-332):

> "Penggolongan deterministik pascaekstraksi | Aturan klasifikasi setelah proses ekstraksi
> untuk memisahkan keterampilan teknis, keterampilan lunak, pengetahuan, alat/teknologi,
> kredensial, syarat pengalaman, bahasa, sikap kerja, dan unsur lain yang tidak boleh dicampur
> sebagai kompetensi teknis inti."

§2.7 (p. 39; line 429):

> "Pengembangan perangkat lunak modern melibatkan komunikasi dengan klien, koordinasi tim, code
> review, dokumentasi, penggunaan version control, perencanaan sprint, serta diskusi lintas
> fungsi. Oleh karena itu, pipeline yang menghasilkan rekomendasi kompetensi keahlian tidak
> boleh hanya membaca daftar tools, tetapi juga harus membedakan kompetensi teknis inti, proses
> rekayasa perangkat lunak, keterampilan pendukung, dan sikap kerja"

§3.6.5, "Analisis Kontrak Rekomendasi dan Pemeringkatan" (p. 126; line 1462):

> "Untuk kompetensi teknis inti, urutan disusun berdasarkan prevalensi pada lowongan, jumlah
> lowongan sumber, skor keterpautan bukti, dan bobot kepentingan masa depan. Bila bobot masa
> depan hanya berasal dari saran model, hal itu dicatat sebagai saran model dan bukan sebuah
> bukti. Uji perbandingan pemeringkatan dilakukan untuk melihat pengaruh tiap komponen terhadap
> kestabilan hasil."

§3.6.5 (p. 126; line 1463):

> "Skor prioritas kompetensi dihitung berdasarkan masing-masing golongannya. Untuk kompetensi
> teknis inti, skor prioritas dapat dirumuskan sebagai gabungan dari prevalensi dalam lowongan,
> jumlah lowongan sumber, kualitas bukti, skor grounding, koherensi cluster, bobot masa depan,
> dan penerimaan ahli. Bobot masing-masing komponen ditetapkan pada tahap pengembangan dan diuji
> melalui ablation study. Ablasi dilakukan dengan menghapus satu komponen pada satu waktu,
> misalnya tanpa future weight, tanpa grounding score, tanpa taxonomy linking, atau tanpa
> validasi ahli, kemudian perubahan urutan rekomendasi dianalisis menggunakan stabilitas Jaccard
> (Jaccard, 1901), perubahan Top-K, dan NDCG@K (Järvelin & Kekäläinen, 2002) apabila acuan
> peringkat tersedia."

Tabel 3.14, "Metrik Evaluasi", two rows (p. 121; lines 1438-1445):

> "NDCG@K / P@K | Kualitas pemeringkatan, memberi bobot lebih pada item relevan di atas |
> Acuan peringkat (bila tersedia) | Dipakai bila acuan peringkat ada"
>
> "Jaccard stability | Kemiripan dua daftar Top-K pada dua kali proses; makin tinggi makin
> stabil | Antar-jalankan | Stabilitas minimum ditetapkan dahulu"

§3.3.3 (line 973):

> "Untuk menjaga validitas eksperimen, hasil model pada benchmark test set akan dibekukan
> sebelum adanya intervensi manusia. Dengan demikian, performa “model saja” dan performa
> “model + human-in-the-loop” dilaporkan secara terpisah."

Instrument C v3.0 (text extraction `inst_C.txt`; a line number there is the line of that file).
Sheet C-4, lines 126-133: its purpose is "Menilai kegunaan daftar peringkat atas (Top-K) pada
setiap golongan kompetensi, yang dihasilkan oleh pemeringkatan sadar-golongan, sebagai acuan
relevansi untuk menghitung NDCG@K dan P@K"; its header asks "Golongan | ☐ Teknis inti ☐ Proses
rekayasa ☐ Keterampilan pendukung ☐ Sinyal lain" and "Nilai K | ☐ 10 ☐ 20"; the scale is "3
berarti sangat relevan dan prioritas, 2 relevan, 1 relevan secara marginal, dan 0 tidak relevan
untuk okupasi ini"; and its one list column, for all four classes, is "Kompetensi (ditampilkan
sistem)". Sheet C-1, lines 66 and 83-88: the scale of K1-K9 and E1-E5 is "5 berarti sangat
setuju, 4 setuju, 3 ragu-ragu, 2 tidak setuju, dan 1 sangat tidak setuju"; the reviewer's
decision is one of "Diterima tanpa perubahan", "Diterima dengan revisi redaksi", "Perlu revisi
substantif (tuliskan alasannya)", "Ditolak karena tidak didukung bukti atau bukan kompetensi
RPL", "Statusnya diturunkan menjadi eksploratif".

What the proposal does **not** give: the boundary between the classes, how the four classes are
read now that only hard skills form competencies, the formula of the score, its form, any
weight, the basis of each component, the minimum Jaccard stability ("ditetapkan dahulu"), the
gain of NDCG, the cut of P@K. Those are this draft's subject.

## 2. The procedure (general; any institution follows these steps with its own values)

1. **Class. [TO DECIDE: question 1.]** Every competency of a finished run gets one class from a
   versioned term list and two thresholds: a competency is *proses rekayasa* when at least a
   share `min_share` of its postings name a term of an active facet in one of its own
   hard-skill phrases; between `mixed_band_low` and `min_share` it stays *teknis inti* and is
   marked mixed. Every facet switch is reported with what it would move, on every run. The two
   other classes are read as **lists that are not competencies**, because since the
   researcher's decision of 2026-11-19 only hard skills form competencies: *Keterampilan
   pendukung* is a list of TERMS of the tags `support_tags` (by default soft skills AND work
   behaviours, although the proposal names "sikap kerja" apart: §2.7 line 429, Tabel 1.2 line
   332); *Sinyal lain* is a list of general duties held back for that alone, of the families the
   reused cluster audit gave the status `penampung_proses_penunjang` (excluded there, not by the
   class rule; question 5), and, once D1-D3 run in the chain, of experience and credential
   requirements. Sheet C-4 prints one column "Kompetensi (ditampilkan sistem)" for all four
   classes, so a list of terms is a reading its validators did not see. **This reading is not
   decided**: it needs the promotors' written acceptance, or the sheet goes back to the
   validators.
2. **Components.** For every competency of the two competency classes, the seven components of
   §3.6.5 are read from the run and its side files, each with its basis named (section 3,
   `priority.*_basis`, `priority.source_basis`, `priority.country_group`).
3. **Cells.** Percentiles are taken inside one cell: class x status (and, for sheet C-4, class x
   status x okupasi). A component the same for the whole cell is left out of that cell and
   named; a component one competency lacks is left out of its score and flagged, never counted
   as the worst value, with one exception: the demand anchor (step 4).
4. **Score and order.** The form `demand_product` is score = d x ((1 - a) + a x m), with d the
   percentile of prevalence, m the weighted mean of the other components and a =
   `adjust_share`. The score never exceeds d, and the other components can lower it to
   d x (1 - a). **At a = 1.0 it is the plain product d x m: the other components weigh as much
   as demand, and the score is not led by demand.** Only a < 1 keeps a share of the score pure
   demand, so the choice of a is part of the choice of the form (question 6). The form
   `weighted_sum` is the weighted mean of all available components. A competency without its
   own prevalence while the rest of its cell has one is not scored on the other components
   alone (`missing_demand`): it is left unscored, flagged, and placed after the scored
   competencies of its status (or, under the other option, given the demand percentile
   `neutral_demand`, recorded). When prevalence is absent, constant or removed for the whole
   cell, every competency of the cell takes the weighted mean of the others, and the cell says
   so. The order is: **status first** (the score never raises or lowers a status), then the
   scored before the unscored, then the score, then `tie_break` (the number of postings, then
   the competency id). A flat list over all classes keeps status first too: inside one status
   teknis inti, then proses rekayasa, then what has no competency class, in today's order. Both
   forms, and `model_only` and `with_experts`, are always stored. The model-only score never
   contains expert acceptance.
5. **The two lists that are not competencies** have no score and no ablation. *Keterampilan
   pendukung* is ordered by the number of postings that name the term (then the tag and the
   term); *Sinyal lain* by the number of postings of the general duty (then its id), and the
   support-process families by their postings (then the group id). When sheet C-4 rates them,
   NDCG@K and P@K are computed on those orders, and for *Sinyal lain* on the general duties
   only.
6. **Ablation.** In each cell of the working list, one component at a time is removed and the
   order compared with the full order: Jaccard of the two Top-K lists, entries and exits, rank
   shift, Kendall's tau. A component that cannot move the order of a cell is reported as
   **inert**, never as stable. Sensitivity to the form, the adjustment share, the country group
   and the weights, and comparison with the demand order and the default order.
7. **Against the reviewers.** Only when the C-4 answers exist: NDCG@K and P@K of each order
   against the reviewers' mean relevance and against each reviewer alone. When expert acceptance
   is part of a score, each reviewer judges an order built without that reviewer's ratings
   (leave-one-reviewer-out).
8. **Report.** Every figure with its K, cell size (a cell smaller than K is flagged), the run, the
   versions and the hashes of the files it was computed from. A side file is current only while
   the files it read (competencies, groups, evidence, the term list; for the score also the
   class file, the demand per country group and the future relevance) and its configuration are
   unchanged.

What is never done, whatever the values: no weight is tuned on the C-4 answers (tuning on the
yardstick and then reporting NDCG against it is circular); KKNI never enters a score or an order
(two inputs that differ only in KKNI give the same order; a test holds it); a tool never enters a
score and a statement never names one; `contract.decide` takes neither the class nor the score;
the class changes no status; a synthetic reference file is refused beside a run.

## 3. This study's values (all starting values)

<!-- values:begin -->
- `classes.version`: `classes-v1`
- `classes.terms_file`: `process_terms_v1.tsv`
- `classes.facets_on`: `planning_method, review, documentation, version_control, coordination`
- `classes.facets_off`: `testing, deployment, maintenance`
- `classes.min_share`: `0.5`
- `classes.mixed_band_low`: `0.25`
- `classes.verb_window`: `6`
- `classes.general_duty_rule`: `only_blocker`
- `classes.support_tags`: `SS, WB`
- `classes.support_min_postings`: `5`
- `classes.support_top_n`: `60`
- `priority.version`: `class-priority-v1`
- `priority.form`: `demand_product`
- `priority.adjust_share`: `1.0`
- `priority.weights`: `equal`
- `priority.country_group`: `indonesia`
- `priority.source_basis`: `posting_groups`
- `priority.quality_basis`: `employer_diversity`
- `priority.grounding_basis`: `statement.grounding`
- `priority.coherence_basis`: `evidence.cohesion_own`
- `priority.future_basis`: `future_relevance.lift`
- `priority.future_zero_sources`: `'', expert_consensus, model_suggestion`
- `priority.expert_basis`: `c1_accept_share`
- `priority.missing_demand`: `unscored_last`
- `priority.neutral_demand`: `0.5`
- `priority.tie_break`: `n_postings, competency_id`
- `priority.scale`: `percentile`
- `priority.drop_constant_components`: `True`
- `priority.classes_ranked`: `teknis_inti, proses_rekayasa`
- `priority.cell_by_okupasi`: `False`
- `priority.okupasi_top_n`: `3`
- `ablation.version`: `ranking-ablation-v1`
- `ablation.ks`: `10, 20`
- `ablation.gain`: `linear`
- `ablation.precision_cut`: `2.0`
- `ablation.okupasi_cells`: `True`
- `ablation.adjust_shares`: `0.5, 0.25`
- `ablation.prevalence_weights`: `0.4, 0.6, 0.8`
- `ablation.duplicate_rho`: `0.999`
- `ablation.n_names`: `20`
<!-- values:end -->

The list between the two markers is kept identical to the code by `tests/test_priority.py`,
which also checks that every setting of the three configurations is in it and that every key of
it has a row in the table below. The single words that can never be a term
(`ClassConfig.ambiguous_words`, 21 words) are listed in the code and in the registry.

Every row is **[TO DECIDE]**; the third column is the developer's recommendation.

| Value | The options | Developer's recommendation and reason |
|---|---|---|
| `classes.version`, `priority.version`, `ablation.version` | the names | **Accept** `classes-v1`, `class-priority-v1`, `ranking-ablation-v1`. "priority-v1" would sit beside the existing `priority-v2` of `competency/delta.py` and read as its predecessor |
| `classes.terms_file` | this list, another, or one published source | **This list until a published source is chosen** (question 2). Of its 115 rows 15 quote a source word for word, 89 are the developer's renderings and 11 the developer's own readings (`competency/classes/SOURCES.md`) |
| `classes.facets_on`, `classes.facets_off` | narrow (five facets) or wide (all eight) | **Narrow.** Proposal §2.7 (line 427) lists "pengujian, dokumentasi, dan pemeliharaan perangkat lunak" among the stable basic competencies and "DevOps, continuous integration/continuous deployment" among the fast-changing ones, beside programming and databases; testing, deployment and maintenance are technical work with their own products. On v17 the wide class would move 113 of 467 working competencies into *proses rekayasa* instead of 18. Documentation is on (question 3) |
| `classes.min_share`, `classes.mixed_band_low` | 0.5 / 0.25 | **Half of the postings**, the convention of `grouping-v2.4`: the class should describe most of the competency's evidence; a quarter marks it mixed |
| `classes.verb_window` | how many first words of a phrase a verb row may reach (after "and", "or", a comma) | **6**: it reaches the third verb of "Develop, test and document APIs"; the developer's choice, not measured |
| `classes.general_duty_rule` | `only_blocker` or `any_blocker` | **only_blocker**: a competency held back for being too general and for nothing else, the same rule as the dashboard's "Tugas umum" list |
| `classes.support_tags` | SS and WB, or SS only | **SS and WB as a reading to put to the promotors** (question 1): the proposal names "keterampilan pendukung" and "sikap kerja" apart; SS only would leave work behaviours out of the C-4 lists |
| `classes.support_min_postings`, `classes.support_top_n` | 5 / 60 | **Keep**: a display limit (terms named by at least 5 postings, at most 60 per tag), not a finding |
| `priority.form`, `priority.adjust_share` | `demand_product` with a = 1.0, 0.5 or 0.25; or `weighted_sum` | **Decide the two together, before any C-4 answer is read** (question 6). §3.6.5 begins the core order with "prevalensi pada lowongan", and a competency nobody asks for should not rise on quality alone; `demand_product` never raises a score above its demand percentile. But at a = 1.0 the other components weigh as much as demand (on v17 the Top-10 of *teknis inti* shares 2 of 10 with the demand order); a = 0.5 keeps half of the score pure demand. The developer leans to **`demand_product` with a = 0.5**; 1.0 stays the starting value because it is the design of 2026-12-02 |
| `priority.weights` | equal (1/7) or other | **Equal** until the promotors set them: §3.6.5 says the weights are "ditetapkan pada tahap pengembangan", and no source gives other values |
| `priority.country_group` | Indonesian postings or pooled | **Indonesian**: the claim is about Indonesia (the researcher's decision of 2026-12-03 to give Indonesian figures apart, with no minimum). Without a figure of the group the pooled share is used, and the record says so |
| `priority.source_basis` | employer/template groups or postings | **Groups**, so that it is not the same number as prevalence. On v17 it still follows the number of postings closely (Spearman 0.97) |
| `priority.quality_basis` | employer diversity (groups / postings), later with extractor confidence | **Employer diversity** until the extractor is measured; under E0 the unit score is a rule constant. It slightly favours small competencies (Spearman -0.27 with postings on v17) |
| `priority.grounding_basis` | the statement's grounding score | **`statement.grounding`** of the run (the only one built). On v17 it is 1.0 for every competency, so it is inert |
| `priority.coherence_basis` | how alike the competency's own phrases are | **`evidence.cohesion_own`** (since 2026-12-17; the older `evidence.cohesion` is the family's first-stage figure, measured before rare phrases joined and before the cut by level, so it said nothing of one competency) |
| `priority.future_basis`, `priority.future_zero_sources` | the lift of `future_relevance.json`; which sources count 0 | **The lift; 0 and labelled `saran_model` when the deciding row has no source, is the "Expert_consensus" row of the draft external prior (`competency/future/external_prior_v1.tsv`, copied from the old `future_domains.csv`), or is a model's suggestion**, following §3.6.5 ("dicatat sebagai saran model dan bukan sebuah bukti"): only a published report may raise a score. A competency no report lists counts 0, labelled "tidak tercantum". On v17 no row gives a lift, so it is inert |
| `priority.expert_basis` | the share of C-1 reviewers deciding "Diterima tanpa perubahan" or "Diterima dengan revisi redaksi"; or the mean of K1-K9 (1-5) | **The share of accepting decisions** (question 10): it is what "penerimaan ahli" says; the K-scores judge the wording, which the decision already weighs. Only in `with_experts`; no C-1 loader is built |
| `priority.missing_demand`, `priority.neutral_demand` | `unscored_last`, or `neutral` with a demand percentile of 0.5 | **unscored_last** (question 9): a competency whose demand is unknown is not ranked on its other qualities; it is shown after the scored ones of its status and flagged. On v17 no competency lacks a demand figure |
| `priority.tie_break` | postings, then id | **Postings, then the id**: the more demanded first, and a total order |
| `priority.scale` | percentiles inside the cell | **Percentile**: the components have different units; a percentile inside class x status compares like with like |
| `priority.drop_constant_components` | leave out a component constant in a cell, or keep it | **Leave it out and name it**: a constant carries no information and would only shift every score alike |
| `priority.classes_ranked` | the two competency classes | **teknis_inti and proses_rekayasa**: the other two are lists (step 1) |
| `priority.cell_by_okupasi`, `priority.okupasi_top_n` | cells per okupasi in the side file; a competency counts in its first n okupasi | **Off in the side file, on in the ablation; n = 3**, as the design proposed for sheet C-4 (question 13) |
| `ablation.ks` | 10 and 20 | **The two K of sheet C-4** |
| `ablation.gain`, `ablation.precision_cut` | linear or exponential gain; relevance >= 1, 2 or 3 | **Linear** (the 0-3 scale is ordinal; exponential gain exaggerates the top grade); **2** = "relevan" on the C-4 scale |
| `ablation.okupasi_cells` | ablate each okupasi x class cell or not | **Yes**: sheet C-4 asks per okupasi; the cell sizes show which cells can be rated |
| `ablation.adjust_shares`, `ablation.prevalence_weights` | the sensitivity variants | **0.5 and 0.25; 0.4, 0.6 and 0.8**: they show how far the order moves between the two forms; reported, never chosen from after the C-4 answers are read |
| `ablation.duplicate_rho` | when two components count as the same signal | **0.999**: only components that order a cell alike are named; the full Spearman table is reported beside |
| `ablation.n_names` | how many top competencies are listed with their words | **20**, the larger K |
| Minimum Jaccard stability (Tabel 3.14: "ditetapkan dahulu"; not a setting yet) | a number for K = 10 and K = 20 | **Not proposed yet** (question 12): it should be set on the frozen candidate release's own between-runs figure, before the confirmatory ablation; the engineering figures below show what range to expect |

## 4. Evidence at drafting (ENGINEERING; not results)

Run `e0_pool_all_v17`, the postings collected so far; extractor E0, unmeasured. Commands:
`python -m competency.classes --run DATA/competency/runs/e0_pool_all_v17`, then
`competency.priority` and `competency.ranking_ablation` with the same `--run`.

- Classes, working list (467): 449 *teknis inti* (9 of them marked mixed), 18 *proses
  rekayasa*; all 118 general duties are *sinyal lain*; 99 supporting terms. Switches on the
  working list: testing on +46 into process, deployment on +14, maintenance on +40; planning
  off -4, review off -5, documentation off -9, version control off 0, coordination off 0.
- The verb row "review" alone makes "Review system specifications" and "Analyse system
  specifications" (10 postings each) *proses rekayasa* (question 4).
- Support-process families (excluded by the reused cluster audit): 11. Read by the term list,
  3 of them would be *proses rekayasa* ("Facilitate Agile ceremonies", 12 postings; "Facilitate
  sprint planning", 11; "Scrum development", 10) and one more is mixed (23 postings)
  (question 5).
- Every competency of v17 has a demand figure of the Indonesian group: no competency is
  unscored, none has an imputed value.
- Inert in both classes: grounding (1.0 for every competency), the future lift (no row of the
  draft reference gives one) and expert acceptance (no ratings). The ablation therefore says
  nothing yet about "tanpa grounding score" or "tanpa future weight".
- *Teknis inti*, leave one out, Jaccard@10 / Jaccard@20 / Kendall's tau: without prevalence
  0.11 / 0.18 / 0.52; without source support 0.43 / 0.48 / 0.83; without evidence quality
  0.67 / 0.43 / 0.87; without coherence 0.25 / 0.33 / 0.82.
- *Teknis inti*, the full order (a = 1.0) against the demand order: Jaccard@10 0.11 (2 of 10
  shared), Kendall's tau 0.66, the same Jaccard@10 as the order without prevalence; against
  a = 0.5: Jaccard@10 0.67. The full order is closest to a weighted sum with prevalence weight
  0.4 (Jaccard@10 0.82) and far from one with weight 0.8 (0.11). At a = 1.0 the score is
  therefore not led by demand.
- *Proses rekayasa* has 18 competencies, fewer than K = 20: its Jaccard@20 is not read.
- Okupasi x class cells (each competency in its first three okupasi): of 43 okupasi, 25 reach
  10 competencies in *teknis inti* and 21 reach 20; none reaches 10 in *proses rekayasa*. So
  sheet C-4 cannot have a Top-10 per okupasi for the process class on this run.

## 5. As a step of the framework

For an institution that follows the framework with its own postings:

| | General (the procedure) | This study's value (a parameter) |
|---|---|---|
| Input | a finished competency run with its evidence, groups, demand per country group and future relevance | `e0_pool_all_v17` today; the frozen candidate release later |
| Class boundary | a versioned term list with a source for every row, a share threshold, a mixed band, facet switches | `process_terms_v1.tsv`, 0.5, 0.25, five facets on |
| Supporting skills and other signals | lists, never competencies, each with its order | SS and WB terms named by at least 5 postings, at most 60 per tag, by postings; general duties by postings |
| Score | components as percentiles inside class x status, each with a named basis; a form; weights adding to 1; a rule for a missing demand figure; a tie rule | seven components, `demand_product`, `adjust_share` 1.0, equal weights, Indonesian prevalence, unscored_last, postings then id |
| Demand basis | the share of the postings of the population the claim is about | Indonesian postings |
| Ablation | leave one component out; inert components named; Jaccard, Top-K change, rank shift, Kendall's tau; NDCG@K and P@K only against the institution's own reviewers | K 10 and 20, linear gain, relevance >= 2 |
| Order shown by default | status first, then whatever the institution registered | unchanged: status, then the persistence weight |

The code holds every value of the right column in a versioned configuration
(`ClassConfig`, `ClassPriorityConfig`, `AblationConfig`); none is written inside the logic.

## 6. Questions for the researcher

1. **The four classes.** May *Keterampilan pendukung* be a list of soft-skill TERMS (not
   competency statements) and *Sinyal lain* a list of held-back general duties and, later, of
   experience and credential requirements, each shown apart from the two competency classes?
   Do work behaviours ("sikap kerja") belong in *Keterampilan pendukung* (today's setting), in
   *Sinyal lain*, or in neither, given that the proposal names them apart (§2.7 line 429;
   Tabel 1.2 line 332)? Sheet C-4 was validated with one column "Kompetensi (ditampilkan
   sistem)" for all four classes: will the promotors accept this reading in writing, or does
   the sheet go back to the validators?
2. Is the process class narrow (planning and method, review, documentation, version control,
   coordination) or does it also take testing, deployment and maintenance? And should one
   published source (for example the knowledge areas of a software engineering body of
   knowledge) fix the boundary, so that it is cited rather than the developer's renderings?
3. Does documentation belong to the process class, as §2.7 line 429 names it, or to the core,
   as line 427, CP p. 455 and CP p. 858 place it?
4. The verb row "review" reaches the review of requirements and designs, which §2.7 line 427
   places in the core. Keep it, or narrow it to the review of code, pull requests and designs?
5. Families of sprint planning, Agile ceremonies and Scrum are excluded by the reused cluster
   audit (status `penampung_proses_penunjang`), although §2.7 names "perencanaan sprint". Should
   a coherent process family become a competency of *proses rekayasa*, the status being kept for
   true catch-alls (the design's question 9)? It would change group statuses, so it would be a
   switch, off until you decide; it is not built.
6. Which form, with which share for the other components: `demand_product` with a = 1.0 (the
   others weigh as much as demand), 0.5 or 0.25, or a plain weighted sum?
7. Do the promotors set the seven weights, or do they stay equal?
8. Is prevalence the share of the Indonesian postings (recommended) or of all postings?
9. A competency without its own demand figure: unscored and shown last in its status, or given
   a neutral demand percentile?
10. Expert acceptance from C-1: the share of reviewers who accept ("Diterima tanpa perubahan" or
    "Diterima dengan revisi redaksi"), or the mean of K1-K9?
11. Should a future lift whose deciding row is the hand-set "Expert_consensus" row of the draft
    external prior, or has no source, count 0 and be labelled *saran model*?
12. Which minimum Jaccard stability counts as stable (Tabel 3.14), and on what figure is it set?
13. Should sheet C-4 be filled per okupasi for the process class at all, given that no okupasi
    cell has 10 process competencies on the current run, or per class only?
14. May the score order ever be shown as the default, and if so, when?
15. Are the two lists that are not competencies rated by C-4 in the orders of section 2,
    step 5 (by postings)?

## Appendix A. Proposed rows for `docs/IMPLEMENTATION_PLAN.md` (not added; the plan is the researcher's)

| Proposal capability | Existing asset | Disposition |
|---|---|---|
| Class-aware ranking (Tabel 1.2; 3.6.5) | `scripts/apply_scientific_sprint1.py` (old classes core_technical / engineering_process / employability_support; not imported) | NEW: `competency/classes.py` (`classes-v1`) with `competency/classes/process_terms_v1.tsv` and `SOURCES.md`; side file `classes.json`; behind `--classes` in the pipeline, off by default |
| Priority score per class (3.6.5) | `competency/delta.py` (`priority_order`, `priority-v2`) | NEW: `competency/priority.py` (`class-priority-v1`); `delta.priority_order(order=...)` with the default unchanged; side file `class_priority.json` |
| Ranking ablation and its measures (3.6.5; Tabel 3.13, 3.14) | `scripts/build_stability_ablation_pack.py` (pre-approval) | NEW: `competency/rank_metrics.py`, `competency/ranking_ablation.py` (`ranking-ablation-v1`); side file `ranking_ablation.json`; reference format `c4-reference-v1` |
| Dashboard views of the classes (Gambar 3.3) | `dashboard_v3/` | ADAPT: `dashboard_v3/classes_view.py`, an additional public tab and admin page, read-only |

## Appendix B. How it will be enforced

- `tests/test_classes.py`, `tests/test_priority.py`, `tests/test_ranking_ablation.py` (plain
  scripts) hold: status first, also across classes in a flat list; two inputs that differ only
  in KKNI give the same order; tools do not change a score; `contract.decide` takes no class or
  score; the default `priority_order` is the old one; a constant component is inert; a
  competency without its own demand never overtakes a competency of known higher demand; no
  silent zero; NDCG and P@K on hand-made lists; a synthetic reference refused beside a run; a
  side file goes stale when the term list, the evidence or the configuration changes; the values
  of section 3 equal the code and each has a [TO DECIDE] row; the quotations of section 1 are at
  the lines given.
- `governance/config_registry.py` lists every value of section 3 as a starting value.
- On registration this file is rewritten as `docs/experiments/PREREG_priority_score.md` with
  the status line "REGISTERED <date>"; this draft stays here as the record.
