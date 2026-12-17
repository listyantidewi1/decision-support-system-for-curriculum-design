# Pre-registration — the time window held back from all development (`holdback-v1`)

**Status: REGISTERED 2026-12-03.** The researcher accepted the recommended
window on 2026-12-03 (evening; her answer "yes" to "rule (b), which six months
of new postings to hold back as a final test. I recommend January to June
2027"). Agreed with the promotors: yes, verbally, as the researcher reported
on 2026-12-17, with both dated notes of that day (no signature is needed, her
decision of 2026-12-03).

**Status at registration (checked 2026-12-03):** the newest posting date among
the 85,740 postings listed in `DATA/gold_standard/posting_keys.parquet` is
2026-11-15; none is dated 2026-12-01 or later, so none is inside the window.
Nothing in the repository reserves a date range yet. The record of what was
weighed is `drafts/DRAFT_PREREG_temporal_holdback.md`, kept unchanged.

---

## 1. What the proposal requires

Proposal §3.3.3 (line 1095 of the text extraction, SHA-256 `b47baf9d8cdc20da…`):
"Seleksi dilakukan pada development set dan jendela waktu pengembangan; … dan
test set serta jendela hold-out temporal hanya dibuka satu kali untuk
konfigurasi terpilih."

Proposal §3.2, Disseminate (line 824): "Uji validasi dilakukan dengan
mengevaluasi konfigurasi yang telah dibekukan pada held-out test set dan jendela
waktu yang disimpan (temporal hold-out), lalu menerbitkan profil kompetensi
berversi pertama beserta catatan batas klaimnya."

Proposal §3.3.3 (line 1042): "disediakan temporal hold-out yang menempatkan
periode paling baru sebagai data pengujian untuk menilai kemampuan model
menghadapi perubahan istilah." Line 1094: "Stabilitas temporal diposisikan
sebagai metrik kelas utama."

The proposal names no dates. This document fixes them. It is a rule at the level
of the competency pipeline; the temporal regime of the annotated sample
(`split_spec_v1.md` §6.9, the most recent 20% of each stratum) is a different
level and is not changed.

## 2. The registered rule

| Value | Registered |
|---|---|
| **Held-back window** | every posting whose posting date is **2027-01-01 to 2027-06-30** |
| Development windows | every posting dated up to 2026-12-31 |
| Opened | **once, in July 2027** (month 10), for the configuration named in the selection receipt of the configuration-selection rule (draft (a), still to be registered) |
| A posting collected on or after 2027-01-01 with no readable posting date | treated as held back (an undated posting cannot be shown to be old) |
| Compared with | the last development window, 2026-07-01 to 2026-12-31 |
| Read | per country group, Indonesia first, and for all postings together |
| Top-K sizes reported | 20 and 50 |
| Pass mark for stability between the two windows | none (section 4) |
| Volume below which the whole held-back result is exploratory | 200 postings in the window, all country groups together (the floor the time analysis already applies to every window, `TemporalConfig.min_postings_per_window`) |
| A minimum for the Indonesian figure | none: reported with its number of postings and its interval (her decision of 2026-12-03, `competency/strata.py`) |

**What "held back" means.** Postings dated inside the window are collected on the
normal due dates, de-duplicated and counted in the corpus audit (how many, from
which platform and country). Their **text** is read by nothing else until the
opening: no extractor run, no sentence pool, no lexicon or rule development, no
silver labelling, no competency run, no draft profile, no dashboard, not even
"just to check the collection worked". The gold standard contains none of them:
its sentence pool was built on 2026-11-16 and is not rebuilt
(`PREREG_gold_enlargement_order.md` §6).

**The opening.** One logged event, which needs the selection receipt. The frozen
configuration is run, with nothing changed, separately on the held-back window
and on the last development window. Reported, per country group:

- the share of the top-K competencies of one window that are formed again in the
  other (K = 20 and 50), after matching the competencies of the two runs;
- the Spearman correlation of demand shares over the matched competencies;
- beside both: the number of postings and the country and platform mix of each
  window, so that a change in the list can be read against a change in the
  sources.

A second opening is refused. If one is ever forced, the reason is written into
the same log and its result is reported as a second look, not as the validation.

## 3. Why January to June 2027

- It is the most recent period the study can still evaluate, as line 1042 asks.
- It is one whole six-month window, the proposal's example unit for the time
  analysis (§3.3.4, line 1101: "misalnya jendela enam bulanan").
- It closes at the end of month 9, before the final evaluation of months 10–11
  (line 1695: "Evaluasi akhir konfigurasi beku dan rilis profil berversi").
- It leaves the collection rounds of December 2026 in development, where they
  raise the Indonesian count.

**What it costs.** For six months the newest postings count in the corpus audit
but appear in no profile and no draft. If the Indonesian part of the corpus is
still small in spring 2027, there will be pressure to open the window early. The
rule says no; the researcher accepted that cost with the window.

## 4. Why no pass mark between the windows

Tabel 3.14 of the proposal asks for a minimum of "Jaccard stability" between
runs ("Antar-jalankan"; "Stabilitas minimum ditetapkan dahulu", lines
1441–1444). That minimum belongs to two runs of the same configuration on the
same data, and is to be set in the configuration-selection rule. Between two
time windows part of any change is the market itself; the proposal calls a
configuration unfit when its ranking "berubah drastis dari waktu ke waktu tanpa
perubahan pasar yang nyata" (line 1094). A fixed pass mark cannot tell the two
apart. The held-back result is therefore reported with the mix of both windows,
and if fewer than 200 postings fall in the window, the whole held-back result is
reported as exploratory, as line 1106 allows ("apabila syarat tidak terpenuhi,
komponen ini diposisikan sebagai analisis eksploratif").

## 5. Limits stated in advance

- The window may be thin or unlike the development windows in its country and
  platform mix; hence per country group, always printed with the mix.
- A posting inside the window may repeat an advertisement seen earlier. Repeats
  are counted and reported, not removed: a repeated advertisement is real demand
  in that window.
- The pipeline's downstream rules were developed on the rule extractor's output
  on the development windows. The held-back window checks them on new postings;
  it cannot remove that history.

## 6. As a step of the framework

The study's contribution is a framework (kerangka kerja) that any educational
institution can follow (the researcher, 2026-12-03). This rule is one step of
it:

| The general procedure (part of the framework) | This study's value |
|---|---|
| Reserve the most recent whole time window, fixed by posting date, before any posting in it is collected | 2027-01-01 to 2027-06-30 |
| Collect and count it, but let nothing read its text until a single logged opening | opened once, July 2027 |
| Treat a posting with no readable date, collected inside or after the window, as held back | — |
| At the opening, run the frozen configuration unchanged on the held-back window and on the neighbouring development window, and report top-K overlap and rank correlation with the source mix, per country group | K = 20 and 50 |
| No pass mark between windows; a volume floor below which the result is exploratory | 200 postings |

An institution that adopts the framework chooses its own window by the same
procedure, from its own collection calendar, and registers it before the first
posting dated inside it is collected.

## 7. What may and may not change

- The dates do not move once the first posting dated inside the window has been
  collected (the January 2027 collection round at the latest).
- The other values of section 2 may be changed by the researcher until the same
  moment, dated, in the evidence section.
- Nothing may read the held-back text before the opening. The corpus audit reads
  counts and metadata only.

## 8. How it is enforced (to be built before the first collection round of January 2027; nothing exists yet)

- `governance/holdback.py`: the version name, the two dates as named constants
  (parameters, so an adopting institution sets its own), `is_held_back()`, and
  `open_once()` writing a single-open log, on the model of
  `gold_standard/seal.py`.
- A guard in the pool builder and in the competency pipeline's sentence loading
  that drops and **counts** held-back postings unless the window has been
  opened, behind a switch that is on by default; the count appears in the run
  report.
- The per-window comparison in `competency/robustness.py`, reusing its matching
  (it reports 25, 50 and 100 today; aligned to 20 and 50).
- Rows in `governance/config_registry.py`, then
  `python -m governance.config_registry`.
- Tests (plain scripts): a posting dated inside the window never reaches a pool
  or a run; the number withheld is reported; a second opening is refused; an
  opening without a selection receipt is refused; the dates in the code and in
  this document are identical; the dashboards gain no path to the window.

---

## Evidence (amend this section only)

2026-12-03 — checked at registration:

- `DATA/gold_standard/posting_keys.parquet`: 85,740 rows; newest
  `date_posted_utc` 2026-11-15; 0 rows dated 2026-12-01 or later.
- `DATA/competency/runs/e0_pool_all_v17/report.json`, time section: four
  six-month windows (354; 4,336; 6,911; 6,919 postings),
  `min_postings_per_window` 200. An engineering run on the postings collected so
  far, not a result.
- `competency/temporal.py`: `min_postings_per_window: int = 200`, applied to all
  postings of a window. `competency/strata.py` records her decision of
  2026-12-03 to set no minimum for Indonesian figures.
- Her answer covered the recommended rule as a whole ("yes"); the values of
  section 2 other than the dates are the draft's recommendations, registered with
  it.

2026-12-17 — how it is enforced after the opening (amendment of section 8; no value of
section 2 changes; no posting dated inside the window had been collected):

- As built, every ordinary development read saw the held-back postings once the single
  opening had been logged, with no warning. An independent audit of 2026-12-16 found it. The
  researcher asked on 2026-12-17 that the open findings be fixed.
- Since then the opening lets only the validation run read the window
  (`window="held_back"`, `--holdback-window held_back`). Development reads go on withholding
  it until a person releases it (`python -m governance.holdback release --reason ... --by ...`),
  which is possible only after the opening, is logged, and puts a warning with the number of
  held-back postings into every later run report.

## Addition of 2026-12-17: does the trend say more than "the next window is the same"? (`trend-check-v1`)

**Registered 2026-12-17** with the researcher's approval ("yes to all three"), before any posting
dated inside the held-back window was collected. It adds a second reading to the one opening of
section 2 and changes no value of that section. Agreed with the promotors: yes, verbally, as the
researcher reported on 2026-12-17.

**Why.** The framework gives each tool and competency a trend, and the trend counts in the
persistence weight (0.25, a starting value). The opening of section 2 asks whether the same list
is formed again. It does not ask whether the trend helps to know what comes next.

**The rule (general procedure).**

1. From the development windows only, two guesses are written down, with a checksum, for each
   item's share of postings in the held-back window, before that window is opened:
   the **simplest guess** (the share of the last development window) and the **trend guess** (that
   share plus the fitted change per window, never below 0 or above 1).
2. At the one opening both are compared with the share that is found. An item not seen in the
   held-back window has the share 0.
3. The main figure is the mean absolute error of the trend guess divided by that of the simplest
   guess, with a 95% interval from drawing the items again with replacement.

| The interval lies | What is said |
|---|---|
| wholly below 1 | the trend adds information about the next window |
| wholly above 1 | the trend is worse than the simplest guess |
| across 1 | not decided with these data; nothing changes |

**What follows if the trend is worse** (her decision): the released profile shows the trend as a
description only, its part of the persistence weight is set to 0 for the next version, and the
result is reported. No weight is tuned on the held-back window.

**This study's values.**

| Item | Value |
|---|---|
| Main items (her decision) | tools and technologies with at least 20 postings in the development windows (`min_item_postings`) |
| Second items, reported beside them | competencies matched between the two runs, with the number not matched |
| Development windows | those `competency/temporal.py` includes, at least 3 development windows, the last one 2026-07-01 to 2026-12-31 |
| Resampling | 10,000 draws, seed 20270701 |
| Third guess, reported only | the mean share of the last three development windows |
| Also reported | how many items labelled "naik" or "turun" moved that way, beside the same figure for all items |
| Groups | all postings together (main), then each country group, Indonesia first; a group with too few development windows has no figure |
| Second reading | only platforms with at least 20 postings in both the last development window and the held-back window |
| Exploratory | Fewer than 200 postings in the held-back window, as in section 2 |

**Why tools are the main items.** A tool is counted by its name and needs no matching between two
runs. The list of competencies moves by itself when the evidence changes a little (EXP-072).

**Limits stated in advance.** There are few development windows, so a fitted change is uncertain.
One held-back window looks six months ahead and no further. Items of one posting are not
independent, so the interval is somewhat too narrow.

**Code.** `competency/trend_check.py`, `tests/test_trend_check.py` (the values above are tested
against the code). The step that counts the held-back window belongs to the opening run and is
still to be built. A rehearsal on development windows was run after the rule was written and
changed nothing in it: experiment log, EXP-084.

## Approval

| | |
|---|---|
| Window accepted by the researcher | 2026-12-03 (evening) |
| Agreed with the promotors | yes, verbally; reported by the researcher on 2026-12-17 (the registration and both notes of that day) |
| Enforcement code built | not yet (section 8); due before the January 2027 collection round |
