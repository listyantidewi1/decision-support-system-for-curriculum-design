# DRAFT PROPOSAL — NOT REGISTERED — the time window that is held back from development

**THIS IS A DRAFT PROPOSAL. NOTHING IN THIS FILE IS REGISTERED, AGREED OR IN FORCE.**

**Status: DRAFT, written by the developer on 2026-12-03 for the researcher to
decide.** No code mirrors it. Every value marked **[TO DECIDE]** is the
researcher's to set; the value printed beside it is the developer's
recommendation only.

**Proposed rule name:** `holdback-v1`.
**Draft (b) of six.** See `README.md` in this folder for the order and the dates.

**Must be registered before:** the first posting dated inside the held-back
window is collected. With the recommended dates that is **before 1 January
2027**. If the researcher prefers a window that starts on 1 December 2026, it
must be registered and enforced before the next collection round of December
2026.

**State of the data on 2026-12-03 (checked):** the newest posting date among the
85,740 postings listed in `DATA/gold_standard/posting_keys.parquet` is
2026-11-15, and none is dated December 2026 or later. So either choice of dates is still clean today.

---

## 1. What the proposal requires

Proposal §3.3.3 (line 1095 of the text extraction):

> "Seleksi dilakukan pada development set dan jendela waktu pengembangan; …
> dan test set serta jendela hold-out temporal hanya dibuka satu kali untuk
> konfigurasi terpilih."

Proposal §3.2, Disseminate (line 824):

> "Uji validasi dilakukan dengan mengevaluasi konfigurasi yang telah dibekukan
> pada held-out test set dan jendela waktu yang disimpan (temporal hold-out),
> lalu menerbitkan profil kompetensi berversi pertama beserta catatan batas
> klaimnya."

Proposal §3.3.3 (line 1042): "disediakan temporal hold-out yang menempatkan
periode paling baru sebagai data pengujian untuk menilai kemampuan model
menghadapi perubahan istilah."

Proposal §3.3.3 (line 1094), on what is measured: "stabilitas temporal berupa
kesamaan peringkat dan keanggotaan daftar kompetensi teratas ketika pipeline
dijalankan pada jendela waktu yang berbeda", and "Stabilitas temporal
diposisikan sebagai metrik kelas utama".

So the proposal promises two things at pipeline level: a set of *development*
windows on which the configuration is chosen, and one *held-back* window that
nothing reads until the chosen configuration is evaluated on it, once. It names
no dates.

## 2. What exists today, and what is missing

- `split_spec_v1.md` §6.9 registers a temporal regime for the **extraction**
  level: the most recent 20% of each stratum of the annotated sample
  (`TEMPORAL_QUANTILE = 0.80`), scored with span F1. It re-partitions the
  annotated sentences. It is not a held-back window for the competency
  pipeline, and this draft does not change it.
- At pipeline level nothing is held back. The current engineering run
  (`e0_pool_all_v17`) uses every window it has: 2025-01 to 2025-06 (354
  postings), 2025-07 to 2025-12 (4,336), 2026-01 to 2026-06 (6,911) and 2026-07
  to 2026-12 (6,919). No date is reserved in the pool builder or in the
  competency pipeline, and nothing would stop later postings from flowing into
  the next run.
- `competency/endtoend.py` lists "temporal stability of the ranking" under what
  it does not measure. `competency/robustness.py` (`robustness-v2`) already
  matches the competencies of two runs and reports top-K overlap and Spearman
  correlation; it can be reused for two windows.

## 3. The proposed rule (`holdback-v1`)

| Value | Recommended | Status | Why |
|---|---|---|---|
| Held-back window | every posting whose **posting date** is 2027-01-01 to 2027-06-30 | **[TO DECIDE]** | section 4 |
| Development windows | every posting dated up to 2026-12-31 | **[TO DECIDE]** (follows from the line above) | |
| Opened | once, in July 2027 (month 10), for the configuration named in the selection receipt of draft (a) | **[TO DECIDE]** | the proposal's schedule puts "Evaluasi akhir konfigurasi beku dan rilis profil berversi" in months 10–11 (line 1695) |
| A posting collected in or after the window with no readable posting date | treated as held back | **[TO DECIDE]** | fail closed: an undated posting cannot be shown to be old |
| Compared with | the last development window, 2026-07 to 2026-12 | **[TO DECIDE]** | the neighbouring window of the same length |
| Read per country group, Indonesia first | yes | **[TO DECIDE]** | the Indonesian claim is the study's primary one; the researcher decided on 2026-12-03 to show Indonesian figures separately |
| Smallest held-back window that supports more than an exploratory reading | 200 postings in the window, all country groups together | follows an existing rule | the floor the time analysis already applies to every window (`TemporalConfig.min_postings_per_window = 200` in `competency/temporal.py`, itself a starting value), as line 1106 asks ("volume per jendela") |
| A minimum for the Indonesian figure | **none**: it is reported with its number of postings and its interval | follows her decision of 2026-12-03 | section 5 |
| Top-K sizes reported | 20 and 50 | **[TO DECIDE]** | 20 is the larger of the two list sizes of the validated review sheet C-4 (10 or 20); 50 is the size the stability floor of draft (a) uses. `robustness-v2` reports 25, 50 and 100 today and would be aligned with the registered sizes |
| A pass mark for stability between the two windows | none | **[TO DECIDE]** | section 5 |

**What "held back" means.** Postings dated inside the window are collected on
the normal due dates, de-duplicated and counted in the corpus audit (how many,
from which platform and country). Their **text** is read by nothing else until
the opening: no extractor run, no sentence pool, no lexicon or rule
development, no silver labelling, no competency run, no draft profile, no
dashboard. The gold standard contains none of them (its pool was built on
2026-11-16; see draft (f), section 6).

**The opening.** One logged event. It needs the selection receipt of draft (a).
The frozen configuration is run, with nothing changed, separately on the
held-back window and on the last development window. Reported, per country
group:

- the share of the top-K competencies of one window that are formed again in
  the other (K = 20 and 50), after matching competencies between the two runs;
- the Spearman correlation of demand shares over the matched competencies;
- beside both: the number of postings, and the country and platform mix of each
  window, so that a change in the list can be read against a change in the
  sources.

A second opening is refused. If one is ever forced, the reason is written into
the same log and the result is reported as a second look, not as the
validation.

## 4. Why January to June 2027

- It is the most recent period the study can still evaluate, as line 1042 asks
  ("periode paling baru sebagai data pengujian").
- It is one whole six-month window, the unit the proposal gives as its example
  for the time analysis (§3.3.4, line 1101: "misalnya jendela enam bulanan").
- It closes at the end of month 9, before the final evaluation of months 10–11.
- It leaves the collection rounds of December 2026 in development, where they
  raise the Indonesian count.

**The alternative, December 2026 to May 2027**, closes a month earlier and gives
the final evaluation more time. Its price: it must be registered and enforced
within days, and the December postings leave development.

**What it costs either way.** For six months the newest postings count in the
corpus audit but appear in no profile and no draft. If the Indonesian part of
the corpus is still small in spring 2027, there will be pressure to open the
window early. The rule says no, and that should be agreed with open eyes.

## 5. Why no pass mark between windows, and where the proposal's "minimum stability" goes

Tabel 3.14 of the proposal has a row "Jaccard stability" with the reference
"Antar-jalankan" and the rule "Stabilitas minimum ditetapkan dahulu" (lines
1441–1444). "Antar-jalankan" is agreement between two runs. The developer reads
that minimum as a floor on two runs of the *same* configuration on the *same*
data, and proposes it in draft (a).

Between two time windows, part of any change is the market itself. The
proposal's own sentence makes the distinction: a configuration is unfit when its
ranking "berubah drastis dari waktu ke waktu tanpa perubahan pasar yang nyata"
(line 1094). A fixed pass mark could not tell the two apart, so the held-back
result is reported with the mix of both windows and enters the choice of
configuration only through the development windows (draft (a)). If the
researcher or the promotors want a pass mark here as well, it must be written
into this document before the window starts.

If the held-back window has fewer than 200 postings in all, the whole held-back
result is reported as exploratory. The proposal allows this: "Seluruh analisis
lintas jendela tunduk pada syarat kecukupan metadata tanggal dan volume per
jendela; apabila syarat tidak terpenuhi, komponen ini diposisikan sebagai
analisis eksploratif" (§3.3.4, line 1106). The 200 is the floor the time
analysis already applies to every window, on all its postings; this draft adds
no new number.

**No minimum for the Indonesian figure.** On 2026-12-03 the researcher decided
to show Indonesian figures separately and to set no minimum for them, in her
words "it's better to have separate indonesian figures because i'm not sure how
to set the minimum scientifically" (quoted in `competency/strata.py`, lines
5–7, which adds: "So no minimum of Indonesian evidence is set and no status
depends on it"). The held-back window is no different: its Indonesian figure is
reported with the number of Indonesian postings it rests on and its interval,
and with no threshold, so a reader can see how thin it is without a number
being invented to judge it. (Revised 2026-12-03 after review: the first version
of this draft proposed 200 Indonesian postings, borrowed from the per-window
floor on all postings, and did not quote her decision.)

## 6. Limits to state in advance

- The held-back window may be thin or unlike the development windows in its
  country and platform mix. The comparison is therefore read per country group
  and always printed with the mix.
- A posting inside the window may be a repeat of an advertisement seen earlier
  (the same employer or template). Such repeats are counted and reported; they
  are not removed, because a repeated advertisement is real demand in that
  window.
- The downstream rules of the pipeline were developed on the output of the rule
  extractor (E0) on the development windows. The held-back window checks them
  on new postings; it cannot remove that history.

## 7. What may and may not change

- This draft may be changed freely until it is registered.
- Once registered, the dates do not move after the first posting dated inside
  the window has been collected.
- Nothing may read the held-back text before the opening, including "just to
  check the collection worked". The corpus audit reads counts and metadata only.

## 8. How it will be enforced (to be built after registration; nothing exists yet)

- `governance/holdback.py`: the version name, the two dates as named constants,
  `is_held_back()`, and `open_once()` writing a single-open log, on the model of
  `gold_standard/seal.py`.
- A guard in the pool builder and in the competency pipeline's sentence loading
  that drops and **counts** held-back postings unless the window has been
  opened, behind a switch that is on by default.
- The per-window comparison in `competency/robustness.py`, reusing its matching.
- Rows in `governance/config_registry.py`, then
  `python -m governance.config_registry`.
- Tests (plain scripts): a posting dated inside the window never reaches a pool
  or a run; the number withheld is reported; a second opening is refused; an
  opening without a selection receipt is refused; the dates in the code and in
  the registered document are identical; the dashboards gain no path to the
  window.

## 9. Questions for the researcher

1. Which dates are held back from all development: 1 January to 30 June 2027
   (recommended), or 1 December 2026 to 31 May 2027?
2. Do you accept that for those six months the newest postings are collected and
   counted but appear in no profile, no draft and no dashboard, until one
   opening in July 2027?

---

## Evidence (amend this section only)

2026-12-03 — checked while this draft was written:

- `DATA/gold_standard/posting_keys.parquet`: 85,740 rows; newest
  `date_posted_utc` 2026-11-15; 0 rows dated 2026-12-01 or later.
- `DATA/competency/runs/e0_pool_all_v17/report.json`, time section: four windows
  included (354; 4,336; 6,911; 6,919 postings), adequacy "memadai",
  `min_postings_per_window` 200, six-month windows. This is an engineering run
  on the postings collected so far, not a result.
- No file in the repository reserves a date range today.
- `competency/temporal.py`: `min_postings_per_window: int = 200` (line 68),
  applied to all postings of a window. `competency/strata.py` (lines 5–7)
  records her decision of 2026-12-03 to set no minimum for Indonesian figures.

## Approval

| | |
|---|---|
| Dates chosen by the researcher | not yet |
| Agreed with the promotors | not yet (an agreement is recorded with its date; no signature is needed, her decision of 2026-12-03) |
| Changes to the recommended values | — |
| Registered as `docs/experiments/PREREG_temporal_holdback.md` | not yet |
