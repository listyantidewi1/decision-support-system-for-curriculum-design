# Pre-registration — a manual check that collected postings are genuine vacancies (`genuineness-check-v1`)

**Status: REGISTERED 2026-12-10.** Written by the developer on 2026-12-10, before any
posting was drawn or read for this check; the researcher approved it as written the same
day (her answer "yes" to "It waits for your yes or your changes"). From now on only the
Evidence section changes; any change of design is a new version (v2) on a new sample.

**Status at registration (checked 2026-12-10):** no sample has been drawn; no checking
sheet exists; `DATA/corpus_checks/` is empty. The warning signs (`warning-signs-v1`) have
been counted on the eligible postings for the experiment log (EXP-064), and masked example
matches were read while the word lists were written; no posting was judged genuine or not.

---

## 1. Why, and what the proposal requires

The researcher asked on 2026-12-09: "how do we know if a job posting is real and not a lie,
and the job portal is credible enough?", and agreed to two answers: "i agree for manual
checks and flags warning signs". The flags are `governance/warning_signs.py`. This document
is the manual check.

Proposal Tabel 3.9, row *Konten*: included is "Lowongan pekerjaan nyata"; excluded are
"Artikel karier, promosi perusahaan, kursus, halaman perusahaan umum, atau iklan
nonpekerjaan". The ladder applies that row as a rule on titles (`governance/rules.py`,
`tabel_3_9_v1`), and the source audit (`docs/corpus/SOURCE_AUDIT.md`, K1–K12) judged the
portals. Neither has been checked against a person reading the postings. The proposal
also keeps every posting that meets the criteria ("total enumeration", 3.4.1): this check
removes nothing.

## 2. Questions

1. Of the postings that pass Tabel 3.9 (N_eligible), what share is a genuine vacancy, per
   country group?
2. How often is a posting that carries a warning sign in fact doubtful or not genuine
   (the precision of each sign)?

## 3. General procedure (any institution can follow it)

1. Draw a stratified random sample of the postings that passed the inclusion rules, plus
   a small extra sample of flagged postings, with a fixed seed, before reading any of them.
2. Show the reader each posting in a shuffled order, without its flags or the part of the
   sample it came from.
3. The reader gives one of four answers per posting by a written rubric (section 5), and
   may check whether the employer exists.
4. Report shares with 95% Wilson intervals, per stratum and weighted by the stratum sizes;
   report each flag's precision with its interval.
5. Nothing follows automatically. A consequence is a separate, dated decision.

## 4. This study's values

| Item | Value |
|---|---|
| Population | postings with `eligible` true in corpus profile `corpus-profile-v2` built on the latest ladder at the draw, whose text a development read may see (hold-back guard) |
| Random part | 80 postings: Indonesia 40, ASEAN without Indonesia 20, OECD 20; simple random within each stratum |
| Flagged part | 20 further postings with at least one warning sign, not already drawn: 5 per sign in the order `no_employer`, `personal_email`, `chat_application`, `payment_request`; a sign with fewer than 5 gives all it has and the rest are filled from the other signs in the same order |
| Seed | 20261210 |
| Order on the sheet | shuffled with the same seed; no flag, no part, no stratum label on the sheet |
| Shown to the reader | title, company, portal, country, location, date posted, link, description (tags removed) |
| Reader | the researcher, alone |
| Sheet | `DATA/corpus_checks/genuineness_v1/LEMBAR_PERIKSA_keaslian_v1.xlsx` (gitignored: it holds posting text and company names); the key (ids, part, stratum, flags) in `sample.json` beside it |

Why 80 + 20: about four hours of reading at two to three minutes a posting. The
interval is wide at this size (for 40 Indonesian postings with 38 genuine, the 95% Wilson
interval is about 84% to 99%); the check can show a large problem, not a small one.

## 5. Rubric (shown on the sheet, in Indonesian)

| Answer | When |
|---|---|
| **asli** | a vacancy for a definite job, from a named employer or from a recruiter for a client, with concrete duties or requirements, and nothing that suggests fraud |
| **meragukan** | a vacancy is plausible, but something essential cannot be confirmed: no employer and generic text; the application only through a private chat or a mobile number; a template with no definite position |
| **tidak asli** | not a vacancy (a course, training that the candidate pays for, an article, company promotion, agent or MLM recruitment, an earnings scheme), or a clear sign of fraud (a fee or deposit from the candidate, pay far out of line with what is asked) |
| **tidak dapat dinilai** | the text is missing or in a language the reader cannot judge |

Optional, per posting: **perusahaan ditemukan** = ya / tidak / tidak diperiksa (the
employer found by a web search: its own site or a professional profile). Only the answer
is recorded, no link. A free-text note is allowed on every posting.

## 6. Analysis (registered)

1. Shares of *asli*, *meragukan* and *tidak asli* in each stratum of the random part, each
   with a 95% Wilson interval; *tidak dapat dinilai* is reported and left out of the
   denominator.
2. The overall share for the eligible postings, weighting each stratum by its number of
   eligible postings at the draw (from the profile's manifest), beside the unweighted share.
   The weighted figure is dominated by OECD postings; the Indonesian figure is reported on
   its own, with no minimum (her decision of 2026-12-03 on Indonesian figures).
3. Precision of each sign: among all judged postings in the sample (both parts) that carry
   the sign, the share judged *meragukan* or *tidak asli*, with a 95% Wilson interval. A sign
   with fewer than 5 judged postings is reported as counts only.
4. The same share among the unflagged postings of the random part, for comparison.
5. The share of *perusahaan ditemukan = ya* among the postings where it was checked.

There is **no pass mark**. No result removes a posting, changes a rule or changes the
order of anything. Any consequence (a ladder rule, a sensitivity analysis without flagged
postings, a new word list) is a separate decision of the researcher, dated after these
numbers and recorded as taken after seeing them. A changed word list is
`warning-signs-v2`, and its precision must be measured on new postings, not on this sample.

## 7. Commands

    python -m governance.genuineness_check draw     # sample + sheet; refuses to overwrite
    python -m governance.genuineness_check score    # reads the answers, writes results.json

`draw` refuses when a sample exists; `--redraw` is refused once any answer is on the sheet.

## 8. Limits

One reader, so no agreement figure; a second reader on a subset would give one. The
reader is the researcher, who knows the study. A posting may have been genuine when it
was collected and no longer verifiable when read (the link expired). The sample is drawn
from postings collected so far; the corpus is still being collected.

---

## Evidence (amend this section only)

**2026-12-10, before the draw: the flags were repaired twice (EXP-064).** Reading masked
matches of `warning-signs-v1` showed pattern faults, repaired as `warning-signs-v1.1`;
reading all 25 v1.1 fee matches showed general kinds of text that ask the candidate for
nothing, repaired as `warning-signs-v1.2`. What each sign means did not change, nor did
anything in sections 2 to 8. The draw uses the profile built with v1.2 (eligible postings
with a sign: 1,632 of 86,302; per sign 1,518 / 56 / 51 / 10). Because the lists were
repaired while reading matches from the same population, the precision measured for the
flagged part is optimistic (section 8 applies).

**2026-12-10 (18:30 UTC on 9 December), the sample was drawn** with
`python -m governance.genuineness_check draw`, seed 20261210, on profile
`corpus-profile-v2` created 2026-12-09T18:19:55Z (warning signs `warning-signs-v1.2`),
ladder 2026-12-09T16:58:17Z. Population: Indonesia 6,280, ASEAN 12,568, OECD 67,454
eligible postings. Drawn: 80 random (40 / 20 / 20), of which 4 carry a sign; 20 flagged,
5 per sign (no sign had fewer than 5), from Indonesia 7, ASEAN 3, OECD 10. Text present
for all 100. Sheet: `DATA/corpus_checks/genuineness_v1/LEMBAR_PERIKSA_keaslian_v1.xlsx`
(100 rows); key: `sample.json` beside it. The sample file of this draw names the profile
but not the sign version (recorded here); later draws record it. Not yet read.

**2026-12-18, the sheet was answered and scored once (EXP-087).** 99 postings "asli", 1 "tidak
dapat dinilai"; none "meragukan" or "tidak asli". Random part, 95% Wilson: Indonesia 39 of 39
(91.0% to 100%), ASEAN 20 of 20 (83.9% to 100%), OECD 20 of 20 (83.9% to 100%), together 79 of
79 (95.4% to 100%; weighted 100%). Signs, judged "meragukan" or "tidak asli": no employer 0 of
7, personal e-mail 0 of 5, chat application 0 of 6, fee 0 of 6; unflagged random postings 0 of
75. Employer found: 99 of 99 checked.
How it was read, to be stated with the numbers: (a) the reader opened the posting's page and
read the description, which matched the sheet; most advertisements had expired, with the
description still shown; (b) "employer found: ya" means that the page leads to a company page,
which is weaker than section 5 (the employer's own site or a professional profile); (c) by the
session's timestamps the reading took under one hour, against about four hours planned;
(d) the one "tidak dapat dinilai" was given because the advertisement was removed, although the
sheet holds its text. No answer was changed after the scoring. In this sample the signs found
no doubtful posting; with 5 to 7 postings per sign this does not show that they never do.
