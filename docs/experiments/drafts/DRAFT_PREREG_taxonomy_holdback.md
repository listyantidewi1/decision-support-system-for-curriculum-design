# DRAFT pre-registration — what the taxonomy measures at the hold-back opening (`taxonomy-holdback-v1`)

**Status: DRAFT, written by the developer on 2026-12-11. Nothing here is in force.**
When the researcher accepts it, it is copied to
`docs/experiments/PREREG_taxonomy_holdback.md` with her date and answers, and this
draft stays unchanged as the record of what was proposed.

**Must be registered before** the first posting dated inside the held-back window
is collected, which is the January 2027 collection round. In practice: by
**31 December 2026**.

---

## 1. Why this is needed

`PREREG_temporal_holdback.md` (`holdback-v1`, registered 2026-12-03) fixes the
held-back window, its single opening and the measures of the competency analysis
(top-K overlap and rank correlation of demand). The taxonomy article uses the same
window for a different question: does a taxonomy release built on development
postings describe postings it has not seen? It proposes three measures for that
question, but they are fixed nowhere with a date. This document fixes them.

Everything else is taken from `holdback-v1` unchanged and is not repeated or changed
here: the window (2027-01-01 to 2027-06-30), the end of development (2026-12-31),
the single logged opening in July 2027, the rule for undated postings, the country
groups, and the floor of 200 postings below which the whole result is exploratory.

## 2. What is compared

- **The release R.** The taxonomy release built by the frozen taxonomy
  configuration from all development postings (dated up to 2026-12-31), before
  human review. It is the last release of the back-tested sequence of the article's
  section 5.4. It uses only postings and reference files available on 2026-12-31:
  a reference version published later (for example an O\*NET release of 2027) is
  not used to build R, because it could contain names that first appear in 2027.
- **The held-back evidence H.** The evidence of the held-back postings, extracted,
  filtered and normalized at the opening by the same frozen configuration as R
  (same extractor, sentence filter, normalizer and alias dictionary). Nothing in R
  is changed after the opening.
- **Reference values.** The same three measures computed for each pair of
  consecutive back-tested releases (release built up to window *t*, compared with
  window *t* + 1). They show what the measures usually look like one window ahead.
  They are reported beside the held-back values; they are not a pass mark.

## 3. The three measures

All counting follows the framework: a posting that repeats a form counts once.

**M1. Alias coverage.** Among the pairs (posting, normalized form) of the
held-back postings, the share whose normalized form already belongs to a concept of
R, whatever that concept's lifecycle state (active, dormant or retired). Forms on
the stop list are left out of both parts of the share. Reported for all five
branches together (primary), per branch, and counted by distinct normalized form
(secondary). The 95% interval comes from a bootstrap over employer or template
groups (2,000 resamples, fixed seed), because postings of one employer are not
independent.

**M2. Concepts missing from R.** Concept formation (the article's Equation 2,
frozen floors) is run on all held-back postings together. A candidate concept *h*
of H counts as known when some concept *c* of R has overlap J(*h*, *c*) ≥ τ, or
contains most of its forms, in(*h* → *c*) ≥ μ (Equation 5, frozen values).
Otherwise it is missing. Reported: the number of missing candidates per branch, out
of all candidates H forms; the share of postings that name at least one missing
candidate, with its interval; and the full list of missing candidates with their
forms and counts, in the supplementary material.

**M3. Emerging concepts that last.** Let E be the concepts of R marked emerging. A
concept of E is still active when the held-back postings that contain one of its
forms (the forms of R, not re-clustered) meet the floors on postings and employer
groups of Equation 2. Reported: the share of E still active, with a Wilson
interval, and beside it the same share for the active concepts of R that are not
emerging, so that a reader can see whether new concepts last as often as
established ones.

**Country groups.** M1 and the posting share of M2 are reported per country group,
Indonesia first, and for all postings together. Concept formation (M2) and the
activity test (M3) are run on all held-back postings together, as the framework
forms concepts on the pooled corpus: the floors of Equation 2 would rarely be met
by one country group's postings in six months. For each missing candidate and each
emerging concept, its share in the Indonesian postings is given beside it, with its
interval.

**Also reported**, as `holdback-v1` requires: the number of held-back postings per
country group and platform beside the last development window, and the number of
held-back postings that repeat an earlier advertisement.

**No pass mark.** Part of any difference between R and H is the market itself.

## 4. When the result counts as confirmatory

All three must hold:

1. This registration is dated before the first posting dated inside the window is
   collected.
2. Before the opening, the taxonomy configuration and the release R are frozen,
   and their hashes are written into a freeze record that the selection receipt
   names. (No code for this exists yet.)
3. The measures are computed at the single opening of `holdback-v1`, from the same
   read. There is no second opening.

If point 2 is not met in July 2027, because the taxonomy stages are not finished,
the opening is not delayed for the taxonomy. Any taxonomy measure computed later on
the held-back postings is reported as exploratory, with the reason.

## 5. Limits stated in advance

- The configuration was tuned on development windows, so the reference values of
  section 2 are likely more favourable than the held-back values.
- H is one half-year. A concept may fail to form in it for lack of postings, not
  because demand ended; M3 is read with the posting counts beside it.
- The platforms collected may differ between the development windows and H. Every
  value is printed with the mix of each window.

## 6. Questions for the researcher

| | Question | Developer's recommendation |
|---|---|---|
| Q1 | Do you accept the three measures M1–M3 as defined in section 3? | Yes |
| Q2 | Is R the automated release before human review? The alternative is the release after review, which may not exist by July 2027, and whose reviewers could be influenced by what they learned in 2027. | The automated release. If a reviewed release has been marked valid before the opening, report it beside as a secondary result |
| Q3 | Do you accept the reference values from consecutive back-tested releases (section 2)? | Yes |
| Q4 | Do you accept that concept formation and the activity test run on all held-back postings together, with the Indonesian share beside each concept (section 3, "Country groups")? | Yes |

After registration, section 5.6 and the decision note in section 4.3 of the
taxonomy article are updated to match.

---

## Approval

| | |
|---|---|
| Accepted by the researcher | not yet |
| Agreed with the promotors | not yet |
| Code that computes M1–M3 and writes the freeze record | not yet |
