# DRAFT: does the trend say more than "next period is the same"? (addition to `holdback-v1`)

Status: **REGISTERED 2026-12-17 (`trend-check-v1`): read `PREREG_temporal_holdback.md`, not this draft.** What follows is the draft as approved. Written by the developer after the researcher's
"yes" to drafting it. It counts only when the researcher approves it, and it must be approved
**before the first posting dated 2027-01-01 or later is collected**. On approval it goes into the
evidence section of `PREREG_temporal_holdback.md`, with its date. No value of that registration's
section 2 changes.

## Why

The framework gives each tool and competency a trend ("naik", "datar", "turun") and lets the
trend count in the persistence weight (0.25, a starting value). The registered opening of July
2027 checks whether the same list is formed again. It does not check whether the trend helps to
know what comes next. In published tests of skill-demand forecasting, simple methods often do as
well as complex ones or better, so a reviewer will ask.

## The rule (general procedure)

1. From the development windows only, write down two guesses for each item's share of postings in
   the held-back window, before that window is opened:
   - **simplest guess:** the share stays what it was in the last development window;
   - **trend guess:** the last share plus the fitted change per window, never below 0 or above 1.
2. At the one opening, compare both with the share that is found.
3. Report one main figure: the mean absolute error of the trend guess divided by that of the
   simplest guess. Below 1, the trend helps; above 1, it misleads.
4. Give a 95% interval by drawing the items again with replacement; each item keeps both errors.

| The interval lies | What is said |
|---|---|
| wholly below 1 | the trend adds information about the next window |
| wholly above 1 | the trend is worse than the simplest guess |
| across 1 | not decided with these data |

## This study's values

| Item | Value |
|---|---|
| Main items | **tools and technologies** with at least 20 postings in the development windows (`min_item_postings`) |
| Second items, reported beside them | competencies that are matched between the two runs, with the number not matched |
| Development windows | the six-month windows used by `competency/temporal.py`, the last one 2026-07-01 to 2026-12-31 |
| Resampling | 10,000 draws, seed 20270701 |
| Third guess, reported only | the mean share of the last three development windows |
| Also reported | of the items labelled "naik" or "turun", how many moved that way, beside the same figure for all items |
| Groups | all postings together (main), then each country group, Indonesia first |
| Second reading | only postings from platforms present in both windows, so that a change of sources is not read as a trend |
| Fewer than 200 postings in the held-back window | exploratory, as already registered |

**Why tools are the main items.** A tool is counted by its name, so it needs no matching between
two runs. The list of competencies moves by itself when the evidence changes a little (EXP-072),
and that movement would be mixed with the trend.

## Limits stated in advance

- There are few development windows (four in run v17), so a fitted change is uncertain.
- One held-back window gives one look ahead of six months. It says nothing about longer periods.
- Items in one posting are not independent, so the interval is somewhat too narrow.

## Two questions for the researcher

1. **Tools as the main items, competencies beside them?** Recommended: yes.
2. **What follows if the trend is worse than the simplest guess?** Recommended: the released
   profile shows the trend as a description only, and its part of the persistence weight is set
   to 0 for the next version, with the result reported. The weights are not tuned on the
   held-back window.

## To be built after approval

A function that writes down the guesses with a checksum before the opening, the comparison
itself, tests on invented data, and rows in the configuration registry.
