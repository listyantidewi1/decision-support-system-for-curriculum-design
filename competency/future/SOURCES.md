# The external prior: what it rests on, and what it does not

## Version 2 (2026-12-17): The Future of Jobs Report 2027. This is the version in use

The researcher decided on 2026-12-17 that the future weight rests on the 2027 edition in place
of the 2025 edition the proposal names (note of the change, with the reasons:
`docs/proposal/CATATAN_PENYIMPANGAN_2026-12-13_FoJR2027.md`). Version 1, described below this
section, stays on disk as it was.

| | |
|---|---|
| Report | World Economic Forum, *The Future of Jobs Report 2027*, December 2026, ISBN 978-2-940631-52-0 |
| File | `docs/proposal/PDF/WEF_Future_of_Jobs_Report_2027.pdf` (local, not in git), supplied by the researcher, saved 2026-12-17, 345 pages |
| SHA-256 | `cc11124e453ed6ef215d3e1376d0ee8539d908fa96c9243361a1ec2c2ff117d4` |
| Survey, horizon | May to September 2026; 2027 to 2032 |
| Figure used | Figure 3.6, p. 43: the global **net increase** as printed. The Indonesia profile is for the discussion only |

**How the figures were copied.** They are printed as numbers, not read off a chart. A program
took the text of page 43 and compared it with `competency/build_future_v2.py`: all 34 net
figures and all 102 shares (decrease, increase, stable) agree, and each net figure equals
increase minus decrease within one point of rounding. That is a check by a program. **No row is
`checked`**: only the researcher's marks on `LEMBAR_PERIKSA_external_prior_v2.xlsx` do that, and
until then no row orders anything.

**Rows.** 32 of the 34 skills. "Constructing and installing" and "Handling and processing
material resources" have a net increase of 0 and are neither rising nor declining. No skill of
the figure declines. The 12 rows of other reports are those of version 1; they order nothing.

**Links.** Terms of version 1 were carried to a 2027 skill where its 2025 row has a counterpart;
others were added for skills version 1 had no row for (author `developer draft 2026-12-17`).
None is reviewed. Left out on purpose, because the report has no such skill: the cloud and
container terms (docker, kubernetes, aws, ci/cd ...; the report treats cloud as a technology
trend, not as a skill), e-commerce and platform terms, AI ethics and governance terms, and
"troubleshooting". "Quality assurance" and "software testing" are not linked to "Quality and
risk management", which is a management skill. `competency.build_future_v2.not_carried()`
lists them all.

**The 2025 edition** is no source of the order, because under the maximum its higher figures
would win (Programming: +27 against +12). `edition_match_v1.tsv` gives the 2025 counterpart of
each skill. It is used twice: as a label in the note of each row, and in the sensitivity check
`--editions-must-agree`. The report prints no table from old to new names; the relation (same,
wider, narrower, split, merged, new, unclear) is the developer's reading. No class "rising, but
weaker" is computed: its limit is the researcher's to set first.

---

# Version 1 (2026-12-03), kept as it was written

`external_prior_v1.tsv` lists the skills an external report names as rising or declining.
`concordance_v1.tsv` says which term or tool category of the corpus points to which of those
rows. `competency/future.py` (step `future-v1.1`) reads both and gives a competency a
future-relevance value when one of its member skills reaches a row that a person has
compared with its report.

**Status: DRAFT, unchecked, unreviewed.** Version 1 was made by the developer on 2026-12-03
without the report at hand (it is not in the repository and no network was used). It must not
be cited. What has to happen before it can be is listed at the end.

## What version 1 is

It is the pre-approval file `future_domains.csv` (repository root, written 2026-05-12),
carried row by row into the new layout by `competency.future.draft_rows()`:

- 24 rows, one per row of that file, with its id, its name and the source it cites.
  12 cite `WEF_FutureOfJobs_2025`, 6 `ONET_BrightOutlook_2024`, 3
  `McKinsey_FutureOfWork_2025`, 2 `ESCO_v1.2_2024`, 1 `Expert_consensus`.
- 321 term links, one per example term of that file.
- Nothing was added to what that file says, and nothing was corrected.

`future_domains.csv` itself was not edited: the pre-approval chain behind the old dashboards
still reads it.

## What is deliberately empty or carried over

| Column | In version 1 | Why |
|---|---|---|
| `published_figure` | empty in every row | No figure was copied from any report. The developer did not have the reports and invented none. |
| `locator` | empty in every row | No page or figure number is known. |
| `score` | the `trend_score` of `future_domains.csv` (absolute value) | Those scores were set by hand before the proposal was approved; the generator of that file calls them "ordinal judgements". No rule derives them from a report. `score_rule` says `legacy-hand-set`. |
| `report_skill` | the name used in `future_domains.csv` | Not yet the report's own wording. |
| `checked` | `no` in every row | No person has compared a row with its report. |
| `reviewed` (concordance) | `no` in every row | No person has read the links. |

So a value this step shows today is a hand-set number from a pre-approval file, attached to a
source name. It is good enough to exercise the method and to show what the method reaches. It
is not what the report says.

## Rows to look at first

Read from `future_domains.csv` and from the docstring of its generator
(`ingest_future_domains.py`), which names ten skills of the report and the rows they were
mapped to:

- `WEF04` (cloud computing), `WEF05` (digital platforms) and `WEF07` (human-AI collaboration)
  cite the WEF report but are not among those ten skills. Check that the report lists each
  as a skill before it orders anything.
- `DEC01` and `DEC03` cite the WEF report; the docstring derives them from declining
  *roles*, not skills.
- `MCK04` and `MCK05` carry a McKinsey id and cite the WEF report.
- `MCK03` cites McKinsey, while the docstring maps two WEF skills (leadership, talent
  management) to it. It is not in the order.
- `MCK02` is `Moderate_Growth` in one column of the old file and `Stable` in another.
- The term `digital payments` sits in two rows of different sources (`WEF05`, `ONET06`).

## Which rows can move a competency

**Today: none.** A row gives a lift only when a person has compared it with its report
(`checked` = `yes`; `FutureConfig.checked_rows_only`, on by default), and no row of version 1
has been. Every row is therefore shown beside a competency as a label with its note, and
orders nothing. This is a rule for all rows, not a list of doubted ones: the proposal wants a
raise that "dapat ditelusuri ke sumber WEF" (3.3.4), and a row nobody compared with the
report is not traced to it.

To see what the method reaches before the rows are checked, a run can be told by name to
let unchecked rows order (`python -m competency.future --run <dir> --include-unchecked-rows`).
That is an engineering exercise: its file is `future_relevance_unchecked_rows.json`, its
first line says what it is, and no profile reads it (`competency.profile.build` refuses a
side file made that way). In the first exercise on run `e0_pool_all_v16`, row `WEF04`, whose
own note says it may not be a skill of the report, decided most of the lifts.

Among the checked rows, only those whose source is in `FutureConfig.sources_in_order`
(starting value: the WEF report
only) give a lift, and only rows marked `rising`. A row of another report is shown beside the
competency with its own name and moves nothing. A row marked `declining` is a label and never
lowers (`allow_lowering` is off). A row without a published source, or with the source
`Expert_consensus`, is "saran, bukan bukti": it is loaded, shown and can never order, whatever
the configuration says (proposal 3.6.5).

## The category links

Eleven rows of the concordance have the kind `onet_commodity_title`. They let a tool reach a
row through the O*NET commodity title that `fivetag/lexicons/v3/ONET_DERIVATION.tsv` records
for it, so that tools need not be listed one by one. They are the developer's proposal
(author `developer draft 2026-12-03`), drafted only where the category title names the
subject of the row in its own words: cloud, security, networks, data analysis, data mining,
testing, databases, project management. Several categories of that file were left unlinked
because the names under them are mixed (for example the title for database query software
also holds a cloud platform and a machine-learning library).

No link uses an ESCO parent group. `ESCO_ICT.tsv` has four parent groups only (computer use;
database and network design and administration; software and applications development and
analysis; not elsewhere classified), and none corresponds to one skill of a report. The kind
`esco_parent_code` is supported by the loader and tested; no row was drafted for it.

A link is a judgement the report did not make. Every value shown for a competency therefore
names the member skill, how it matched, the row and the source.

## The rule for a checked row

When a row is checked against its report: put the report's own figure for the skill in
`published_figure` (in percent), the page or figure number in `locator`, set `score_rule` to
`figure-percent-v1` and `score` to the figure divided by 100 (kept inside 0 to 1), and set
`checked` to `yes`. The loader refuses a checked row without a source, a figure or a locator,
and a score that is not the rule applied to the figure. Which figure of the report is used
(for example the share of employers who expect the skill's use to rise) is the researcher's
decision; the rule is a starting value. A changed row is a new version of the file.

## Before this can be cited

1. The researcher or the developer copies the report's skill list and figures from the
   report itself, with pages (WEF, *The Future of Jobs Report 2025*,
   https://www.weforum.org/publications/the-future-of-jobs-report-2025/).
   **Prepared 2026-12-04 (EXP-060):** the checking sheet
   `LEMBAR_PERIKSA_external_prior_v1.xlsx` (this folder) gives, for each of the 24 rows,
   the report's own skill name, its Figure 3.4 net-increase figure, the PDF page and one
   exact quote, all taken from the PDF she supplied (`docs/proposal/PDF/`, SHA-256 prefix
   F25987C0DEE6EBA2); all 47 quotes were matched mechanically against the text of their
   page. In short: of the 12 rows citing WEF, 2 match a report skill exactly (WEF03,
   WEF08), 6 partly (WEF01 and WEF02 are the same report skill, "AI and big data"), and
   WEF04 (the word "cloud" does not occur in the report), WEF05, WEF07, DEC01 and DEC03
   are not report skills. She marks each row and decides; the developer marks nothing.
   A version 2 of this table is made only from her marks.
2. Rows the report does not list as a skill are removed or moved to another source.
3. The researcher reads the concordance; it then goes to the expert review with the verb table.
4. The promotors agree which reports may order, the aggregation rule and the share of the
   order given to the future relevance.
