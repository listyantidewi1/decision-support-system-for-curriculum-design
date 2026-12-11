# Marker themes: what the list rests on

`marker_themes_v1.tsv` is the list of marker themes ("tema penanda") that the demand-theme
audit (`competency/themes.py`, step `theme-audit-v2`) traces through a finished run. The
proposal asks for that audit "untuk menguji apakah suatu tema memang didukung bukti dalam
korpus atau justru dipaksakan" (§3.3.1, the section that begins on p. 86) and "untuk memastikan
tema penanda tidak dipaksakan muncul" (§3.6.3, the section that begins on p. 125). The proposal
is a .docx without fixed pages; a page here is where the section begins by the document's own
table of contents.

**Status: REHEARSAL list (`list` = `gladi` in every row). It is the developer's list, not the
study's.** It must not be cited as the marker themes of the study. The audit prints this on
every output.

## What version 1 is

The nine probes of the pre-approval demand-theme audit, `THEME_PROBES` in
`pipeline_scientific_audits.py` (written before 2026-10-04; that file is not edited, the old
chain behind the old dashboards still reads it). The probes have no recorded source: a
developer chose them. Three of them are tool or product names (Python, Kubernetes, and the
cloud products of `cloud_iac`), and several others are mostly product names (Airflow, Spark,
pytest, Jest, Cypress, Selenium, Terraform).

What was carried over and what was changed, row by row:

| Column | In version 1 |
|---|---|
| `theme_id`, `label_en` | the `id` and `label` of the old probe, unchanged |
| `terms_en` | the old regular expressions written as terms: `\bpython\b` is `python`; `\bapi(s)?\b` is `api` and `apis`; a pattern open at its end (`\bdebug`, `\bdata pipeline`) is a term ending in `*` |
| `terms_id` | ADDED by the developer on 2026-12-03 (the old probes were English only): Indonesian words for the same theme. The developer's choice, unreviewed |
| `label_id` | ADDED: an Indonesian label for the dashboards |
| `assessable` (old) | DROPPED: the old audit called a theme "strong" when an activity word stood near it; this audit asks instead whether a competency's statement names the theme |

## How a term is matched

Whole words only, case-insensitive: a term matches when no letter or digit stands directly
before or after it. A term ending in `*` may continue with letters (`debug*` matches
"debugging"). Several words must stand in that order, separated by spaces. So `rest` does
NOT match "RESTful", and does match "the rest of" (a weakness of the old probe, kept).

## What the real list must be

The audit is only honest if its list is fixed and dated BEFORE the run it checks; a list
chosen after reading the output would always agree with it. The developer's recommendation to
the researcher (design of 2026-12-02, item "dacum"):

1. official expectations: the elements of the PPLG/RPL concentration in Spektrum Keahlian and
   the SKKNI programming unit groups;
2. the future domains already listed in `future_domains.csv`;
3. the themes the Define informants name as important, added by the researcher after the
   interviews.

A new list is a new file (`marker_themes_v2.tsv`), with its date, its source in every row and
`list` = `penelitian`; its SHA-256 is registered in `governance/config_registry.py` before the
run it audits. Version 1 stays as the labelled rehearsal list.

## What the list never does

It is a probe, never a seed: no grouping, structure, statement, formulation or qualifier code
reads it (`tests/test_themes.py` checks the sources of those modules). A theme the postings do
not support is reported as "tidak direkomendasikan dari korpus ini"; it is never added.
