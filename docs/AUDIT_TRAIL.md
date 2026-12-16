# Audit trail: what was done, who decided it, and what is still wrong

For independent auditors. Written 2026-12-17 by the AI coding assistant (Claude) that did the
work, at the researcher's request. It is a self-report: where a statement matters, use the check
beside it and do not take the statement on trust.

**In short**

- No result of the study exists yet. The experts' gold standard is unfinished (the pilot is about
  half done by the researcher's report of 2026-12-16). Every number so far comes from a
  development, rehearsal or engineering run.
- The independent audit of 2026-12-16 (by a Gemini model) was checked against the code. Most of
  the points put to the researcher were fixed. **Others were confirmed and are still open.** The
  experiment log entry of 2026-12-16 (EXP-080) did not name those; section 3 does.
- The most important open ones: the span verifier accepts part of a word, the E5 example search
  does not enforce the training split, the E6 router's triggers fire too widely, the ladder
  removes duplicates before it checks eligibility, and the hold-back guard stops withholding for
  every reader after its one opening.

## 1. Where the evidence is

| Question | Source | On GitHub? |
|---|---|---|
| What was run, with which settings and numbers | `docs/experiments/EXPERIMENT_LOG.md` (EXP numbers; entries are not deleted) | yes |
| What was fixed before any data existed | `docs/experiments/PREREG_*.md` (12 files); amendments are dated inside each file | yes |
| Every version, threshold and prompt hash | `docs/CONFIG_REGISTRY.md` (generated): 235 entries, 102 of them starting values that nobody has validated | yes |
| Current state and next steps | `docs/HANDOFF.md` | yes |
| The approved scope | `docs/IMPLEMENTATION_PLAN.md`, sole specification in the repository | yes |
| Sources and permission decisions | `docs/corpus/SOURCE_AUDIT.md` | yes |
| The postings, evidence tables and finished runs | `DATA/preprocessing/`, `DATA/competency/runs/` | no: the corpus is local only |
| The annotations | `DATA/gold_standard/collector/` | no |
| The independent audit itself | `docs/independet-audit/Gemini/independent_pipeline_audit.md`, SHA-256 starts `e9013137b0e710f9` | no |
| The approved proposal | `docs/proposal/PDF/proposal_coworking/` | no |

Three things that mislead a reader of the git history:

1. Commit dates are not authorship dates. Many files written before the approval of 2026-10-04
   were first tracked in one commit of 2026-10-20.
2. The history was rewritten on 2026-11-17 to remove the scraped corpus. Commit ids noted before
   that date no longer exist.
3. On 2026-12-17 the last commit of a push was replaced by `0b33ccd` with a forced push. Only
   two draft documents differ, in details that are not public yet; no code, number or rule
   changed. The researcher can give an auditor the details.

**Local differences left on purpose.** Nine tracked files show as modified in the researcher's
folder, and several files are untracked. They belong to a draft operating model that interview
informants must not see before their interviews end. The pushed code was tested without them. An
auditor who sees only GitHub sees 28 fewer registry entries than the working copy has (235
against 263).

## 2. Work since 12 December 2026

Earlier work is in the experiment log (EXP-001 to EXP-069). "Researcher" means the researcher
decided it; the assistant's proposals are named as such. Agreement of the promotors is recorded
as the researcher reported it; no document is held here.

| Date | What | Who decided | Log |
|---|---|---|---|
| 12 Dec | Run v20 with a newer skill dictionary. A 0.19% change of the evidence regrouped about a fifth of the list. v20 was not made the current run | Researcher (wait for the rebuilt pool) | EXP-070 |
| 12 Dec | A measure of how much the list moves by itself | Researcher | EXP-072 |
| 12–13 Dec | A steadier first grouping step, as a switch that is off by default | Researcher: on for the next full run | EXP-073 |
| 13 Dec | The minimum stability registered before any confirmatory run | Researcher; not yet shown to the promotors | EXP-074 |
| 13 Dec | Two more grouping rules tried and read blind. One is used in the next full run, one is not | Researcher, on the assistant's recommendation | EXP-075 |
| 13 Dec | A report of where postings fall outside the list | Researcher | EXP-076 |
| 13 Dec | A stricter grouping rule, with its pass mark written first. **Paused: see below** | Researcher left it to the assistant | EXP-077 |
| 13 Dec | Postings in languages the extractor cannot read stay in the pool for now | Researcher | `docs/HANDOFF.md` |
| 16 Dec | Batch service for paid model calls. Built; no real batch sent | Researcher | EXP-079 |
| 16 Dec | The independent audit checked and partly acted on | Researcher, point by point | EXP-080 |
| 16 Dec | Forms for a rating study of the statements. Rehearsal only, no registration | Researcher asked for it; design choices open | EXP-081 |
| 17 Dec | The future weight moved to the Future of Jobs Report 2027. No row checked by a person, so it changes no order | Researcher | EXP-082 |
| 17 Dec | A sensitivity check that resamples posting groups instead of sentences | Researcher; promotors agreed by the researcher's report | `PREREG_gold_standard_size.md`, section 3a |
| Dec | The December collection round. One platform answered HTTP 403 and its sessions are still open; nothing was done to get round the refusal | Standing decision of the researcher | EXP-065 |
| 17 Dec | Six commits pushed, `dd3c80c` to `0b33ccd` | Researcher | git |

**EXP-077 needs an auditor's attention.** Its trial run `e0_pool_all_v20_steady_line` has been
finished on disk since 2026-12-13 11:58, about seven minutes after it started. Its pass mark
(stability, two blind reading sheets, reach) has not been applied, and the log entry has no
result. The independent audit of 16 December quotes a few counts from that run. The pass mark was
written before the run and must not be changed because of those counts.

**The corpus after the new domain filter** (ladder run `20261216T171618Z`, EXP-065): 311,412 raw
records, 177,506 unique, 89,619 eligible, of which Indonesia 6,376, ASEAN 16,164 and OECD 67,079.
The corpus profile and the sentence pool have not been rebuilt, so every competency run still
rests on the older pool.

**Cost.** Metered paid model calls recorded over the whole project: $12.06 (upper bound $12.64).
The table at the end of the experiment log gives each one. None is recorded since 4 December.

## 3. The independent audit, finding by finding

The audit read the code as pushed on 2026-12-11 (`4dc7c6d`), so it could not see work that was
still uncommitted; it also read finished runs in the main folder. Nothing of its own code was
merged. "Confirmed" means the assistant re-read or ran the code on 2026-12-16 or 2026-12-17.

### 3.1 Fixed

| Finding | What stands now | Check |
|---|---|---|
| A1. The sealed test could be opened once per model | One opening, for the selected configuration and the comparators declared beforehand (`test-opening-v1`). A forced reopening needs a written reason | `PREREG_test_opening.md`, `tests/test_split_seal.py` |
| A2, first half. The theme audit read held-back postings | It reads through the guard | `tests/test_themes.py` |
| B4, in part. A weak title such as "Business Developer" counted as software work; patterns for C++, C#, .NET, "West Java", "rest of the team" and "Three.js" were wrong; letters outside a–z were ignored in duplicate texts | `tabel-3.9-v1.1`. The researcher chose a narrower rule than the audit proposed | EXP-080 has the counts of all three versions |
| C8, in part. No classifier conflict counted as high risk; a lower status could overwrite a higher one; additions were proposed from a corpus nobody had declared valid | `d3-routing-v2` (dated amendment) and `delta-v2` | `tests/test_fivetag.py`, `tests/test_competency.py` |
| D9, in part. The KKNI confidence was read after the tie-break | It is read before it: 7 to 10 confident of 972 in run v19 | EXP-080 |
| Moderate. A seeded agreement interval changed between runs; contradictory answers were not flagged; the gate could overwrite its input | Corrected; no registered value changed | `tests/test_iaa.py`, `tests/test_after_annotation.py` |
| Roadmap 7. A missing occupation match kept core skills such as "Perform debugging" off the working list | `contract-v4`: it blocks only the formal step. On run v19, 126 competencies would join the 468, some of them noise | EXP-080 |

Run v19 and profile draft 14, which the dashboards show, were made **before** these fixes.

### 3.2 Not taken over, by decision

| Finding | Decision and reason |
|---|---|
| A minimum number of Indonesian postings for each competency | Researcher, 2026-12-03: show Indonesian figures separately, set no minimum. The audit counted 45 of 468 working items with no Indonesian posting and 205 with fewer than five |
| Items marked "not work" or "mixed" should leave the list | Researcher, 2026-11-21: mark them, do not remove them |
| Competencies split by cognitive level | Researcher, 2026-11-20. One posting can therefore count on several levels of a family, so demand must not be summed across levels |
| The audit's wider domain filter | Researcher, 2026-12-16: the narrower one |
| An extra completeness check in the main gate | Assistant: it would change a registered rule |
| Count unusable model answers as wrong in the audit accuracy | Assistant: they are never applied; their number is shown beside the accuracy. An auditor may disagree, because the accuracy then covers only usable answers |

### 3.3 Confirmed and still open

None of these has been corrected. "Before" says when it must be settled.

| Finding | What the code does | Before |
|---|---|---|
| C6. Span verifier | `labeling/verify.py` finds "Java" inside "JavaScript" and "Go" inside "Google". An answer whose spans are all rejected still has the status VALID | silver labels, E4–E6 |
| A3. E5 example search | `Retriever` in `fivetag/llm.py` refuses rows marked `test` only. Development or unmarked rows pass; there is no minimum similarity; only the identical sentence is excluded | E5 benchmark |
| C7. E6 router | The confidence band contains the rule extractor's fixed values; any unknown capitalised word and any "/" triggers the model. The answer is checked for matching text but not by `labeling.verify`. The thresholds are starting values, to be fixed on the development split | E6 benchmark |
| B5. Corpus ladder | Near-duplicate search runs only on records that pass the domain rule, yet feeds the count of unique records. Duplicates go before content, language and source exclusion, so both copies can be lost. Matches are not confirmed by an exact comparison | the confirmatory corpus count |
| A2, second half. Hold-back | After the one opening in July 2027, ordinary development reads are no longer withheld, and no warning is given | July 2027 |
| B4, remainder | A strong title overrides the non-job filter: "Free Software Developer Bootcamp" and "Kursus Web Developer Gratis" are still accepted | the next pool |
| C8, remainder | P3's cost leaves out answers already paid for in P2, so the costs cannot be compared. The text report still counts only "kandidat tinjauan". The P1–P3 runner keeps spans whose model answer was unusable and does not send them to a person. "Mengurangi" can be proposed on a very small decline | P1–P3 |
| D9, remainder | Matching short English phrases to long Indonesian regulation text is weak: 10 of 972 confident. KKNI decides nothing in the chain, but the level shown should not be relied on | expert review |
| D10. Cohesion | After rare phrases are attached and after the split by level, cohesion is not measured again; after a merge it is a weighted mean. The draft priority score reads it | registering the priority score |
| D11. Time analysis | Volatility uses the population standard deviation, and an item seen in one window can read "rendah". The advice to recommend at a broader level (`recommend_at`) is computed but reaches no later step. `load_prior` does not look at whether a person checked the row | any trend claim |
| D12. Formulation switches | The second reading of "too general" and the carry-over of old entries pass only one of the rule switches. The normal settings are unaffected; an ablation that turns another switch off is not a clean one | any ablation of these rules |
| D12. Priority score | In the demand form the weight of prevalence is not used, and with all other weights at zero the other components still count. The score is a draft and orders nothing | registering the priority score |
| Sentence filter | A line such as "Job Type: Full-time" at the top of a posting without other headers puts all later sentences in the "admin" zone, which is dropped. Word weights are fitted on all sentences before the held-out split. The filter is unvalidated | the next full run |
| `train_720` | The size-matched training part removes groups with one sentence first | the cross-country benchmark |
| E4 against E5 | The raw reading strips code fences; the strict verifier rejects them | E4/E5 benchmark |
| D1/D2 | Both read the same dictionary, so their agreement is not independent evidence. One lookup table is built from an unordered set. Initials of dictionary terms count as technology or knowledge anchors | D1–D3 benchmark |
| Label alignment | `labeling/align.py` merges overlapping spans without looking at the label. How often that makes a false conflict was not measured | silver labels |
| Intervals | Agreement intervals still resample sentences. The posting-group check exists only where section 3a of the registration names it | reporting |
| Audit part 5 | Own small fixes of the audit that were not taken over: Indonesian passive verbs in the coverage match, and the curriculum page's use of the written Indonesian statements, its sorting and its caching | the next profile |

### 3.4 Not examined

The assistant has not checked these claims and takes no position on them: the McNemar test on
unclustered sentences; made-up "untuk ..." outcomes and tools outside the top eight in
`formulate.check`; the treatment of a cell's lowest item and of a missing Indonesian share in the
priority score; the statistical power of the trend test at three windows; the audit's correlations
and overlaps for runs v19 and v20 (its sections 3.1 and 5.1); and its reading of 55 sampled
statements (3.2), except where a row above covers it.

## 4. Mistakes made and corrected

| Mistake | How it was found | Correction |
|---|---|---|
| EXP-080 reported what was fixed and did not list the confirmed findings left open | Writing this record | Section 3.3, and a dated addition to EXP-080 |
| The researcher was told that three sessions of the refused platform were saved. They were not; a plan file had been read as if it were a result | The collection log showed HTTP 403 | Corrected to the researcher and in the report, the log and the hand-off |
| The report of 13 December placed the annotators' calibration before the pilot | The runbook | Corrected in the report of 17 December |
| Two modules stopped with an error on a computer without the corpus profile | Testing a clean checkout before the push | Fixed; 11 of 11 tests pass there |
| Two pushed draft documents carried details that are not public yet | The second AI session | Commit replaced, see section 1 |

Earlier mistakes stay in the log and in `CLAUDE.md`, section 4. The gravest for an auditor: four
synthetic agreement reports once stood in the real evidence folder; they are quarantined and
`tests/test_iaa_provenance.py` guards against a repeat.

## 5. What the checks showed

- **Tests on a clean checkout of the pushed code, 2026-12-17:** 1,260 tests, 1,244 passed, 14
  skipped, 2 failed. The two failures need files that are only on the researcher's computer (the
  SKKNI reference and the pilot sample). Two stand-ins were needed: an empty access-token file and
  a link to the Python environment.
- **What the tests do not show.** Five older suites contain no runner: they print nothing and
  report success without running a test (`CLAUDE.md`, section 3). There is no automatic test
  service. Passing tests show that the code does what its author meant, not that the method is
  valid; every open finding in 3.3 passed the tests.
- **Scan of the 10,544 added lines before the push:** no keys, links, real posting ids or e-mail
  addresses.

To repeat a check on Windows, with the environment in `.venv-ml`:

```
.venv-ml\Scripts\python.exe tests\test_split_seal.py      # any suite by its name
.venv-ml\Scripts\python.exe -c "from labeling.verify import _occurrences; print(_occurrences('We use JavaScript', 'Java'))"
```

The second command prints `[7]`: finding C6 is open. It should print `[]` once it is fixed.

## 6. The part played by AI

- Claude wrote the code, the tests, the log entries and this record. A second Claude session
  writes the manuscripts. The researcher decides; a message between the two sessions is never
  taken as approval.
- The "blind readers" in EXP-073 and EXP-075, and the judges in earlier entries, are Claude
  subagents. They are not experts, and they come from the same model family as the author of the
  code.
- Paid language models write the Indonesian statements and mark doubtful ones. No expert has
  judged any of them.
- The annotators do not see model output.
- The independent audit was also made by an AI model. No human expert has audited the code.

## 7. What an auditor should ask next

1. Were the findings in 3.3 settled before the step named beside each one?
2. Was the pass mark of EXP-077 applied as written?
3. Did any threshold in `PREREG_pilot_gate.md` change after the pilot began? It should not have.
4. Have the promotors seen `PREREG_test_opening.md`, the amendment in
   `PREREG_d3_conflict_routing.md` and `PREREG_minimum_stability.md`? On 2026-12-17 they had not.
