# Audit trail: what was done, who decided it, and what is still wrong

For independent auditors. Written 2026-12-17 by the AI coding assistant (Claude) that did the
work, at the researcher's request. It is a self-report: where a statement matters, use the check
beside it and do not take the statement on trust.

**In short**

- No result of the study exists yet. The experts' gold standard is unfinished (the pilot is about
  half done by the researcher's report of 2026-12-16). Every number so far comes from a
  development, rehearsal or engineering run.
- The independent audit of 2026-12-16 (by a Gemini model) was checked against the code. Most of
  the points put to the researcher were fixed that day (EXP-080). The others, which that entry did
  not name, were listed here as open and were repaired on 2026-12-17 (EXP-083, section 3.3).
- Four matters stay open (section 3.4). The main one: **no rule has been validated against
  people**, because the gold standard is not finished. The assistant that made the faults also
  made and tested the repairs; nobody else has reviewed them yet.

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

### 3.3 Fixed on 2026-12-17 (EXP-083), at the researcher's word "fix all the open findings"

Until that day these were listed here as confirmed and open. Each repair is a general rule with a
switch that gives the old reading back, and a test. **No finished run, published draft or number
in the log was changed**; the repairs act from the next run on.

| Finding | What stands now | Measured effect |
|---|---|---|
| C6. Span verifier accepted part of a word; an answer that lost every span counted as valid | A span must be whole words; such an answer is no longer counted as a valid empty one (`labeling` 0.2.0) | On 14 stored runs (2,493 answers): no half-word span had ever been returned; 32 answers had lost every span |
| A3. E5 example search | Examples come from rows marked `train` only, unless a stand-in pool is named. A least similarity, no near copy, none of the same posting group (`retriever-v2`) | On 209 development sentences: 7% have a fourth example under the least similarity; 2 had a near copy |
| C7. E6 router | The rule extractor's fixed values are not read as confidence; a compound is one mention; a capitalised word needs context; the model's answer goes through `labeling.verify` (`router-v2`) | On 3,000 sentences: 40.5% sent to the model, was 67.6%. The thresholds are still starting values |
| B5. Corpus ladder | Duplicates are searched among all unique records, a match is confirmed by its exact similarity, and of a set of copies one that passes the other rules is kept (`governance` 1.2.0) | On the same 311,412 records: unique 177,506 to 172,040; eligible 89,619 to 90,259; Indonesia 6,376 to 6,395 |
| A2, second half. Hold-back | After the opening in July 2027, development reads stay withheld until a second, logged step releases the window; every report then carries a warning. Dated amendment in `PREREG_temporal_holdback.md` | none yet: the window has not begun |
| B4, remainder | A title that offers training or a free course is decided by its description (`tabel-3.9-v1.2`). The audit's own list would have removed real jobs, for example an engineer for an anti-scam product | Of 234,327 distinct records, 80 have such a word and 8 had been kept by the title alone |
| C8, remainder | Each pipeline also reports what it would cost alone, whoever paid first. An unusable answer sends the conflict to a person. The text counts the working list. "Mengurangi" needs a decline the time analysis itself calls a decline (`delta-v3`) | On run v20, 22 competencies fall in every window, before and after |
| D10. Cohesion | Every competency gets the figure of its own phrases (`evidence.cohesion_own`); the draft score reads that one | On run v20 the two figures rank the competencies quite differently (Spearman 0.39, 846 competencies): the finding was right |
| D11. Time analysis | Sample standard deviation; one window gives "tidak cukup data"; only rows a person has checked are read as prior; the advice to recommend at a broader level is written beside each tool and shown on the page (`temporal-v3`) | On run v20: "tinggi" 216 competencies, was 187; 4 of 169 tools are recommended at their group |
| D12. Formulation switches | One place gives all six switches to every reading | none at the normal settings |
| D12. Priority score | With all other weights at zero the score is demand alone; the text says that demand is the anchor and its weight is not read | none: the score orders nothing |
| Sentence filter | A "Job Type: Full-time" line labels only itself. Words are weighted on the training postings only when agreement is reported (`zoning-v3`) | 436,884 of 662,248 sentences kept, was 429,890. Agreement with the headers was 0.830 with the leak, 0.821 without it, and is 0.829 with the new rule |
| `train_720` | Groups are removed at random whatever their size | no such file had been made from real labels |
| E4 against E5 | Both accept a code fence; strict validity is reported beside it | no benchmark has been run |
| D1/D2 | Word lists in a fixed order; initials need three letters; agreements that rest on the same dictionary entry are counted apart (`typing-v2`) | D1 and D2 still share the dictionary: their agreement is not independent evidence |
| Label alignment | Spans with the same label are paired first | Conflicts in the stored runs 105 to 96, accepted spans 1,080 to 1,083; all of it came from the whole-word rule, none from the pairing |
| Audit part 5 | Indonesian passive verbs are read; the curriculum page compares the written Indonesian statements, follows the chosen order and loads its model once | The passives change nothing in today's references: none of their parts states a capability only in the passive |

**Found while repairing, not by the audit:** the rule that keeps the skill list at the start of a
line when an employer text was merged to its end had been written and tested for `zoning-v2`, but
the chain never called it (869 such lines in the pool of run v20). It does now.

`--zoning-v2` gives the old sentence filter back, for reproducing the runs up to v20.

### 3.4 Still open

| Finding | Why it stays open |
|---|---|
| D9, remainder. KKNI | Matching short English phrases to long Indonesian regulation text is weak: 10 of 972 confident. KKNI decides nothing in the chain, but the level shown should not be relied on before the experts' review |
| Intervals | Agreement intervals resample sentences, as registered before the data. The posting-group check exists only where section 3a of the registration names it. The pilot's 100 sentences come from 100 postings in 94 groups, so the difference should be small there |
| No rule is validated against people | The sentence filter, the router's thresholds, the example search's two similarity values and the cuts of the time analysis are the developer's starting values. The repairs make them behave as described; only the gold standard can show that they are good |
| Volatility | With four windows of very unequal size, part of what reads as "tinggi" is sampling noise |

### 3.5 Not examined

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
  valid; every finding of section 3.3 had passed the tests of its day.
- **Scan of the 10,544 added lines before the push:** no keys, links, real posting ids or e-mail
  addresses.

To repeat a check on Windows, with the environment in `.venv-ml`:

```
.venv-ml\Scripts\python.exe tests\test_split_seal.py      # any suite by its name
.venv-ml\Scripts\python.exe -c "from labeling.verify import verify_output as v; print(v('m', 's', 'We use JavaScript', {'spans': [{'text': 'Java', 'label': 'TT'}]}).status)"
```

The second command prints `INVALID`: the half word "Java" is refused (finding C6).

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

1. Do the repairs of 3.3 do what the table says? Start with the corpus ladder and the sentence
   filter: they change the data of the next run.
2. Was the pass mark of EXP-077 applied as written?
3. Did any threshold in `PREREG_pilot_gate.md` change after the pilot began? It should not have.
4. Have the promotors seen `PREREG_test_opening.md`, the amendment in
   `PREREG_d3_conflict_routing.md` and `PREREG_minimum_stability.md`? On 2026-12-17 they had not.
