# Pre-registration — the minimum stability of the competency list

**Status: REGISTERED 2026-12-13.** Proposed by the developer at the researcher's request
("I'm not sure, I need your recommendation") and approved by her the same day ("ok i agree"),
as drafted (`drafts/DRAFT_PREREG_minimum_stability.md`, kept unchanged as the record of what
was proposed). Rule id: `minimum-stability-v1`. Not yet discussed with the promotors.

From this date the rule in sections 2 to 4 is fixed. It may be rehearsed on engineering runs
as often as wanted. It may NOT be lowered after a run has been judged by it; a higher bar, or
a second size of change judged beside the first, is a dated amendment made before the
confirmatory run.

**Status at registration:** no confirmatory run exists. The study's corpus is still being
collected; the extractor has not been measured against a gold standard; the runs that exist
(up to `e0_pool_all_v20` and the trial run `e0_pool_all_v20_steady`) are engineering runs.
The steadier first grouping stage (`grouping-v2.5`, EXP-073) is built and switched off; two
further grouping rules are being built and have NOT been measured: they will be judged by
this rule, written before their results.

The proposal names the measure and the duty: Tabel 3.14, "Jaccard stability: kemiripan dua
daftar Top-K pada dua kali proses", and "stabilitas minimum ditetapkan dahulu".

The code that reads a finished stability series against this rule is
`competency/stability_gate.py`; a test keeps its values identical to section 3. The code
reports MET or NOT MET. It never sets `StudyFacts.stability_validated`: that stays the
researcher's act, for a named run.

---

## 1. Why this is written down in advance

A list of competencies that changes when a few postings are left out cannot carry a
comparison between two runs, two periods or two countries: the difference could be the list
moving by itself. So how steady the list must be, how that is measured and what happens when
it is not met are fixed before the confirmatory run.

**What this registration cannot claim.** It is written AFTER engineering runs were seen
(EXP-070, EXP-072, EXP-073), at the researcher's decision of 2026-12-12 ("set it after the
grouping has been made steadier"). The bar below is therefore taken from a published
convention and not from those runs, and section 5 says where those runs stand against it.

## 2. The procedure (general: any institution that follows the framework can use it)

1. Take the finished run that is to be judged (the base run) and its own evidence table.
2. Leave a random share of the POSTINGS out (every sentence and every unit of each), by a
   fixed seed, and run the same chain with the same settings on the rest
   (`python -m competency.stability series --kind postings`). Postings are the unit because
   that is how a corpus differs from one collection to the next.
3. Repeat for a fixed number of draws.
4. For each draw, compare the K most demanded lines of the working list of the base run with
   those of the rerun (a line is a statement with its cognitive level; demand is the number
   of postings): the Jaccard similarity of the two top-K sets.
5. The self-check must hold first: a rerun with nothing left out gives the base run back
   exactly. If it does not, no figure is read.

## 3. This study's values

| Setting | Value | Why |
|---|---|---|
| Share of postings left out | 1% | a small change of the corpus, far below one monthly round |
| Number of draws | 10 (seeds 1 to 10) | the engineering series used 3; 10 gives a range that one unlucky draw does not decide |
| K | 25, 50 and 100 | the lengths a reader of the profile works with; the top 10 is reported but not judged, because with ten lines one changed line already gives 0.82 and two give 0.67 |
| Minimum, mean over the draws | Jaccard >= 0.75 at each K | Hennig's convention for a stable cluster under resampling |
| Minimum, any single draw | Jaccard >= 0.60 at each K | the same convention: below 0.60 a result "should not be trusted" |

Source of the two values: C. Hennig, "Cluster-wise assessment of cluster stability",
Computational Statistics & Data Analysis 52 (2007) 258-271, as given in the documentation of
`clusterboot` in the R package `fpc` (a mean Jaccard of 0.75 or more for a valid, stable
cluster; between 0.60 and 0.75 a pattern whose members are doubtful; below 0.60 not to be
trusted). **A borrowed convention:** it was written for the members of one cluster, and is
applied here to the members of a top-K list. The two values were checked against that
documentation (written by the paper's author) on 2026-12-13, not against the paper itself.

## 4. What each outcome triggers

| Outcome | What follows |
|---|---|
| Both minima met at K = 25, 50 and 100 | the researcher may set `stability_validated` for that run; the figures are reported |
| A mean under 0.75 or a draw under 0.60 at any K | `stability_validated` stays unset; no competency of that run reaches "siap ditelaah formal"; the figures are reported as they are; a comparison between runs is reported only for the lines that return in every draw |
| The self-check fails | nothing is read; the harness is repaired first |

The bar is not lowered after a run. A change of the grouping after registration is a new
version, judged by the same procedure against the same bar.

Always reported beside it, whatever the result: the share of the lines that return and the
demand they carry, the adjusted Rand index of the grouping, the top 10, and the lines that
return in every draw.

## 5. Where the engineering runs stand (so that the reader can see what was known)

Leave-out of 1% of the postings, 3 draws each, mean (lowest draw) of the Jaccard:

| | top 25 | top 50 | top 100 |
|---|---|---|---|
| run v20, old first grouping stage (EXP-072) | 0.79 (0.79) | 0.73 (0.72) | 0.74 (0.71) |
| trial run, steady first stage (EXP-073) | 1.00 (1.00) | 0.88 (0.82) | 0.88 (0.83) |

So the old stage would not have met the bar and the steady stage would, on these three
draws. That is why the bar is taken from an outside convention: it was not moved to sit
between the two.

## 6. What was left as drafted

The draft asked four questions. The researcher approved the draft as written, so: only the
1% change is judged (a larger one may be reported beside it); K is 25, 50 and 100; only
which lines are in the top K is judged, not their order; and the promotors have not yet seen
this rule.

## 7. Evidence

(Dated entries are added here when a run is judged by this rule. The registered sections
above are never edited.)

### 2026-12-13 — REHEARSAL on the trial run `e0_pool_all_v20_steady` (ENGINEERING, not a confirmatory judgment)

The rule was run as registered on the trial run of EXP-073 (run v20's own evidence, steady
first stage on, the two work rules off): the self-check gave the base run back (1,790 of
1,790 competencies), then ten draws leaving out 1% of the postings (seeds 1 to 10; seeds 1
to 3 were made for EXP-073 between 2026-12-12 23:50 and 2026-12-13 00:11, before the rule
was written; seeds 4 to 10 on 2026-12-13 between 00:33 and 01:28, after it).

| Top K | Mean Jaccard (line: 0.75) | Lowest draw (line: 0.60) | The ten draws |
|---|---|---|---|
| 25 | 0.9923 | 0.9231 | 1.0 nine times, 0.9231 once |
| 50 | 0.8732 | 0.8182 | 0.8182, 0.8868, 0.9231, 0.8868, 0.8519, 0.8519, 0.8519, 0.8868, 0.8519, 0.9231 |
| 100 | 0.8894 | 0.8349 | 0.8349, 0.9231, 0.8868, 0.9231, 0.9231, 0.8519, 0.8349, 0.9231, 0.8519, 0.9417 |

Reported beside it, not judged: top 10 mean Jaccard 0.8909; lines that return 95.3%; demand
they carry 97.5%. Verdict of `python -m competency.stability_gate --base
e0_pool_all_v20_steady`: **MET** (file `DATA/competency/stability/e0_pool_all_v20_steady/
minimum_stability.json`).

What this is and is not. It shows that the steadier first stage can meet the rule on the
postings collected so far. It is NOT the judgment the rule exists for: the run is an
engineering run on an unfinished corpus, with an extractor that has not been measured, and
three of its ten draws were known when the values were chosen (section 5). No study fact was
set and none may be set from it. The old first stage was not given the ten draws; on its
three draws of EXP-073 it stood at 0.79 / 0.73 / 0.74, under the line at top 50 and top 100.

### 2026-12-13 — REHEARSALS on three trial runs with the two work rules of EXP-075 (ENGINEERING, not confirmatory judgments)

The rule was run as registered on the three trial runs of EXP-075, each built from run v20's
own evidence with the steady first stage on. All thirty draws and the three self-checks were
made on 2026-12-13 after the registration (02:20 to 06:21), with the code as it stood after
the repair of `structure.shared_objects` that EXP-075 describes; the self-check of the first
rehearsal's run (`e0_pool_all_v20_steady`) was repeated with that code and gave the run back
again (1,790 of 1,790).

**`e0_pool_all_v20_steady_verbs` (steady stage + `verbs_of_one_process_are_one_word`)**, self-check 1,740 of 1,740 competencies, draws made 05:14 to 06:21:

| Top K | Mean Jaccard (line: 0.75) | Lowest draw (line: 0.60) | The ten draws, seeds 1 to 10 |
|---|---|---|---|
| 25 | 0.9923 | 0.9231 | 0.9231, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 |
| 50 | 0.8907 | 0.8519 | 0.8519, 0.9231, 0.9231, 0.8868, 0.8868, 0.8519, 0.8868, 0.8868, 0.8868, 0.9231 |
| 100 | 0.8856 | 0.8349 | 0.8519, 0.9231, 0.8868, 0.9048, 0.9231, 0.8349, 0.8519, 0.9048, 0.8519, 0.9231 |

Reported beside it, not judged: top 10 mean Jaccard 0.9091; lines that return 94.9%; demand
they carry 97.5%. Verdict of `python -m competency.stability_gate --base e0_pool_all_v20_steady_verbs`: **MET**.

**`e0_pool_all_v20_steady_attach` (steady stage + `attach_rare_by_work`)**, self-check 2,024 of 2,024 competencies, draws made 03:58 to 05:14:

| Top K | Mean Jaccard (line: 0.75) | Lowest draw (line: 0.60) | The ten draws, seeds 1 to 10 |
|---|---|---|---|
| 25 | 0.9039 | 0.7857 | 0.9231, 0.9231, 1.0, 0.9231, 1.0, 0.7857, 0.7857, 0.9231, 0.9231, 0.8519 |
| 50 | 0.8877 | 0.8182 | 0.8519, 0.8519, 0.9608, 0.9231, 0.9231, 0.8182, 0.8519, 0.9231, 0.8868, 0.8868 |
| 100 | 0.9034 | 0.8519 | 0.8692, 0.9048, 0.9231, 0.9231, 0.9608, 0.8868, 0.8519, 0.9231, 0.9048, 0.8868 |

Reported beside it, not judged: top 10 mean Jaccard 0.8424; lines that return 96.3%; demand
they carry 97.0%. Verdict of `python -m competency.stability_gate --base e0_pool_all_v20_steady_attach`: **MET**.

**`e0_pool_all_v20_steady_work` (steady stage + both rules, `grouping-v2.6`)**, self-check 2,006 of 2,006 competencies, draws made 02:20 to 03:58:

| Top K | Mean Jaccard (line: 0.75) | Lowest draw (line: 0.60) | The ten draws, seeds 1 to 10 |
|---|---|---|---|
| 25 | 0.9182 | 0.7857 | 1.0, 0.9231, 1.0, 0.9231, 1.0, 0.7857, 0.8519, 0.9231, 0.9231, 0.8519 |
| 50 | 0.9238 | 0.8519 | 0.9231, 0.8868, 0.9608, 0.9608, 0.9608, 0.8519, 0.8868, 0.9608, 0.9231, 0.9231 |
| 100 | 0.9180 | 0.8692 | 0.8868, 0.9231, 0.9417, 0.9417, 0.9608, 0.8692, 0.8868, 0.9417, 0.9048, 0.9231 |

Reported beside it, not judged: top 10 mean Jaccard 0.9333; lines that return 96.2%; demand
they carry 97.4%. Verdict of `python -m competency.stability_gate --base e0_pool_all_v20_steady_work`: **MET**.

What these are and are not. They show that neither work rule brings the unstable list back
on the postings collected so far. They are NOT judgments of the rule: engineering runs on an
unfinished corpus, an unmeasured extractor, and no statement written by the paid writer. No
study fact was set and none may be set from them. Stability is not the whole of a rule's
worth: the blind reading of EXP-075 found that the rule `attach_rare_by_work`, steady as it
is, halves the lines that read as one piece of work.
