# DRAFT pre-registration — the minimum stability of the competency list

**Status: DRAFT, not registered.** Written by the code session on 2026-12-13 because the
researcher asked for a recommendation ("I'm not sure, I need your recommendation"). Nothing
in the code reads this file. It becomes a registration only when she approves it, with her
changes; until then no minimum is set and `StudyFacts.stability_validated` stays unset.

The proposal names the measure and the duty: Tabel 3.14, "Jaccard stability: kemiripan dua
daftar Top-K pada dua kali proses", and "stabilitas minimum ditetapkan dahulu".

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
applied here to the members of a top-K list. The original paper still has to be read against
this wording before registration.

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

## 6. Open questions for the researcher

1. Is 1% of the postings the right size of change, or should a second, larger change (5%)
   be judged too?
2. Are K = 25, 50 and 100 the list lengths the study will show and discuss?
3. Should the order of the list be judged as well (the profile's own order also reads
   persistence), or only which lines are in the top K?
4. Should the promotors see this before it is registered?
