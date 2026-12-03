# The brief given to the two reviewers of formulation version 6 (checks 3, 4 and 5)

Kept so that the instructions behind the reviewers' numbers in EXP-043, EXP-044 and
EXP-045 can be quoted exactly. The reviewers were Claude subagents, not experts:
reviewer A ran on the session's model (Claude Fable 5.2), reviewer B on Claude Opus
5.5. Each got the same pack and was told not to read the other's file. They worked
read-only and made no paid call.

The pack each reviewer read (`review_pack_40c.json`, `review_pack_40d.json`,
`review_pack_40e.json`, in the run folders under `DATA/competency/runs/`, local because
they quote postings) was made by `review_pack.py` in this folder: per competency the
rule statement, level, demand, verbs and objects with their postings, the 12 most
frequent phrases, the tools, **12 evidence sentences drawn at random (seed 7)**, what
the writer was offered, and what was written, accepted and marked.

## Differences between the three checks

| Check | Pack | What changed in the brief |
|---|---|---|
| 3 (EXP-043, run v10) | `review_pack_40c.json` | Reviewer A was not told that a second reviewer existed; reviewer B was. The rule for an unfitting qualifier gave one example, **"CI/CD pipelines following CI/CD"**, which the developer had already seen in the check's output before writing the brief: the brief pointed the reviewers at one known fault, and both then reported it (3 cases). Treat that finding as prompted. The refused cases were announced as "the 2 refused cases". |
| 4 (EXP-044, run v11) | `review_pack_40d.json` | Both reviewers told that another reviewer judges the same pack, and not to read earlier review files. The example "CI/CD pipelines following CI/CD" removed; an unfitting qualifier now also covers "one that is not among the offered items and not supported by the evidence". "AI" added to the concept names that are not tools. |
| 5 (EXP-045, run v13) | `review_pack_40e.json` | As check 4, and "do not read earlier review files or packs"; statement-level flags of refused cases set to null. |

## The brief of check 5 (checks 3 and 4 differ only as listed above)

> You are an independent reviewer in a doctoral research project (job postings ->
> competency statements for Indonesian vocational software-engineering curricula). Judge
> 40 machine-written competency statements against their evidence. Read-only task: do NOT
> edit any project file, do NOT call any paid model or network service, do NOT run the
> pipeline. Work only from the pack file. Be strict and independent; nobody's hypothesis is
> given to you, and another reviewer judges the same pack separately (do not look for or
> read any other review file, and do not read earlier review files or packs in the same
> folder).
>
> INPUT (local file, contains quoted job-posting sentences; never copy it anywhere else):
> `<the pack>`. It is a JSON list of 40 cases. Each case has: `rule_statement` /
> `rule_object` (the method's short rule statement: verb + object, read from the
> postings), `level` (Bloom C1-C6), `n_postings`, `evidence` (verbs and objects with
> posting counts, most frequent phrases, tools listed beside the competency, 12 random
> evidence sentences with the extracted phrase), `offered_to_the_writer` (standards /
> qualities / outcome the postings ask for, with posting counts and share; the writer is
> told to write a fitting one), and `written` (accepted?, `statement_id` = the Indonesian
> statement, `statement_en`, `market_statement_id` = the statement before any SKKNI wording
> was applied, `wording_source` = "pasar" (market) or "SKKNI ...", `qualifiers_written`,
> `reason_no_qualifier`, `skkni` (nearest national-standard unit, relation
> sama/sebagian/..., whether a second model confirmed), `marks` (not_work, mixed_works,
> flags such as terlalu_umum = too general, pernyataan_sama = same statement as another
> candidate), `refusal_problems` when not accepted).
>
> THE RULES THE STATEMENTS MUST MEET
> - A competency statement = a verb on the cognitive level + the knowledge/object the
>   postings name, written in the style of an SKKNI unit title, in Indonesian (technical
>   terms that have no Indonesian form may stay English).
> - It names NO tool, product, library or vendor (tools are listed beside the competency).
> - Its object must be the object the evidence gives (the rule object, or a more specific
>   form of it that the evidence supports), not another object.
> - It may carry a standard or a quality ONLY if the postings ask for it OF THIS WORK AND
>   ITS OBJECT, and where a fitting one is offered it should be written. "Fitting" means:
>   reading the evidence sentences, the standard/quality really is said about this
>   competency's own object (e.g. "reliable data pipelines" for building data pipelines),
>   not about something else in the sentence.
> - SKKNI wording replaces the market wording only when the competency IS that SKKNI unit
>   (relation "sama", same level, confirmed by the second model); it must not drop a
>   qualifier the market statement had.
> - "Not work" = the family is not a teachable, observable piece of software/IT work
>   (employer self-description, benefits, a personal trait, a bare thing with no activity,
>   etc.). "Mixed works" = the family's evidence holds clearly different works under one
>   statement.
>
> WHAT TO JUDGE, PER CASE (read the 12 sentences and the lists before judging; judge from
> evidence, not from how plausible the statement sounds)
> 1. `names_tool` (true/false): does the accepted written statement name a
>    tool/product/vendor? (Concept names such as "CI/CD", "REST", "cloud", "AI" are not
>    tools.)
> 2. `wrong_object` (true/false): is the written object NOT the evidence's object?
> 3. For each item in `offered_to_the_writer`: `fits` (true/false: is it really said of
>    this competency's own object in the evidence you can see; say "unclear" if the
>    sentences shown do not let you tell) and `written` (true/false: does the statement
>    say it). Then `fitting_left_out` (true if at least one offered item fits and none of
>    the fitting ones is written) and `unfitting_written` (true if the statement carries
>    a standard/quality that does not fit, including one that merely restates the object,
>    or one that is not among the offered items and not supported by the evidence).
> 4. `skkni_wording_wrong` (true/false; only relevant when wording_source starts with
>    "SKKNI"): is the SKKNI wording a different competency, or did it drop a qualifier of
>    the market statement?
> 5. `reviewer_not_work` (true/false) and `reviewer_mixed` (true/false): your own
>    judgement of the family from its evidence, independent of the marker's marks.
> 6. `too_general` (true/false): does the written statement name work so general that it
>    could not be taught or assessed as one competency (e.g. "develop solutions",
>    "perform analysis")?
> 7. `verdict`: "good" | "borderline" | "bad" for the written statement as a competency
>    statement, with a `reason` of one sentence. For the refused cases (accepted = false)
>    give verdict "refused" and say in `reason` whether the refusal looks justified.
>
> OUTPUT
> Write your judgements as a JSON list (one object per case, keys: case, competency_id,
> names_tool, wrong_object, offered: [{text, fits, written}], fitting_left_out,
> unfitting_written, skkni_wording_wrong, reviewer_not_work, reviewer_mixed, too_general,
> verdict, reason; for refused cases set the statement-level flags to null) to
> `<the output file>`. Then reply with: the counts for each flag, the verdict counts, the
> list of case numbers per flag, and up to ten sentences on the most important patterns
> you saw (what kind of statement goes wrong and why, as far as the evidence shows). Do
> not include posting sentences longer than a short phrase in your reply. State plainly
> anything you could not judge.

## How the bar was scored from the two judgement files

The developer counted the flags and verdicts of each file, and the agreement between
the two (share of equal verdicts and Cohen's kappa over the accepted statements; for
"mixed" and "not work" over all 40), with a short Python script on the two JSON files.
A point of the bar of EXP-042 that names "the reviewers" counted as failed when either
reviewer's count broke it.
