# The brief of the check of the rules of EXP-049 (rewritten general duties)

Two independent reviewers (Claude subagents, not experts) and, where they disagree on
either question, one adjudicator judged blind the competencies whose status or rule
statement the rules of EXP-049 changed between run `e0_pool_all_v14` and run
`e0_pool_all_v16`, mixed with a seeded sample of unchanged review candidates and unchanged
general duties (`rewrite_pack.py`, seed 20261128). All three ran on Claude Opus 5.5 at the
highest reasoning effort, as the researcher asked on 2026-12-02 ("use opus 5.5 max"); unlike
EXP-048, where reviewer A ran on Claude Fable 5.2, the two reviewers are therefore two
separate instances of one model, which makes them less independent. The reviewers read a
copy of the pack in a folder without the key (`review_rewrite/blind/`), were not told which
items changed, nor the rules; they were given the researcher's own calls as the standard,
including her calibration of 2026-11-28. They worked read-only and made no paid call. The
workflow script is kept beside this file (`rewrite_review_workflow.js`).

## The reviewers' brief

> You are an independent reviewer in a doctoral research project: job postings are turned
> into competency statements for the Indonesian vocational (SMK) software-engineering
> curriculum. Read-only: do NOT edit any project file, do NOT call any paid model or
> network service, do NOT run the pipeline. Work only from your pack file. Be strict and
> independent: another reviewer judges the same items separately; do not look for or read
> any other file in the folder, nor earlier review files.
>
> INPUT: `<pack file>`, a JSON list of items (competencies). Each item has: item (its id),
> level (Bloom C1-C6, read from the verbs the postings use), n_postings, rule_statement
> (the method's short English statement: a verb and an object read from the postings),
> verbs and objects with their posting counts, most_frequent_phrases,
> tools_listed_beside_it, and random_evidence_sentences (the extracted phrase and the
> sentence it came from). The file holds posting text: never copy it anywhere.
>
> TWO QUESTIONS, for each item:
> 1. FAITHFUL: does the rule statement name the work that most of the item's evidence
>    names (its activity and its object)? "yes", "partly" (it names part of it, or a
>    minority sense), or "no" (it names another work).
> 2. COMPETENCY OR GENERAL DUTY: is the work, as the statement names it, specific enough
>    that a vocational school could teach it and assess it as ONE competency (a definite
>    activity on a definite object or kind of artefact, on a cognitive level one can
>    read), or a general duty?
>
> THE RESEARCHER'S OWN STANDARD (her calls; apply them to new cases):
> - Too general: "menerapkan AI", "merancang tests", "menerapkan solusi AI/ML",
>   "mendukung implementasi", "melakukan SIT", "mendukung pelaporan", "menulis tests",
>   "mendukung analytics" (23 November 2026; and "mendukung" has no clear cognitive level);
>   "Menerapkan perubahan", "Menjaga standar", "Menerapkan teknologi", a bare
>   "Mengembangkan aplikasi" (21 November); "Membangun capabilities" (28 November); a bare
>   "Merancang eksperimen" and a bare "Mengimplementasikan arsitektur" lean too general
>   (28 November, "maybe yes").
> - NOT too general: "Menulis unit tests" (27 November); "Melaksanakan pengujian
>   integrasi", "Meningkatkan kualitas kode", "Menerapkan best practices rekayasa
>   perangkat lunak" (28 November); "Mengembangkan sistem yang skalabel" (23 November: a
>   quality the postings ask for makes a general object a competency); "Mengembangkan
>   aplikasi mobile" and "Mengembangkan aplikasi web" (22 November: an area makes a duty a
>   competency of that area).
>
> LABELS: "competency", "general_duty", "not_work" (not a teachable piece of software or
> IT work at all: employer text, benefits, a personal trait, a thing with no activity),
> "unclear". `reason`: one sentence, from the evidence.
>
> OUTPUT, through the structured output: judgements, exactly one per item in its order
> (item, faithful, label, reason), and patterns: up to 6 sentences on what you saw. Quote
> no posting sentence longer than a short phrase.

The adjudicator read the items the reviewers labelled differently (either question), with
both reviewers' answers and reasons, and decided with the same brief.

## How the result is scored

`score_rewrite_review.py`. Per item: its kind from `rewrite_pack_key.json` (rewritten,
rewritten but still held back, newly held, newly kept, control), the two reviewers' answers
and the adjudicated ones where they disagreed. Reported: the share of rewritten statements
judged faithful and competency; the share of held items (newly held, rewritten but still
held) judged general duties; the controls as a baseline; the reviewers' agreement (Cohen's
kappa) on each question; every item the rules got wrong, with its old and new statement.
