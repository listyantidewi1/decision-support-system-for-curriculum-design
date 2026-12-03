# The brief of the review of the "too general" readings (EXP-048)

Two independent reviewers (Claude subagents, not experts: reviewer A on Claude Fable 5.2,
reviewer B on Claude Opus 5.5) and, for the items on which they disagree, one adjudicator
(Claude Opus 5.5) judged, blind, every competency that run `e0_pool_all_v14` holds back
ONLY for being too general, mixed with a seeded sample of the review candidates it keeps
(`general_duty_pack.py`, seed 20261128, 15 per cognitive level). The reviewers were not
told which items were held back, nor the rules that hold them back; they were given the
researcher's own examples as the standard to apply. The pack shows the rule statement and
the evidence, not the written Indonesian statement: only the candidates and the
competencies held back since the last statement run have one, so its absence would have
told a reviewer which items were held back. They worked read-only and made no
paid call. The workflow script that ran them is kept beside this file
(`general_duty_review_workflow.js`).

## The reviewers' brief

> You are an independent reviewer in a doctoral research project: job postings are turned
> into competency statements for the Indonesian vocational (SMK) software-engineering
> curriculum. Read-only: do NOT edit any project file, do NOT call any paid model or
> network service, do NOT run the pipeline. Work only from your pack file. Be strict and
> independent: another reviewer judges the same items separately; do not look for or read
> any other file in the folder.
>
> INPUT: `<pack file>`, a JSON list of items (competencies). Each item has: `item` (its
> id), `level` (Bloom C1-C6, read from the verbs the postings use), `n_postings`,
> `rule_statement` (the method's short English statement: a verb and an object read from
> the postings), `verbs` and `objects` with their posting counts,
> `most_frequent_phrases`, `tools_listed_beside_it`, and `random_evidence_sentences` (the
> extracted phrase and the sentence it came from).
>
> THE QUESTION, for each item: is this a COMPETENCY, specific enough that a vocational
> school could teach it and assess it as ONE competency (a definite activity on a definite
> object or a definite kind of artefact, on a cognitive level one can read), or a GENERAL
> DUTY, too general to be taught or assessed as one competency? Judge the work the
> postings ask for, as the rule statement names it, read against the evidence; not how
> plausible the wording sounds. The researcher's examples below are Indonesian statements
> written from such rule statements ("mendukung implementasi" from "Support
> implementation").
>
> THE RESEARCHER'S OWN STANDARD (these are her calls; apply them to new cases):
> - Too general (her words, 23 November 2026, reading the list): "menerapkan AI",
>   "merancang tests", "menerapkan solusi AI/ML", "mendukung implementasi", "melakukan
>   SIT", "mendukung pelaporan", "menulis tests", "mendukung analytics"; and the verb
>   "mendukung" (support) has no clear cognitive level. Earlier (21 November): "Menerapkan
>   perubahan", "Menjaga standar", "Menerapkan teknologi", and a bare "Mengembangkan
>   aplikasi", are too broad.
> - NOT too general (her decisions): "Menulis unit tests" (27 November); "Mengembangkan
>   sistem yang skalabel" (23 November: a quality the postings ask for makes a general
>   object a competency); "Mengembangkan aplikasi mobile" and "Mengembangkan aplikasi web"
>   (22 November: an area makes a duty a competency of that area).
>
> LABELS
> - "competency": as above.
> - "general_duty": too general to teach or assess as one competency.
> - "not_work": not a teachable piece of software or IT work at all (employer text,
>   benefits, a personal trait, a thing with no activity).
> - "unclear": the item does not let you tell.
> For a "general_duty", `more_specific_work` says whether the evidence shows ONE more
> specific work that most of its postings mean (for example "pengujian aplikasi web"), or
> "" when the postings mean many different things or nothing more specific.
> `level_readable`: true when the cognitive level of the work can be read from the
> statement's verb, false when the verb names no level (for example only "support").
> `reason`: one sentence, from the evidence.
>
> OUTPUT, through the structured output: `judgements`, one per item of your file in its
> order, and `patterns`: up to 8 sentences on which kinds of item were general duties and
> why. Quote no posting sentence longer than a short phrase.

## The adjudicator's brief

> Two independent reviewers disagreed on the items listed below. For each, read the item
> in its pack file (only those items), weigh both reasons against the evidence, and decide
> with the same question, standard and labels as the reviewers (given below in full).
> You do not know which items the method held back; do not guess it. Read-only, no paid
> call. Output, through the structured output: `judgements` (one per listed item) and
> `patterns` (up to 5 sentences on what the disagreements were about).

The adjudicator was given the reviewers' brief in full after this paragraph, and per item
the pack file, the item id, and each reviewer's label and reason.

## How the result is scored

Per item: the method's side (held back or kept, from `general_pack_key.json`), the two
reviewers' labels and the adjudicated label where they disagreed. Reported: each
reviewer's counts; their agreement (share of equal labels, Cohen's kappa); and the method
against the reviewers' final label ("general_duty" against the rest), as the share of
held-back items the reviewers call competencies (held back wrongly) and of kept items they
call general duties (kept wrongly), overall and per reading.
