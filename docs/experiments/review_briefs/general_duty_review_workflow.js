export const meta = {
  name: 'review-general-duty-readings',
  description: 'Blind review of the too-general readings on run v14: two independent reviewers per chunk, one adjudicator on disagreements',
  phases: [
    { title: 'Review', detail: 'each pack chunk judged by reviewer A (Fable 5.2) and reviewer B (Opus 5.5), independently' },
    { title: 'Adjudicate', detail: 'one adjudicator (Opus 5.5) on the items the two reviewers disagree on' },
  ],
}

const FILES = args.files

const STANDARD = `THE QUESTION, for each item: is this a COMPETENCY, specific enough that a vocational school could teach it and assess it as ONE competency (a definite activity on a definite object or a definite kind of artefact, on a cognitive level one can read), or a GENERAL DUTY, too general to be taught or assessed as one competency? Judge the work the postings ask for, as the rule statement names it, read against the evidence; not how plausible the wording sounds. The researcher's examples below are Indonesian statements written from such rule statements ("mendukung implementasi" from "Support implementation").

THE RESEARCHER'S OWN STANDARD (these are her calls; apply them to new cases):
- Too general (her words, 23 November 2026, reading the list): "menerapkan AI", "merancang tests", "menerapkan solusi AI/ML", "mendukung implementasi", "melakukan SIT", "mendukung pelaporan", "menulis tests", "mendukung analytics"; and the verb "mendukung" (support) has no clear cognitive level. Earlier (21 November): "Menerapkan perubahan", "Menjaga standar", "Menerapkan teknologi", and a bare "Mengembangkan aplikasi", are too broad.
- NOT too general (her decisions): "Menulis unit tests" (27 November); "Mengembangkan sistem yang skalabel" (23 November: a quality the postings ask for makes a general object a competency); "Mengembangkan aplikasi mobile" and "Mengembangkan aplikasi web" (22 November: an area makes a duty a competency of that area).

LABELS
- "competency": as above.
- "general_duty": too general to teach or assess as one competency.
- "not_work": not a teachable piece of software or IT work at all (employer text, benefits, a personal trait, a thing with no activity).
- "unclear": the item does not let you tell.
For a "general_duty", more_specific_work says whether the evidence shows ONE more specific work that most of its postings mean (for example "pengujian aplikasi web"), or "" when the postings mean many different things or nothing more specific. For the other labels give "".
level_readable: true when the cognitive level of the work can be read from the statement's verb, false when the verb names no level (for example only "support").
reason: one sentence, from the evidence.`

function reviewerBrief(file) {
  return `You are an independent reviewer in a doctoral research project: job postings are turned into competency statements for the Indonesian vocational (SMK) software-engineering curriculum. Read-only: do NOT edit any project file, do NOT call any paid model or network service, do NOT run the pipeline. Work only from your pack file. Be strict and independent: another reviewer judges the same items separately; do not look for or read any other file in the folder.

INPUT: ${file}
A JSON list of items (competencies). Each item has: item (its id), level (Bloom C1-C6, read from the verbs the postings use), n_postings, rule_statement (the method's short English statement: a verb and an object read from the postings), verbs and objects with their posting counts, most_frequent_phrases, tools_listed_beside_it, and random_evidence_sentences (the extracted phrase and the sentence it came from). The file holds posting text: never copy it anywhere.

${STANDARD}

OUTPUT, through the structured output: judgements, exactly one per item of your file, in its order (every item, none skipped), and patterns: up to 8 sentences on which kinds of item were general duties and why. Quote no posting sentence longer than a short phrase.`
}

function adjudicatorBrief(list) {
  return `Two independent reviewers disagreed on the items listed below (a JSON list: the pack file of each item, its id, and each reviewer's label and reason). For each item, read it in its pack file (only the listed items), weigh both reasons against the evidence, and decide with the same question, standard and labels as the reviewers, given below in full. You do not know which items the method held back; do not guess it. Read-only: do NOT edit any file, do NOT call any paid model or network service. The pack files hold posting text: never copy it anywhere.

ITEMS:
${JSON.stringify(list, null, 1)}

${STANDARD}

OUTPUT, through the structured output: judgements, exactly one per listed item, and patterns: up to 5 sentences on what the disagreements were about. Quote no posting sentence longer than a short phrase.`
}

const SCHEMA = {
  type: 'object',
  properties: {
    judgements: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          item: { type: 'string' },
          label: { type: 'string', enum: ['competency', 'general_duty', 'not_work', 'unclear'] },
          more_specific_work: { type: 'string' },
          level_readable: { type: 'boolean' },
          reason: { type: 'string' },
        },
        required: ['item', 'label', 'more_specific_work', 'level_readable', 'reason'],
      },
    },
    patterns: { type: 'string' },
  },
  required: ['judgements', 'patterns'],
}

phase('Review')
// the adjudicator needs every disagreement at once, to apply one standard across all chunks
const reviews = await parallel(FILES.map((f, i) => () =>
  parallel([
    () => agent(reviewerBrief(f), { label: `A chunk ${i + 1}`, phase: 'Review', schema: SCHEMA, model: 'fable' }),
    () => agent(reviewerBrief(f), { label: `B chunk ${i + 1}`, phase: 'Review', schema: SCHEMA }),
  ]).then(([a, b]) => ({ file: f, a, b }))
))

const disagreements = []
const oneSided = []
let failed = 0
for (const r of reviews) {
  if (!r || !r.a || !r.b) { failed++; continue }
  const A = new Map(r.a.judgements.map(j => [j.item, j]))
  const B = new Map(r.b.judgements.map(j => [j.item, j]))
  for (const it of new Set([...A.keys(), ...B.keys()])) {
    const ja = A.get(it), jb = B.get(it)
    if (!ja || !jb) { oneSided.push({ file: r.file, item: it }); continue }
    if (ja.label !== jb.label) {
      disagreements.push({ file: r.file, item: it,
        A: { label: ja.label, reason: ja.reason }, B: { label: jb.label, reason: jb.reason } })
    }
  }
}
log(`${disagreements.length} disagreements; ${oneSided.length} items judged by one reviewer only; ${failed} chunks with a failed reviewer`)

phase('Adjudicate')
let adjudicated = { judgements: [], patterns: '' }
if (disagreements.length) {
  adjudicated = await agent(adjudicatorBrief(disagreements), { label: 'adjudicator', phase: 'Adjudicate', schema: SCHEMA })
}
return { reviews, disagreements, oneSided, failed, adjudicated }
