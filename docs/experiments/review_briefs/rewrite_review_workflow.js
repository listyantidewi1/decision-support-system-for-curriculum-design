export const meta = {
  name: 'review-rewritten-statements',
  description: 'Blind check of the statements the rules of EXP-049 rewrote (v14 vs v16): two independent reviewers, one adjudicator on disagreements',
  phases: [
    { title: 'Review', detail: 'reviewer A and reviewer B judge the 44 items independently (Opus 5.5, max effort)', model: 'opus' },
    { title: 'Adjudicate', detail: 'one adjudicator on the items the two reviewers answered differently', model: 'opus' },
  ],
}

const FILE = args.file

const STANDARD = `TWO QUESTIONS, for each item:
1. FAITHFUL: does the rule statement name the work that most of the item's evidence names (its activity and its object)? "yes", "partly" (it names part of it, or a minority sense), or "no" (it names another work).
2. COMPETENCY OR GENERAL DUTY: is the work, as the statement names it, specific enough that a vocational school could teach it and assess it as ONE competency (a definite activity on a definite object or kind of artefact, on a cognitive level one can read), or a general duty?

THE RESEARCHER'S OWN STANDARD (her calls; apply them to new cases):
- Too general: "menerapkan AI", "merancang tests", "menerapkan solusi AI/ML", "mendukung implementasi", "melakukan SIT", "mendukung pelaporan", "menulis tests", "mendukung analytics" (23 November 2026; and "mendukung" has no clear cognitive level); "Menerapkan perubahan", "Menjaga standar", "Menerapkan teknologi", a bare "Mengembangkan aplikasi" (21 November); "Membangun capabilities" (28 November); a bare "Merancang eksperimen" and a bare "Mengimplementasikan arsitektur" lean too general (28 November, "maybe yes").
- NOT too general: "Menulis unit tests" (27 November); "Melaksanakan pengujian integrasi", "Meningkatkan kualitas kode", "Menerapkan best practices rekayasa perangkat lunak" (28 November); "Mengembangkan sistem yang skalabel" (23 November: a quality the postings ask for makes a general object a competency); "Mengembangkan aplikasi mobile" and "Mengembangkan aplikasi web" (22 November: an area makes a duty a competency of that area).

LABELS: "competency", "general_duty", "not_work" (not a teachable piece of software or IT work at all: employer text, benefits, a personal trait, a thing with no activity), "unclear". reason: one sentence, from the evidence.`

function reviewerBrief(file) {
  return `You are an independent reviewer in a doctoral research project: job postings are turned into competency statements for the Indonesian vocational (SMK) software-engineering curriculum. Read-only: do NOT edit any project file, do NOT call any paid model or network service, do NOT run the pipeline. Work only from your pack file. Be strict and independent: another reviewer judges the same items separately; do not look for or read any other file in the folder, nor earlier review files.

INPUT: ${file}
A JSON list of items (competencies). Each item has: item (its id), level (Bloom C1-C6, read from the verbs the postings use), n_postings, rule_statement (the method's short English statement: a verb and an object read from the postings), verbs and objects with their posting counts, most_frequent_phrases, tools_listed_beside_it, and random_evidence_sentences (the extracted phrase and the sentence it came from). The file holds posting text: never copy it anywhere.

${STANDARD}

OUTPUT, through the structured output: judgements, exactly one per item in its order (item, faithful, label, reason), and patterns: up to 6 sentences on what you saw. Quote no posting sentence longer than a short phrase.`
}

function adjudicatorBrief(file, list) {
  return `Two independent reviewers answered differently on the items listed below (a JSON list: each item's id and each reviewer's answers and reason). For each item, read it in the pack file ${file} (only the listed items), weigh both reasons against the evidence, and decide with the same questions, standard and labels as the reviewers, given below in full. You do not know which items the method changed; do not guess it. Read-only: do NOT edit any file, do NOT call any paid model or network service; do not read any other file in the folder. The pack file holds posting text: never copy it anywhere.

ITEMS:
${JSON.stringify(list, null, 1)}

${STANDARD}

OUTPUT, through the structured output: judgements, exactly one per listed item (item, faithful, label, reason), and patterns: up to 5 sentences on what the disagreements were about. Quote no posting sentence longer than a short phrase.`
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
          faithful: { type: 'string', enum: ['yes', 'partly', 'no'] },
          label: { type: 'string', enum: ['competency', 'general_duty', 'not_work', 'unclear'] },
          reason: { type: 'string' },
        },
        required: ['item', 'faithful', 'label', 'reason'],
      },
    },
    patterns: { type: 'string' },
  },
  required: ['judgements', 'patterns'],
}

phase('Review')
// the adjudicator needs both reviewers' answers on every item
const [a, b] = await parallel([
  () => agent(reviewerBrief(FILE), { label: 'reviewer A', phase: 'Review', schema: SCHEMA, model: 'opus', effort: 'max' }),
  () => agent(reviewerBrief(FILE), { label: 'reviewer B', phase: 'Review', schema: SCHEMA, model: 'opus', effort: 'max' }),
])
const reviews = [{ file: FILE, a, b }]
const disagreements = []
const oneSided = []
let failed = 0
if (!a || !b) {
  failed = 1
} else {
  const A = new Map(a.judgements.map(j => [j.item, j]))
  const B = new Map(b.judgements.map(j => [j.item, j]))
  for (const it of new Set([...A.keys(), ...B.keys()])) {
    const ja = A.get(it), jb = B.get(it)
    if (!ja || !jb) { oneSided.push({ item: it }); continue }
    if (ja.label !== jb.label || ja.faithful !== jb.faithful) {
      disagreements.push({ item: it,
        A: { faithful: ja.faithful, label: ja.label, reason: ja.reason },
        B: { faithful: jb.faithful, label: jb.label, reason: jb.reason } })
    }
  }
}
log(`${disagreements.length} items answered differently; ${oneSided.length} judged by one reviewer only; failed reviewers: ${failed}`)

phase('Adjudicate')
let adjudicated = { judgements: [], patterns: '' }
if (disagreements.length) {
  adjudicated = await agent(adjudicatorBrief(FILE, disagreements), { label: 'adjudicator', phase: 'Adjudicate', schema: SCHEMA, model: 'opus', effort: 'max' })
}
return { reviews, disagreements, oneSided, failed, adjudicated }
