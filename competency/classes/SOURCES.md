# `process_terms_v1.tsv`: sources, the boundary it draws, and what is the developer's

**Status: DRAFT of 2026-12-04, written by the developer's agent. The researcher has not
reviewed the list, the boundary or the sources.** Every setting that reads this file
(`competency/classes.py`, `classes-v1`) is registered as a *starting value*.

This file is the term list of the rule that tells the two competency classes apart:
*teknis inti* (core technical) and *proses rekayasa* (engineering process). The proposal
asks for the classes but defines the second only by example; the list below writes those
examples out, adds their usual surface forms, and says which rows are the developer's.

## The sources, quoted

Every quotation is copied from the extracted text of the document, with runs of white space
collapsed to one space. A page number is the page of the PDF file (1 = its first page).

### The approved proposal

`docs/proposal/PDF/proposal_coworking/Proposal_Disertasi_04102026_4D_final.docx`, extracted to
`DATA/competency/method_scripts_2026-11/reviews_2026-12-02/source_texts/proposal_text.txt`
(local). The .docx has no page numbers in its text; the section's first page is taken from the
proposal's own table of contents. Line numbers count the way a text editor and Python count
them: the file begins with a lone carriage return, so `grep -n` gives one less.

| Code | Where | Quotation |
|---|---|---|
| `P27` | §2.7, which begins on p. 39 (line 429 of the extracted text) | "Pengembangan perangkat lunak modern melibatkan komunikasi dengan klien, koordinasi tim, code review, dokumentasi, penggunaan version control, perencanaan sprint, serta diskusi lintas fungsi. Oleh karena itu, pipeline yang menghasilkan rekomendasi kompetensi keahlian tidak boleh hanya membaca daftar tools, tetapi juga harus membedakan kompetensi teknis inti, proses rekayasa perangkat lunak, keterampilan pendukung, dan sikap kerja" |
| `P427` | §2.7, line 427 of the extracted text | "Pada satu sisi, terdapat kompetensi dasar yang relatif stabil, seperti pemrograman, struktur data, algoritma, basis data, analisis kebutuhan, perancangan sistem, pengujian, dokumentasi, dan pemeliharaan perangkat lunak." |
| `P427B` | §2.7, line 427 of the extracted text | "Pada sisi lain, terdapat kompetensi yang cepat berubah, seperti framework web, cloud computing, containerization, DevOps, continuous integration/continuous deployment, automated testing, cybersecurity, data engineering, machine learning, dan penggunaan AI-assisted coding." |

The class itself is defined in Tabel 1.2 (line 335 of the extracted text): "Pemeringkatan
kompetensi yang tidak mencampur semua jenis keterampilan dalam satu daftar tunggal, tetapi
membedakan kompetensi teknis inti, proses rekayasa, keterampilan pendukung, dan sinyal lain
sebelum menetapkan prioritas." Section 3.3.1 (p. 86 onwards; line 924) asks that the evidence be
"digolongkan ulang menurut aturan baku yang memisahkan keterampilan teknis inti dari proses
rekayasa teknis, keterampilan lunak penunjang, sifat pribadi, syarat kredensial atau ijazah,
istilah di luar bidang, dan penggalan teks yang tak bermakna", and line 912 defines
deterministic: "keluaran ditentukan oleh aturan, kamus, threshold, dan prioritas yang
ditetapkan dalam versi tertentu".

### The national Capaian Pembelajaran (CP)

Keputusan Kepala BSKAP Nomor 046/H/KR/2025; `docs/proposal/PDF/capaian_pembelajaran_all.pdf`,
SHA-256 beginning `F8E5F478DE4DC179` (the full hash is in
`DATA/spektrum_keahlian/reference_v1/SOURCES.md`); page text in
`DATA/reference_sources/capaian_pembelajaran_all.txt` (local). The researcher asked on
2026-12-03 for the CP of Dasar-Dasar Pengembangan Perangkat Lunak dan Gim (Fase E), Rekayasa
Perangkat Lunak and Pengembangan Gim (Fase F).

| Code | Where | Quotation |
|---|---|---|
| `CP455A` | p. 455, Dasar-dasar Pengembangan Perangkat Lunak dan Gim, Karakteristik | "Mata pelajaran Dasar-dasar Pengembangan Perangkat Lunak dan Gim membangun soft skills yang menjadi fondasi dalam pengembangan hard skills seperti pemodelan, implementasi, dokumentasi serta testing perangkat lunak." |
| `CP455B` | p. 455, the same subject, description of the element "Wawasan Dunia Kerja Bidang Pengembangan Perangkat Lunak dan Gim" | "... peluang usaha di bidang perangkat lunak dan gim, budaya mutu, manajemen proyek serta pemahaman terhadap kebutuhan pelanggan, dan validasi perangkat lunak dan gim sesuai dengan User Experience" |
| `CP456` | p. 456, the same subject, Capaian Pembelajaran of element 1 | "Menganalisis langkah-langkah kerja dalam pengembangan perangkat lunak dan gim dengan metode yang menerapkan prinsip sesuai kebutuhan pelanggan" |
| `CP857` | p. 857, Rekayasa Perangkat Lunak (Fase F), Tujuan, point 5 | "menerapkan manajemen pekerjaan (perencanaan, pengorganisasian, pelaksanaan, evaluasi, presentasi) dan kerja sama tim" |
| `CP858` | p. 858, Rekayasa Perangkat Lunak (Fase F), Capaian Pembelajaran, element 3 ("Pemrograman web"; element 4, "Pemrograman perangkat bergerak", names "pendokumentasian" the same way) | "Menerapkan bahasa pemrograman server-side, framework, dan pendokumentasian pada pembuatan web statis dan dinamis untuk beragam kebutuhan yang kontekstual." |

CP858 is quoted for the **core** side of the documentation question below: the CP names
"pendokumentasian" inside its programming elements. Since the review of 2026-12-04 it is the
source of no process row.

### Bare codes, `DEV:<code>` and `DEV`

A bare code (`P27`, `CP857`, ...) means the term is written, word for word, in the quoted
passage. `DEV:<code>` is the developer's rendering of the concept that source names: its
English or Indonesian form, a plural or verb form, an abbreviation, or another name for the same
practice (for example "source control" for "version control", or Git as the version control
system the postings name). The `note` column says which words of the source it renders. Plain
`DEV` is the developer's own reading that no source names, with its reason in the note: the six
`not_process` rows, and the named methods Agile, Kanban and Waterfall (with "metode agile" and
"metodologi agile"), which neither the proposal nor the CP names (CP456 says only "dengan
metode").

Of the 115 rows, 15 quote their source verbatim (a bare code), 89 are the developer's renderings (`DEV:<code>`) and 11 are the developer's own readings (`DEV`).

So most of the boundary rests on the developer's renderings, not on quotations. None of the
`DEV` and `DEV:<code>` rows is quoted from a source; they are what the researcher should read
first. (A test keeps the counts in the sentence above equal to the file.)

## The boundary this list draws (and the switches that move it)

The proposal gives examples, not a boundary. The list follows the recommendation of the design
of 2026-12-02 (`promised_items_design.json`, item `classes_ranking`): a **narrow process class**,
"how the work is planned, reviewed, documented, versioned and coordinated". Five facets are on:

| Facet | On by default | Named by |
|---|---|---|
| `planning_method` | yes | P27 "perencanaan sprint"; CP455B "manajemen proyek"; CP857 "manajemen pekerjaan (perencanaan, ...)"; CP456 "langkah-langkah kerja ... dengan metode", which names no method (so Scrum and its events are `DEV:P27`, and Agile, Kanban and Waterfall are `DEV`) |
| `review` | yes | P27 "code review" (the verb row "review" reaches further: see below) |
| `documentation` | yes | P27 "dokumentasi" only (P427, CP455A and CP858 place documentation in the core: see below) |
| `version_control` | yes | P27 "penggunaan version control" |
| `coordination` | yes | P27 "komunikasi dengan klien, koordinasi tim, ... diskusi lintas fungsi"; CP857 "kerja sama tim" |
| `testing` | **no** | P427 lists "pengujian" among the stable basic competencies; CP455A names "testing perangkat lunak" a hard skill |
| `deployment` | **no** | P427B lists "DevOps, continuous integration/continuous deployment" among the fast-changing competencies |
| `maintenance` | **no** | P427 lists "pemeliharaan perangkat lunak" among the stable basic competencies |

Testing, deployment and maintenance stay **teknis inti** by default because both sources place
them beside programming and databases: technical work with its own products, taught as subject
matter in RPL. Their rows are in the file all the same, so that every run reports what each of
the three switches would move (`classes.json`, `summary.switches`). Which reading holds is the
researcher's decision.

Three tensions the researcher should know about:

* Documentation. Three passages place it in the **core**: P427 lists *dokumentasi* among the
  stable basic competencies; CP455A calls documentation a hard skill; CP858 names
  *pendokumentasian* inside the CP elements "Pemrograman web" and "Pemrograman perangkat
  bergerak". Only P27 gives it as an example of the engineering process. The list follows P27
  (the passage that defines the process class); `documentation` is a switch like every other
  facet (on run `e0_pool_all_v17` switching it off moves 9 competencies of the working list
  out of *proses rekayasa*).
* The verb row "review" (`DEV:P27`) widens P27's "code review" to the review of any work
  product, so it also reaches the review of requirements and designs. P427 places "analisis
  kebutuhan, perancangan sistem" among the stable basic competencies (the core). On run
  `e0_pool_all_v17` this row alone makes "Review system specifications" (10 postings, share 1.0)
  and "Analyse system specifications" (10 postings, share 0.5) *proses rekayasa*. The row is
  kept as it is; narrowing it (for example to the review of code, pull requests and designs
  only) is the researcher's decision. The switch `review=off` moves 5 competencies of the
  working list out of *proses rekayasa* (the review of code among them).
* CP857 and P27 also name team work and client communication, which the five-tag guideline
  tags as soft skills when they stand alone. Here they count only inside a SKILL_HARD phrase
  ("Coordinate with the QA team to plan releases"); the soft-skill terms themselves are the
  list *keterampilan pendukung*, never a competency.

## How the list is read (classes-v1)

* Each hard-skill phrase of a competency (its evidence units) is compared with the list word by
  word, after the same normalisation of both sides: lower case, runs of letters and digits,
  a plural "s" removed. "Code reviews" therefore matches "code review".
* The longest match wins: a `not_process` row ("predictive maintenance") blocks the shorter term
  inside it ("maintenance"), and "github actions" (deployment) wins over "github"
  (version control).
* A single word that is ambiguous on its own ("process", "standards", "quality", "project",
  "planning", "team", "management", "communication", in English and Indonesian) can never be a
  row: the loader refuses it. "Automate business processes" and "Develop ETL processes" therefore
  stay teknis inti.
* A row with position `verb` matches only the phrase's verb: its first word, or a word right
  after "and", "or", "dan", "atau", "serta" or a comma among its first words ("Develop and
  maintain ..."). "Process documents" does not match the verb "document".
* A competency is **proses rekayasa** when at least half of its postings name a term of an
  active facet in one of its phrases; from a quarter to half it stays teknis inti with the mark
  `golongan_campuran`. The share and the band are settings.

## Known limits

* The line between the two classes is not cited from one published source. The design of
  2026-12-02 recommended choosing one (for example the knowledge areas of a software
  engineering body of knowledge) so that the line is cited, not invented; that has not been
  done. Which source, if any, is the researcher's decision (question 2 of
  `docs/experiments/drafts/PREREG_priority_score_DRAFT.md`).
* Indonesian coverage is thin: most rule statements of the current run are English, so the
  Indonesian rows are untested on real text.
* The list reads the phrases the extractor (E0, unmeasured) cut. A phrase cut before its object
  is read as it is.
* A family that mixes process and core work gets one label; the mixed mark shows it, it does not
  repair it.
