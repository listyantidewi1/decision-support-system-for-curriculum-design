# Reference `spektrum-cp-v1`: sources, what was keyed, and by whom

**Status: keyed by the developer's agent from the PDF text, NOT yet checked by the researcher.**
Every row of both files carries `verified: false`, and neither file names a checker. The
loader (`competency/reference.py`) refuses the folder as it is; only an engineering run that
asks by name (`--allow-unverified`) may use it, its output is labelled
"rujukan belum diperiksa peneliti", and a profile for release refuses it.

This folder is the second official reference of the coverage audit (proposal 1.4 and 3.3.5):
the Spektrum Keahlian with the national Capaian Pembelajaran (CP). The three files one level
up (`spektrum_keahlian.json`, `spektrum_mapping.csv`, `README.md`) are a pre-approval stub
and are NOT this reference; see "The old stub" below.

## The two documents

Both PDFs were supplied by the researcher on 2026-12-03 and lie in `docs/proposal/PDF/`
(ignored by git). A page number below is the page of the PDF file (1 = its first page).

| | Spektrum Keahlian | Capaian Pembelajaran |
|---|---|---|
| Document | Keputusan Menteri Pendidikan, Kebudayaan, Riset, dan Teknologi Republik Indonesia Nomor 244/M/2024 tentang Spektrum Keahlian dan Konversi Spektrum Keahlian Sekolah Menengah Kejuruan/Madrasah Aliyah Kejuruan pada Kurikulum Merdeka | Keputusan Kepala Badan Standar, Kurikulum, dan Asesmen Pendidikan Kementerian Pendidikan Dasar dan Menengah Nomor 046/H/KR/2025 tentang Capaian Pembelajaran pada Pendidikan Anak Usia Dini, Jenjang Pendidikan Dasar, dan Jenjang Pendidikan Menengah |
| Number, as printed | "NOMOR 244/M/2024" (p. 1) | "NOMOR 046/H/KR/2025" (p. 1) |
| Date, as printed | "Ditetapkan di Jakarta pada tanggal 10 Juni 2024" (p. 3) | "Ditetapkan di Jakarta pada tanggal 16 Juli 2025" (p. 6) |
| Pages of the PDF | 25 | 1,691 |
| SHA-256 of the PDF | `dce1291a303777f3a65b5ed976019969940ac13c0b38b8b41df4d4f6cc1411f5` | `f8e5f478de4dc1790bfc800104135f992c8fe6cb2d8f770f46b616932a2aec34` |
| File in `docs/proposal/PDF/` | the file whose name holds "PERMENDIKBUD NOMOR 244-M-2024" | `capaian_pembelajaran_all.pdf` |
| SHA-256 of the extracted page text (`DATA/reference_sources/`, local) | `kepmen_244_m_2024_spektrum.txt`: `fa903a6f67814ea31f445f3af3a8f0d7dd1fd0f27784a67dc8e9e4687ade84ad` | `capaian_pembelajaran_all.txt`: `a35a66061abfef4e4bccd389ba1c4997486b2a69c10d41c2a2095182e6d606db` |

**The copy of the Kepmen (the researcher, 2026-12-03):** "The official kepmen is no longer
there, but that copy is exactly the same." The official publication can no longer be fetched
from its source; the PDF used here is a copy from another website (its file name carries that
site's name), which she has compared and judged identical to the official text. The SHA-256
above identifies the copy that was keyed. Cite the decree by its number and date, not by the
website the copy came from.

**How to check this folder:** `LEMBAR_PERIKSA_spektrum-cp-v1.xlsx` beside this file (made
2026-12-03) lists every name and text to compare, 38 lines for the 25 entries (each CP element
has its outcome and its description), with the PDF page and a Ya/Tidak column. When it is
filled in, the Ya marks are carried into the two JSON files as `verified: true` with her name
in `checked`.

The CP decree states that it replaces the earlier one: diktum KETUJUH (p. 5) revokes
"Keputusan Kepala Badan Standar, Kurikulum, dan Asesmen Pendidikan Kementerian Pendidikan,
Kebudayaan, Riset, dan Teknologi Nomor 32/H/KR/2024". The CP for SMK/MAK is its Lampiran III
(from p. 348; Lampiran IV starts on p. 1191). A later CP edition is a new reference version
(`spektrum-cp-v2`), never an edit of this folder.

## What was keyed

| File | Content | Rows | SHA-256 of the file |
|---|---|---|---|
| `spektrum_ti.json` | Bidang keahlian 4, Teknologi Informasi, of Lampiran I of the Kepmen (pp. 6 and 7): 1 bidang, 2 program keahlian, 6 konsentrasi keahlian, each with its code, its name as printed, the length of the programme and the page | 9 | `886224e763078554f40684dd928d3c4a0e931418cd208115747d771563e120d1` |
| `cp_units.json` | One unit per element of section D ("Capaian Pembelajaran") of the three subjects the researcher named on 2026-12-03: the element's number and title, the outcome text verbatim, its page(s); beside it the row of the same element in the table "Elemen / Deskripsi" of section C, verbatim, with its page(s) | 3 subjects, 13 units | `205fbee8970716f01ebf740fd57766d3523ba3a923c81399396d2343d87bba69` |

The three subjects, with the heading the CP prints:

| Subject | Heading as printed | Fase | Pages | Elements | Linked to |
|---|---|---|---|---|---|
| Dasar-dasar Pengembangan Perangkat Lunak dan Gim | "V.21. CAPAIAN PEMBELAJARAN DASAR-DASAR PENGEMBANGAN PERANGKAT LUNAK DAN GIM" | E | 452 to 457 | 5 | program keahlian 4.1 |
| Rekayasa Perangkat Lunak | "VI.63. CAPAIAN PEMBELAJARAN REKAYASA PERANGKAT LUNAK" | F | 855 to 858 | 4 | konsentrasi 4.1.1 |
| Pengembangan Gim | "VI.64. CAPAIAN PEMBELAJARAN PENGEMBANGAN GIM" | F | 859 to 863 | 4 | konsentrasi 4.1.2 |

Section D of each subject opens with "Pada akhir Fase E, murid memiliki kemampuan sebagai
berikut." (p. 456) or the same sentence with "Fase F" (pp. 858 and 862).

The CP prints no Spektrum code. The link from a subject to a code is by the name alone
("Dasar-dasar" + the name of programme 4.1; the names of konsentrasi 4.1.1 and 4.1.2) and is
the keyer's, not the document's.

The other four konsentrasi of bidang 4 are in the index only. Their CP (for instance
"VI.65. CAPAIAN PEMBELAJARAN SISTEM INFORMASI, JARINGAN, DAN APLIKASI", from p. 863) was not
keyed: the researcher named three subjects.

## How it was keyed, and what that does and does not guarantee

- Who: the developer's agent (Claude), on 2026-12-03.
- How: the page text of each PDF had been extracted to plain text with page markers. A script
  cut each name and each text out of that page text by position. Nothing was retyped. Line
  breaks of the PDF layout and zero-width characters became one space; one word that the
  layout breaks with a hyphen at a line end ("server-" / "side", p. 858, in a description)
  was joined.
- Mechanical check: `python -m competency.reference --allow-unverified --check-source
  DATA/reference_sources` finds every keyed name and text on the page it names (whitespace
  ignored). On 2026-12-03 it reported no difference.
- What that does not show: that the text extraction itself is faithful to the printed page
  (a ligature, a diacritic, a table cell read in the wrong order), that the three subjects and
  their elements are complete, and that the page numbers are the ones a reader will cite.
  Only a person reading the PDF can confirm these.

Oddities of the documents, kept as printed:

- p. 455 introduces the element table with "mata pelajaran Dasar-dasar Perangkat Lunak dan
  Gim" (without "Pengembangan").
- The Pengembangan Gim table (p. 862) has "desain properti (properti design)", the outcome
  (p. 863) "property design".
- The element titles are capitalised in the table of section C ("Basis Data") and in
  sentence case in section D ("Basis data"). `element` is the title of section D;
  `description_element` the one of section C.

## What the researcher checks

For each row: open the PDF at the page given, compare the name or the text, and set
`verified: true`. When a whole file is done, fill its `checked` block (`by`, `on`) and add
the line below. Rows marked verified in a file that names no checker are refused.

| File | Checked by | Date |
|---|---|---|
| `spektrum_ti.json` | (not yet) | |
| `cp_units.json` | (not yet) | |

After that, run `python -m competency.reference` (it must pass without a switch) and
`python -m governance.config_registry` (the hashes change).

## Does the Kepmen describe what graduates of a konsentrasi do?

No. Proposal 2.4.1 says the Kepmen "melengkapi tiap konsentrasi keahlian SMK dengan deskripsi
tugas yang akan dilakukan lulusan di dunia kerja". The document supplied does not:

- Its three pages of decree set the Spektrum and its conversion (diktum KESATU and KEDUA,
  p. 2) and say what the Spektrum consists of: "a. bidang keahlian; b. program keahlian; dan
  c. konsentrasi keahlian." (diktum KETIGA, p. 3).
- Lampiran I (pp. 4 to 9) is one table with the columns "Bidang Keahlian", "Program
  Keahlian", "Konsentrasi Keahlian" and "Program" ("3 tahun", "4 tahun", marked "v"). Counted
  by a script from the page text: 10 bidang, 50 program, 128 konsentrasi.
- Lampiran II (pp. 10 to 25) is the conversion table, "Spektrum Keahlian pada Kurikulum 2013"
  beside "Spektrum Keahlian pada Kurikulum Merdeka".
- In the text of all 25 pages the words "deskripsi", "lulusan", "tugas", "dunia kerja",
  "okupasi", "profil" and "uraian" do not occur. "Pekerjaan" occurs 14 times, each time in
  the name "Pekerjaan Sosial" (pp. 7 and 18).

So the Kepmen gives names, codes and the length of the programme. What comes nearest to a
description of graduates' work is in the CP, per subject: section C of Dasar-dasar
Pengembangan Perangkat Lunak dan Gim names the jobs the subject prepares for ("tenaga
pengembang IT, programmer, database administrator, web engineer (merancang dan membangun
website), game developer (mengembangkan perangkat lunak multimedia gim), network engineer,
cloud engineer, IT support, field engineer, dan jabatan lain sesuai dengan perkembangan dunia
kerja", pp. 454 and 455). The sentence of the proposal therefore needs a correction in the
dissertation, and the CP is where the comparable text is.

## The old stub (`../spektrum_keahlian.json`, `../spektrum_mapping.csv`)

Not changed: the earlier dashboard (`dashboard/app.py`) and `future_weight_mapping.py` read
them. `python -m competency.reference --allow-unverified --stub` prints this comparison.

Bidang keahlian 4 against the Kepmen:

| Code | The stub says | The Kepmen prints | Page |
|---|---|---|---|
| 4 | Teknologi Informasi | Teknologi Informasi | 6 |
| 4.1 | Produk Kreatif dan Kewirausahaan | Pengembangan Perangkat Lunak dan Gim | 6 |
| 4.1.1 | Rekayasa Perangkat Lunak | Rekayasa Perangkat Lunak (3 tahun) | 6 |
| 4.1.2 | Pengembangan Gim | Pengembangan Gim (3 tahun) | 6 |
| 4.1.3 | Sistem Informasi, Jaringan dan Aplikasi | Sistem Informasi, Jaringan, dan Aplikasi (4 tahun) | 6 |
| 4.2 | Teknik Komputer dan Informatika | Teknik Jaringan Komputer dan Telekomunikasi | 7 |
| 4.2.1 | Teknik Komputer dan Jaringan | Teknik Komputer dan Jaringan (3 tahun) | 7 |
| 4.2.2 | Sistem Informatika, Jaringan dan Aplikasi | Teknik Jaringan Akses Telekomunikasi (3 tahun) | 7 |
| 4.2.3 | (absent) | Teknik Transmisi Telekomunikasi (3 tahun) | 7 |

Two of the stub's wrong names are names of the OLDER spektrum, which Lampiran II lists under
"Spektrum Keahlian pada Kurikulum 2013": programme "3.1 Teknik Komputer dan Informatika"
(p. 17) and kompetensi keahlian "3.1.4 Sistem Informatika, Jaringan dan Aplikasi", which the
Kepmen converts to 4.1.3 (p. 18). "Produk Kreatif dan Kewirausahaan" occurs nowhere in the
Kepmen (the word "Kewirausahaan" does not occur in it at all).

The whole stub against Lampiran I (names read by a script from the page text of pp. 4 to 9;
only bidang 4 is keyed into this reference):

- Bidang: the 10 names agree with the Kepmen.
- Program keahlian: 4 of the stub's 14 names agree (2.1 Teknik Mesin, 2.2 Teknik Otomotif,
  3.1 Teknik Ketenagalistrikan, 6.1 Agribisnis Tanaman). The Kepmen has 50 programmes.
- Konsentrasi keahlian: 3 of the stub's 19 names agree (4.1.1, 4.1.2, 4.2.1). The Kepmen has
  128 konsentrasi; the stub's code 8.1.3 does not exist in it (programme 8.1 "Pemasaran" has
  8.1.1 "Bisnis Digital" and 8.1.2 "Bisnis Retail", p. 8).
- In five entries the stub's konsentrasi only repeats the name of its programme (1.1.1, 2.1.1,
  2.2.1, 2.3.1, 3.1.1).
- `spektrum_mapping.csv` names two codes that are not in the stub's JSON: 4.3.1 ("Siber dan
  Jaringan Komputer"; the Kepmen has no programme 4.3, bidang 4 ends with 4.2.3) and 8.3.3
  ("Akuntansi dan Keuangan"; the Kepmen's 8.3.3 is "Akuntansi", p. 8). Eight konsentrasi of
  the stub have no mapping row (2.2.1, 2.3.1, 3.1.1, 4.2.2, 8.1.1, 8.1.2, 8.1.3, 9.2.1).
- The stub gives no page, no hash of its source and no name of who keyed it; its README
  dates the extraction 2025-02-25.

The stub must not be cited as the Spektrum. Nothing in `competency/`, `dashboard_v3/`,
`governance/` or `fivetag/` reads it.
