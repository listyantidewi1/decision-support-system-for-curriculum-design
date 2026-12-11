"""The validated wording of the expert review sheets C-1 to C-4, in one tracked place.

Source: instrument package C, "Paket C — Instrumen Tahap Develop", document code
INS-C-DEVELOP, version 3.0, drawn up 7 Oktober 2026, validated by three experts with
Aiken's V before use (no revision asked; 2026-11-18). The .docx is kept on the
researcher's computer only (`docs/**/*.docx` is ignored by git):

    docs/proposal/PDF/proposal_coworking/instruments/C_Paket_Develop_Telaah_Ahli_Delphi_Uji_Pengguna_v3.0.docx

Every item code, item text, scale, tick box and decision option below is copied from that
file character for character. Changing a word would undo the validation, so nothing here
is edited by hand without the instrument: `check_against_instrument()` reads the .docx with
the standard library (zipfile) and lists every string that is not in it, and
`tests/test_review_forms.py` runs it whenever the file is present (on a clone without the
file the test says that it skipped the comparison). `forms_sha256()` is the fingerprint the
configuration registry holds, so a changed constant also changes a registered value.

What is NOT here: C-0 beyond its reviewer table and principles, and C-5 to C-8 (the
interview, Delphi, user trial and product questionnaire are not sheets a package fills).
Two codes of the instrument repeat in other places: R1 to R3 name the reviewers AND R1 to
R7 name the risks of C-4; E1 to E5 are the evidence items of C-1 AND the first interview
questions of C-5. Here they are always kept under their sheet.

Used by `competency.review_package` (the workbooks) and nothing else.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

FORMS_VERSION = "review-forms-v1"
REPO_ROOT = Path(__file__).resolve().parents[1]
INSTRUMENT_FILE = (REPO_ROOT / "docs" / "proposal" / "PDF" / "proposal_coworking" / "instruments"
                   / "C_Paket_Develop_Telaah_Ahli_Delphi_Uji_Pengguna_v3.0.docx")
INSTRUMENT = {"code": "INS-C-DEVELOP", "version": "3.0", "date": "7 Oktober 2026",
              "title": "Paket C — Instrumen Tahap Develop",
              "file": "docs/proposal/PDF/proposal_coworking/instruments/"
                      "C_Paket_Develop_Telaah_Ahli_Delphi_Uji_Pengguna_v3.0.docx"}

BOX, TICKED = "☐", "☒"

# C-0, section 4: the three reviewers
REVIEWERS = {
    "R1": ("Ahli pendidikan vokasi atau kurikulum",
           "Pendidikan berbasis kompetensi (CBET), analisis tugas DACUM, penyusunan capaian "
           "pembelajaran, dan Spektrum Keahlian"),
    "R2": ("Praktisi atau ahli industri RPL",
           "Relevansi okupasi, kewajaran tuntutan kerja, dan istilah teknis"),
    "R3": ("Asesor kompetensi atau ahli KKNI dan SKKNI",
           "Jenjang KKNI, unit kompetensi SKKNI, dan peta okupasi"),
}
REVIEWERS_HEADER = ("Kode", "Penelaah", "Fokus keahlian")

# C-0, section 5: the principles (the first three concern the sheets)
PRINCIPLES = (
    "Penelaah menilai berdasarkan bukti yang ditampilkan, bukan berdasarkan pengetahuan umum "
    "tentang okupasi. Apabila bukti tidak cukup, penelaah memilih pilihan \"tidak dapat "
    "dinilai\".",
    "Penelaah bekerja secara independen pada C-1 sampai C-4. Kesepakatan antarpenelaah "
    "dihitung oleh peneliti dan dilaporkan sebelum produk direvisi.",
    "Hasil telaah menghasilkan revisi yang dicatat untuk setiap butir, yaitu diterima, "
    "direvisi, ditolak, atau diturunkan statusnya, dan catatan tersebut menjadi bagian berkas "
    "bukti sebagai catatan validasi ahli.",
)

# C-0, section 3: when each sheet is used
SHEET_ORDER = (
    ("C-3", "Lembar Telaah Koherensi Pengelompokan", "Minimal tiga penelaah ahli",
     "Sebelum C-1", "Status setiap kelompok kompetensi"),
    ("C-1", "Lembar Telaah Pernyataan Kompetensi dan Berkas Bukti", "Minimal tiga penelaah ahli",
     "Setelah konfigurasi terpilih menghasilkan rilis kandidat",
     "Skor dan keputusan untuk setiap pernyataan kompetensi"),
    ("C-2", "Lembar Telaah Pemetaan KKNI, Okupasi, Spektrum Keahlian, dan Kesenjangan",
     "Minimal tiga penelaah ahli; penelaah R2 mengisi sebagian butir", "Bersamaan dengan C-1",
     "Ketepatan jenjang, okupasi, cakupan, dan status kesenjangan"),
    ("C-4", "Lembar Telaah Kegunaan Peringkat Atas (Top-K) dan Risiko Rekomendasi",
     "Minimal tiga penelaah ahli", "Bersamaan dengan C-1",
     "Relevansi bertingkat untuk NDCG@K dan P@K serta daftar risiko"),
)
SHEET_ORDER_HEADER = ("Kode", "Instrumen", "Pengguna", "Waktu penggunaan", "Keluaran")

REVIEWER_FIELD = "R1, R2, R3, atau lainnya: ____"
REVIEWER_FIELD_SHORT = "R1, R2, atau R3"
CONTRACT_BOXES = ("Eksploratif", "Kandidat tinjauan", "Siap ditelaah formal")
IDENTITY = ("Kode penelaah", "Kode rekomendasi atau pernyataan kompetensi",
            "Rilis kandidat dan tanggal telaah",
            "Kelompok dan golongan kompetensi (teknis inti, proses rekayasa, pendukung, atau "
            "sinyal lain)",
            "Status kontrak yang diusulkan sistem")
SCALE_1_5 = ("Skala penilaian: 5 berarti sangat setuju, 4 setuju, 3 ragu-ragu, 2 tidak setuju, "
             "dan 1 sangat tidak setuju. Tuliskan TD apabila butir tidak dapat dinilai dari "
             "bukti yang ditampilkan.")
SCORE_OPTIONS = ("1", "2", "3", "4", "5", "TD")

C1 = {
    "code": "C-1",
    "title": "C-1  LEMBAR TELAAH PERNYATAAN KOMPETENSI DAN BERKAS BUKTI",
    "purpose": "Tujuan. Menilai kualitas setiap pernyataan kompetensi, yaitu apakah pernyataan "
               "diawali kata kerja, dapat dinilai, terpaut pada bukti, dan sesuai dengan "
               "pendidikan berbasis kompetensi (CBET) sebagaimana Tabel 3.12 proposal, serta "
               "menilai kegunaan berkas bukti (evidence package), yaitu keterbacaan bukti, "
               "kalimat sumber, status audit, dan hambatan sebagaimana Tabel 3.11 proposal. "
               "Satu lembar digunakan untuk satu pernyataan kompetensi. Apabila rilis memuat "
               "banyak pernyataan, format tabel ringkas pada Bagian 3 dapat digunakan dengan "
               "kolom yang sama.",
    "part1": "Bagian 1. Identitas",
    "statement_heading": "Pernyataan kompetensi (sebagaimana dihasilkan sistem)",
    "summary_label": "Ringkasan berkas bukti",
    "summary_fields": "Jumlah lowongan: ____; jumlah perusahaan: ____; negara: ____; jendela "
                      "waktu: ____; penautan ke bukti (grounding): ____; status audit korpus: "
                      "____",
    "sentences_label": "Kalimat sumber yang ditampilkan (tiga sampai lima kalimat)",
    "part2": "Bagian 2. Penilaian",
    "scale": SCALE_1_5,
    "k_header": ("Kode", "Kualitas pernyataan kompetensi", "Skor 1–5", "Komentar"),
    "k_items": (
        ("K1", "Pernyataan diawali kata kerja tindakan yang dapat diamati."),
        ("K2", "Pernyataan memuat objek kerja dan konteks penerapan yang jelas."),
        ("K3", "Tingkat kompleksitas yang tersirat dalam pernyataan sesuai dengan jenjang yang "
               "diklaim."),
        ("K4", "Pernyataan dapat dinilai melalui kinerja kerja sesuai prinsip pendidikan "
               "berbasis kompetensi (CBET)."),
        ("K5", "Pernyataan terpaut pada bukti, yaitu kalimat sumber dalam berkas bukti "
               "benar-benar mendukungnya."),
        ("K6", "Pernyataan tidak mencampurkan keterampilan lunak, kredensial, pengalaman, atau "
               "syarat bahasa dengan kompetensi teknis inti."),
        ("K7", "Pernyataan relevan dengan tugas kerja nyata pada okupasi RPL yang dituju (area "
               "tugas DACUM)."),
        ("K8", "Bukti memadai dan tidak tampak bias, misalnya tidak hanya berasal dari satu "
               "perusahaan, satu kota, atau satu platform."),
        ("K9", "Rumusan menggunakan tingkat abstraksi yang tepat, yaitu tidak terikat pada satu "
               "teknologi yang cepat usang kecuali dibenarkan oleh bukti."),
    ),
    "e_header": ("Kode", "Kegunaan berkas bukti", "Skor 1–5", "Komentar"),
    "e_items": (
        ("E1", "Kalimat sumber mudah dibaca dan jelas asal-usulnya (sumber, negara, dan "
               "tanggal)."),
        ("E2", "Status audit korpus dan status kontrak rekomendasi tertera dengan jelas dan dapat "
               "dipahami."),
        ("E3", "Ringkasan bukti (jumlah lowongan, perusahaan, negara, dan jendela waktu) sesuai "
               "dengan kalimat sumber yang ditampilkan."),
        ("E4", "Dasar pemeringkatan dan pengelompokan dapat dipahami tanpa penjelasan "
               "tambahan."),
        ("E5", "Tidak ada hambatan yang membuat penelaah tidak dapat menilai, misalnya informasi "
               "hilang, tautan rusak, atau bahasa yang tidak terbaca."),
    ),
    "part3": "Bagian 3. Keputusan Penelaah",
    "decisions": (
        "Diterima tanpa perubahan",
        "Diterima dengan revisi redaksi (tuliskan usulan redaksinya)",
        "Perlu revisi substantif (tuliskan alasannya)",
        "Ditolak karena tidak didukung bukti atau bukan kompetensi RPL",
        "Statusnya diturunkan menjadi eksploratif",
    ),
    "proposal_field": "Usulan redaksi pernyataan kompetensi:",
    "reason_field": "Alasan dan rujukan ke kalimat sumber:",
    "compact_heading": "Format tabel ringkas untuk rilis dengan banyak pernyataan",
    "compact_header": ("Kode", "Pernyataan kompetensi (ringkas)", "K1", "K2", "K3", "K4", "K5",
                       "K6", "K7", "K8", "K9", "Rerata E1–E5", "Keputusan", "Komentar"),
}

C2 = {
    "code": "C-2",
    "title": "C-2  LEMBAR TELAAH PEMETAAN KKNI, OKUPASI, SPEKTRUM KEAHLIAN, DAN KESENJANGAN",
    "purpose": "Tujuan. Menilai ketepatan jenjang kompleksitas menurut KKNI, kesesuaian okupasi "
               "menurut peta okupasi atau SKKNI, cakupan terhadap Spektrum Keahlian atau capaian "
               "pembelajaran, dan status kesenjangan terhadap rujukan resmi yang tersedia (Tabel "
               "3.11 dan 3.13 proposal). Penelaah R1 dan R3 mengisi seluruh butir, sedangkan "
               "penelaah R2 mengisi butir M2 dan M5.",
    "mapping_label": "Pemetaan yang diusulkan sistem",
    # the one cell of the form, paragraph by paragraph
    "mapping_cell": ("Jenjang KKNI: ____; okupasi: ____________; unit SKKNI, elemen Spektrum "
                     "Keahlian, atau capaian pembelajaran: ____________",
                     "Status cakupan: ☐ Tercakup  ☐ Tercakup sebagian  ☐ Belum tercakup  "
                     "☐ Tidak dapat dipetakan",
                     "Dasar pemetaan yang ditampilkan sistem: ______"),
    "coverage_boxes": ("Tercakup", "Tercakup sebagian", "Belum tercakup", "Tidak dapat dipetakan"),
    "m_header": ("Kode", "Pernyataan", "Skor 1–5", "Usulan penelaah apabila tidak setuju",
                 "Komentar"),
    "m_items": (
        ("M1", "Jenjang KKNI yang diusulkan tepat untuk kompleksitas kompetensi ini."),
        ("M2", "Okupasi yang dipetakan (menurut peta okupasi atau SKKNI) tepat."),
        ("M3", "Unit atau elemen SKKNI, elemen Spektrum Keahlian, atau capaian pembelajaran yang "
               "dipetakan tepat."),
        ("M4", "Status cakupan terhadap kurikulum atau rujukan resmi (tercakup, tercakup "
               "sebagian, belum tercakup, atau tidak dapat dipetakan) tepat."),
        ("M5", "Apabila berstatus kesenjangan, kesenjangan ini layak menjadi bahan revisi "
               "kurikulum dan bukan sekadar artefak korpus."),
    ),
    # C-2's purpose: R2 fills M2 and M5 only
    "r2_items": ("M2", "M5"),
    "decision_heading": "Keputusan penelaah",
    "decisions": (
        "Pemetaan tepat",
        "Pemetaan perlu direvisi sesuai usulan di atas",
        "Tidak dapat dipetakan ke rujukan yang tersedia (tuliskan alasannya)",
    ),
    "note_field": "Catatan:",
}

C3 = {
    "code": "C-3",
    "title": "C-3  LEMBAR TELAAH KOHERENSI PENGELOMPOKAN",
    "purpose": "Tujuan. Menilai apakah setiap kelompok kompetensi koheren, yaitu tidak menjadi "
               "tempat menampung sisa dan tidak mencampurkan domain yang tidak berkaitan (Tabel "
               "3.12 proposal), dan menetapkan status setiap kelompok sesuai Tabel 3.13 proposal, "
               "yaitu sahih, perlu dipecah, perlu digabung, atau tidak direkomendasikan dari "
               "korpus. Satu baris digunakan untuk satu kelompok, dan setiap penelaah menilai "
               "secara independen.",
    "identity": ("Kode penelaah", "Rilis kandidat, konfigurasi pengelompokan, dan tanggal"),
    "header": ("Kode kelompok", "Nama kelompok dan anggota utamanya (ditampilkan sistem)", "G1",
               "G2", "G3", "G4", "G5", "Status (S, P, G, atau T)",
               "Usulan penelaah (dipecah menjadi, digabung dengan, atau nama baru)"),
    "scoring_note": "Butir G1 sampai G5 diberi skor 1 sampai 5 menurut penjelasan pada tabel "
                    "berikut. Kode status: S berarti sahih, P berarti perlu dipecah, G berarti "
                    "perlu digabung, dan T berarti tidak direkomendasikan dari korpus.",
    "g_header": ("Kode", "Butir koherensi"),
    "g_items": (
        ("G1", "Anggota kelompok homogen, yaitu berada dalam satu domain kompetensi."),
        ("G2", "Kelompok bukan tempat menampung sisa (catch-all) bagi butir yang tidak cocok di "
               "kelompok lain."),
        ("G3", "Nama atau label kelompok mewakili seluruh anggotanya."),
        ("G4", "Kelompok tidak tumpang tindih secara berarti dengan kelompok lain."),
        ("G5", "Tingkat kerincian (granularitas) kelompok tepat untuk digunakan dalam telaah "
               "kurikulum."),
    ),
    "status_codes": (("S", "sahih"), ("P", "perlu dipecah"), ("G", "perlu digabung"),
                     ("T", "tidak direkomendasikan dari korpus")),
    "pattern_field": "Pola masalah yang terlihat pada beberapa kelompok sekaligus, misalnya dua "
                     "domain yang selalu tercampur:",
}

C4 = {
    "code": "C-4",
    "title": "C-4  LEMBAR TELAAH KEGUNAAN PERINGKAT ATAS (TOP-K) DAN RISIKO REKOMENDASI",
    "purpose": "Tujuan. Menilai kegunaan daftar peringkat atas (Top-K) pada setiap golongan "
               "kompetensi, yang dihasilkan oleh pemeringkatan sadar-golongan, sebagai acuan "
               "relevansi untuk menghitung NDCG@K dan P@K (Järvelin & Kekäläinen, 2002; Tabel "
               "3.13 proposal). Lembar ini juga memeriksa risiko rekomendasi, yaitu klaim "
               "berlebih, halusinasi, pencampuran domain, dan bias korpus (Tabel 3.11 proposal), "
               "serta kesesuaian status kontrak rekomendasi dengan syarat pada Tabel 3.8 "
               "proposal.",
    "identity": ("Kode penelaah", "Okupasi, korpus, dan jendela waktu", "Golongan", "Nilai K"),
    "golongan_boxes": ("Teknis inti", "Proses rekayasa", "Keterampilan pendukung", "Sinyal lain"),
    "k_values": ("10", "20"),
    "part1": "Bagian 1. Relevansi Bertingkat Peringkat Atas (Top-K)",
    "relevance_scale": "Skala relevansi: 3 berarti sangat relevan dan prioritas, 2 relevan, 1 "
                       "relevan secara marginal, dan 0 tidak relevan untuk okupasi ini. Kolom "
                       "\"Seharusnya masuk Top-K?\" diisi dengan Ya atau Tidak.",
    "relevance_options": ("0", "1", "2", "3"),
    "yes_no": ("Ya", "Tidak"),
    "topk_header": ("Peringkat", "Kompetensi (ditampilkan sistem)", "Status kontrak",
                    "Relevansi (0–3)", "Seharusnya masuk Top-K?", "Komentar"),
    "missing_field": "Kompetensi penting yang tidak muncul dalam daftar peringkat atas, beserta "
                     "perkiraan alasannya:",
    "part2": "Bagian 2. Pemeriksaan Risiko Rekomendasi",
    "risk_header": ("Kode", "Risiko", "Ditemukan?", "Kode rekomendasi yang terdampak",
                    "Bukti dan penjelasan"),
    "risk_found_cell": "☐ Ya ☐ Tidak",
    "risks": (
        ("R1", "Klaim berlebih, yaitu rekomendasi dinyatakan lebih kuat daripada yang didukung "
               "oleh bukti."),
        ("R2", "Halusinasi, yaitu kompetensi atau istilah yang tidak terdapat pada kalimat "
               "sumber."),
        ("R3", "Pencampuran domain, yaitu kompetensi dari okupasi atau bidang lain masuk ke "
               "profil RPL."),
        ("R4", "Bias korpus, yaitu dominasi perusahaan besar, kota tertentu, posisi senior, atau "
               "platform tertentu."),
        ("R5", "Rekomendasi terikat pada teknologi spesifik yang cepat usang tanpa penjenjangan "
               "abstraksi."),
        ("R6", "Bobot persistensi atau bobot masa depan (future weight) tidak transparan atau tidak "
               "dapat ditelusuri ke sumbernya."),
        ("R7", "Status kontrak rekomendasi (eksploratif, kandidat tinjauan, atau siap ditelaah "
               "formal) tidak sesuai dengan syarat pada Tabel 3.8 proposal."),
    ),
    "part3": "Bagian 3. Keputusan tentang Status Kontrak Rekomendasi",
    "status_header": ("Kode rekomendasi", "Status menurut sistem", "Status menurut penelaah",
                      "Alasan dengan merujuk syarat pada Tabel 3.8 proposal"),
}

FORMS = {"version": FORMS_VERSION, "instrument": {k: v for k, v in INSTRUMENT.items()
                                                  if k != "file"},
         "reviewers": REVIEWERS, "principles": PRINCIPLES, "sheet_order": SHEET_ORDER,
         "reviewer_field": REVIEWER_FIELD, "contract_boxes": CONTRACT_BOXES,
         "identity": IDENTITY, "scale_1_5": SCALE_1_5, "score_options": SCORE_OPTIONS,
         "C-1": C1, "C-2": C2, "C-3": C3, "C-4": C4}


def boxes(options, ticked=None, sep: str = "  ") -> str:
    """The tick-box line of the form ("☐ Eksploratif  ☐ Kandidat tinjauan  ..."), with the
    option `ticked` (if any) shown as ☒."""
    return sep.join(f"{TICKED if o == ticked else BOX} {o}" for o in options)


def all_codes() -> list[str]:
    """Every item code of the four sheets, sheet-prefixed where a code repeats."""
    return ([c for c, _ in C1["k_items"]] + [c for c, _ in C1["e_items"]]
            + [c for c, _ in C2["m_items"]] + [c for c, _ in C3["g_items"]]
            + [f"C-4/{c}" for c, _ in C4["risks"]])


def forms_sha256() -> str:
    """Fingerprint of every constant above (registered in governance/config_registry.py)."""
    blob = json.dumps(FORMS, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ------------------------------------------------------------ comparison with the .docx
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _text(el) -> str:
    out = []
    for node in el.iter():
        if node.tag == _W + "t":
            out.append(node.text or "")
        elif node.tag == _W + "tab":
            out.append("\t")
    return "".join(out)


def read_instrument(path: Path = INSTRUMENT_FILE) -> dict:
    """{"paragraphs": [...], "rows": [[cell paragraphs, ...], ...]} of the .docx, in order.
    A cell is the tuple of its non-empty paragraphs. Standard library only."""
    with zipfile.ZipFile(Path(path)) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    paragraphs, rows = [], []

    def walk(parent):
        for child in parent:
            if child.tag == _W + "p":
                t = _text(child)
                if t.strip():
                    paragraphs.append(t)
            elif child.tag == _W + "tbl":
                for tr in child.findall(_W + "tr"):
                    rows.append([tuple(t for t in (_text(p) for p in tc.iter(_W + "p"))
                                       if t.strip()) for tc in tr.findall(_W + "tc")])
            elif child.tag == _W + "sdt":
                content = child.find(_W + "sdtContent")
                if content is not None:
                    walk(content)
    walk(root.find(_W + "body"))
    return {"paragraphs": paragraphs, "rows": rows}


def check_against_instrument(path: Path = INSTRUMENT_FILE) -> list[str]:
    """Every constant that the instrument does not hold exactly; [] when all match.
    Raises FileNotFoundError when the file is absent (the caller decides what that means)."""
    doc = read_instrument(path)
    paras = set(doc["paragraphs"])
    # a row as plain strings, a multi-paragraph cell joined by newlines
    rows = [tuple("\n".join(cell) for cell in r) for r in doc["rows"]]
    row_set = set(rows)
    cells = {c for r in rows for c in r}
    problems: list[str] = []

    def para(s, what):
        if s not in paras:
            problems.append(f"{what}: paragraph not in the instrument: {s!r}")

    def row(r, what):
        if tuple(r) not in row_set:
            problems.append(f"{what}: table row not in the instrument: {r!r}")

    def row_starting(prefix, what):
        if not any(x[:len(prefix)] == tuple(prefix) for x in rows):
            problems.append(f"{what}: no table row begins with {prefix!r}")

    def cell(s, what):
        if s not in cells:
            problems.append(f"{what}: cell not in the instrument: {s!r}")

    for code, (who, focus) in REVIEWERS.items():
        row((code, who, focus), f"reviewer {code}")
    row(REVIEWERS_HEADER, "reviewer table header")
    for p in PRINCIPLES:
        para(p, "principle")
    row(SHEET_ORDER_HEADER, "instrument map header")
    for r in SHEET_ORDER:
        row(r, f"instrument map {r[0]}")
    contract_cell = boxes(CONTRACT_BOXES)
    for label in IDENTITY[:-1]:
        row_starting((label,), f"identity {label!r}")
    row((IDENTITY[-1], contract_cell), "contract boxes")
    row((IDENTITY[0], REVIEWER_FIELD), "reviewer field")
    para(SCALE_1_5, "scale 1-5")
    # C-1
    for key in ("title",):
        cell(C1[key], f"C-1 {key}")
    for key in ("purpose", "part1", "statement_heading", "part2", "part3", "proposal_field",
                "reason_field", "compact_heading"):
        para(C1[key], f"C-1 {key}")
    row((C1["summary_label"], C1["summary_fields"]), "C-1 evidence summary")
    row_starting((C1["sentences_label"],), "C-1 source sentences")
    row(C1["k_header"], "C-1 K header")
    row(C1["e_header"], "C-1 E header")
    for code, text in C1["k_items"] + C1["e_items"]:
        row_starting((code, text), f"C-1 {code}")
    for d in C1["decisions"]:
        para(f"{BOX} {d}", "C-1 decision")
    row(C1["compact_header"], "C-1 compact header")
    # C-2
    cell(C2["title"], "C-2 title")
    for key in ("purpose", "decision_heading", "note_field"):
        para(C2[key], f"C-2 {key}")
    row((C2["mapping_label"], "\n".join(C2["mapping_cell"])), "C-2 mapping")
    if boxes(C2["coverage_boxes"]) not in C2["mapping_cell"][1]:
        problems.append("C-2 coverage boxes do not match the mapping cell")
    row(C2["m_header"], "C-2 M header")
    for code, text in C2["m_items"]:
        row_starting((code, text), f"C-2 {code}")
    for d in C2["decisions"]:
        para(f"{BOX} {d}", "C-2 decision")
    if "penelaah R2 mengisi butir " + " dan ".join(C2["r2_items"]) not in C2["purpose"]:
        problems.append("C-2 r2_items do not match the purpose text")
    # C-3
    cell(C3["title"], "C-3 title")
    for key in ("purpose", "scoring_note", "pattern_field"):
        para(C3[key], f"C-3 {key}")
    row((C3["identity"][0], REVIEWER_FIELD_SHORT), "C-3 reviewer field")
    row_starting((C3["identity"][1],), "C-3 identity")
    row(C3["header"], "C-3 header")
    row(C3["g_header"], "C-3 G header")
    for code, text in C3["g_items"]:
        row((code, text), f"C-3 {code}")
    for code, name in C3["status_codes"]:
        if f"{code} berarti {name}" not in C3["scoring_note"]:
            problems.append(f"C-3 status code {code} not in the scoring note")
    # C-4
    cell(C4["title"], "C-4 title")
    for key in ("purpose", "part1", "relevance_scale", "missing_field", "part2", "part3"):
        para(C4[key], f"C-4 {key}")
    row((C4["identity"][0], REVIEWER_FIELD_SHORT), "C-4 reviewer field")
    row_starting((C4["identity"][1],), "C-4 identity")
    row((C4["identity"][2], boxes(C4["golongan_boxes"])), "C-4 golongan boxes")
    row((C4["identity"][3], boxes(C4["k_values"])), "C-4 K values")
    row(C4["topk_header"], "C-4 top-K header")
    row(C4["risk_header"], "C-4 risk header")
    for code, text in C4["risks"]:
        row_starting((code, text, C4["risk_found_cell"]), f"C-4 risk {code}")
    row(C4["status_header"], "C-4 status header")
    return problems
