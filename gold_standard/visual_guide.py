"""The illustrated guide on the annotation page (`visual-guide-v1`).

The researcher asked on 2026-12-11, while the annotators were on the practice split, for "a
visualizer or infographic to make them work easier and understand the guide easier", and
added: "keep the UI clean and user-friendly". The guide is one collapsed panel with tabs:
the steps for one sentence, the five tags, the decision order, the span rules, the
guideline's worked examples, and the SS/WB help that was already on the page.

Everything in it comes from guideline B v3.0 (AG-RPL-LIMA-v3.0) or its Adendum 1. Text in
«...» is quoted word for word; every example sentence is the guideline's own; every marked
span carries the guideline's own wording of that annotation (`basis`). No practice, pilot or
model sentence is used: the experts annotate against the guideline, and an example invented
here would be a second, unvalidated ruling. tests/test_visual_guide.py holds all of it to
the two documents and checks that every marked span is in its sentence.

A marked span shows its tag in words as well as in colour, so nothing depends on colour
alone. The functions build HTML strings; `show` lays them out with the Streamlit module it
is given, so the content can be tested without running the page.
"""
from __future__ import annotations

import html as _html
from dataclasses import dataclass, field

VERSION = "visual-guide-v1"

TAG_NAME = {"SH": "SKILL_HARD", "SS": "SKILL_SOFT", "KN": "KNOWLEDGE",
            "TT": "TOOL_TECHNOLOGY", "WB": "WORK_BEHAVIOR"}
# (light fill behind the words, dark ink of the tag chip); white on each ink is >= 4.5:1
TAG_COLOR = {"SH": ("#DBEAFE", "#1D4ED8"), "SS": ("#CCFBF1", "#0F766E"),
             "KN": ("#EDE9FE", "#6D28D9"), "TT": ("#FFEDD5", "#C2410C"),
             "WB": ("#FCE7F3", "#BE185D")}


@dataclass
class Ex:
    """One example sentence with its spans. A span is (text, tag) and is found at its first
    occurrence, or (text, tag, start) when the text occurs more than once."""
    sentence: str
    spans: list = field(default_factory=list)
    basis: str = ""          # the guideline's own words for this annotation (quoted)
    wrong: tuple = ()        # the guideline's "bukan" versions (quoted)
    src: str = "B"           # "B" = guideline B v3.0, "A1" = Adendum 1


# --- 1. Steps for one sentence (§3.1–3.3, §7.8, §11, Adendum 1 §6) -------------------------
RELEVANCE = (
    ("RELEVANT", "Kalimat memuat informasi tentang profil kebutuhan pekerjaan, yaitu "
     "keterampilan teknis, keterampilan lunak, pengetahuan, teknologi, perilaku kerja, "
     "pendidikan, pengalaman, sertifikasi, atau persyaratan kerja lainnya."),
    ("NON_RELEVANT", "Kalimat tidak memberikan informasi tentang kebutuhan pekerjaan, "
     "misalnya profil perusahaan, fasilitas, atau ajakan untuk melamar."),
    ("UNCERTAIN", "Konteks tidak cukup untuk menentukan relevansi, bahkan setelah kalimat "
     "sebelum dan sesudahnya dibaca."),
)
HAS5_QUESTION = ("apakah kalimat ini mengandung paling sedikit satu entitas dari lima "
                 "kategori tag?")
HAS5_NONREL = "Kalimat yang berstatus NON_RELEVANT secara otomatis diberi nilai has_5tag = TIDAK."
HAS5_TIDAK = ("Kalimat \"Minimum three years of experience and a bachelor’s degree.\" berstatus "
              "RELEVANT dengan has_5tag = TIDAK, karena pengalaman dan pendidikan bukan "
              "termasuk lima tag.")
OUT_OF_SCHEMA = ("Kalimatnya tetap berstatus RELEVANT dengan has_5tag = TIDAK, dan diberi "
                 "penanda OUT_OF_SCHEMA bila perlu.")
SPAN_RULE = "Pada kalimat dengan has_5tag = YA, setiap entitas dicatat sebagai satu span"
SPAN_MANY = "Satu kalimat dapat memuat lebih dari satu span."
CHECKLIST = (
    "Relevansi kalimat telah ditentukan.",
    "Penanda has_5tag telah diisi.",
    "Seluruh entitas yang benar-benar tertulis telah diperiksa.",
    "Tidak ada entitas yang hanya berupa simpulan anotator.",
    "Nama teknologi telah dipisahkan dari tindakan kerja bila memungkinkan.",
    "Label SKILL_HARD dan KNOWLEDGE tidak tertukar, dan label SKILL_SOFT dan WORK_BEHAVIOR "
    "tidak tertukar.",
    "Batas span sudah sesingkat mungkin tetapi tetap bermakna.",
    "Tanda baca tidak masuk ke dalam span tanpa alasan.",
    "Teks span sama persis dengan teks sumber, tidak diterjemahkan dan tidak dinormalisasi.",
    "Kasus yang bermakna ganda telah diberi penanda dan catatan.",
    "Tingkat keyakinan telah diisi untuk setiap span.",
)
CHECKLIST_A1 = "Kata kerja yang berbagi satu objek ditandai sebagai satu span (aturan 6.11)."

# --- 2. The five tags (§4.1–4.5) ------------------------------------------------------------
TAGS = (
    {"tag": "SH", "sec": "4.1",
     "def": "Kemampuan teknis berupa tindakan kerja yang dapat diamati atau dinilai dalam "
            "pekerjaan RPL.",
     "ask": "Apakah seseorang dapat diminta melakukan hal ini dalam pekerjaannya?",
     "ex": Ex("Develop REST APIs for internal services.", [("Develop REST APIs", "SH")],
              basis="span \"Develop REST APIs\" diberi label SKILL_HARD"),
     "not": "Label ini tidak dipakai untuk nama teknologi yang berdiri sendiri (misalnya "
            "\"Python\") atau nama konsep tanpa kata yang menunjukkan tindakan (misalnya "
            "\"database normalization\")."},
    {"tag": "SS", "sec": "4.2",
     "def": "Kemampuan antarpribadi atau kemampuan mengelola diri yang membantu seseorang "
            "melaksanakan pekerjaan, bekerja bersama orang lain, atau mengelola kegiatan "
            "kerjanya.",
     "ask": "Apakah frasa ini menggambarkan kemampuan berkomunikasi, bekerja sama, memimpin, "
            "berkoordinasi, atau mengelola diri?",
     "ex": Ex("Communicate technical issues to non-technical stakeholders.",
              [("Communicate technical issues to non-technical stakeholders", "SS")],
              basis="seluruh frasa diberi label SKILL_SOFT"),
     "not": "Label ini tidak dipakai untuk sifat atau watak pribadi seperti teliti, proaktif, "
            "disiplin, dan adaptif, karena sifat seperti itu termasuk WORK_BEHAVIOR."},
    {"tag": "KN", "sec": "4.3",
     "def": "Konsep, prinsip, teori, arsitektur, metode, atau domain pengetahuan yang perlu "
            "dipahami pekerja.",
     "ask": "Apakah yang ditekankan adalah sesuatu yang perlu dipahami, bukan tindakan yang "
            "harus dilakukan?",
     "ex": Ex("Strong understanding of relational database concepts.",
              [("relational database concepts", "KN")],
              basis="span \"relational database concepts\" diberi label KNOWLEDGE"),
     "not": "Label ini tidak dipakai untuk nama teknologi. Pada frasa \"Knowledge of Python\", "
            "kata \"Python\" tetap diberi label TOOL_TECHNOLOGY."},
    {"tag": "TT", "sec": "4.4",
     "def": "Nama bahasa pemrograman, alat, framework, pustaka (library), platform, sistem "
            "basis data, layanan komputasi awan, perangkat pengembangan, atau teknologi "
            "tertentu lainnya.",
     "ask": "Apakah istilah ini merupakan nama teknologi tertentu?",
     "ex": Ex("Experience with Docker and Kubernetes.",
              [("Docker", "TT"), ("Kubernetes", "TT")],
              basis="span \"Docker\" dan \"Kubernetes\" diberi label TOOL_TECHNOLOGY, tanpa "
                    "menyertakan kata \"Experience with\""),
     "not": "Label ini tidak dipakai untuk kelompok teknologi yang disebut secara umum tanpa "
            "nama produk, misalnya \"cloud platforms\" atau \"frontend frameworks\""},
    {"tag": "WB", "sec": "4.5",
     "def": "Sikap, disposisi, kebiasaan, atau kecenderungan perilaku yang diharapkan dalam "
            "bekerja.",
     "ask": "Apakah frasa ini menggambarkan sifat atau cara seseorang berperilaku?",
     "ex": Ex("We are looking for a detail-oriented developer.",
              [("detail-oriented", "WB")],
              basis="span \"detail-oriented\" diberi label WORK_BEHAVIOR"),
     "not": "Label ini tidak dipakai untuk kemampuan yang dilakukan bersama orang lain, "
            "seperti collaborate dan communicate, karena kemampuan seperti itu termasuk "
            "SKILL_SOFT."},
)

# --- 3. Decision order (§5) -----------------------------------------------------------------
DECISION_INTRO = ("Apabila kategori belum jelas, ajukan pertanyaan berikut secara berurutan "
                  "dan berhenti pada jawaban \"ya\" yang pertama.")
DECISION = (
    ("Apakah istilah merupakan nama teknologi tertentu?", "TT"),
    ("Apakah frasa menggambarkan tindakan teknis yang harus dapat dilakukan?", "SH"),
    ("Apakah frasa menggambarkan konsep atau prinsip yang harus dipahami?", "KN"),
    ("Apakah frasa menggambarkan kemampuan berkomunikasi, bekerja sama, memimpin, "
     "berkoordinasi, atau mengelola diri?", "SS"),
    ("Apakah frasa menggambarkan sifat atau cara seseorang berperilaku?", "WB"),
)
PAIRS = (
    ("SH atau KN", (
        Ex("Understanding object-oriented programming principles.",
           [("object-oriented programming principles", "KN")],
           basis="Span \"object-oriented programming principles\" diberi label KNOWLEDGE "
                 "karena kalimat menekankan pemahaman."),
        Ex("Apply object-oriented programming principles when designing applications.",
           [("Apply object-oriented programming principles when designing applications", "SH")],
           basis="Seluruh frasa diberi label SKILL_HARD karena kalimat menekankan tindakan."))),
    ("TT atau KN", (
        Ex("Strong knowledge of Python.", [("Python", "TT")]),
        Ex("Strong knowledge of software architecture principles.",
           [("software architecture principles", "KN")],
           basis="Span \"Python\" diberi label TOOL_TECHNOLOGY, sedangkan span \"software "
                 "architecture principles\" diberi label KNOWLEDGE."))),
    ("SS atau SH", (
        Ex("Present technical designs to stakeholders.",
           [("Present technical designs to stakeholders", "SS")],
           basis="Frasa \"Present technical designs to stakeholders\" diberi label SKILL_SOFT."),
        Ex("Facilitate Scrum ceremonies.", [("Facilitate Scrum ceremonies", "SH")],
           basis="Frasa \"Facilitate Scrum ceremonies\" diberi label SKILL_HARD apabila "
                 "konteksnya adalah tindakan dalam proses kerja profesional."))),
)

# --- 4. Span rules (§6; Adendum 1 for 6.11) -------------------------------------------------
OPENING_LIST = ("must, should, required to, able to, experience in, proficiency in, familiar "
                "with, strong knowledge of, memiliki kemampuan, berpengalaman dalam, dan menguasai")
RULES = (
    {"no": "6.1", "rule": "Ambil span terpendek yang masih mempertahankan makna.",
     "ex": (Ex("Must have experience in automated testing.", [("automated testing", "SH")],
               basis="ambil \"automated testing\" saja sebagai SKILL_HARD",
               wrong=("bukan seluruh kalimat",)),)},
    {"no": "6.2", "rule": "Untuk tindakan kerja, pertahankan kata kerjanya apabila kata kerja "
                          "itu bagian dari kemampuan.",
     "ex": (Ex("Design database schemas.", [("Design database schemas", "SH")],
               wrong=("bukan hanya \"database schemas\"",)),)},
    {"no": "6.3", "rule": "Jangan memasukkan kata pembuka yang umum ke dalam span.",
     "opening": True,
     "ex": (Ex("Experience with Docker and Kubernetes.", [("Docker", "TT"), ("Kubernetes", "TT")],
               basis="tanpa menyertakan kata \"Experience with\""),
            Ex("Mampu merancang dan mengembangkan aplikasi web.",
               [("merancang dan mengembangkan aplikasi web", "SH")],
               basis="\"Mampu\" adalah kata pembuka (aturan 6.3).", src="A1"))},
    {"no": "6.4", "rule": "Pertahankan kata yang mengubah makna.",
     "ex": (Ex("Strong understanding of relational database concepts.",
               [("relational database concepts", "KN")],
               wrong=("frasa \"relational database concepts\" tidak boleh dipersempit menjadi "
                      "\"database\"",
                      "Frasa \"automated testing\" tidak boleh dipersempit menjadi \"testing\"")),)},
    {"no": "6.5", "rule": "Butir-butir daftar yang dipisahkan oleh kata \"dan\", \"atau\", atau "
                          "tanda koma dianotasi secara terpisah.",
     "ex": (Ex("Python, Java, and Go.", [("Python", "TT"), ("Java", "TT"), ("Go", "TT")],
               basis="dibuat tiga span TOOL_TECHNOLOGY"),
            Ex("Design database schemas and write unit tests.",
               [("Design database schemas", "SH"), ("write unit tests", "SH")],
               basis="dua span SKILL_HARD: \"Design database schemas\" dan \"write unit tests\"",
               src="A1"))},
    {"no": "6.6", "rule": "Nama lengkap dan akronimnya yang berdampingan dihitung sebagai satu "
                          "span.",
     "ex": (Ex("Amazon Web Services (AWS)", [("Amazon Web Services (AWS)", "TT")],
               basis="Frasa \"Amazon Web Services (AWS)\" dihitung sebagai satu span."),)},
    {"no": "6.7", "rule": "Tanda baca di luar nama entitas tidak dimasukkan ke dalam span.",
     "ex": (Ex("Python, Docker, and React.",
               [("Python", "TT"), ("Docker", "TT"), ("React", "TT")],
               basis="tanpa tanda koma dan titik"),)},
    {"no": "6.8", "rule": "Pisahkan tindakan dari teknologi yang dipakai.",
     "ex": (Ex("Build web applications using React.",
               [("Build web applications", "SH"), ("React", "TT")],
               basis="span \"Build web applications\" diberi label SKILL_HARD dan span \"React\" "
                     "diberi label TOOL_TECHNOLOGY"),)},
    {"no": "6.9", "rule": "Span yang bertumpang tindih boleh dicatat keduanya apabila fungsinya "
                          "berbeda. Beri penanda OVERLAP_POTENTIAL dan isi parent_span_id.",
     "ex": (Ex("Configure Kubernetes clusters.",
               [("Configure Kubernetes clusters", "SH"), ("Kubernetes", "TT")],
               basis="seluruh frasa diberi label SKILL_HARD, dan di dalamnya kata \"Kubernetes\" "
                     "diberi label TOOL_TECHNOLOGY"),)},
    {"no": "6.10", "rule": "Nomor versi yang melekat pada nama teknologi dimasukkan ke dalam "
                           "span.",
     "ex": (Ex("Java 17", [("Java 17", "TT")]), Ex("Vue 3", [("Vue 3", "TT")]),
            Ex("Python 3.11", [("Python 3.11", "TT")]))},
    {"no": "6.11", "src": "A1",
     "rule": "Dua kata kerja atau lebih yang berbagi satu objek dianotasi sebagai SATU span, "
             "mulai dari kata kerja pertama sampai akhir objek yang dibagi bersama itu.",
     "ex": (Ex("Write and maintain technical documentation.",
               [("Write and maintain technical documentation", "SH")],
               wrong=("\"Write\" dan \"maintain technical documentation\" sebagai dua span",),
               src="A1"),
            Ex("Experience creating, compiling, and debugging programs.",
               [("creating, compiling, and debugging programs", "SH")],
               basis="\"Experience\" adalah kata pembuka (aturan 6.3).",
               wrong=("\"creating\", \"compiling\", dan \"debugging programs\" sebagai tiga span",),
               src="A1"),
            Ex("Build and deploy web applications using React.",
               [("Build and deploy web applications", "SH"), ("React", "TT")],
               basis="\"React\" → TOOL_TECHNOLOGY (aturan 6.8)",
               wrong=("seluruh kalimat sebagai satu span",), src="A1")),
     # (lead-in in the page's own words, quotation)
     "after": (("", "Aturan 6.11 hanya berlaku bila kata-kata kerja itu bersama-sama menunjuk "
                    "ke satu objek yang sama."),
               ("Bila ragu apakah kata-kata kerja itu berbagi satu objek:",
                "beri penanda AMBIGUOUS_BOUNDARY (AB), dan tuliskan alasannya pada catatan"))},
)

# --- 5. Worked examples (§12) ---------------------------------------------------------------
WORKED = (
    Ex("Mengembangkan REST API menggunakan Laravel dan PostgreSQL.",
       [("Mengembangkan REST API", "SH"), ("Laravel", "TT"), ("PostgreSQL", "TT")]),
    Ex("Strong understanding of object-oriented programming and software architecture.",
       [("object-oriented programming", "KN"), ("software architecture", "KN")]),
    Ex("Collaborate effectively with product, QA, and design teams.",
       [("Collaborate effectively with product, QA, and design teams", "SS")],
       basis="Kata \"QA\" di sini bukan TOOL_TECHNOLOGY karena menunjuk fungsi atau tim, bukan "
             "teknologi."),
    Ex("Must be proactive, detail-oriented, and willing to learn.",
       [("proactive", "WB"), ("detail-oriented", "WB"), ("willing to learn", "WB")]),
    Ex("Experience with Python, Django, Docker, and AWS.",
       [("Python", "TT"), ("Django", "TT"), ("Docker", "TT"), ("AWS", "TT")],
       basis="Tidak ada SKILL_HARD yang dibuat karena tindakan teknis tidak dinyatakan dalam "
             "kalimat."),
    Ex("Write unit tests and perform integration testing using Jest.",
       [("Write unit tests", "SH"), ("perform integration testing", "SH"), ("Jest", "TT")]),
    Ex("Minimum S1 Teknik Informatika dengan pengalaman 3 tahun dan fasih berbahasa Inggris.",
       [], basis="Kalimat berstatus RELEVANT dengan has_5tag = TIDAK, dan diberi penanda "
                 "OUT_OF_SCHEMA karena berisi pendidikan, pengalaman, dan syarat bahasa."),
    Ex("No prior experience with Kubernetes is required.", [("Kubernetes", "TT")],
       basis="Penyebutannya bersifat negatif sehingga bukan bukti kebutuhan; hal ini dicatat "
             "pada kolom catatan anotator."),
)


# --- rendering -----------------------------------------------------------------------------
CSS = """<style>
.vg-sent{font-size:1.02rem;line-height:2.1;margin:.15rem 0}
.vg-m{border-radius:4px;padding:2px 3px;color:#111;-webkit-box-decoration-break:clone;
 box-decoration-break:clone}
.vg-chip{display:inline;font-size:.66rem;font-weight:700;color:#fff;border-radius:3px;
 padding:0 4px;margin-left:3px;line-height:1.45;vertical-align:.12em;letter-spacing:.02em}
.vg-note{font-size:.86rem;opacity:.85;margin:.05rem 0 .35rem}
.vg-bad{font-size:.86rem;margin:.05rem 0 .35rem}
.vg-bad .x{color:#DC2626}
.vg-card{border:1px solid rgba(128,128,128,.35);border-radius:10px;padding:.6rem .85rem;
 margin:0 0 .75rem}
.vg-h{font-weight:700;margin-bottom:.25rem}
.vg-src{font-size:.72rem;opacity:.65;font-weight:400}
.vg-flow{display:flex;flex-wrap:wrap;gap:.35rem;align-items:stretch;margin:.2rem 0 .8rem}
.vg-step{flex:1 1 150px;border:1px solid rgba(128,128,128,.35);border-radius:10px;
 padding:.5rem .7rem}
.vg-step .n{display:inline-block;width:1.6em;height:1.6em;line-height:1.6em;text-align:center;
 border-radius:50%;background:rgba(128,128,128,.22);font-weight:700;margin-right:.3rem}
.vg-arrow{align-self:center;font-size:1.25rem;opacity:.55}
.vg-row{display:flex;gap:.55rem;align-items:flex-start;margin:.25rem 0}
.vg-pill{display:inline-block;border:1px solid rgba(128,128,128,.5);border-radius:999px;
 padding:0 .55rem;font-size:.8rem;font-weight:600;white-space:nowrap}
.vg-q{display:flex;align-items:center;gap:.6rem;border:1px solid rgba(128,128,128,.35);
 border-radius:10px;padding:.45rem .7rem}
.vg-down{margin:.1rem 0 .1rem 1.1rem;font-size:.8rem;opacity:.7}
.vg-word{display:inline-block;border:1px dashed rgba(128,128,128,.6);border-radius:4px;
 padding:0 .35rem;margin:.12rem .15rem;font-size:.85rem;text-decoration:line-through;opacity:.8}
</style>"""


def esc(s: str) -> str:
    return _html.escape(s or "", quote=False)


def chip(tag: str) -> str:
    return (f"<span class='vg-chip' style='background:{TAG_COLOR[tag][1]}' "
            f"title='{TAG_NAME[tag]}'>{tag}</span>")


def tag_badge(tag: str) -> str:
    """A tag shown in a legend: the chip followed by the full name."""
    light, dark = TAG_COLOR[tag]
    return (f"<span class='vg-m' style='background:{light};border:1px solid {dark}'>"
            f"{TAG_NAME[tag]}{chip(tag)}</span>")


def locate(ex: Ex) -> list[tuple[int, int, str]]:
    """(start, end, tag) of every span of an example; raises ValueError if a span text is
    not in its sentence."""
    out = []
    for sp in ex.spans:
        text, tag = sp[0], sp[1]
        start = sp[2] if len(sp) > 2 else ex.sentence.find(text)
        if start < 0 or ex.sentence[start:start + len(text)] != text:
            raise ValueError(f"span {text!r} not in {ex.sentence!r}")
        out.append((start, start + len(text), tag))
    return out


def sentence_html(ex: Ex) -> str:
    """The sentence with every span marked (fill colour plus a chip naming the tag).
    Nested spans (rule 6.9) are drawn inside each other."""
    spans = sorted(locate(ex), key=lambda t: (t[0], -t[1]))

    def build(lo: int, hi: int, inner: list) -> str:
        out, pos, k = [], lo, 0
        while k < len(inner):
            s, e, tag = inner[k]
            kids, k = [], k + 1
            while k < len(inner) and inner[k][0] < e:
                kids.append(inner[k])
                k += 1
            out.append(esc(ex.sentence[pos:s]))
            light, dark = TAG_COLOR[tag]
            out.append(f"<span class='vg-m' style='background:{light};"
                       f"border-bottom:2px solid {dark}'>{build(s, e, kids)}{chip(tag)}</span>")
            pos = e
        out.append(esc(ex.sentence[pos:hi]))
        return "".join(out)

    return f"<div class='vg-sent'>{build(0, len(ex.sentence), spans)}</div>"


def example_html(ex: Ex) -> str:
    parts = [sentence_html(ex)]
    if not ex.spans:
        parts.append("<div class='vg-note'>Tidak ada span.</div>")
    if ex.basis:
        parts.append(f"<div class='vg-note'>«{esc(ex.basis)}»</div>")
    for w in ex.wrong:
        parts.append(f"<div class='vg-bad'><b><span class='x'>✗</span> Bukan:</b> «{esc(w)}»</div>")
    return "".join(parts)


def _src(code: str) -> str:
    return "Adendum 1" if code == "A1" else "Pedoman"


def legend_html() -> str:
    return " ".join(tag_badge(t) for t in TAG_NAME)


def workflow_html() -> str:
    steps = (("1", "Relevansi", "RELEVANT, NON_RELEVANT, atau UNCERTAIN"),
             ("2", "has_5tag", "YA atau TIDAK"),
             ("3", "Span", "teks, label, keyakinan, penanda bila ada"),
             ("4", "Periksa", "daftar pemeriksaan sebelum menyimpan"))
    flow = "<span class='vg-arrow'>→</span>".join(
        f"<div class='vg-step'><span class='n'>{n}</span><b>{esc(t)}</b>"
        f"<div class='vg-note'>{esc(d)}</div></div>" for n, t, d in steps)
    rel = "".join(f"<div class='vg-row'><span class='vg-pill'>{r}</span>"
                  f"<span class='vg-note'>«{esc(d)}»</span></div>" for r, d in RELEVANCE)
    return (
        f"<div class='vg-flow'>{flow}</div>"
        f"<div class='vg-card'><div class='vg-h'>1 · Relevansi kalimat "
        f"<span class='vg-src'>§3.1</span></div>{rel}</div>"
        f"<div class='vg-card'><div class='vg-h'>2 · has_5tag <span class='vg-src'>§3.2, §7.8"
        f"</span></div><div class='vg-note'>«{esc(HAS5_QUESTION)}»</div>"
        f"<div class='vg-row'><span class='vg-pill'>YA</span><span class='vg-note'>lanjut ke "
        f"langkah 3</span></div>"
        f"<div class='vg-row'><span class='vg-pill'>TIDAK</span><span class='vg-note'>tanpa "
        f"span. «{esc(HAS5_TIDAK)}» «{esc(OUT_OF_SCHEMA)}»</span></div>"
        f"<div class='vg-row'><span class='vg-pill'>NON_RELEVANT</span><span class='vg-note'>"
        f"«{esc(HAS5_NONREL)}»</span></div></div>"
        f"<div class='vg-card'><div class='vg-h'>3 · Span <span class='vg-src'>§3.3</span></div>"
        f"<div class='vg-note'>«{esc(SPAN_RULE)}». «{esc(SPAN_MANY)}»</div>"
        f"<div class='vg-note'>Klik kata-katanya, pilih label dan tingkat keyakinan, lalu "
        f"tekan ➕ Tambah span. Ulangi untuk setiap entitas.</div></div>"
        f"<div class='vg-card'><div class='vg-h'>4 · Periksa sebelum menyimpan "
        f"<span class='vg-src'>§11, Adendum 1</span></div>"
        + "".join(f"<div class='vg-note'>☐ {esc(c)}</div>" for c in CHECKLIST + (CHECKLIST_A1,))
        + "</div>")


def tag_card_html(t: dict) -> str:
    return (f"<div class='vg-card'><div class='vg-h'>{tag_badge(t['tag'])} "
            f"<span class='vg-src'>§{t['sec']}</span></div>"
            f"<div class='vg-note'>«{esc(t['def'])}»</div>"
            f"<div class='vg-note'><b>Tanyakan:</b> «{esc(t['ask'])}»</div>"
            f"{example_html(t['ex'])}"
            f"<div class='vg-bad'><b><span class='x'>✗</span> Bukan:</b> «{esc(t['not'])}»</div></div>")


def decision_html() -> str:
    rows = []
    for n, (q, tag) in enumerate(DECISION, 1):
        rows.append(f"<div class='vg-q'><span class='vg-pill'>{n}</span>"
                    f"<span style='flex:1'>«{esc(q)}»</span><span class='vg-note'>ya →</span>"
                    f"{tag_badge(tag)}</div>")
        if n < len(DECISION):
            rows.append("<div class='vg-down'>↓ tidak</div>")
    return (f"<div class='vg-note'>«{esc(DECISION_INTRO)}» <span class='vg-src'>§5</span>"
            f"</div>{''.join(rows)}")


def pair_html(name: str, exs: tuple) -> str:
    return (f"<div class='vg-card'><div class='vg-h'>{esc(name)} <span class='vg-src'>§5"
            f"</span></div>{''.join(example_html(e) for e in exs)}</div>")


def rule_card_html(r: dict) -> str:
    src = r.get("src", "B")
    head = (f"<div class='vg-h'>Aturan {r['no']} <span class='vg-src'>{_src(src)}</span></div>"
            f"<div class='vg-note'>«{esc(r['rule'])}»</div>")
    extra = ""
    if r.get("opening"):
        words = OPENING_LIST.replace(", dan ", ", ").split(", ")
        extra = ("<div class='vg-note'>Kata pembuka, misalnya:</div><div>"
                 + "".join(f"<span class='vg-word'>{esc(w)}</span>" for w in words)
                 + "".join(f"<span class='vg-word'>{w}</span>" for w in ("Experience", "Mampu"))
                 + "</div><div class='vg-note'>«Kata seperti ini hanya dimasukkan apabila memang "
                   "penting bagi makna frasa.» Experience dan Mampu: Adendum 1.</div>")
    after = "".join(f"<div class='vg-note'>{esc(lead) + ' ' if lead else ''}«{esc(a)}»</div>"
                    for lead, a in r.get("after", ()))
    body = "".join(example_html(e) for e in r["ex"])
    return f"<div class='vg-card'>{head}{body}{extra}{after}</div>"


def worked_html(n: int, ex: Ex) -> str:
    return (f"<div class='vg-card'><div class='vg-h'>Contoh {n} "
            f"<span class='vg-src'>§12</span></div>{example_html(ex)}</div>")


def all_quotes() -> list[tuple[str, str]]:
    """(source, quotation) for every quotation the guide shows: the test reads this."""
    q: list[tuple[str, str]] = [("B", d) for _, d in RELEVANCE]
    q += [("B", s) for s in (HAS5_QUESTION, HAS5_NONREL, HAS5_TIDAK, OUT_OF_SCHEMA, SPAN_RULE,
                             SPAN_MANY, DECISION_INTRO, OPENING_LIST,
                             "Kata seperti ini hanya dimasukkan apabila memang penting bagi "
                             "makna frasa.")]
    q += [("B", c) for c in CHECKLIST] + [("A1", CHECKLIST_A1)]
    q += [("B", qq) for qq, _ in DECISION]
    for t in TAGS:
        q += [("B", t["def"]), ("B", t["ask"]), ("B", t["not"])]
    for r in RULES:
        q.append((r.get("src", "B"), r["rule"]))
        q += [(r.get("src", "B"), a) for _, a in r.get("after", ())]
    return q


def all_examples() -> list[Ex]:
    exs = [t["ex"] for t in TAGS] + [e for _, es in PAIRS for e in es]
    exs += [e for r in RULES for e in r["ex"]] + list(WORKED)
    return exs


def _two_columns(st, cards: list[str]) -> None:
    """Cards in two columns, each filled top-down in number order (first half left), so
    the reading order is plain and the columns stay about as long."""
    half = (len(cards) + 1) // 2
    for col, part in zip(st.columns(2), (cards[:half], cards[half:])):
        for card in part:
            col.markdown(card, unsafe_allow_html=True)


def show(st, ss_wb_help: tuple = ()) -> None:
    """Lay the guide out in tabs, using the Streamlit module `st`."""
    names = ["Alur kerja", "Lima tag", "Urutan keputusan", "Batas span", "Contoh pedoman"]
    if ss_wb_help:
        names.append("SS atau WB?")
    st.markdown(CSS, unsafe_allow_html=True)          # once: a style block applies page-wide
    tabs = st.tabs(names)
    with tabs[0]:
        st.markdown(workflow_html(), unsafe_allow_html=True)
    with tabs[1]:
        st.markdown(f"<div class='vg-note'>Pada setiap contoh, warna menandai span dan "
                    f"kotak kecil menyebut tag-nya.</div><div>{legend_html()}</div>",
                    unsafe_allow_html=True)
        _two_columns(st, [tag_card_html(t) for t in TAGS])
    with tabs[2]:
        st.markdown(decision_html(), unsafe_allow_html=True)
        st.markdown(f"<div class='vg-h' style='margin-top:.8rem'>Kasus yang sering "
                    f"tertukar</div>", unsafe_allow_html=True)
        cols = st.columns(len(PAIRS))
        for k, (name, exs) in enumerate(PAIRS):
            cols[k].markdown(pair_html(name, exs), unsafe_allow_html=True)
        if ss_wb_help:
            st.caption("Untuk SS atau WB, lihat tab \"SS atau WB?\".")
    with tabs[3]:
        _two_columns(st, [rule_card_html(r) for r in RULES])
    with tabs[4]:
        _two_columns(st, [worked_html(k + 1, ex) for k, ex in enumerate(WORKED)])
    if ss_wb_help:
        with tabs[5]:
            for block in ss_wb_help:
                st.markdown(block)
