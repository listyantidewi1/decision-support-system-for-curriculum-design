"""Version 2 of the external prior: The Future of Jobs Report 2027 (World Economic Forum,
December 2026) in place of the 2025 edition.

    python -m competency.build_future_v2 write     the three reference files and the sheet
    python -m competency.build_future_v2 check     the tracked files are what this file makes

It writes, in `competency/future/`:

  external_prior_v2.tsv   the skills of Figure 3.6 (p. 43) with the net increase printed there,
                          and the rows of OTHER reports carried from version 1 as they were.
                          The rows version 1 ascribed to the 2025 edition are not carried: five
                          of them are no skill of that report (EXP-060)
  concordance_v2.tsv      which term or tool category points to which row. A link of version 1
                          is carried when its 2025 row has a counterpart in the 2027 list
  edition_match_v1.tsv    the 2025 counterpart of each 2027 skill, for the label
                          "konsistensi antaredisi" and the sensitivity check. It never gives a
                          lift of its own

Every row is `checked` = no. Only the researcher's marks on the sheet change that, in a later
version of the file. Version 1 is not touched.

The figures were copied by a program from the text of the PDF (they are printed as numbers, not
read off a chart) and tested: the printed net increase equals the printed share "increasing"
minus the printed share "decreasing", within the one point that rounding allows.
"""
from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

REF = Path(__file__).resolve().parent / "future"
SOURCE = "WEF_FutureOfJobs_2027"
SOURCE_2025 = "WEF_FutureOfJobs_2025"
LOCATOR = "Figure 3.6, p. 43"
DRAFTED = "developer draft 2026-12-17"
PDF_SHA256 = "cc11124e453ed6ef215d3e1376d0ee8539d908fa96c9243361a1ec2c2ff117d4"

# (id, skill as printed, % decreasing, % increasing, net increase as printed), in the order of
# Figure 3.6
SKILLS = (
    ("WEF27_01", "AI literacy", 5, 82, 77),
    ("WEF27_02", "AI, automation and data application", 5, 80, 75),
    ("WEF27_03", "Cybersecurity and networks", 6, 68, 63),
    ("WEF27_04", "Technological literacy (excluding AI)", 6, 64, 58),
    ("WEF27_05", "Agility, flexibility and resilience", 5, 63, 57),
    ("WEF27_06", "Creative thinking", 7, 62, 55),
    ("WEF27_07", "Analytical and systems thinking", 6, 59, 53),
    ("WEF27_08", "Curiosity and lifelong learning", 7, 57, 50),
    ("WEF27_09", "Leadership and social influence", 5, 54, 49),
    ("WEF27_10", "Collaboration", 7, 51, 44),
    ("WEF27_11", "Talent management", 6, 49, 42),
    ("WEF27_12", "Quality and risk management", 5, 47, 41),
    ("WEF27_13", "Motivation and self-awareness", 6, 46, 40),
    ("WEF27_14", "Autonomous systems application and design", 8, 47, 39),
    ("WEF27_15", "Business ethics and governance", 5, 43, 38),
    ("WEF27_16", "Active listening and empathy", 6, 44, 38),
    ("WEF27_17", "Sustainable resource management", 7, 44, 38),
    ("WEF27_18", "Customer service and service orientation", 12, 47, 35),
    ("WEF27_19", "Design and user experience", 11, 40, 29),
    ("WEF27_20", "Attention to detail and dependability", 9, 38, 29),
    ("WEF27_21", "Mentoring and teaching", 10, 38, 29),
    ("WEF27_22", "Mathematical and statistical thinking", 11, 39, 28),
    ("WEF27_23", "Energy and environmental systems literacy", 10, 37, 28),
    ("WEF27_24", "Economic and financial literacy", 7, 34, 27),
    ("WEF27_25", "Financial and operations management", 10, 33, 23),
    ("WEF27_26", "Verbal and written communication", 15, 35, 20),
    ("WEF27_27", "Marketing and media", 15, 32, 17),
    ("WEF27_28", "Energy and utilities management", 13, 30, 17),
    ("WEF27_29", "Programming", 24, 36, 12),
    ("WEF27_30", "Multilingualism", 20, 31, 11),
    ("WEF27_31", "Assisting and caring", 16, 26, 11),
    ("WEF27_32", "Operating equipment and machinery", 24, 27, 3),
    ("WEF27_33", "Constructing and installing", 22, 22, 0),
    ("WEF27_34", "Handling and processing material resources", 22, 21, 0),
)

# Figure 3.4 (p. 37) of the 2025 edition: net increase as printed
SKILLS_2025 = {
    "AI and big data": 87, "Networks and cybersecurity": 70, "Technological literacy": 68,
    "Creative thinking": 66, "Resilience, flexibility and agility": 66,
    "Curiosity and lifelong learning": 61, "Leadership and social influence": 58,
    "Talent management": 58, "Analytical thinking": 55, "Environmental stewardship": 53,
    "Systems thinking": 51, "Motivation and self-awareness": 47,
    "Empathy and active listening": 46, "Design and user experience": 45,
    "Service orientation and customer service": 41, "Teaching and mentoring": 30,
    "Programming": 27, "Marketing and media": 25, "Resource management and operations": 24,
    "Quality control": 20, "Global citizenship": 19, "Multi-lingualism": 16,
    "Sensory-processing abilities": 13, "Dependability and attention to detail": 12,
    "Reading, writing and mathematics": -4, "Manual dexterity, endurance and precision": -24,
}
LOCATOR_2025 = "Figure 3.4, p. 37"

# how a 2027 name relates to the 2025 name(s); the developer's reading, unchecked
SAME, WIDER, NARROWER, SPLIT, MERGED, NEW, UNCLEAR = (
    "same", "wider", "narrower", "split", "merged", "new", "unclear")
EDITIONS = {
    "WEF27_01": (NEW, ()),
    "WEF27_02": (WIDER, ("AI and big data",)),
    "WEF27_03": (SAME, ("Networks and cybersecurity",)),
    "WEF27_04": (NARROWER, ("Technological literacy",)),
    "WEF27_05": (SAME, ("Resilience, flexibility and agility",)),
    "WEF27_06": (SAME, ("Creative thinking",)),
    "WEF27_07": (MERGED, ("Analytical thinking", "Systems thinking")),
    "WEF27_08": (SAME, ("Curiosity and lifelong learning",)),
    "WEF27_09": (SAME, ("Leadership and social influence",)),
    "WEF27_10": (NEW, ()),
    "WEF27_11": (SAME, ("Talent management",)),
    "WEF27_12": (WIDER, ("Quality control",)),
    "WEF27_13": (SAME, ("Motivation and self-awareness",)),
    "WEF27_14": (NEW, ()),
    "WEF27_15": (NEW, ()),
    "WEF27_16": (SAME, ("Empathy and active listening",)),
    "WEF27_17": (SPLIT, ("Environmental stewardship",)),
    "WEF27_18": (SAME, ("Service orientation and customer service",)),
    "WEF27_19": (SAME, ("Design and user experience",)),
    "WEF27_20": (SAME, ("Dependability and attention to detail",)),
    "WEF27_21": (SAME, ("Teaching and mentoring",)),
    "WEF27_22": (SPLIT, ("Reading, writing and mathematics",)),
    "WEF27_23": (SPLIT, ("Environmental stewardship",)),
    "WEF27_24": (NEW, ()),
    "WEF27_25": (UNCLEAR, ("Resource management and operations",)),
    "WEF27_26": (UNCLEAR, ("Reading, writing and mathematics",)),
    "WEF27_27": (SAME, ("Marketing and media",)),
    "WEF27_28": (NEW, ()),
    "WEF27_29": (SAME, ("Programming",)),
    "WEF27_30": (SAME, ("Multi-lingualism",)),
    "WEF27_31": (NEW, ()),
    "WEF27_32": (UNCLEAR, ("Manual dexterity, endurance and precision",)),
    "WEF27_33": (UNCLEAR, ("Manual dexterity, endurance and precision",)),
    "WEF27_34": (UNCLEAR, ("Manual dexterity, endurance and precision",)),
}
RELATION_ID = {SAME: "nama sama", WIDER: "melebar", NARROWER: "menyempit", SPLIT: "terbelah",
               MERGED: "tergabung", NEW: "baru", UNCLEAR: "tidak jelas"}

# links of version 1 carried whole: 2027 row <- the version 1 rows of the 2025 edition
CARRY_ALL = {"WEF27_02": ("WEF01", "WEF02"), "WEF27_03": ("WEF03",), "WEF27_04": ("WEF08",)}
# links of version 1 carried term by term, because its row held several skills of the report
CARRY_TERMS = {
    "WEF27_01": ("WEF07", ("prompt engineering", "ai-assisted coding", "copilot", "ai fluency")),
    "WEF27_05": ("MCK05", ("resilience", "flexibility", "agility", "adaptability",
                           "change management", "stress management")),
    "WEF27_06": ("MCK04", ("creative thinking", "creativity", "ideation", "design thinking",
                           "innovation", "lateral thinking")),
    "WEF27_07": ("MCK04", ("analytical thinking", "critical thinking", "problem solving",
                           "logical reasoning", "root cause analysis", "systems thinking")),
    "WEF27_08": ("MCK05", ("continuous learning", "lifelong learning", "growth mindset",
                           "curiosity", "intellectual curiosity", "learning agility",
                           "upskilling", "reskilling")),
    "WEF27_13": ("MCK05", ("self-motivation",)),
    "WEF27_17": ("WEF06", ("carbon footprint", "circular economy", "esg metrics",
                           "lifecycle assessment", "environmental stewardship")),
    "WEF27_23": ("WEF06", ("green technology", "environmental monitoring", "renewable energy",
                           "clean tech")),
    "WEF27_28": ("WEF06", ("energy efficiency", "smart grids")),
    "WEF27_27": ("WEF05", ("digital marketing",)),
}
# links the developer adds, because version 1 had no row for the skill (or only a row of
# another report). Only terms that say the skill's own name or an ordinary name of its work
ADDED = {
    "WEF27_01": ("ai literacy",),
    "WEF27_02": ("artificial intelligence", "robotic process automation",
                 "workflow automation"),
    "WEF27_09": ("leadership", "people management", "team management"),
    "WEF27_10": ("collaboration", "teamwork", "cross-functional collaboration"),
    "WEF27_11": ("talent management", "performance management"),
    "WEF27_12": ("quality management", "quality control", "risk management"),
    "WEF27_14": ("autonomous systems", "robotics"),
    "WEF27_15": ("business ethics", "corporate governance"),
    "WEF27_16": ("active listening", "empathy"),
    "WEF27_18": ("customer service", "service orientation"),
    "WEF27_19": ("user experience", "user interface", "ux design", "ui design", "wireframing",
                 "prototyping", "user research", "usability testing", "information architecture",
                 "figma"),
    "WEF27_20": ("attention to detail",),
    "WEF27_21": ("mentoring", "coaching", "teaching"),
    "WEF27_22": ("mathematics", "statistics", "statistical analysis"),
    "WEF27_24": ("financial literacy",),
    "WEF27_25": ("financial management", "operations management"),
    "WEF27_26": ("written communication", "verbal communication", "technical writing",
                 "presentation skills"),
    "WEF27_29": ("programming", "coding", "computer programming", "programming languages",
                 "scripting"),
    "WEF27_30": ("multilingualism",),
}

P_COLS = ("row_id", "source", "report_skill", "direction", "published_figure", "locator",
          "score", "score_rule", "checked", "horizon_year", "note")
C_COLS = ("term", "kind", "row_id", "author", "reviewed", "note")
E_COLS = ("row_id", "skill_2027", "relation", "skill_2025", "figure_2025", "locator_2025",
          "checked")


def _read(path: Path) -> list[dict]:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.startswith("#")]
    return list(csv.DictReader(lines, delimiter="\t"))


def _tsv(head: str, cols, rows) -> str:
    out = io.StringIO()
    out.write("".join(f"# {ln}\n" for ln in head.strip().splitlines()))
    w = csv.DictWriter(out, cols, delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows([{c: r.get(c, "") for c in cols} for r in rows])
    return out.getvalue()


def verify_figures() -> None:
    assert len(SKILLS) == 34 and len(SKILLS_2025) == 26 and set(EDITIONS) == {s[0] for s in SKILLS}
    for rid, name, down, up, net in SKILLS:
        assert abs((up - down) - net) <= 1, (rid, name, up - down, net)
    nets = [s[4] for s in SKILLS]
    assert nets == sorted(nets, reverse=True), "the figure ranks by net increase"
    for rid, (rel, old) in EDITIONS.items():
        assert all(o in SKILLS_2025 for o in old) and bool(old) == (rel != NEW), rid


def prior_rows() -> list[dict]:
    out = []
    for rid, name, _down, _up, net in SKILLS:
        if net <= 0:
            continue                         # neither rising nor declining: no row
        rel, old = EDITIONS[rid]
        was = ("tidak ada padanan pada edisi 2025" if rel == NEW else
               "edisi 2025: " + "; ".join(f"{o} ({SKILLS_2025[o]:+d})" for o in old)
               + f"; padanan: {RELATION_ID[rel]}")
        out.append({"row_id": rid, "source": SOURCE, "report_skill": name, "direction": "rising",
                    "published_figure": net, "locator": LOCATOR, "score": f"{net / 100:g}",
                    "score_rule": "figure-percent-v1", "checked": "no", "horizon_year": "2032",
                    "note": was + " (belum diperiksa)"})
    for r in _read(REF / "external_prior_v1.tsv"):
        if r["source"] != SOURCE_2025:
            out.append(r)
    return out


def links() -> list[dict]:
    v1 = _read(REF / "concordance_v1.tsv")
    by_row: dict[str, list[dict]] = {}
    for r in v1:
        by_row.setdefault(r["row_id"], []).append(r)
    out = []
    for rid, *_ in SKILLS:
        for old in CARRY_ALL.get(rid, ()):
            out += [{**r, "row_id": rid} for r in by_row[old]]
        if rid in CARRY_TERMS:
            old, terms = CARRY_TERMS[rid]
            have = {r["term"]: r for r in by_row[old] if r["kind"] == "term"}
            out += [{**have[t], "row_id": rid} for t in terms]
        out += [{"term": t, "kind": "term", "row_id": rid, "author": DRAFTED, "reviewed": "no",
                 "note": ""} for t in ADDED.get(rid, ())]
    kept = {r["row_id"] for r in prior_rows()}
    return out + [r for r in v1 if r["row_id"] in kept]


def not_carried() -> dict[str, list[str]]:
    """The links of version 1 to rows of the 2025 edition that no 2027 row takes over."""
    used = {(r["kind"], r["term"]) for r in links() if r["row_id"].startswith("WEF27")}
    old = {r["row_id"] for r in _read(REF / "external_prior_v1.tsv") if r["source"] == SOURCE_2025}
    out: dict[str, list[str]] = {}
    for r in _read(REF / "concordance_v1.tsv"):
        if r["row_id"] in old and (r["kind"], r["term"]) not in used:
            out.setdefault(r["row_id"], []).append(r["term"])
    return out


def edition_rows() -> list[dict]:
    out = []
    for rid, name, *_ in SKILLS:
        rel, old = EDITIONS[rid]
        for o in old or ("",):
            out.append({"row_id": rid, "skill_2027": name, "relation": rel, "skill_2025": o,
                        "figure_2025": SKILLS_2025[o] if o else "",
                        "locator_2025": LOCATOR_2025 if o else "", "checked": "no"})
    return out


def texts() -> dict[str, str]:
    verify_figures()
    zero = "; ".join(s[1] for s in SKILLS if s[4] <= 0)
    prior = _tsv(f"""External prior, version 2. Made by competency/build_future_v2.py on 2026-12-17.
The rows of {SOURCE}: World Economic Forum, The Future of Jobs Report 2027, {LOCATOR},
the net increase printed there (share of employers who expect the skill to increase in use
by 2032 minus the share who expect a decrease). PDF SHA-256 {PDF_SHA256[:16]}...
NO ROW IS CHECKED YET: only the researcher's marks on the sheet make a row "checked", and an
unchecked row orders nothing. Two skills of the figure have a net increase of 0 and get no
row, because they are neither rising nor declining: {zero}.
The rows of other reports are those of version 1, unchanged and unchecked. They order nothing.
Columns: see external_prior_v1.tsv and SOURCES.md. A changed row is a new version of the file.""",
                 P_COLS, prior_rows())
    conc = _tsv(f"""Concordance, version 2. Made by competency/build_future_v2.py on 2026-12-17.
Which term or tool category points to which row of external_prior_v2.tsv. Every link is
unreviewed. author future_domains.csv / developer draft 2026-12-03 = carried from version 1;
{DRAFTED} = added for a skill that version 1 had no row for.
A link is a judgement the report did not make. See SOURCES.md.""", C_COLS, links())
    ed = _tsv("""Edition match, version 1. Made by competency/build_future_v2.py on 2026-12-17.
The 2025 counterpart of each skill of the 2027 edition, for the label "konsistensi antaredisi"
and for the sensitivity check (FutureConfig.editions_must_agree). It never gives a lift.
relation: same | wider | narrower | split | merged | new | unclear (the developer's reading of
the names; the 2027 report prints no table from old to new names). Figures of the two editions
are not comparable as numbers: other sample, other list of skills, other horizon.""",
              E_COLS, edition_rows())
    return {"external_prior_v2.tsv": prior, "concordance_v2.tsv": conc,
            "edition_match_v1.tsv": ed}


def sheet(path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    bold, fill = Font(bold=True), PatternFill("solid", fgColor="FFF2CC")
    wrap = Alignment(wrap_text=True, vertical="top")

    ws = wb.active
    ws.title = "Petunjuk"
    ws.column_dimensions["A"].width = 110
    for i, t in enumerate((
            "Lembar periksa: angka The Future of Jobs Report 2027 (external_prior_v2)",
            "",
            "Angka disalin dari Gambar 3.6, halaman 43, berkas "
            "docs/proposal/PDF/WEF_Future_of_Jobs_Report_2027.pdf.",
            "Selama belum diperiksa, tidak ada angka yang memengaruhi urutan kompetensi.",
            "",
            "Cara memeriksa:",
            "1. Lembar \"Angka 2027\": bandingkan nama dan kenaikan bersih setiap baris dengan "
            "Gambar 3.6, lalu pilih Ya atau Tidak pada kolom kuning.",
            "2. Lembar \"Padanan 2025\": nilai apakah nama lama dan nama baru memang berpadanan. "
            "Jenis padanan adalah bacaan pengembang. Angka 2025 ada pada Gambar 3.4, halaman 37, "
            "laporan 2025.",
            "3. Lembar \"Istilah\" (boleh belakangan): istilah lowongan yang dihubungkan dengan "
            "setiap keterampilan. Beri tanda pada istilah yang tidak tepat.",
            "4. Simpan berkas ini, lalu beri tahu Claude. Berkas rujukan versi berikutnya dibuat "
            "hanya dari tanda Anda."), 1):
        c = ws.cell(i, 1, t)
        c.alignment = wrap
        if i in (1, 6):
            c.font = bold

    def table(title, head, widths, rows, choices: dict[int, str]):
        w = wb.create_sheet(title)
        w.append(head)
        for r in rows:
            w.append(r)
        for j, wd in enumerate(widths):
            w.column_dimensions["ABCDEFGHIJ"[j]].width = wd
        for row in w.iter_rows():
            for c in row:
                c.alignment = wrap
                if c.row == 1:
                    c.font = bold
                elif c.column in choices or c.column == len(head):
                    c.fill = fill
        for col, formula in choices.items():
            dv = DataValidation(type="list", formula1=formula, allow_blank=True)
            w.add_data_validation(dv)
            letter = "ABCDEFGHIJ"[col - 1]
            dv.add(f"{letter}2:{letter}{len(rows) + 1}")
        w.freeze_panes = "A2"

    table("Angka 2027", ["Baris", "Keterampilan (seperti tercetak)", "Naik (%)", "Turun (%)",
                         "Kenaikan bersih (%)", "Sesuai dengan Gambar 3.6?", "Catatan Anda"],
          [10, 44, 10, 10, 14, 18, 44],
          [[rid, name, up, down, net, None, None] for rid, name, down, up, net in SKILLS],
          {6: '"Ya,Tidak"'})
    table("Padanan 2025", ["Baris", "Keterampilan 2027", "Keterampilan 2025", "Angka 2025 (%)",
                           "Jenis padanan (bacaan pengembang)", "Setuju?", "Catatan Anda"],
          [10, 42, 42, 12, 24, 12, 44],
          [[e["row_id"], e["skill_2027"], e["skill_2025"] or "(tidak ada)",
            e["figure_2025"] if e["figure_2025"] != "" else None, RELATION_ID[e["relation"]],
            None, None] for e in edition_rows()], {6: '"Ya,Tidak"'})
    names = {s[0]: s[1] for s in SKILLS}
    table("Istilah", ["Baris", "Keterampilan 2027", "Istilah atau kategori alat", "Asal",
                      "Tepat?", "Catatan Anda"], [10, 42, 46, 16, 12, 44],
          [[k["row_id"], names[k["row_id"]], k["term"],
            "ditambahkan" if k["author"] == DRAFTED else "dari versi 1", None, None]
           for k in links() if k["row_id"] in names], {5: '"Ya,Tidak"'})
    wb.save(path)


def main(argv=None) -> int:
    cmd = (argv if argv is not None else sys.argv[1:] or ["check"])[0]
    if cmd == "write":
        for name, text in texts().items():
            (REF / name).write_text(text, encoding="utf-8", newline="\n")
            print("written", name)
        out = REF / "LEMBAR_PERIKSA_external_prior_v2.xlsx"
        if out.exists():
            print("kept", out.name, "(it may hold the researcher's marks; never overwritten)")
        else:
            sheet(out)
            print("written", out.name)
    bad = [n for n, t in texts().items()
           if (REF / n).read_text(encoding="utf-8") != t]
    print("not carried from version 1:", not_carried())
    print("differs:" if bad else "the tracked files are what this module makes", bad or "")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
