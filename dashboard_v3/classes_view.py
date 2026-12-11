"""The four classes of proposal Tabel 1.2 and the priority score per class, read-only.

Public tab "Golongan & prioritas" (only when the profile carries the side files of
competency.classes and competency.priority) and the admin page "Pemeringkatan per golongan"
(the ranking ablation of a run, competency.ranking_ablation). Both only READ JSON that was
written from the command line: nothing here computes a class, a score or an ablation, and
nothing changes the profile's own order. The default order of every list is the profile's
`rank` (status, then the persistence weight), exactly as on the main list.

The four lists are never mixed: technical core competencies, engineering process
competencies, supporting skills (terms, never competency statements) and other signals.
Text shown to the reader is formal Indonesian addressing the reader as "Anda"; the terms of
the proposal are kept as printed with a short gloss; technical detail goes in a caption that
starts "Keterangan teknis:".
"""
from __future__ import annotations

from pathlib import Path

from dashboard_v3 import common as C
from dashboard_v3 import explanations as EX

CORE, PROCESS, SUPPORT, OTHER = "teknis_inti", "proses_rekayasa", "pendukung", "sinyal_lain"
CLASS_TITLE = {CORE: "Kompetensi teknis inti", PROCESS: "Proses rekayasa",
               SUPPORT: "Keterampilan pendukung", OTHER: "Sinyal lain"}
MIXED = "golongan_campuran"
# the seven components of proposal 3.6.5, in the proposal's own words
COMPONENT_LABEL = {"prevalence": "Prevalensi dalam lowongan",
                   "source_support": "Jumlah lowongan sumber",
                   "evidence_quality": "Kualitas bukti",
                   "grounding": "Skor grounding",
                   "coherence": "Koherensi cluster",
                   "future": "Bobot masa depan",
                   "expert_acceptance": "Penerimaan ahli"}
COMPONENT_GLOSS = {
    "prevalence": "porsi lowongan kelompok negara yang dipilih yang meminta kompetensi ini",
    "source_support": "banyaknya pemberi kerja atau templat berbeda di balik lowongannya",
    "evidence_quality": "keragaman pemberi kerja: kelompok pemberi kerja dibagi jumlah lowongan",
    "grounding": "seberapa jauh pernyataan bertumpu pada frasa lowongan",
    "coherence": "kerapatan kelompok frasa (kohesi cluster)",
    "future": "relevansi masa depan dari laporan eksternal",
    "expert_acceptance": "penilaian ahli; belum ada, dan tidak pernah masuk skor model saja"}
ORDER_RANK = "prioritas"
ORDER_POSTINGS = "lowongan"
ORDER_SCORE = "skor_golongan"
ORDER_LABEL = {ORDER_RANK: "Prioritas (status, lalu bobot persistensi)",
               ORDER_POSTINGS: "Jumlah lowongan terbanyak",
               ORDER_SCORE: "Skor prioritas per golongan (nilai awal)"}
SWITCH_LABEL = {"testing": "pengujian", "deployment": "penerapan (deployment)",
                "maintenance": "pemeliharaan", "planning_method": "perencanaan dan metode",
                "review": "telaah (review)", "documentation": "dokumentasi",
                "version_control": "kontrol versi", "coordination": "koordinasi"}
ABLATION_FILE = "ranking_ablation.json"


def has_classes(profile: dict | None) -> bool:
    return bool((profile or {}).get("classes"))


def class_of(rec: dict) -> str | None:
    return (rec.get("golongan") or {}).get("class")


def order_options(profile: dict) -> list[str]:
    return [k for k in ORDER_LABEL if k != ORDER_SCORE or profile.get("class_priority")]


def sort_in_class(recs: list[dict], order: str) -> list[dict]:
    """The default is the profile's own rank. The score order uses the class rank the side
    file stored (status first, then the score); it is never the default."""
    if order == ORDER_POSTINGS:
        return sorted(recs, key=lambda r: (-r["n_postings"], r["rank"]))
    if order == ORDER_SCORE:
        big = 10 ** 9
        return sorted(recs, key=lambda r: ((r.get("class_priority") or {}).get("rank_in_class")
                                           or big, r["rank"]))
    return sorted(recs, key=lambda r: r["rank"])


def switch_text(key: str) -> str:
    facet, _, state = key.partition("=")
    return (f"{SWITCH_LABEL.get(facet, facet)} "
            f"{'dihitung sebagai proses' if state == 'on' else 'tidak dihitung sebagai proses'}")


def family_class_text(rec: dict | None) -> str:
    """The class the term list would give an excluded support-process family."""
    if not rec:
        return "—"
    text = {CORE: "teknis inti", PROCESS: "proses rekayasa"}.get(rec.get("class"), "—")
    if rec.get("mark") == MIXED:
        text += " (golongan campuran)"
    return f"{text}, {_pct(rec.get('class_share'))} lowongan"


def _pct(x) -> str:
    return "—" if x is None else f"{float(x):.0%}"


def _num(x, nd: int = 2) -> str:
    return "—" if x is None else f"{float(x):.{nd}f}"


def competency_rows(recs: list[dict], with_score: bool) -> list[dict]:
    rows = []
    for i, r in enumerate(recs, 1):
        g = r.get("golongan") or {}
        row = {"No.": i, "Pernyataan": C.statement_text(r),
               "Status": C.STATUS_LABEL.get(r["contract"]["status"],
                                            C.code_text(r["contract"]["status"])),
               "Lowongan": r["n_postings"], "Peringkat profil": r["rank"],
               "Porsi frasa proses": _pct(g.get("class_share")),
               "Tanda": "golongan campuran" if g.get("mark") == MIXED else ""}
        if with_score:
            cp = r.get("class_priority") or {}
            row["Skor (nilai awal)"] = ("tidak dinilai" if cp.get("unscored")
                                        else _num(cp.get("score"), 3))
            for comp, label in COMPONENT_LABEL.items():
                c = (cp.get("components") or {}).get(comp) or {}
                row[label] = (_num(c.get("percentile")) if c.get("takes_part")
                              else "tidak ikut")
        rows.append(row)
    return rows


def render(st, profile: dict, recs: list[dict]) -> None:
    """The tab of the public dashboard."""
    cls = profile.get("classes") or {}
    pri = profile.get("class_priority")
    st.write("Proposal penelitian ini meminta agar pemeringkatan tidak mencampur semua jenis "
             "keterampilan dalam satu daftar, tetapi membedakan kompetensi teknis inti, proses "
             "rekayasa, keterampilan pendukung, dan sinyal lain sebelum menetapkan prioritas. "
             "Halaman ini menampilkan keempatnya sebagai daftar yang terpisah.")
    st.warning("Pembagian golongan dan skor prioritas di halaman ini masih rancangan: cara "
               "membaca keempat golongan, daftar istilah, batas golongan, dan bobot skor adalah "
               "nilai awal yang belum disetujui peneliti maupun ahli. Golongan hanya label; "
               "golongan tidak mengubah status dan tidak mengubah urutan pada daftar utama.")
    show_all = st.checkbox("Tampilkan juga status Eksploratif", value=False,
                           key="golongan_semua_status",
                           help="Pada awalnya hanya daftar kerja yang ditampilkan, sama seperti "
                                "daftar utama.")
    order = st.radio("Urutan di dalam setiap golongan", order_options(profile),
                     format_func=lambda k: ORDER_LABEL[k], key="golongan_urutan",
                     help="Urutan awal sama dengan daftar utama: status, lalu bobot "
                          "persistensi. Skor prioritas per golongan adalah urutan pembanding "
                          "yang bobotnya masih nilai awal.")
    keep = [r for r in recs if show_all or r["contract"]["status"] in C.DEFAULT_STATUSES]
    with_score = bool(pri) and order == ORDER_SCORE
    for key in (CORE, PROCESS):
        members = sort_in_class([r for r in keep if class_of(r) == key], order)
        st.subheader(f"{CLASS_TITLE[key]} ({len(members)})")
        if key == CORE:
            st.caption("Pekerjaan teknis dengan hasil kerjanya sendiri, misalnya pemrograman, "
                       "basis data, pengujian, dan penerapan aplikasi.")
        else:
            st.caption("Cara pekerjaan direncanakan, ditelaah, didokumentasikan, dikendalikan "
                       "versinya, dan dikoordinasikan. Suatu kompetensi masuk golongan ini bila "
                       "sedikitnya separuh lowongannya menyebut istilah proses dalam frasanya.")
        if members:
            st.dataframe(competency_rows(members, with_score), hide_index=True, width="stretch")
            EX.explain(st, "classes.inti" if key == CORE else "classes.proses")
        else:
            st.info("Tidak ada kompetensi pada golongan ini untuk pilihan Anda.")
    if with_score:
        st.caption("Keterangan teknis: skor dihitung per golongan dan per status dari tujuh "
                   "komponen proposal 3.6.5; setiap komponen diubah menjadi persentil di dalam "
                   "selnya. Kompetensi yang tidak memiliki angka prevalensinya sendiri tidak "
                   "dinilai dan ditempatkan setelah kompetensi yang dinilai pada status yang "
                   "sama. " + "; ".join(f"{COMPONENT_LABEL[k]}: {v}"
                                         for k, v in COMPONENT_GLOSS.items())
                   + f". Aturan: {(pri or {}).get('rule', '')}")
        EX.explain(st, "classes.skor")

    support = cls.get(SUPPORT) or {}
    terms = support.get("terms") or []
    st.subheader(f"{CLASS_TITLE[SUPPORT]} ({len(terms)} istilah)")
    st.caption("Keterampilan lunak dan sikap kerja yang disebut lowongan. Daftar ini berisi "
               "istilah, bukan pernyataan kompetensi, dan tidak diberi peringkat prioritas. "
               "Apakah sikap kerja termasuk dalam daftar ini masih menunggu keputusan peneliti.")
    if terms:
        st.dataframe([{"Istilah": t["term"],
                       "Jenis": ("Keterampilan lunak" if t["kind"] == "keterampilan_lunak"
                                 else "Sikap kerja"),
                       "Lowongan": t["n_postings"],
                       "Porsi lowongan": _pct(t["share_of_postings"]),
                       "Lift pada daftar kerja": _num(t.get("lift")),
                       "Kompetensi yang mencantumkannya": t["n_working_competencies_listing_it"]}
                      for t in terms], hide_index=True, width="stretch")
        st.caption("Keterangan teknis: lift adalah porsi istilah di antara lowongan daftar "
                   "kerja dibagi porsinya di antara semua lowongan. " + str(support.get("rule", "")))
        EX.explain(st, "classes.pendukung")

    other = cls.get(OTHER) or {}
    duties = (other.get("general_duties") or {}).get("items") or []
    fams = (other.get("support_process_families") or {}).get("items") or []
    st.subheader(f"{CLASS_TITLE[OTHER]}")
    st.caption("Sinyal yang bukan kompetensi: tugas umum yang ditahan karena terlalu umum, "
               "kelompok frasa yang dikeluarkan oleh audit kelompok sebagai penampung proses "
               "penunjang, serta syarat pengalaman atau kredensial.")
    st.markdown(f"**Tugas umum yang ditahan ({len(duties)})**")
    if duties:
        st.dataframe([{"Tugas": d["duty"], "Lowongan": d["n_postings"],
                       "Status": C.STATUS_LABEL.get(d["status"], C.code_text(d["status"]))}
                      for d in duties], hide_index=True, width="stretch")
        EX.explain(st, "classes.tugas_umum")
    st.markdown(f"**Kelompok yang dikeluarkan sebagai penampung proses penunjang ({len(fams)})**")
    if fams:
        st.caption("Kelompok ini dikeluarkan oleh audit kelompok yang dipakai ulang dari tahap "
                   "pengelompokan, bukan oleh aturan golongan di halaman ini. Kolom \"Menurut "
                   "daftar istilah\" menunjukkan golongan yang akan diberikan aturan golongan "
                   "bila kelompok itu dibaca sebagai kompetensi. Apakah kelompok proses yang "
                   "padu, misalnya perencanaan sprint, seharusnya menjadi kompetensi proses "
                   "rekayasa masih menunggu keputusan peneliti.")
        st.dataframe([{"Label": f["label"], "Lowongan": f["n_postings"],
                       "Menurut daftar istilah": family_class_text(f.get("by_the_term_list")),
                       "Contoh frasa": "; ".join(f["members"][:4])} for f in fams],
                     hide_index=True, width="stretch")
        st.caption("Keterangan teknis: " + str((other.get("support_process_families") or {})
                                               .get("excluded_by", "")))
        EX.explain(st, "classes.penampung")
    if not (other.get("experience_and_credential") or {}).get("available"):
        st.info("Syarat pengalaman dan kredensial belum dapat ditampilkan: pengklasifikasi yang "
                "mengenalinya belum dijalankan pada run profil ini.")

    switches = (cls.get("summary") or {}).get("switches") or {}
    if switches:
        with st.expander("Apa yang berubah bila batas golongan digeser"):
            st.caption("Setiap baris menunjukkan berapa kompetensi daftar kerja yang akan "
                       "berpindah golongan bila satu batas diubah. Batas yang berlaku saat ini "
                       "adalah usulan awal; peneliti yang menetapkannya.")
            st.dataframe([{"Pengubahan": switch_text(k),
                           "Masuk proses rekayasa": v["n_working_list_into_proses_rekayasa"],
                           "Keluar dari proses rekayasa": v["n_working_list_out_of_proses_rekayasa"],
                           "Hanya tandanya berubah": v["n_working_list_whose_mark_changes"]}
                          for k, v in switches.items()], hide_index=True, width="stretch")
            EX.explain(st, "classes.geser")
    st.caption(f"Keterangan teknis: golongan {cls.get('version', '')}, daftar istilah "
               f"{(cls.get('terms_file') or {}).get('name', '')}; skor "
               f"{(pri or {}).get('version', 'tidak ada')}. Aturan golongan: {cls.get('rule', '')}")


# ------------------------------------------------------------------ admin
def leave_one_out_rows(cell: dict) -> list[dict]:
    rows = []
    for comp, row in (cell.get("leave_one_out") or {}).items():
        label = COMPONENT_LABEL.get(comp, comp)
        if row.get("inert"):
            rows.append({"Komponen": label, "Keadaan": "tidak berpengaruh (inert)",
                         "Jaccard@10": "—", "Jaccard@20": "—", "Kendall tau": "—",
                         "Pergeseran terbesar": "—", "Alasan": row.get("reason", "")})
            continue
        at = row.get("at_k") or {}
        rows.append({"Komponen": label, "Keadaan": "dihitung",
                     **{f"Jaccard@{k}": ("daftar terlalu pendek" if (at.get(k) or {}).get("too_small")
                                         else _num((at.get(k) or {}).get("jaccard")))
                        for k in ("10", "20")},
                     "Kendall tau": _num(row.get("kendall_tau")),
                     "Pergeseran terbesar": ("—" if row.get("max_shift") is None
                                             else str(row["max_shift"])), "Alasan": ""})
    return rows


def sensitivity_rows(cell: dict) -> list[dict]:
    return [{"Pembanding": name,
             **{f"Jaccard@{k}": ("daftar terlalu pendek" if (row["at_k"].get(k) or {}).get("too_small")
                                 else _num((row["at_k"].get(k) or {}).get("jaccard")))
                for k in ("10", "20")},
             "Kendall tau": _num(row.get("kendall_tau"))}
            for name, row in (cell.get("sensitivity") or {}).items()]


def render_admin(st, run: Path) -> None:
    """The admin page: the ranking ablation of the chosen run, read from its side file."""
    data = C.load_json(run / ABLATION_FILE) if (run / ABLATION_FILE).is_file() else None
    if data is None:
        st.info("Run ini belum memiliki hasil ablasi pemeringkatan.")
        st.caption(f"Keterangan teknis: buat berkasnya dari baris perintah, berurutan: "
                   f"python -m competency.classes --run {run}; python -m competency.priority "
                   f"--run {run}; python -m competency.ranking_ablation --run {run}.")
        return
    st.warning("Hasil ini adalah hasil rekayasa pada lowongan yang terkumpul sejauh ini, bukan "
               "temuan. Komponen yang ditandai tidak berpengaruh (inert) tidak dapat mengubah "
               "urutan, sehingga nilainya tidak menunjukkan kestabilan. Catatan pada berkas: "
               + str(data.get("notice", "")))
    st.write("Ablasi menghapus satu komponen skor pada satu waktu, lalu membandingkan urutan "
             "baru dengan urutan lengkap: kemiripan sepuluh dan dua puluh teratas (Jaccard), "
             "kesesuaian urutan (Kendall tau), dan pergeseran peringkat terbesar.")
    names = data.get("names") or {}
    for key, cell in (data.get("main_cells") or {}).items():
        st.subheader(f"{CLASS_TITLE.get(key, key)} ({cell.get('n', 0)} kompetensi daftar kerja)")
        if cell.get("note"):
            st.info("Golongan ini terlalu kecil untuk diurutkan.")
            continue
        st.markdown("**Tanpa satu komponen**")
        st.dataframe(leave_one_out_rows(cell), hide_index=True, width="stretch")
        EX.explain(st, "ablasi.tanpa_komponen", suffix=key)
        st.markdown("**Pembanding lain**")
        st.dataframe(sensitivity_rows(cell), hide_index=True, width="stretch")
        EX.explain(st, "ablasi.pembanding", suffix=key)
        top = cell.get("top") or []
        if top:
            st.markdown("**Dua puluh teratas menurut skor (nilai awal)**")
            st.dataframe([{"No.": i, "Pernyataan": (names.get(cid) or {}).get("statement", cid),
                           "Lowongan": (names.get(cid) or {}).get("n_postings")}
                          for i, cid in enumerate(top, 1)], hide_index=True, width="stretch")
            EX.explain(st, "ablasi.teratas", suffix=key)
    switches = (data.get("class_switches") or {}).get("switches") or {}
    if switches:
        st.subheader("Bila batas golongan digeser")
        st.dataframe([{"Pengubahan": switch_text(k),
                       "Kompetensi yang berpindah": v["n_moved_in_the_working_list"],
                       "Teknis inti": v["sizes"].get(CORE), "Proses rekayasa": v["sizes"].get(PROCESS)}
                      for k, v in switches.items()], hide_index=True, width="stretch")
        EX.explain(st, "ablasi.geser")
    sizes = data.get("cell_sizes") or {}
    if sizes.get("cells"):
        st.subheader("Ukuran sel okupasi dan golongan")
        st.caption("Lembar C-4 meminta sepuluh atau dua puluh teratas per okupasi dan golongan. "
                   "Tabel ini menunjukkan berapa kompetensi daftar kerja yang tersedia pada "
                   "setiap sel. Okupasi berlabel komunitas berasal dari peta okupasi komunitas, "
                   "bukan dari standar resmi.")
        st.dataframe([{"Okupasi": r["okupasi"], "Sumber": r["label"],
                       "Teknis inti": r.get(CORE), "Proses rekayasa": r.get(PROCESS)}
                      for r in sizes["cells"]], hide_index=True, width="stretch")
        EX.explain(st, "ablasi.sel")
    ref = data.get("reference") or {}
    if not ref.get("available"):
        st.info("NDCG@K dan P@K belum tersedia: keduanya hanya dihitung terhadap acuan "
                "peringkat dari ahli (lembar C-4), dan lembar itu belum diisi.")
    st.caption(f"Keterangan teknis: {data.get('version', '')} pada run {data.get('run', run.name)}. "
               f"Aturan skor: {data.get('priority_rule', '')}")
