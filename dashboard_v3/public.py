"""Public dashboard: a school reads a published competency profile (Gambar 3.3).

    .venv-ml\\Scripts\\streamlit.exe run dashboard_v3/public.py --server.port 8511 --server.address 127.0.0.1

`--server.address 127.0.0.1` keeps it on this computer: the evidence shown
holds phrases from the local corpus, and Streamlit otherwise listens on every
network interface. Do not put that address in a project-wide
`.streamlit/config.toml`: the annotator UI (`run_annotation_stack.ps1`) relies
on the default to be reachable by the annotators on the network.

It shows one versioned profile at a time: the recommendations with their
status, the evidence behind each one, the proposed KKNI level and okupasi, the
proposed coverage by the official references, the change log, and — when a
curriculum document is uploaded — its coverage and the delta recommendations.

It only READS profiles. It never runs the pipeline, never calls a paid model
and never collects postings. A draft profile is shown with a warning on every
page: it comes from an engineering run and is not a finding.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard_v3 import common as C                                       # noqa: E402
from dashboard_v3 import explanations as EX                               # noqa: E402

st.set_page_config(page_title="Profil Kompetensi RPL", layout="wide")

profiles = C.list_profiles()
if not profiles:
    st.title("Profil Kompetensi RPL")
    st.info("Belum ada profil yang diterbitkan. Profil diterbitkan oleh pengelola melalui "
            "dasbor admin; silakan kembali ke halaman ini setelah profil pertama terbit.")
    st.stop()

# The page's wording is natural and formal Indonesian (the researcher, 2026-12-03: "it is
# better to make every text in the UI more humanized, but formal"); the method's own terms
# (the status names, KKNI, SKKNI, okupasi, C1-C6, "Tugas umum yang banyak diminta") stay
# as printed, and every stored value is unchanged: only what is displayed changed.
SHOW_MARKED_LABEL = ("Tampilkan juga pernyataan yang ditandai terlalu umum, bukan pekerjaan, "
                     "atau berulang")

with st.sidebar:
    st.header("Profil")
    chosen = st.selectbox("Versi profil", profiles, format_func=lambda p: p["label"])
    profile = C.load_json(chosen["path"])
    recs = profile["recommendations"]
    st.header("Saring daftar")
    # "Eksploratif" is not a recommendation yet (too little evidence, a cut phrase, no
    # okupasi): hidden unless asked for, so a school does not read it as one (the
    # researcher's decision of 2026-11-21, after "Write clean" showed in the list)
    status = st.multiselect("Status kelayakan", C.STATUS_ORDER, default=C.DEFAULT_STATUSES,
                            format_func=lambda s: C.STATUS_LABEL[s],
                            help="Status *Eksploratif* (hanya untuk pemantauan) disembunyikan pada "
                                 "awalnya karena belum memenuhi syarat bukti, misalnya frasanya "
                                 "terpotong atau okupasinya belum terpetakan. Silakan pilih status "
                                 "tersebut bila Anda ingin melihatnya.")
    stream = st.multiselect("Jenis kompetensi", ["technical", "soft"], default=["technical", "soft"],
                            format_func=lambda s: "Teknis" if s == "technical"
                            else "Penunjang (keterampilan nonteknis atau soft skill)")
    level_options = [c for c in C.LEVEL_CODES + [C.NO_LEVEL]
                     if any(C.level_code(r) == c for r in recs)]
    levels = st.multiselect(
        "Tingkat kognitif (Bloom, C1 sampai C6)", level_options, default=level_options,
        help="Tingkat kognitif menurut taksonomi Bloom: C1 mengingat, C2 memahami, C3 "
             "menerapkan, C4 menganalisis, C5 mengevaluasi, dan C6 mencipta. Tingkat ini dibaca "
             "dari kata kerja yang dipakai lowongan; \"tanpa kata kerja\" berarti lowongan tidak "
             "memakai kata kerja sehingga tingkatnya tidak dapat dibaca. Silakan pilih tingkat "
             "yang sesuai dengan jenjang lembaga Anda.") if level_options else []
    min_postings = st.number_input("Jumlah lowongan paling sedikit", min_value=0, value=0, step=1)
    query = st.text_input("Cari kata dalam pernyataan kompetensi")
    show_marked = st.checkbox(
        SHOW_MARKED_LABEL, value=False,
        help="Pernyataan dengan objek yang umum (misalnya aplikasi, fitur, solusi, atau proses) "
             "adalah tugas umum, belum kompetensi. Tugas seperti ini perlu dirinci oleh ahli: "
             "seberapa baik, menurut standar apa, dan dengan hasil apa. Pernyataan yang ditandai "
             "bukan pekerjaan atau berulang juga disembunyikan. Semuanya hanya ditandai, tidak "
             "dihapus.")
    st.header("Urutkan daftar")
    # the second order is offered only when this profile carries it (a profile published
    # before 2026-12-03 does not: it would show the first order under the second's caption)
    order = st.radio("Urutan daftar", C.order_options(recs),
                     format_func=lambda k: C.ORDER_LABEL[k],
                     help="Prioritas: diurutkan menurut status, lalu menurut bobot persistensi, "
                          "yaitu permintaan pada periode terakhir dan arah di korpus. Bagian "
                          "untuk bidang masa depan belum "
                          "diterapkan pada kompetensi, jadi tidak ikut mengurutkan. Jumlah "
                          "lowongan terbanyak: diurutkan menurut permintaan saja, dengan semua "
                          "status digabung."
                          + (" Prioritas v2: diurutkan menurut status, lalu menurut permintaan "
                             "yang digabung dengan relevansi masa depan dari laporan eksternal. "
                             "Relevansi masa depan adalah prior global (petunjuk awal dari "
                             "laporan internasional), bukan bukti kebutuhan Indonesia, dan "
                             "pembagiannya masih nilai awal. Keterangan di atas daftar "
                             "menjelaskan isi urutan ini pada profil yang sedang Anda buka."
                             if C.has_v2_order(recs) else
                             " Profil ini diterbitkan sebelum urutan Prioritas v2 tersedia, "
                             "sehingga pilihan tersebut tidak ditawarkan."))

ident, corpus = profile["identity"], profile["corpus"]
st.title(ident["title"])
if ident.get("notice"):
    # the profile's own notice (competency.profile: set on every profile not ticked "sah
    # untuk dirilis") is kept word for word after the Indonesian explanation
    st.warning("Profil ini masih draf: profil disusun dari run rekayasa (pengolahan uji coba "
               "untuk memeriksa cara kerja kerangka), belum dirilis, dan bukan temuan penelitian. "
               "Angka di halaman ini belum boleh dikutip sebagai temuan. Catatan pada profil: "
               + ident["notice"])
c1, c2, c3, c4 = st.columns(4)
c1.metric("Lowongan yang dianalisis", f"{corpus['denominators']['n_postings']:,}")
c2.metric("Unit bukti", f"{corpus['n_evidence']:,}",
          help="Satu unit bukti adalah satu frasa yang ditandai pada sebuah kalimat lowongan.")
c3.metric("Kelompok bukti", f"{corpus['grouping']['n_groups']:,}",
          help="Frasa-frasa yang menyebut pekerjaan yang sama dikumpulkan menjadi satu kelompok.")
c4.metric("Rekomendasi kompetensi", f"{len(recs):,}")
EX.explain(st, "public.angka_pokok")

# every filter but the status: the general duties are listed whatever their status
# (they are held back from the review candidates since 2026-11-23)
in_view = [r for r in recs
           if r["stream"] in stream and r["n_postings"] >= min_postings
           and (C.level_code(r) is None or C.level_code(r) in levels)
           and (not query or query.lower() in (C.statement_text(r) + " " + r["statement"]["text"]).lower())]
filtered = [r for r in in_view if r["contract"]["status"] in status]
shown = [r for r in filtered if show_marked or not C.hidden_by_marks(r)]
n_hidden_marked = len(filtered) - len(shown)
shown = C.sort_recommendations(shown, order)

# the official references this profile carries a coverage status for: one column, one
# detail and one chart each. The view "Peta CP" exists only when the profile carries the
# coverage against the Spektrum Keahlian and the national Capaian Pembelajaran
references = C.official_references(profile)
has_cp_map = C.cp_map(profile) is not None
# the four classes of proposal Tabel 1.2 and the score per class: a tab of its own, only when
# the profile carries them (competency.classes, competency.priority); the main list and its
# default order are unchanged
from dashboard_v3 import classes_view                                      # noqa: E402
has_classes = classes_view.has_classes(profile)
tab_names = (["Rekomendasi", "Peta pengetahuan & teknologi", "Ringkasan"]
             + (["Peta CP"] if has_cp_map else [])
             + (["Golongan & prioritas"] if has_classes else [])
             + ["Cara kerja kerangka", "Kurikulum Anda", "Catatan perubahan", "Tentang"])
tabs = dict(zip(tab_names, st.tabs(tab_names)))
tab_list, tab_map, tab_summary = (tabs["Rekomendasi"], tabs["Peta pengetahuan & teknologi"],
                                  tabs["Ringkasan"])
tab_framework, tab_curriculum = tabs["Cara kerja kerangka"], tabs["Kurikulum Anda"]
tab_changes, tab_about = tabs["Catatan perubahan"], tabs["Tentang"]

if has_cp_map:
    with tabs["Peta CP"]:
        from dashboard_v3 import reference_view
        reference_view.render(st, profile, recs)

if has_classes:
    with tabs["Golongan & prioritas"]:
        classes_view.render(st, profile, recs)

with tab_framework:
    # the framework step by step, as the profile's run carried it out: what each step
    # does and what it changed, and the checks run on it (the researcher, 2026-11-22:
    # "the dashboard is to visualize and prove that the framework works")
    from dashboard_v3 import framework_view
    framework_view.render(st, profile, recs)

with tab_map:
    map_path = Path(chosen["path"]).parent / "term_map.json"
    if map_path.is_file():
        from dashboard_v3 import termmap_view
        termmap_view.render(st, C.load_json(map_path), recs)
    else:
        st.info("Profil ini diterbitkan sebelum peta kelompok istilah tersedia, sehingga peta "
                "belum dapat ditampilkan untuk profil ini.")
        st.caption("Keterangan teknis: terbitkan versi baru dari run yang memuat berkas "
                   "term_map.json untuk menampilkan peta.")

with tab_list:
    st.caption(C.order_caption(order, len(shown), len(recs), profile))
    if n_hidden_marked:
        st.caption(f"{n_hidden_marked} pernyataan lain disembunyikan karena ditandai terlalu umum, "
                   f"bukan pekerjaan, atau berulang. Untuk melihatnya, silakan centang "
                   f"\"{SHOW_MARKED_LABEL}\" di bagian samping.")
    # the hidden duties stay in sight: important ones must not be dropped, they are to
    # be elaborated into competencies (the researcher, 2026-11-21)
    duties = [] if show_marked else C.general_duties(in_view)
    if duties:
        with st.expander(f"Tugas umum yang banyak diminta ({len(duties)}): perlu dirinci "
                         f"menjadi kompetensi"):
            st.caption("Lowongan meminta tugas-tugas ini, tetapi objeknya umum, dan lowongan "
                       "tidak menyebut seberapa baik, menurut standar apa, atau dengan hasil apa "
                       "tugas itu dikerjakan. Karena itu tugas-tugas ini belum memenuhi definisi "
                       "kompetensi dan tidak dimasukkan ke daftar kandidat tinjauan (kompetensi "
                       "yang layak ditelaah ahli). Tugas-tugas ini tidak dibuang: frasa lowongan "
                       "dan teknologi di sampingnya menunjukkan pekerjaan yang lebih rinci, dan "
                       "menjadi bahan bagi ahli untuk merincinya menjadi kompetensi.")
            st.dataframe([{"#": r["rank"], "Tugas umum": C.statement_text(r),
                           "Lowongan": r["n_postings"], "Pangsa": f"{r['share_of_postings']:.1%}",
                           "Bobot persistensi": C.weight_text(r),
                           "Tingkat kognitif": C.level_text(r.get("cognitive")),
                           "Frasa lowongan yang paling sering": "; ".join(C.frequent_phrases(r)),
                           "Teknologi yang paling sering": ", ".join(
                               t["text"] for t in (r.get("evidence") or {}).get("technologies", [])[:4])}
                          for r in duties], width="stretch", hide_index=True)
            EX.explain(st, "public.tugas_umum")
    table = [{"#": r["rank"], "Pernyataan kompetensi": C.statement_text(r),
              "Tanda": ", ".join(C.mark_labels(r)),
              "SKKNI": ((r.get("formulated") or {}).get("skkni") or {}).get("kode") or "",
              "Status": C.STATUS_LABEL[r["contract"]["status"]],
              "Lowongan": r["n_postings"], "Pangsa": f"{r['share_of_postings']:.1%}",
              **({"Lowongan Indonesia": r["by_stratum"]["indonesia"]["n_postings"],
                  "Pangsa di Indonesia": f"{r['by_stratum']['indonesia']['share']:.1%}"}
                 if (r.get("by_stratum") or {}).get("indonesia") else {}),
              "Bobot persistensi": C.weight_text(r),
              # shown with the order that uses it, so the default list stays as it was
              **({"Peringkat Prioritas v2": r.get("rank_v2", ""),
                  "Relevansi masa depan (prior eksternal)": C.future_value_text(r)}
                 if order == "prioritas_v2" else {}),
              "Tingkat kognitif": C.level_text(r.get("cognitive")),
              "KKNI (usulan)": (f"{r['kkni']['level']}"
                                + ("" if r["kkni"].get("confident") else " (keyakinan rendah)"))
              if r.get("kkni") and r["kkni"].get("level") else "",
              # one column per official reference, never one merged "rujukan resmi"
              **C.coverage_columns(r, references)}
             for r in shown]
    st.dataframe(table, width="stretch", hide_index=True)
    if references:
        st.caption("Kolom cakupan berisi usulan sistem untuk setiap rujukan resmi: " + "; ".join(
            f"{ref['short']}: {ref['note']}" for ref in references) + ".")
    EX.explain(st, "public.daftar")
    st.subheader("Bukti di balik satu rekomendasi")
    if shown:
        pick = st.selectbox("Pilih pernyataan", shown,
                            format_func=lambda r: f"{r['rank']}. {C.statement_text(r)[:110]}",
                            help="Silakan pilih satu pernyataan untuk melihat bukti dan rinciannya.")
        a, b = st.columns(2)
        with a:
            fm = pick.get("formulated")
            st.markdown(f"**{C.statement_text(pick)}**")
            if fm:
                src = str(fm.get("sumber_rumusan", "")).replace(" + ", " dan ")
                st.caption((f"Dalam bahasa Inggris: {fm['statement_en']}. "
                            if fm.get("statement_en") else "")
                           + "Sumber rumusan: "
                           + ("pasar (dirumuskan dari bukti lowongan)" if src == "pasar" else src)
                           + ".")
                if (fm.get("carried_from") or {}).get("exact") is False:
                    st.caption("Rumusan ini dibawa dari draf sebelumnya. Bukti pendukungnya sedikit "
                               "berubah setelah perbaikan ekstraksi, tetapi rumusannya belum ditulis "
                               "ulang.")
                if fm.get("kualifikasi"):
                    st.write("Standar, mutu, dan hasil yang diminta lowongan: " + "; ".join(
                        f"{q['text']} ({q['n_postings']} lowongan)" for q in fm["kualifikasi"]))
                sk = fm.get("skkni")
                if sk:
                    rel = {"sama": "kompetensi yang sama", "sebagian": "tumpang tindih"}.get(
                        sk["hubungan"], sk["hubungan"])
                    lvl = ("" if sk.get("tingkat_sama") or not sk.get("kode_tingkat_judul") else
                           f"; judul SKKNI pada {sk['kode_tingkat_judul']}, sedangkan lowongan "
                           f"meminta {(pick.get('cognitive') or {}).get('code') or 'tingkat yang tidak dinyatakan'}")
                    st.write(f"Hubungan dengan unit SKKNI {sk['kode']} ({sk.get('tahun', '')}) "
                             f"“{sk['judul']}”: {rel}{lvl}.")
                else:
                    st.write("Di antara 8 unit SKKNI terdekat, tidak ada yang sama atau tumpang "
                             "tindih menurut model bahasa penulis rumusan (belum diperiksa ahli).")
                st.caption(f"Pernyataan aturan (tanpa model bahasa): {pick['statement']['text']}")
            else:
                st.caption("Belum ada rumusan bergaya SKKNI untuk kompetensi ini, karena rumusannya "
                           "ditolak pemeriksa atau belum ditulis. Yang ditampilkan adalah pernyataan "
                           "aturan, yaitu pernyataan yang disusun dengan aturan tanpa model bahasa.")
            EX.explain(st, "public.rumusan")
            for flag in C.rec_flags(pick):
                st.warning(C.flag_text(flag))
            if C.rec_flags(pick):
                st.caption("Tanda tidak mengubah status: kompetensi yang ditandai tetap ditampilkan "
                           "agar penelaah dapat memutuskannya.")
                EX.explain(st, "public.tanda")
            st.write(f"Status: **{C.STATUS_LABEL[pick['contract']['status']]}**")
            if pick["contract"]["blockers"]:
                st.write("Belum naik status karena: " + "; ".join(
                    C.blocker_text(code) for code in pick["contract"]["blockers"]) + ".")
                st.caption("Keterangan teknis: kode alasan "
                           + ", ".join(pick["contract"]["blockers"]) + ".")
            EX.explain(st, "public.status")
            dem = pick.get("demand") or {}
            # three signals, read apart and each under its own label: demand, the direction
            # inside the corpus, and the future relevance from an external report
            st.markdown("**Sinyal 1 · Permintaan**")
            st.write(f"Diminta oleh {pick['n_postings']} lowongan "
                     f"(dari {pick.get('n_posting_groups', pick['n_postings'])} kelompok pemberi "
                     f"kerja atau templat iklan), yaitu {pick['share_of_postings']:.1%} dari "
                     f"lowongan yang dianalisis"
                     + (f" (selang kepercayaan 95%: {dem['ci95'][0]:.1%}–{dem['ci95'][1]:.1%})"
                        if dem.get("ci95") else "") + ".")
            if C.stratum_text(pick):
                st.write("Menurut kelompok negara, " + C.stratum_text(pick) + ".")
                st.caption("Setiap pangsa dihitung terhadap jumlah lowongan kelompok negaranya "
                           "sendiri. Angka Indonesia menjadi dasar klaim untuk Indonesia, sedangkan "
                           "angka ASEAN dan OECD menjadi pembanding. Tidak ada batas minimum yang "
                           "ditetapkan untuk angka-angka ini.")
                EX.explain(st, "public.strata")
            if dem.get("rank"):
                lo, hi = dem["rank_interval90"]
                st.write(f"Peringkat menurut jumlah lowongan: **{dem['rank']}** "
                         f"(rentang 90% bila sampel lowongan diambil ulang secara acak: "
                         f"{lo}–{hi}). Dua kompetensi yang rentangnya tumpang tindih belum "
                         f"terbukti berbeda peringkat.")
            EX.explain(st, "public.permintaan")
            st.markdown("**Sinyal 2 · Arah di korpus (eksploratif)**")
            st.write("Arah pangsa lowongan antarjendela waktu: " + C.direction_text(pick) + ".")
            st.caption("Korpus adalah kumpulan lowongan yang dianalisis. Eksploratif: arah ini "
                       "dibaca dari sedikit jendela waktu, dan isi setiap jendela bergantung pada "
                       "putaran pengumpulan lowongan. Karena itu arah ini belum dapat dibaca "
                       "sebagai tren pasar"
                       # the second order is named only where this profile offers it
                       + (" dan tidak ikut mengurutkan pada Prioritas v2." if C.has_v2_order(recs)
                          else "."))
            if (pick.get("temporal") or {}).get("direction"):
                st.caption(C.DIRECTION_NOTE)
            EX.explain(st, "public.arah")
            st.markdown("**Sinyal 3 · Relevansi masa depan (prior eksternal)**")
            st.write("Menurut laporan eksternal: " + C.future_text(pick) + ".")
            EX.explain(st, "public.masa_depan")
            if pick.get("future") is not None:
                st.caption(C.FUTURE_NOTE + (" " + C.FUTURE_DRAFT_NOTE if (profile.get("future") or {})
                                            .get("reference_is_a_draft") else ""))
                # the three-part persistence weight of the proposal, with this signal as its
                # prior part: reported here, used by no order
                if C.persistence_text(pick):
                    st.caption(C.persistence_text(pick))
                basis = C.future_rows(pick, (profile.get("future") or {}).get("rows"))
                if basis:
                    with st.expander("Dasar relevansi masa depan: keterampilan penyusun, "
                                     "sumber, dan pangsanya"):
                        st.dataframe(basis, hide_index=True, width="stretch")
                        if C.future_figures_text(pick):
                            st.caption(C.future_figures_text(pick))
                        st.caption("Tabel ini menyebut alat sebagai bukti di samping kompetensi, "
                                   "sedangkan pernyataan kompetensi tetap tidak menyebut alat. "
                                   "Tautan dari alat atau istilah ke keterampilan pada laporan "
                                   "adalah penilaian penyusun kerangka dan belum ditelaah ahli.")
                        EX.explain(st, "public.masa_depan_dasar")
            cog = pick.get("cognitive")
            default_verb = pick["statement"].get("verb_source") == "default"
            fam = pick.get("family")
            if fam:                              # one competency per level of a family
                n_fam = fam["n_postings"]
                if cog.get("level"):
                    st.write(f"Tingkat kognitif: **{C.level_text(cog)}**, diminta oleh "
                             f"{cog['n_postings']} lowongan, atau "
                             f"{cog['share_of_family_postings']:.0%} dari {n_fam} lowongan "
                             f"rumpun kompetensi ini.")
                    read = cog.get("read_from") or {}
                    from_noun = read.get("noun made from a verb", 0)
                    if from_noun:
                        st.caption(
                            f"Cara membaca tingkat: {read.get('verb', 0)} frasa memakai kata "
                            f"kerja secara langsung, dan {from_noun} frasa menyebut pekerjaannya "
                            f"dengan kata benda bentukan kata kerja (misalnya 'development' dibaca "
                            f"sebagai develop, dan 'pengujian' sebagai menguji) sehingga diberi "
                            f"tingkat kata kerja tersebut.")
                    if pick["statement"].get("verb_source") == "light verb":
                        st.caption("Kata 'Perform' atau 'Melakukan' pada pernyataan ini hanya "
                                   "bagian dari susunan kalimat; tingkat kognitifnya berasal dari "
                                   "kata bendanya.")
                else:
                    st.write(f"Tingkat kognitif: **tidak dinyatakan lowongan**. Sebanyak "
                             f"{cog['n_postings']} lowongan menyebut pekerjaan ini tanpa kata "
                             f"kerja, sehingga tingkatnya tidak dapat dibaca.")
                if len(fam.get("competencies") or []) > 1:
                    st.markdown("**Kompetensi serumpun, per tingkat kognitif**")
                    st.dataframe([{"Tingkat": C.level_text(x) or "tidak dinyatakan",
                                   "Pernyataan kompetensi": x["statement"],
                                   "Lowongan": x["n_postings"],
                                   "": "sedang Anda lihat"
                                   if x["competency_id"] == pick["competency_id"] else ""}
                                  for x in fam["competencies"]], hide_index=True, width="stretch")
                    st.caption("Rumpun adalah sekelompok kompetensi yang mengerjakan pekerjaan "
                               "yang sama pada tingkat kognitif yang berbeda. Satu lowongan dapat "
                               "meminta lebih dari satu tingkat, sehingga jumlahnya dapat melebihi "
                               "jumlah lowongan rumpun.")
                    EX.explain(st, "public.rumpun")
                if fam.get("description"):
                    with st.expander("Uraian rumpun (ditulis oleh model bahasa, mencakup semua "
                                     "tingkat)"):
                        st.write(fam["description"]["text"])
                        st.caption("Uraian ini ditulis untuk seluruh rumpun dan mencampur "
                                   "beberapa tingkat, sehingga bukan pernyataan kompetensi untuk "
                                   "satu tingkat.")
            elif cog is None:                    # a profile published before 2026-11-20
                st.write(f"Kata kerja: *{pick['statement']['verb']}* · tingkat kognitif "
                         f"(Krathwohl): {C.LEVEL_LABEL.get(pick['statement']['krathwohl'], pick['statement']['krathwohl'])}")
            elif cog.get("level"):
                st.write(f"Tingkat kognitif yang diminta lowongan: **{C.level_text(cog)}**, yaitu "
                         f"oleh {cog['share']:.0%} dari {cog['n_postings_with_a_verb']} lowongan "
                         f"yang memakai kata kerja"
                         + (f". Tingkat tertinggi yang diminta oleh sedikitnya seperlima lowongan: "
                            f"{C.level_text(cog['highest'])}."
                            if cog["highest"]["level"] != cog["level"] else "."))
                st.dataframe([{"Tingkat": C.level_text(lv), "Lowongan": lv["n_postings"],
                               "Pangsa": f"{lv['share']:.0%}"} for lv in cog["levels"]],
                             hide_index=True, width="stretch")
            else:
                st.write("Tingkat kognitif: **tidak dapat dibaca**, karena lowongan kelompok ini "
                         "hampir tidak memakai kata kerja.")
            EX.explain(st, "public.tingkat")
            st.write(f"Kata kerja pada pernyataan: *{pick['statement']['verb']}*"
                     + (" (kata kerja bawaan metode, bukan dari lowongan; tidak menentukan "
                        "tingkat)" if default_verb else "")
                     + f" · keterpautan pada bukti: {pick['statement']['grounding']:.2f}")
            EX.explain(st, "public.keterpautan")
            kk = pick.get("kkni") or {}
            if kk.get("level"):
                st.write(f"Jenjang KKNI (Kerangka Kualifikasi Nasional Indonesia), usulan sistem: "
                         f"**{kk['level']}**"
                         + ("" if kk.get("confident") else
                            ", dengan keyakinan rendah; menunggu telaah ahli"))
                EX.explain(st, "public.kkni")
            if pick.get("okupasi"):
                st.write("Okupasi (jabatan kerja) terdekat: " + C.okupasi_text(pick))
                st.caption("Keterangan: *resmi* berarti berasal dari skema okupasi nasional; "
                           "*komunitas* berarti berasal dari daftar okupasi yang disusun "
                           "komunitas dan belum divalidasi ahli (pemetaan eksploratif).")
                EX.explain(st, "public.okupasi")
            for ref in references:               # each official reference under its own name
                cov = (pick.get("coverage") or {}).get(ref["name"])
                if not cov:
                    continue
                st.markdown(f"**Rujukan resmi · {ref['label']}**")
                st.write(f"Cakupan ({ref['note']}): "
                         f"**{C.COVERAGE_LABEL.get(cov['proposed'], cov['proposed'])}**")
                EX.explain(st, "public.cakupan_cp" if ref["name"] == C.CP_REFERENCE
                           else "public.cakupan_skkni", suffix=ref["name"])
                if C.placement_text(pick, ref["name"]):
                    st.write("Penempatan menurut elemen terdekat (usulan): "
                             + C.placement_text(pick, ref["name"]) + ".")
                if cov.get("text_compared"):
                    st.caption(f"Teks kompetensi yang dibandingkan: {cov['text_compared']}."
                               + (f" Rujukan: {ref['edition']}." if ref.get("edition") else ""))
                if cov.get("matches"):
                    st.dataframe(C.coverage_matches(pick, ref["name"]), hide_index=True,
                                 width="stretch")
        with b:
            st.markdown("**Frasa dari lowongan**")
            st.dataframe([{"Frasa": m["text"], "Tag": m["tag"], "Lowongan": m["n_postings"]}
                          for m in pick["evidence"]["members"][:15]], hide_index=True,
                         width="stretch")
            st.caption("Kode tag mengikuti lima tag pedoman anotasi: SH (SKILL_HARD), SS "
                       "(SKILL_SOFT), KN (KNOWLEDGE), TT (TOOL_TECHNOLOGY), dan WB "
                       "(WORK_BEHAVIOR).")
            EX.explain(st, "public.frasa")
            verbs = pick["evidence"].get("verbs") or []
            objects = pick["evidence"].get("knowledge_objects") or []
            if verbs or objects:
                st.markdown("**Susunan kompetensi: kata kerja dan pengetahuan yang dikerjakan**")
                if verbs:
                    st.write("Kata kerja yang dipakai lowongan: " + ", ".join(
                        f"{v['verb']} ({C.LEVEL_LABEL.get(v['krathwohl'], v['krathwohl'])}, "
                        f"{v['n_postings']} lowongan)" for v in verbs[:6]))
                if objects:
                    st.dataframe([{"Pengetahuan yang dikerjakan": o["text"],
                                   "Lowongan": o["n_postings"], "Pangsa": f"{o['share']:.0%}",
                                   "Kata kerja": ", ".join(o["verbs"])} for o in objects],
                                 hide_index=True, width="stretch")
                EX.explain(st, "public.susunan")
            if pick["evidence"]["technologies"]:
                st.markdown("**Alat dan teknologi yang paling banyak dipakai**")
                st.write(", ".join(f"{t['text']} ({t['n_postings']} lowongan)"
                                   for t in pick["evidence"]["technologies"]))
                raised = [t for t in pick["evidence"]["technologies"]
                          if (t.get("recommend_at") or {}).get("level") == "parent"]
                if raised:
                    st.caption("Permintaan alat berikut naik turun tajam antarperiode, sehingga "
                               "sebaiknya dipelajari pada tingkat kelompoknya: "
                               + "; ".join(f"{t['text']} (contoh dari kelompok "
                                           f"{t['recommend_at']['node']})" for t in raised) + ".")
                EX.explain(st, "public.teknologi")
            for key, title in (("knowledge", "Pengetahuan lain yang diminta bersama"),
                               ("soft_skills",
                                "Keterampilan nonteknis (soft skill) yang diharapkan"),
                               ("work_behaviours", "Perilaku kerja yang diharapkan")):
                rows = pick["evidence"].get(key) or []
                if rows:
                    st.markdown(f"**{title}**")
                    st.dataframe([{"": t["text"], "Lowongan": t["n_postings"],
                                   "Pangsa": f"{t['share']:.0%}",
                                   "Dibanding seluruh lowongan": f"{t['lift']} kali"
                                   if t.get("lift") else ""}
                                  for t in rows], hide_index=True, width="stretch")
            if any(pick["evidence"].get(k) for k in ("knowledge", "soft_skills", "work_behaviours")):
                st.caption("Kolom \"Dibanding seluruh lowongan\" menunjukkan berapa kali lebih "
                           "sering hal itu diminta pada lowongan kompetensi ini dibandingkan pada "
                           "seluruh lowongan.")
                EX.explain(st, "public.pendamping")
            if pick["evidence"].get("samples"):
                st.markdown("**Contoh kalimat dari lowongan**")
                for s in pick["evidence"]["samples"][:3]:
                    st.caption(s["sentence_text"])
                EX.explain(st, "public.contoh")
            t = pick.get("temporal")
            if t and t.get("shares"):
                st.markdown("**Pangsa lowongan per jendela waktu**")
                st.line_chart(t["shares"], height=160, color=C.BLUE)
                st.caption(f"Arah: {C.code_text(t['direction'])} · volatilitas: "
                           f"{C.code_text(t['volatility'])} · uji tren: {C.code_text(t['trend'])}")
                st.caption(C.DIRECTION_NOTE)
                EX.explain(st, "public.grafik_waktu")

with tab_summary:
    a, b = st.columns(2)
    by_status = C.counts(recs, lambda r: C.STATUS_LABEL[r["contract"]["status"]])
    a.subheader("Status kelayakan")
    a.bar_chart(by_status, horizontal=True, color=C.BLUE)
    EX.explain(a, "public.ringkasan_status")
    by_kkni = C.counts(recs, lambda r: f"KKNI {r['kkni']['level']}" if r.get("kkni") and r["kkni"].get("level") else None)
    if by_kkni:
        b.subheader("Jenjang KKNI (usulan)")
        b.bar_chart(dict(sorted(by_kkni.items())), horizontal=True, color=C.BLUE)
        EX.explain(b, "public.ringkasan_kkni")
    for ref in references:                       # one chart per official reference
        by_cov = C.counts(recs, lambda r, name=ref["name"]: C.coverage_label(r, name) or None)
        if by_cov:
            st.subheader(f"Cakupan oleh rujukan resmi: {ref['label']} ({ref['note']})")
            st.bar_chart(by_cov, horizontal=True, color=C.BLUE)
            EX.explain(st, "public.ringkasan_cakupan_cp" if ref["name"] == C.CP_REFERENCE
                       else "public.ringkasan_cakupan_skkni", suffix=ref["name"])

@st.cache_resource(show_spinner=False)
def curriculum_embedder():
    """The embedding model of the comparison, loaded once for the page."""
    from competency import coverage as CV
    return CV._embedder(CV.CoverageConfig().embedder_model)


with tab_curriculum:
    st.write("Silakan unggah dokumen kurikulum Anda (berkas teks atau PDF) untuk melihat "
             "kompetensi mana yang sudah tercakup dan usulan tindakan terhadap dokumen tersebut. "
             "Dokumen diproses di komputer ini dan tidak disimpan.")
    up = st.file_uploader("Dokumen kurikulum (TXT, MD, atau PDF)", type=["txt", "md", "pdf"])
    level = st.selectbox("Jenjang KKNI dokumen kurikulum (bila diketahui)",
                         [None, 2, 3, 4, 5, 6], format_func=lambda v: "tidak diisi" if v is None else str(v))
    if up is not None and st.button("Analisis cakupan dokumen"):
        from competency import coverage as CV
        from competency import delta as DL
        data = up.getvalue()
        units = (CV.units_from_curriculum_pdf(data) if up.name.lower().endswith(".pdf")
                 else CV.units_from_curriculum_text(data.decode("utf-8", errors="replace")))
        if not units:
            st.error("Tidak ada bagian yang dapat dibaca dari dokumen ini. Silakan periksa "
                     "dokumennya, atau coba dengan berkas lain.")
        else:
            work = [dict(r, competency_id=r["competency_id"]) for r in recs]
            with st.spinner("Sedang membandingkan rekomendasi dengan dokumen Anda…"):
                # the accepted Indonesian statement is compared where there is one: the
                # documents are Indonesian, and it is the statement this page shows
                CV.audit(work, units, "kurikulum",
                         CV.CoverageConfig(text_source=CV.TEXT_FORMULATED_FIRST),
                         embedder=curriculum_embedder(), official=False,
                         formulated={r["competency_id"]: (r.get("formulated") or {}).get("pernyataan")
                                     or "" for r in work})
                summary = DL.apply(work, "kurikulum", level)
            st.success(f"Sebanyak {len(units)} bagian dokumen sudah dibandingkan dengan "
                       f"{len(work)} rekomendasi kompetensi.")
            st.bar_chart({C.DELTA_LABEL[k]: v for k, v in summary["counts"].items() if v},
                         horizontal=True, color=C.BLUE)
            EX.explain(st, "public.kurikulum_grafik")
            st.dataframe([{"Usulan": C.DELTA_LABEL[r["delta"]["type"]],
                           "Pernyataan kompetensi": C.statement_text(r),
                           "Status": C.STATUS_LABEL[r["delta"]["effective_status"]],
                           "Bila korpus dinyatakan valid":
                               C.DELTA_LABEL.get(r["delta"].get("when_corpus_valid"), "–"),
                           "Dasar usulan": " ".join(r["delta"]["basis"])}
                          for r in (DL.priority_order(work) if order == "prioritas"
                                    else C.sort_recommendations(work, order))], hide_index=True,
                         width="stretch")
            EX.explain(st, "public.kurikulum_tabel")
            st.caption("Semua hasil ini adalah usulan. Cakupan belum divalidasi ahli, dan usulan "
                       "'Mengurangi penekanan' tidak pernah melebihi status eksploratif tanpa "
                       "telaah ahli.")

with tab_changes:
    log = profile["changelog"]
    if log.get("previous_version") is None:
        st.info("Versi pertama: belum ada catatan perubahan karena belum ada versi sebelumnya.")
    else:
        st.write(f"Profil ini dibandingkan dengan versi **{log['previous_version']}**.")
        EX.explain(st, "public.perubahan")
        for name, title in (("naik", "Naik status"), ("turun", "Turun status"),
                            ("masuk", "Masuk daftar"), ("keluar", "Keluar dari daftar")):
            st.subheader(f"{title} ({len(log[name])} pernyataan)")
            if log[name]:
                st.dataframe([{"Pernyataan": r["statement"], "Alasan": r["reason"]}
                              for r in log[name]], hide_index=True, width="stretch")

with tab_about:
    st.write(f"Sumber bukti: {corpus['evidence_source']}")
    st.write(f"Profil ini dibuat pada {ident['created']} dari run **{ident['source_run']}**, "
             f"yaitu satu kali pengolahan data oleh kerangka, dari lowongan sampai rekomendasi.")
    for ref in references:
        st.write(f"Rujukan resmi: {ref['label']}"
                 + (f", {ref['edition']}" if ref["edition"] else "") + f" ({ref['note']}).")
    st.markdown(
        "- Profil ini merangkum kompetensi Rekayasa Perangkat Lunak (RPL) yang diminta lowongan "
        "kerja. Setiap rekomendasi dapat ditelusuri ke kalimat lowongan yang menjadi buktinya.\n"
        "- Status kelayakan mengikuti kontrak rekomendasi: *eksploratif* hanya untuk pemantauan; "
        "*Eksploratif · memenuhi syarat lain, menunggu korpus valid* berarti kompetensi itu sudah "
        "memenuhi syarat lainnya, tetapi masih menunggu korpus dinyatakan valid oleh peneliti; "
        "*kandidat tinjauan* layak ditelaah ahli; *siap ditelaah formal* memerlukan validasi ahli "
        "dan uji stabilitas, dan tidak pernah diberikan secara otomatis.\n"
        "- Jenjang KKNI, okupasi, dan cakupan rujukan resmi adalah **usulan** sistem yang masih "
        "menunggu validasi ahli. SKKNI adalah Standar Kompetensi Kerja Nasional Indonesia; "
        "okupasi adalah jabatan kerja.\n"
        "- Profil ini adalah bahan telaah, bukan keputusan kurikulum.")
