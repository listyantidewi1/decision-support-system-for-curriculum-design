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

st.set_page_config(page_title="Profil Kompetensi RPL", layout="wide")

profiles = C.list_profiles()
if not profiles:
    st.title("Profil Kompetensi RPL")
    st.info("Belum ada profil yang diterbitkan. Operator menerbitkannya dari dasbor admin.")
    st.stop()

with st.sidebar:
    st.header("Profil")
    chosen = st.selectbox("Versi", profiles, format_func=lambda p: p["label"])
    profile = C.load_json(chosen["path"])
    recs = profile["recommendations"]
    st.header("Saring")
    # "Eksploratif" is not a recommendation yet (too little evidence, a cut phrase, no
    # okupasi): hidden unless asked for, so a school does not read it as one (the
    # researcher's decision of 2026-11-21, after "Write clean" showed in the list)
    status = st.multiselect("Status kelayakan", C.STATUS_ORDER, default=C.DEFAULT_STATUSES,
                            format_func=lambda s: C.STATUS_LABEL[s],
                            help="Eksploratif disembunyikan pada awalnya: belum memenuhi syarat "
                                 "bukti (misalnya frasa terpotong atau okupasi belum terpetakan). "
                                 "Pilih bila ingin melihatnya.")
    stream = st.multiselect("Jenis", ["technical", "soft"], default=["technical", "soft"],
                            format_func=lambda s: "Teknis" if s == "technical" else "Penunjang (soft skill)")
    level_options = [c for c in C.LEVEL_CODES + [C.NO_LEVEL]
                     if any(C.level_code(r) == c for r in recs)]
    levels = st.multiselect(
        "Tingkat kognitif (Bloom)", level_options, default=level_options,
        help="Tingkat yang diminta lowongan, dibaca dari kata kerja yang mereka pakai. "
             "Pilih tingkat yang sesuai dengan jenjang lembaga Anda.") if level_options else []
    min_postings = st.number_input("Minimal jumlah lowongan", min_value=0, value=0, step=1)
    query = st.text_input("Cari dalam pernyataan")
    show_marked = st.checkbox(
        "Tampilkan juga yang terlalu umum / bukan pekerjaan", value=False,
        help="Pernyataan dengan objek umum (aplikasi, fitur, solusi, proses...) adalah tugas "
             "umum, belum kompetensi: perlu dirinci ahli (seberapa baik, standar apa, hasil apa). "
             "Ditandai, tidak dihapus.")
    st.header("Urutkan")
    # the second order is offered only when this profile carries it (a profile published
    # before 2026-12-03 does not: it would show the first order under the second's caption)
    order = st.radio("Urutan daftar", C.order_options(recs),
                     format_func=lambda k: C.ORDER_LABEL[k],
                     help="Prioritas: status, lalu bobot persistensi (permintaan pada periode "
                          "terakhir dan arah di korpus; bagian untuk bidang masa depan belum "
                          "diterapkan pada kompetensi, jadi tidak ikut mengurutkan). Jumlah "
                          "lowongan: permintaan saja, semua status digabung."
                          + (" Prioritas v2: status, lalu permintaan digabung dengan relevansi "
                             "masa depan dari laporan eksternal (prior global, bukan bukti "
                             "kebutuhan Indonesia; nilai awal). Keterangan di atas daftar "
                             "menyebut apa isi urutan itu pada profil ini."
                             if C.has_v2_order(recs) else
                             " Profil ini diterbitkan sebelum urutan kedua (Prioritas v2) ada, "
                             "sehingga pilihan itu tidak ditawarkan."))

ident, corpus = profile["identity"], profile["corpus"]
st.title(ident["title"])
if ident.get("notice"):
    st.warning(ident["notice"] + " Angka di halaman ini belum boleh dikutip sebagai temuan.")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Lowongan dianalisis", f"{corpus['denominators']['n_postings']:,}")
c2.metric("Unit bukti", f"{corpus['n_evidence']:,}")
c3.metric("Kelompok bukti", f"{corpus['grouping']['n_groups']:,}")
c4.metric("Rekomendasi", f"{len(recs):,}")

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
tab_names = (["Rekomendasi", "Peta pengetahuan & teknologi", "Ringkasan"]
             + (["Peta CP"] if has_cp_map else [])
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
        st.info("Profil ini diterbitkan sebelum peta kelompok tersedia. Terbitkan versi baru "
                "dari run yang memuat `term_map.json` untuk melihatnya.")

with tab_list:
    st.caption(C.order_caption(order, len(shown), len(recs), profile))
    if n_hidden_marked:
        st.caption(f"{n_hidden_marked} pernyataan lain disembunyikan karena ditandai terlalu umum "
                   f"atau bukan pekerjaan; centang \"Tampilkan juga yang terlalu umum / bukan "
                   f"pekerjaan\" untuk melihatnya.")
    # the hidden duties stay in sight: important ones must not be dropped, they are to
    # be elaborated into competencies (the researcher, 2026-11-21)
    duties = [] if show_marked else C.general_duties(in_view)
    if duties:
        with st.expander(f"Tugas umum yang banyak diminta ({len(duties)}): perlu dirinci "
                         f"menjadi kompetensi"):
            st.caption("Lowongan meminta tugas-tugas ini, tetapi objeknya umum dan lowongan "
                       "tidak menyebut seberapa baik, standar apa, atau hasil apa, sehingga belum "
                       "memenuhi definisi kompetensi. Tugas ini tidak masuk daftar kandidat "
                       "tinjauan, tetapi tidak dibuang: frasa lowongan dan teknologi "
                       "di sampingnya menunjukkan pekerjaan yang lebih rinci, bahan bagi ahli "
                       "untuk merincinya menjadi kompetensi.")
            st.dataframe([{"#": r["rank"], "Tugas umum": C.statement_text(r),
                           "Lowongan": r["n_postings"], "Pangsa": f"{r['share_of_postings']:.1%}",
                           "Bobot persistensi": C.weight_text(r),
                           "Tingkat kognitif": C.level_text(r.get("cognitive")),
                           "Frasa lowongan tersering": "; ".join(C.frequent_phrases(r)),
                           "Teknologi tersering": ", ".join(
                               t["text"] for t in (r.get("evidence") or {}).get("technologies", [])[:4])}
                          for r in duties], width="stretch", hide_index=True)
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
              **({"# v2": r.get("rank_v2", ""),
                  "Relevansi masa depan (prior eksternal)": C.future_value_text(r)}
                 if order == "prioritas_v2" else {}),
              "Tingkat kognitif": C.level_text(r.get("cognitive")),
              "KKNI (usulan)": (f"{r['kkni']['level']}" + ("" if r["kkni"].get("confident") else " ?"))
              if r.get("kkni") and r["kkni"].get("level") else "",
              # one column per official reference, never one merged "rujukan resmi"
              **C.coverage_columns(r, references)}
             for r in shown]
    st.dataframe(table, width="stretch", hide_index=True)
    if references:
        st.caption("Kolom cakupan — " + " · ".join(
            f"{ref['short']}: {ref['note']}" for ref in references) + ".")
    st.subheader("Bukti di balik satu rekomendasi")
    if shown:
        pick = st.selectbox("Pilih pernyataan", shown,
                            format_func=lambda r: f"{r['rank']}. {C.statement_text(r)[:110]}")
        a, b = st.columns(2)
        with a:
            fm = pick.get("formulated")
            st.markdown(f"**{C.statement_text(pick)}**")
            if fm:
                st.caption(f"{fm.get('statement_en', '')} · rumusan: {fm.get('sumber_rumusan', '')}")
                if (fm.get("carried_from") or {}).get("exact") is False:
                    st.caption("Rumusan ini dibawa dari draf sebelumnya: bukti pendukungnya sedikit "
                               "berubah setelah perbaikan ekstraksi, rumusannya belum ditulis ulang.")
                if fm.get("kualifikasi"):
                    st.write("Standar, mutu, dan hasil yang diminta lowongan: " + "; ".join(
                        f"{q['text']} ({q['n_postings']} lowongan)" for q in fm["kualifikasi"]))
                sk = fm.get("skkni")
                if sk:
                    rel = {"sama": "kompetensi yang sama", "sebagian": "tumpang tindih"}.get(
                        sk["hubungan"], sk["hubungan"])
                    lvl = ("" if sk.get("tingkat_sama") or not sk.get("kode_tingkat_judul") else
                           f" — judul SKKNI pada {sk['kode_tingkat_judul']}, lowongan meminta "
                           f"{(pick.get('cognitive') or {}).get('code') or 'tanpa tingkat'}")
                    st.write(f"SKKNI {sk['kode']} ({sk.get('tahun', '')}) “{sk['judul']}”: {rel}{lvl}.")
                else:
                    st.write("Di antara 8 unit SKKNI terdekat, tidak ada yang sama atau tumpang "
                             "tindih menurut penulis rumusan (belum diperiksa ahli).")
                st.caption(f"Pernyataan aturan (tanpa model bahasa): {pick['statement']['text']}")
            else:
                st.caption("Belum ada rumusan bergaya SKKNI untuk kompetensi ini (ditolak pemeriksa "
                           "atau belum ditulis); yang tampil adalah pernyataan aturan.")
            for flag in C.rec_flags(pick):
                st.warning(C.flag_text(flag))
            if C.rec_flags(pick):
                st.caption("Tanda tidak mengubah status: kompetensi yang ditandai tetap tersedia "
                           "agar penelaah dapat memutuskan.")
            st.write(f"Status: **{C.STATUS_LABEL[pick['contract']['status']]}**")
            if pick["contract"]["blockers"]:
                st.write("Belum naik status karena: " + ", ".join(pick["contract"]["blockers"]))
            dem = pick.get("demand") or {}
            # three signals, read apart and each under its own label: demand, the direction
            # inside the corpus, and the future relevance from an external report
            st.markdown("**Sinyal 1 · Permintaan**")
            st.write(f"Diminta oleh {pick['n_postings']} lowongan "
                     f"({pick.get('n_posting_groups', pick['n_postings'])} pemberi kerja/templat), "
                     f"{pick['share_of_postings']:.1%} dari lowongan yang dianalisis"
                     + (f" (selang kepercayaan 95%: {dem['ci95'][0]:.1%}–{dem['ci95'][1]:.1%})"
                        if dem.get("ci95") else "") + ".")
            if C.stratum_text(pick):
                st.write("Per kelompok negara — " + C.stratum_text(pick) + ".")
                st.caption("Tiap pangsa dihitung terhadap lowongan kelompok negaranya sendiri. "
                           "Angka Indonesia adalah dasar klaim untuk Indonesia; ASEAN dan OECD "
                           "adalah pembanding. Tidak ada batas minimum yang ditetapkan.")
            if dem.get("rank"):
                lo, hi = dem["rank_interval90"]
                st.write(f"Peringkat menurut jumlah lowongan: **{dem['rank']}** "
                         f"(rentang 90% bila lowongan disampel ulang: {lo}–{hi}). Dua kompetensi "
                         f"yang rentangnya tumpang-tindih belum terbukti berbeda peringkat.")
            st.markdown("**Sinyal 2 · Arah di korpus (eksploratif)**")
            st.write("Arah pangsa lowongan antarjendela waktu: " + C.direction_text(pick) + ".")
            st.caption("Eksploratif: arah ini dibaca dari sedikit jendela waktu, yang isinya "
                       "bergantung pada putaran pengumpulan lowongan; belum dapat dibaca sebagai "
                       "tren pasar"
                       # the second order is named only where this profile offers it
                       + (" dan tidak ikut mengurutkan pada Prioritas v2." if C.has_v2_order(recs)
                          else "."))
            st.markdown("**Sinyal 3 · Relevansi masa depan (prior eksternal)**")
            st.write("Menurut laporan eksternal: " + C.future_text(pick) + ".")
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
                        st.caption("Tabel ini menyebut alat sebagai bukti di samping kompetensi; "
                                   "pernyataan kompetensi tetap tidak menyebut alat. Tautan dari "
                                   "alat atau istilah ke keterampilan pada laporan adalah "
                                   "penilaian penyusun kerangka, belum ditelaah ahli.")
            cog = pick.get("cognitive")
            default_verb = pick["statement"].get("verb_source") == "default"
            fam = pick.get("family")
            if fam:                              # one competency per level of a family
                n_fam = fam["n_postings"]
                if cog.get("level"):
                    st.write(f"Tingkat kognitif: **{C.level_text(cog)}** — diminta "
                             f"{cog['n_postings']} lowongan, "
                             f"{cog['share_of_family_postings']:.0%} dari {n_fam} lowongan "
                             f"rumpun kompetensi ini.")
                    read = cog.get("read_from") or {}
                    from_noun = read.get("noun made from a verb", 0)
                    if from_noun:
                        st.caption(
                            f"Cara membaca tingkat: {read.get('verb', 0)} frasa memakai kata "
                            f"kerja langsung; {from_noun} frasa menyebut pekerjaannya dengan kata "
                            f"benda bentukan kata kerja (mis. 'development' = develop, "
                            f"'pengujian' = menguji) dan diberi tingkat kata kerja itu.")
                    if pick["statement"].get("verb_source") == "light verb":
                        st.caption("Kata 'Perform'/'Melakukan' pada pernyataan ini hanya "
                                   "susunan kalimat; tingkatnya berasal dari kata bendanya.")
                else:
                    st.write(f"Tingkat kognitif: **tidak dinyatakan lowongan** — "
                             f"{cog['n_postings']} lowongan menyebut pekerjaan ini tanpa kata "
                             f"kerja, sehingga tingkatnya tidak dapat dibaca.")
                if len(fam.get("competencies") or []) > 1:
                    st.markdown("**Kompetensi serumpun, per tingkat kognitif**")
                    st.dataframe([{"Tingkat": C.level_text(x) or "tidak dinyatakan",
                                   "Pernyataan kompetensi": x["statement"],
                                   "Lowongan": x["n_postings"],
                                   "": "← yang sedang dibuka"
                                   if x["competency_id"] == pick["competency_id"] else ""}
                                  for x in fam["competencies"]], hide_index=True, width="stretch")
                    st.caption("Satu lowongan dapat meminta lebih dari satu tingkat, sehingga "
                               "jumlahnya dapat melebihi jumlah lowongan rumpun.")
                if fam.get("description"):
                    with st.expander("Uraian rumpun (ditulis model bahasa, mencakup semua tingkat)"):
                        st.write(fam["description"]["text"])
                        st.caption("Uraian ini ditulis untuk seluruh rumpun dan mencampur "
                                   "beberapa tingkat; bukan pernyataan kompetensi satu tingkat.")
            elif cog is None:                    # a profile published before 2026-11-20
                st.write(f"Kata kerja: *{pick['statement']['verb']}* · tingkat kognitif "
                         f"(Krathwohl): {pick['statement']['krathwohl']}")
            elif cog.get("level"):
                st.write(f"Tingkat kognitif yang diminta lowongan: **{C.level_text(cog)}** — "
                         f"{cog['share']:.0%} dari {cog['n_postings_with_a_verb']} lowongan "
                         f"yang memakai kata kerja"
                         + (f". Tertinggi yang diminta sedikitnya seperlima lowongan: "
                            f"{C.level_text(cog['highest'])}."
                            if cog["highest"]["level"] != cog["level"] else "."))
                st.dataframe([{"Tingkat": C.level_text(lv), "Lowongan": lv["n_postings"],
                               "Pangsa": f"{lv['share']:.0%}"} for lv in cog["levels"]],
                             hide_index=True, width="stretch")
            else:
                st.write("Tingkat kognitif: **tidak dapat dibaca** — lowongan kelompok ini "
                         "hampir tidak memakai kata kerja.")
            st.write(f"Kata kerja pada pernyataan: *{pick['statement']['verb']}*"
                     + (" (bawaan metode, bukan dari lowongan; tidak menentukan tingkat)"
                        if default_verb else "")
                     + f" · keterpautan bukti {pick['statement']['grounding']:.2f}")
            kk = pick.get("kkni") or {}
            if kk.get("level"):
                st.write(f"Jenjang KKNI (usulan): **{kk['level']}**"
                         + ("" if kk.get("confident") else " — keyakinan rendah, menunggu telaah ahli"))
            if pick.get("okupasi"):
                st.write("Okupasi terdekat: " + C.okupasi_text(pick))
                st.caption("resmi = dari skema okupasi nasional; komunitas = daftar okupasi yang "
                           "disusun komunitas, belum divalidasi ahli (pemetaan eksploratif).")
            for ref in references:               # each official reference under its own name
                cov = (pick.get("coverage") or {}).get(ref["name"])
                if not cov:
                    continue
                st.markdown(f"**Rujukan resmi · {ref['label']}**")
                st.write(f"Cakupan ({ref['note']}): "
                         f"**{C.COVERAGE_LABEL.get(cov['proposed'], cov['proposed'])}**")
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
            verbs = pick["evidence"].get("verbs") or []
            objects = pick["evidence"].get("knowledge_objects") or []
            if verbs or objects:
                st.markdown("**Kompetensi = kata kerja + pengetahuan**")
                if verbs:
                    st.write("Kata kerja yang dipakai lowongan: " + ", ".join(
                        f"{v['verb']} ({v['krathwohl']}, {v['n_postings']})" for v in verbs[:6]))
                if objects:
                    st.dataframe([{"Pengetahuan yang dikerjakan": o["text"],
                                   "Lowongan": o["n_postings"], "Pangsa": f"{o['share']:.0%}",
                                   "Kata kerja": ", ".join(o["verbs"])} for o in objects],
                                 hide_index=True, width="stretch")
            if pick["evidence"]["technologies"]:
                st.markdown("**Alat dan teknologi yang paling banyak dipakai**")
                st.write(", ".join(f"{t['text']} ({t['n_postings']})"
                                   for t in pick["evidence"]["technologies"]))
            for key, title in (("knowledge", "Pengetahuan lain yang diminta bersama"),
                               ("soft_skills", "Soft skill yang diharapkan"),
                               ("work_behaviours", "Perilaku kerja yang diharapkan")):
                rows = pick["evidence"].get(key) or []
                if rows:
                    st.markdown(f"**{title}**")
                    st.dataframe([{"": t["text"], "Lowongan": t["n_postings"],
                                   "Pangsa": f"{t['share']:.0%}",
                                   "Dibanding umum": f"{t['lift']}×" if t.get("lift") else ""}
                                  for t in rows], hide_index=True, width="stretch")
            if pick["evidence"].get("samples"):
                st.markdown("**Contoh kalimat sumber**")
                for s in pick["evidence"]["samples"][:3]:
                    st.caption(s["sentence_text"])
            t = pick.get("temporal")
            if t and t.get("shares"):
                st.markdown("**Pangsa per jendela waktu**")
                st.line_chart(t["shares"], height=160, color=C.BLUE)
                st.caption(f"Arah: {t['direction']} · volatilitas: {t['volatility']} · uji tren: {t['trend']}")

with tab_summary:
    a, b = st.columns(2)
    by_status = C.counts(recs, lambda r: C.STATUS_LABEL[r["contract"]["status"]])
    a.subheader("Status kelayakan")
    a.bar_chart(by_status, horizontal=True, color=C.BLUE)
    by_kkni = C.counts(recs, lambda r: f"KKNI {r['kkni']['level']}" if r.get("kkni") and r["kkni"].get("level") else None)
    if by_kkni:
        b.subheader("Jenjang KKNI (usulan)")
        b.bar_chart(dict(sorted(by_kkni.items())), horizontal=True, color=C.BLUE)
    for ref in references:                       # one chart per official reference
        by_cov = C.counts(recs, lambda r, name=ref["name"]: C.coverage_label(r, name) or None)
        if by_cov:
            st.subheader(f"Cakupan oleh rujukan resmi: {ref['label']} ({ref['note']})")
            st.bar_chart(by_cov, horizontal=True, color=C.BLUE)

with tab_curriculum:
    st.write("Unggah dokumen kurikulum (teks atau PDF) untuk melihat kompetensi mana yang sudah "
             "tercakup dan usulan tindakan terhadap dokumen itu. Dokumen diproses di komputer "
             "ini dan tidak disimpan.")
    up = st.file_uploader("Dokumen kurikulum", type=["txt", "md", "pdf"])
    level = st.selectbox("Jenjang KKNI dokumen kurikulum (bila diketahui)",
                         [None, 2, 3, 4, 5, 6], format_func=lambda v: "tidak diisi" if v is None else str(v))
    if up is not None and st.button("Analisis cakupan"):
        from competency import coverage as CV
        from competency import delta as DL
        data = up.getvalue()
        units = (CV.units_from_curriculum_pdf(data) if up.name.lower().endswith(".pdf")
                 else CV.units_from_curriculum_text(data.decode("utf-8", errors="replace")))
        if not units:
            st.error("Tidak ada bagian yang dapat dibaca dari dokumen ini.")
        else:
            work = [dict(r, competency_id=r["competency_id"]) for r in recs]
            with st.spinner("Membandingkan dengan dokumen…"):
                CV.audit(work, units, "kurikulum", official=False)
                summary = DL.apply(work, "kurikulum", level)
            st.success(f"{len(units)} bagian dokumen dibandingkan dengan {len(work)} rekomendasi.")
            st.bar_chart({C.DELTA_LABEL[k]: v for k, v in summary["counts"].items() if v},
                         horizontal=True, color=C.BLUE)
            st.dataframe([{"Usulan": C.DELTA_LABEL[r["delta"]["type"]],
                           "Pernyataan kompetensi": r["statement"]["text"],
                           "Status": C.STATUS_LABEL[r["delta"]["effective_status"]],
                           "Dasar": " ".join(r["delta"]["basis"])}
                          for r in DL.priority_order(work)], hide_index=True,
                         width="stretch")
            st.caption("Semua ini usulan. Cakupan belum divalidasi ahli, dan usulan 'mengurangi "
                       "penekanan' tidak pernah melebihi status eksploratif tanpa telaah ahli.")

with tab_changes:
    log = profile["changelog"]
    if log.get("previous_version") is None:
        st.info("Versi pertama: belum ada catatan perubahan.")
    else:
        st.write(f"Dibandingkan dengan versi **{log['previous_version']}**.")
        for name, title in (("naik", "Naik status"), ("turun", "Turun status"),
                            ("masuk", "Masuk daftar"), ("keluar", "Keluar dari daftar")):
            st.subheader(f"{title} ({len(log[name])})")
            if log[name]:
                st.dataframe([{"Pernyataan": r["statement"], "Alasan": r["reason"]}
                              for r in log[name]], hide_index=True, width="stretch")

with tab_about:
    st.write(f"Sumber bukti: {corpus['evidence_source']}")
    st.write(f"Dibuat {ident['created']} dari run `{ident['source_run']}`.")
    for ref in references:
        st.write(f"Rujukan resmi: {ref['label']}"
                 + (f" — {ref['edition']}" if ref["edition"] else "") + f" ({ref['note']}).")
    st.markdown(
        "- Setiap rekomendasi dapat ditelusuri ke kalimat lowongan yang menjadi buktinya.\n"
        "- Status kelayakan mengikuti kontrak rekomendasi: *eksploratif* hanya untuk pemantauan; "
        "*kandidat tinjauan* layak ditelaah ahli; *siap ditelaah formal* memerlukan validasi ahli "
        "dan uji stabilitas, dan tidak pernah diberikan otomatis.\n"
        "- Jenjang KKNI, okupasi dan cakupan rujukan resmi adalah **usulan** sistem yang menunggu "
        "validasi ahli.\n"
        "- Profil ini bahan telaah, bukan keputusan kurikulum.")
