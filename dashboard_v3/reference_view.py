"""The view "Peta CP": the coverage audit read from the side of the official reference.

Proposal §3.3.5 asks for both directions: a status per competency, and "bagian mana dari
rujukan resmi yang masih selaras, perlu diperkuat, atau perlu ditinjau kembali". This view
is the second direction in FIGURES only: per element of the national Capaian Pembelajaran
(CP) of the konsentrasi in scope, the competencies that reach it and the postings behind
them, pooled and per country group. It gives no label to an element: an element nothing
reaches is "tidak terlihat pada lowongan", never obsolete.

It only READS the profile (`profile["reference_coverage"]`, written by
`competency.profile.build` from the side file of `competency.reference_coverage`). Nothing
is computed here, no model is called and nothing is stored.
"""
from __future__ import annotations

from dashboard_v3 import common as C


def render(st, profile: dict, recs: list[dict]) -> None:
    block = C.cp_map(profile)
    if not block:
        st.info("Profil ini belum memuat cakupan terhadap Spektrum Keahlian dan Capaian "
                "Pembelajaran.")
        return
    ref = block.get("reference") or {}
    st.subheader("Peta Capaian Pembelajaran (CP): dari sisi rujukan resmi")
    st.warning("Semua angka di halaman ini adalah **" + C.PROPOSAL_NOTE + "**"
               + ("" if ref.get("verified") else
                  ", dan berkas rujukannya masih **" + C.UNVERIFIED_NOTE + "** (disalin dari "
                  "teks PDF, belum dicocokkan baris demi baris oleh peneliti)")
               + ". Belum boleh dikutip.")
    st.caption(f"Rujukan: {ref.get('edition', '')}. Spektrum Keahlian (Kepmen) hanya memuat "
               f"nama bidang, program, dan konsentrasi keahlian; yang dibandingkan adalah "
               f"elemen Capaian Pembelajaran mata pelajaran kejuruannya. Cakupan: "
               + ", ".join(f"{k['code']} {k['name']}" for k in block["scope"]["konsentrasi"])
               + (" dan mata pelajaran dasar program keahliannya (Fase E)."
                  if block["scope"].get("programme_basics") else "."))
    st.caption(C.SEEN_NOTE)
    elements = block["elements"]
    a, b, c = st.columns([1, 2, 2])
    fases = sorted({e["fase"] for e in elements})
    fase = a.multiselect("Fase", fases, default=fases, key="cp_fase",
                         format_func=lambda f: f"Fase {f}")
    codes = sorted({e["spektrum_code"] for e in elements})
    names = {e["spektrum_code"]: e["spektrum_name"] for e in elements}
    code = b.multiselect("Program / konsentrasi keahlian", codes, default=codes, key="cp_code",
                         format_func=lambda k: f"{k} {names[k]}")
    which = c.radio("Kompetensi yang dihitung", ["working_list", "all"], horizontal=True,
                    key="cp_which",
                    format_func=lambda k: "Daftar kerja" if k == "working_list"
                    else "Semua (termasuk eksploratif)")
    rows = C.cp_map_rows(elements, fase, code, which)
    if not rows:
        st.info("Tidak ada elemen CP dengan saringan ini.")
        return
    st.dataframe(rows, hide_index=True, width="stretch")
    capability = bool(block.get("capability_rule"))
    st.caption("Satu kompetensi \"menjangkau\" suatu elemen bila kemiripannya dengan "
               + ("kalimat capaian elemen itu yang menyatakan kemampuan (kata kerja beserta "
                  "objeknya) " if capability else "salah satu bagian elemen itu ")
               + f"mencapai ambang cakupan sebagian ({block['config']['partial_at']}); satu "
               "kompetensi dapat menjangkau beberapa elemen, dan satu lowongan dihitung sekali "
               "per elemen. Pangsa Indonesia dihitung terhadap lowongan Indonesia saja. Ambang "
               "adalah nilai awal yang belum dikalibrasi dengan penilaian ahli.")
    if any(C.ONLY_TITLE_COLUMN in r for r in rows):
        st.caption(f"Kolom \"{C.ONLY_TITLE_COLUMN}\": kompetensi yang dekat dengan elemen "
                   "hanya melalui judulnya atau bagian yang tidak menyatakan kemampuan. Judul "
                   "hanya menyebut topik, sehingga kompetensi ini "
                   + ("tidak dihitung di kolom sebelumnya dan lowongannya tidak ikut dijumlah."
                      if capability else "ikut dihitung di kolom sebelumnya."))
    unseen = [e for e in elements if e["fase"] in fase and e["spektrum_code"] in code
              and not e[which]["n_competencies"]]
    if unseen:
        st.markdown("**Elemen CP yang tidak terlihat pada lowongan**")
        for e in unseen:
            st.write(f"- Fase {e['fase']} · {e['subject']} · {e['element_no']}. {e['element']} "
                     f"(hal. {', '.join(str(p) for p in e['pages'])}): {e['seen']}")
    shown = [e for e in elements if e["fase"] in fase and e["spektrum_code"] in code]
    pick = st.selectbox("Lihat satu elemen CP", shown, key="cp_pick",
                        format_func=lambda e: f"Fase {e['fase']} · {e['subject']} · "
                                              f"{e['element_no']}. {e['element']}")
    if pick:
        st.markdown(f"**{pick['element_no']}. {pick['element']}**")
        st.write(pick["text"])
        st.caption(f"Kutipan dari dokumen rujukan, halaman "
                   f"{', '.join(str(p) for p in pick['pages'])}"
                   + ("" if pick.get("verified") else f" · {C.UNVERIFIED_NOTE}") + ".")
        side = pick[which]
        by = side.get("by_stratum") or {}
        if by:
            st.write("Lowongan di balik kompetensi yang menjangkau elemen ini — " + " · ".join(
                f"{label}: {by[key]['n_postings']} ({by[key]['share']:.1%} dari lowongan {label})"
                for key, label in C.STRATUM_LABEL.items() if key in by) + ".")
        near = pick.get("competencies") or []
        if near:
            st.markdown("**Kompetensi daftar kerja yang paling dekat dengan elemen ini**")
            st.dataframe([{"Pernyataan kompetensi": x["statement"],
                           "Kemiripan": x["similarity"],
                           "Cakupan terhadap elemen ini (usulan)": C.COVERAGE_LABEL.get(
                               x["proposed_for_this_element"], x["proposed_for_this_element"]),
                           "Lowongan": x["n_postings"]} for x in near],
                         hide_index=True, width="stretch")
            st.caption("Paling banyak 25 kompetensi terdekat yang ditampilkan. Kemiripan "
                       "dihitung oleh model bahasa atas teks; ia menunjukkan topik yang "
                       "serupa, belum kedalaman yang sama.")
        else:
            st.write(f"Tidak ada kompetensi daftar kerja yang menjangkau elemen ini: "
                     f"**{pick['seen']}**.")
