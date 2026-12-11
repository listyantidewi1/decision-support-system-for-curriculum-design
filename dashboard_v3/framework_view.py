"""The "Cara kerja kerangka" tab of the public dashboard: the framework step by
step, as the profile's source run carried it out (`profile["framework"]`, built
by `competency.framework.summary`), then the checks run on it. Counts only; no
corpus text. Every number is the run's own record; nothing is computed here
except what this profile shows and hides.
"""
from __future__ import annotations

import json

from dashboard_v3 import common as C
from dashboard_v3 import explanations as EX

# Display wording only (the researcher, 2026-12-03: "humanized, but formal"); the keys are
# the run's own record names and never change.
_NUM_LABEL = {
    "n_postings": "Lowongan", "n_sentences": "Kalimat",
    "n_posting_groups": "Kelompok pemberi kerja atau templat",
    "n_evidence": "Unit bukti", "n_evidence_groupable": "Unit SKILL_HARD yang dapat dikelompokkan",
    "n_evidence_grouped": "Unit yang masuk rumpun", "n_evidence_left_ungrouped": "Unit di luar rumpun",
    "n_groups": "Rumpun", "n_families": "Rumpun", "n_competencies": "Kompetensi",
    "n_families_with_more_than_one_level": "Rumpun dengan lebih dari satu tingkat",
    "n_entries": "Kompetensi yang dirumuskan", "n_written": "Pernyataan yang diterima",
    "n_refused": "Ditolak pemeriksa", "n_carried_over": "Dibawa dari run sebelumnya",
    "n_with_a_standard_or_quality": "Menyebut standar atau mutu",
}
_TAG = {"SH": "Keterampilan teknis (SKILL_HARD)", "SS": "Keterampilan nonteknis (SKILL_SOFT)",
        "KN": "Pengetahuan (KNOWLEDGE)", "TT": "Alat dan teknologi (TOOL_TECHNOLOGY)",
        "WB": "Perilaku kerja (WORK_BEHAVIOR)"}
_MARK = {**C.MARK_LABEL, "pernyataan_sama": "Pernyataan sama dengan yang lain"}
# the root-cause trace's own codes (EXP-038), as a reader sees them; an unknown one as it is
_VERDICT = {"good": "baik", "borderline": "meragukan", "bad": "buruk"}
_STAGE = {"EXTRACTION": "ekstraksi", "GROUPING": "pengelompokan", "ZONING": "penyaring kalimat",
          "WRITER": "penulisan pernyataan", "STRUCTURE_READING": "pembacaan kata kerja dan objek",
          "SOURCE_POSTINGS": "teks lowongan sumber", "GUIDELINE": "pedoman anotasi",
          "NONE": "tidak ada"}


def _n(v) -> str:
    if isinstance(v, float):
        return f"{v:.3f}" if v < 1 else f"{v:,.1f}"
    if isinstance(v, int):
        return f"{v:,}"
    return "—" if v is None else str(v)


def _metrics(st, numbers: dict, keys) -> None:
    shown = [(k, numbers[k]) for k in keys if isinstance(numbers.get(k), (int, float))]
    if shown:
        cols = st.columns(len(shown))
        for col, (k, v) in zip(cols, shown):
            col.metric(_NUM_LABEL.get(k, k), _n(v))


def load_methods() -> dict:
    """What each step uses and why (`competency/framework_methods.json`, written from the
    code and the project records; the same file produces docs/FRAMEWORK_METHODS.md)."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "competency" / "framework_methods.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


_FIELDS = (("apa", "Apa yang dilakukan"), ("alat", "Alat dan pustaka"), ("model", "Model"),
           ("algoritma", "Algoritma dan parameter"), ("alasan", "Mengapa dipilih"),
           ("belum_divalidasi", "Yang belum divalidasi dan kelemahan yang diketahui"),
           ("berkas", "Berkas kode"))


def _methods(st, step_methods: dict | None, label: str = "Alat, model, algoritma, dan alasannya") -> None:
    comps = (step_methods or {}).get("components") or []
    if not comps:
        return
    with st.expander(label):
        for c in comps:
            st.markdown(f"**{c.get('nama', '')}**")
            for key, title in _FIELDS:
                if c.get(key):
                    st.markdown(f"- *{title}:* {c[key]}")


def _recorded(st, step: dict) -> None:
    extra = {k: v for k, v in (step.get("recorded") or {}).items() if v not in (None, {}, [])}
    if extra:
        with st.expander("Keterangan teknis: semua yang dicatat langkah ini"):
            st.code(json.dumps(extra, indent=1, ensure_ascii=False, default=str), language="json")


def _step(st, i: int, step: dict, methods: dict | None = None) -> None:
    st.subheader(f"{i}. {step['title']}")
    if step.get("version"):
        st.caption(f"Versi aturan: {step['version']}")
    st.write(step.get("rule", ""))
    _methods(st, (methods or {}).get(step["key"]))
    num = step.get("numbers") or {}
    key = step["key"]
    if key == "corpus":
        _metrics(st, num, ("n_postings", "n_sentences", "n_posting_groups"))
        EX.explain(st, "framework.corpus")
        if step.get("windows"):
            st.dataframe([{"Jendela waktu (mulai)": w["start"], "Lowongan": w["n_postings"],
                           "Dipakai untuk analisis tren": "ya" if w["included"]
                           else "tidak (lowongannya terlalu sedikit)"}
                          for w in step["windows"]], hide_index=True, width="stretch")
    elif key == "filter":
        before, after = num.get("evidence_before") or {}, num.get("evidence_after") or {}
        if before:
            a, b, c = st.columns(3)
            a.metric("Unit bukti sebelum disaring", _n(sum(before.values())))
            b.metric("Sesudah disaring", _n(sum(after.values())))
            c.metric("Dibuang", f"{1 - sum(after.values()) / max(1, sum(before.values())):.1%}")
            st.dataframe([{"Tag": _TAG.get(t, t), "Sebelum disaring": before[t],
                           "Sesudah disaring": after.get(t, 0),
                           "Dibuang": f"{(num.get('evidence_dropped_share') or {}).get(t, 0):.1%}"}
                          for t in before], hide_index=True, width="stretch")
            EX.explain(st, "framework.filter")
        agree = num.get("agreement_with_header_labels") or {}
        if agree:
            st.caption(f"Keterangan teknis: kesesuaian penyaring dengan label lemah yang dibaca "
                       f"dari judul bagian lowongan, diukur pada lowongan yang tidak dipakai untuk "
                       f"melatih penyaring: akurasi {_n(agree.get('accuracy'))}, presisi kalimat "
                       f"yang dibuang {_n(agree.get('drop_precision'))}, dan recall kalimat yang "
                       f"dibuang {_n(agree.get('drop_recall'))}. Angka ini adalah kesesuaian "
                       f"dengan label lemah, bukan akurasi terhadap penilaian orang.")
    elif key == "extraction":
        _metrics(st, num, ("n_evidence",))
        EX.explain(st, "framework.extraction")
        by = num.get("n_evidence_by_tag") or {}
        if by:
            st.bar_chart({_TAG.get(t, t): v for t, v in by.items()}, horizontal=True, color=C.BLUE)
    elif key == "grouping":
        _metrics(st, num, ("n_evidence_groupable", "n_evidence_grouped", "n_evidence_left_ungrouped",
                           "n_groups"))
        EX.explain(st, "framework.grouping")
        if num.get("status_distribution"):
            st.dataframe([{"Status rumpun": C.code_text(k), "Jumlah": v}
                          for k, v in num["status_distribution"].items()], hide_index=True)
        m = num.get("merge") or {}
        if m.get("n_families_before"):
            st.caption(f"Rumpun yang hampir sama digabungkan (kemiripan kosinus sedikitnya "
                       f"{m.get('merge_threshold')}): dari {m['n_families_before']} rumpun menjadi "
                       f"{m.get('n_families_after')} rumpun.")
    elif key == "structure":
        _metrics(st, num, ("n_families", "n_competencies", "n_families_with_more_than_one_level"))
        EX.explain(st, "framework.structure")
        by = num.get("by_level") or {}
        if by:
            st.bar_chart({k: by[k] for k in sorted(by)}, color=C.BLUE)
    elif key == "weighting":
        EX.explain(st, "framework.weighting")
        if num.get("adequacy"):
            st.caption(f"Kecukupan data waktu: {num['adequacy']} ({num.get('adequacy_reason', '')}). "
                       f"{num.get('trend_test_note', '')}")
        if num.get("trend_counts"):
            st.dataframe([{"Hasil uji tren": C.code_text(k), "Jumlah kompetensi": v}
                          for k, v in num["trend_counts"].items()], hide_index=True)
        fut = num.get("future")
        if fut:
            st.markdown("**Relevansi masa depan (prior eksternal)**")
            floor = (f"sedikitnya {(fut.get('min_member_share') or 0):.0%} lowongan kompetensi itu"
                     + (f" dan sedikitnya {fut['min_member_postings']} lowongan"
                        if (fut.get("min_member_postings") or 1) > 1 else ""))
            if fut.get("aggregation") == "prevalence_weighted_mean":
                # the floor sentence belongs to this rule only when the rule asks for it
                rule = ("rerata berbobot prevalensi atas semua keterampilan penyusun; "
                        "keterampilan yang tidak tercantum menyumbang nol"
                        + (f", dan keterampilan yang tidak disebut {floor} tidak menyumbang"
                           if fut.get("mean_honours_floor", True) else
                           "; ambang pangsa tidak dipakai pada aturan ini"))
            else:
                rule = f"nilai tertinggi di antara keterampilan penyusun yang disebut {floor}"
            st.write(f"{_n(fut.get('n_with_a_lift'))} dari {_n(fut.get('n_working_list'))} "
                     f"kompetensi daftar kerja (yang berstatus siap ditelaah formal, kandidat "
                     f"tinjauan, atau menunggu korpus valid) mendapat nilai dari baris rujukan yang boleh mengurutkan; "
                     f"{_n(fut.get('n_not_listed'))} kompetensi tidak mendapat nilai. "
                     f"Aturan penilaiannya: {rule}.")
            EX.explain(st, "framework.future")
            if fut.get("unchecked_rows_give_a_lift"):
                st.warning("Latihan rekayasa: pada profil ini, baris rujukan yang belum diperiksa "
                           "terhadap laporannya ikut memberi nilai. Nilai-nilai tersebut bukan "
                           "pernyataan laporan.")
            elif fut.get("reference_is_a_draft"):
                st.caption("Baris rujukan yang belum diperiksa terhadap laporannya tidak "
                           "memberi nilai dan tidak mengurutkan; baris itu hanya ditampilkan "
                           "sebagai label.")
            scope = fut.get("lifted_per_deciding_scope")
            if scope:
                label = {"the competency's own phrase or object":
                         "frasa atau objek kompetensi itu sendiri",
                         "a tool or term of the same sentence only":
                         "alat atau istilah di kalimat yang sama saja"}
                st.dataframe([{"Nilai ditentukan oleh": label.get(k, k), "Jumlah kompetensi": v}
                              for k, v in scope.items()], hide_index=True)
            pw = fut.get("persistence_with_the_prior")
            if pw and pw.get("n_with_a_time_row"):
                st.caption(f"Bobot persistensi tiga bagian (permintaan terkini, arah di korpus, "
                           f"dan prior eksternal) dihitung untuk {_n(pw['n_with_a_time_row'])} "
                           f"kompetensi yang memiliki data waktu; {_n(pw.get('n_with_a_prior'))} di "
                           f"antaranya mendapat bagian prior. Bobot ini hanya dilaporkan dan tidak "
                           f"dipakai oleh urutan mana pun.")
            if fut.get("sources"):
                st.dataframe([{"Sumber": k, "Baris rujukan": v.get("n_rows"),
                               "Sudah diperiksa terhadap laporan": v.get("n_rows_checked"),
                               "Peran": v.get("role")} for k, v in fut["sources"].items()],
                             hide_index=True, width="stretch")
            if fut.get("reference_is_a_draft"):
                st.caption("Berkas rujukan masih DRAF: baris-barisnya belum diperiksa terhadap "
                           "laporan aslinya, dan nilainya bukan angka yang diterbitkan laporan. "
                           "Belum boleh dikutip.")
    elif key == "status":
        EX.explain(st, "framework.status")
        if num.get("by_status"):
            st.dataframe([{"Status": C.STATUS_LABEL.get(k, k), "Jumlah": v}
                          for k, v in num["by_status"].items()], hide_index=True)
        if num.get("blockers"):
            st.caption("Alasan yang menahan kompetensi pada status eksploratif:")
            st.dataframe([{"Alasan": C.blocker_text(k), "Jumlah": v} for k, v in
                          sorted(num["blockers"].items(), key=lambda kv: -kv[1])], hide_index=True)
    elif key == "statements" and num:
        _metrics(st, num, ("n_entries", "n_written", "n_refused", "n_carried_over",
                           "n_with_a_standard_or_quality"))
        EX.explain(st, "framework.statements")
        if num.get("marks"):
            st.dataframe([{"Tanda": _MARK.get(k, k), "Jumlah": v} for k, v in num["marks"].items()],
                         hide_index=True)
        if num.get("skkni_relation"):
            st.caption("Hubungan rumusan dengan unit SKKNI: " + "; ".join(
                f"{C.code_text(k)} ({v} pernyataan)" for k, v in num["skkni_relation"].items())
                + ".")
    _recorded(st, step)


def _checks(st, checks: dict) -> None:
    st.subheader("Pemeriksaan kerangka")
    st.caption("Pemeriksaan ini adalah latihan metode pada run rekayasa, bukan temuan: ekstraktor "
               "belum diukur terhadap standar emas (data acuan yang dianotasi para ahli), dan "
               "korpus penelitian yang sebenarnya masih dikumpulkan. Rinciannya ada pada catatan "
               "eksperimen EXP-036 dan EXP-038.")
    prev = checks.get("previous_run")
    if prev and prev.get("paired_by_evidence_sentences"):
        p = prev["paired_by_evidence_sentences"]
        st.markdown("**Ketahanan terhadap perbaikan ekstraktor (dari run sebelumnya ke run ini)**")
        st.write(f"{p.get('base_candidates_found', 0):.0%} kandidat dari run sebelumnya ditemukan "
                 f"lagi dengan bukti yang sama. Tumpang tindih daftar 25, 50, dan 100 teratas, "
                 f"berturut-turut: "
                 f"{' / '.join(_n(v) for v in (p.get('top_k_overlap') or {}).values())}.")
        EX.explain(st, "framework.cek_run_sebelumnya")
    groups = checks.get("country_groups")
    if groups:
        st.markdown("**Kelompok negara: kerangka dijalankan pada satu kelompok negara saja**")
        st.dataframe([{"Kelompok": k, "Lowongan": v.get("n_part_postings"),
                       "Kandidat yang juga menjadi kandidat pada run atas semua lowongan yang terkumpul": f"{(v.get('part_candidates_inside_a_whole_run_candidate') or 0):.0%}",
                       "Tumpang tindih 25 teratas": (v.get("top_k_overlap_within_the_part") or {}).get("25"),
                       "Korelasi Spearman pangsa": v.get("spearman_within_shares_candidate_pairs")}
                      for k, v in groups.items()], hide_index=True, width="stretch")
        EX.explain(st, "framework.cek_negara")
        between = (checks.get("between_country_groups") or {}).get("pairs") or {}
        if between:
            st.caption("Perbandingan permintaan antarkelompok negara atas kandidat yang sama "
                       "(korelasi peringkat Spearman, lalu tumpang tindih 50 teratas): " + "; ".join(
                           f"{k}: {_n(v.get('spearman_within_shares'))} dan {_n(v.get('top_50_overlap'))}"
                           for k, v in between.items()) + ".")
    settings = checks.get("settings")
    if settings:
        st.markdown("**Pengaruh mengubah satu pengaturan**")
        st.dataframe([{"Varian": k, "Kompetensi / kandidat": " / ".join(_n(x) for x in (v.get("n_competencies") or [])),
                       "Kandidat run ini yang ditemukan lagi": f"{((v.get('paired_by_evidence_sentences') or {}).get('base_candidates_found') or 0):.0%}"}
                      for k, v in settings.items()], hide_index=True, width="stretch")
        EX.explain(st, "framework.cek_pengaturan")
    t = (checks.get("time_check") or {}).get("all_dated_postings")
    if t and t.get("spearman_with_the_next_share"):
        sp, null = t["spearman_with_the_next_share"], t.get("no_change_null") or {}
        st.markdown("**Apakah bobot persistensi meramalkan jendela waktu berikutnya?**")
        st.dataframe([
            {"Urutan": "Bobot persistensi", "Korelasi Spearman": sp.get("persistence_weight"),
             "Bila tidak ada yang berubah (pembanding)": (null.get("persistence_weight") or {}).get("mean")},
            {"Urutan": "Pangsa terkini saja", "Korelasi Spearman": sp.get("current_share"),
             "Bila tidak ada yang berubah (pembanding)": (null.get("current_share") or {}).get("mean")},
            {"Urutan": "Tren saja", "Korelasi Spearman": sp.get("trend_alone"),
             "Bila tidak ada yang berubah (pembanding)": (null.get("trend_alone") or {}).get("mean")}],
            hide_index=True, width="stretch")
        st.caption("Selisih yang sama juga muncul bila tidak ada yang berubah. Artinya, pada "
                   "jendela waktu ini tren belum memberi sinyal; pemeriksaan ini diulang pada "
                   "korpus penelitian yang sebenarnya.")
        EX.explain(st, "framework.cek_waktu")
    rc = checks.get("root_cause_sample")
    if rc:
        st.markdown(f"**Penelusuran akar masalah pada {rc['n']} kompetensi sampel**")
        st.write("Penilaian: " + "; ".join(f"{_VERDICT.get(k, k)}: {v}"
                                         for k, v in rc["verdicts"].items())
                 + ". Langkah pertama yang keliru: "
                 + "; ".join(f"{_STAGE.get(k, k)}: {v}" for k, v in rc["first_faulty_stage"].items())
                 + ".")
        EX.explain(st, "framework.cek_akar")


def render(st, profile: dict, recs: list[dict]) -> None:
    fw = profile.get("framework")
    if not fw or fw.get("error"):
        st.info("Profil ini diterbitkan sebelum ringkasan langkah-langkah kerangka tersedia, "
                "sehingga ringkasan ini belum dapat ditampilkan.")
        st.caption("Keterangan teknis: terbitkan versi baru dari run yang sama untuk "
                   "menampilkannya."
                   + (f" Galat: {fw['error']}" if fw and fw.get("error") else ""))
        return
    st.write("Kerangka ini mengolah kumpulan lowongan kerja (korpus) menjadi rekomendasi "
             "kompetensi yang berbobot. Setiap langkah di bawah menjelaskan aturannya dan apa yang "
             f"dihasilkannya pada run **{fw.get('source_run')}**. Run adalah satu kali pengolahan "
             "data oleh kerangka, dari lowongan sampai rekomendasi.")
    if profile.get("identity", {}).get("notice"):
        st.caption("Run ini adalah latihan versi 1 pada lowongan yang terkumpul sampai sekarang, "
                   "bukan korpus akhir penelitian (korpus masih dikumpulkan setiap bulan). "
                   "Angka-angkanya menunjukkan bahwa langkah-langkah kerangka bekerja, bukan temuan "
                   "tentang pasar kerja.")
    meth = load_methods()
    by_key = {s["key"]: s for s in meth.get("steps", [])}
    steps = fw.get("steps", [])
    run_keys = {s["key"] for s in steps}
    before = [s for s in meth.get("steps", []) if s.get("stage") == "before" and s["key"] not in run_keys]
    if before:
        st.subheader("Sebelum run: data, standar emas, dan model")
        st.write("Langkah-langkah ini menyiapkan korpus dan alat ukur kerangka; hasilnya tidak "
                 "dihitung ulang setiap kali run dijalankan. Standar emas adalah data acuan yang "
                 "dianotasi para ahli.")
        for s in before:
            _methods(st, s, label=s.get("title", s["key"]))
    for i, step in enumerate(steps, 1):
        _step(st, i, step, by_key)
    after = [s for s in meth.get("steps", []) if s.get("stage") == "after" and s["key"] not in run_keys]
    if after:
        st.subheader("Langkah lain kerangka")
        for s in after:
            _methods(st, s, label=s.get("title", s["key"]))
    if meth.get("updated"):
        st.caption(f"Uraian alat, model, dan alasan di atas: versi {meth.get('version', '')}, "
                   f"diperbarui {meth['updated']}. Uraian lengkapnya ada dalam dokumen "
                   "docs/FRAMEWORK_METHODS.md.")
    cand = [r for r in recs if r["contract"]["status"] != "eksploratif"]
    hidden = [r for r in cand if C.hidden_by_marks(r)]
    st.subheader(f"{len(steps) + 1}. Profil ini")
    st.write("Pernyataan yang ditandai terlalu umum, bukan pekerjaan, atau berulang tidak "
             "ditampilkan di daftar utama; \"Tugas umum yang banyak diminta\" didaftar terpisah "
             "untuk dirinci ahli. Tidak ada yang dibuang.")
    a, b, c = st.columns(3)
    # the count is every competency that is not plain "eksploratif", i.e. the working list
    # (contract-v3: with no valid corpus yet these are "menunggu korpus valid", not yet
    # "kandidat tinjauan"); the label says so
    a.metric("Daftar kerja", _n(len(cand)),
             help="Kompetensi yang berstatus siap ditelaah formal, kandidat tinjauan, atau "
                  "menunggu korpus valid.")
    b.metric("Ditampilkan di daftar utama", _n(len(cand) - len(hidden)))
    c.metric("Tugas umum untuk dirinci", _n(len(C.general_duties(recs))))
    EX.explain(st, "framework.profil_ini")
    _checks(st, fw.get("checks") or {})
