"""The "Cara kerja kerangka" tab of the public dashboard: the framework step by
step, as the profile's source run carried it out (`profile["framework"]`, built
by `competency.framework.summary`), then the checks run on it. Counts only; no
corpus text. Every number is the run's own record; nothing is computed here
except what this profile shows and hides.
"""
from __future__ import annotations

import json

from dashboard_v3 import common as C

_NUM_LABEL = {
    "n_postings": "Lowongan", "n_sentences": "Kalimat", "n_posting_groups": "Kelompok pemberi kerja/templat",
    "n_evidence": "Unit bukti", "n_evidence_groupable": "Unit SH yang dikelompokkan",
    "n_evidence_grouped": "Unit masuk rumpun", "n_evidence_left_ungrouped": "Unit di luar rumpun",
    "n_groups": "Rumpun", "n_families": "Rumpun", "n_competencies": "Kompetensi",
    "n_families_with_more_than_one_level": "Rumpun dengan lebih dari satu tingkat",
    "n_entries": "Kompetensi yang dirumuskan", "n_written": "Pernyataan diterima",
    "n_refused": "Ditolak pemeriksa", "n_carried_over": "Dibawa dari run sebelumnya",
    "n_with_a_standard_or_quality": "Menyebut standar/mutu",
}
_TAG = {"SH": "Keterampilan teknis (SH)", "SS": "Keterampilan lunak (SS)", "KN": "Pengetahuan (KN)",
        "TT": "Alat & teknologi (TT)", "WB": "Perilaku kerja (WB)"}
_MARK = {**C.MARK_LABEL, "pernyataan_sama": "Pernyataan sama dengan yang lain"}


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
           ("algoritma", "Algoritma dan parameter"), ("alasan", "Mengapa"),
           ("belum_divalidasi", "Belum divalidasi / kelemahan yang diketahui"), ("berkas", "Berkas"))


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
        with st.expander("Semua yang dicatat langkah ini"):
            st.code(json.dumps(extra, indent=1, ensure_ascii=False, default=str), language="json")


def _step(st, i: int, step: dict, methods: dict | None = None) -> None:
    st.subheader(f"{i}. {step['title']}")
    if step.get("version"):
        st.caption(f"Versi: {step['version']}")
    st.write(step.get("rule", ""))
    _methods(st, (methods or {}).get(step["key"]))
    num = step.get("numbers") or {}
    key = step["key"]
    if key == "corpus":
        _metrics(st, num, ("n_postings", "n_sentences", "n_posting_groups"))
        if step.get("windows"):
            st.dataframe([{"Jendela": w["start"], "Lowongan": w["n_postings"],
                           "Dipakai untuk tren": "ya" if w["included"] else "tidak (terlalu sedikit)"}
                          for w in step["windows"]], hide_index=True, width="stretch")
    elif key == "filter":
        before, after = num.get("evidence_before") or {}, num.get("evidence_after") or {}
        if before:
            a, b, c = st.columns(3)
            a.metric("Unit bukti sebelum", _n(sum(before.values())))
            b.metric("Sesudah", _n(sum(after.values())))
            c.metric("Dibuang", f"{1 - sum(after.values()) / max(1, sum(before.values())):.1%}")
            st.dataframe([{"Tag": _TAG.get(t, t), "Sebelum": before[t], "Sesudah": after.get(t, 0),
                           "Dibuang": f"{(num.get('evidence_dropped_share') or {}).get(t, 0):.1%}"}
                          for t in before], hide_index=True, width="stretch")
        agree = num.get("agreement_with_header_labels") or {}
        if agree:
            st.caption(f"Kesesuaian dengan label dari judul bagian pada lowongan yang disisihkan: "
                       f"akurasi {_n(agree.get('accuracy'))}, presisi buang {_n(agree.get('drop_precision'))}, "
                       f"recall buang {_n(agree.get('drop_recall'))}. Ini kesesuaian dengan label "
                       f"lemah, bukan akurasi terhadap penilaian orang.")
    elif key == "extraction":
        _metrics(st, num, ("n_evidence",))
        by = num.get("n_evidence_by_tag") or {}
        if by:
            st.bar_chart({_TAG.get(t, t): v for t, v in by.items()}, horizontal=True, color=C.BLUE)
    elif key == "grouping":
        _metrics(st, num, ("n_evidence_groupable", "n_evidence_grouped", "n_evidence_left_ungrouped",
                           "n_groups"))
        if num.get("status_distribution"):
            st.dataframe([{"Status rumpun": k, "Jumlah": v} for k, v in num["status_distribution"].items()],
                         hide_index=True)
        m = num.get("merge") or {}
        if m.get("n_families_before"):
            st.caption(f"Penggabungan rumpun yang hampir sama (kosinus ≥ {m.get('merge_threshold')}): "
                       f"{m['n_families_before']} → {m.get('n_families_after')} rumpun.")
    elif key == "structure":
        _metrics(st, num, ("n_families", "n_competencies", "n_families_with_more_than_one_level"))
        by = num.get("by_level") or {}
        if by:
            st.bar_chart({k: by[k] for k in sorted(by)}, color=C.BLUE)
    elif key == "weighting":
        if num.get("adequacy"):
            st.caption(f"Kecukupan data waktu: {num['adequacy']} ({num.get('adequacy_reason', '')}). "
                       f"{num.get('trend_test_note', '')}")
        if num.get("trend_counts"):
            st.dataframe([{"Uji tren": k, "Jumlah kompetensi": v} for k, v in num["trend_counts"].items()],
                         hide_index=True)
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
                     f"kompetensi daftar kerja mendapat nilai dari baris rujukan yang boleh "
                     f"mengurutkan; {_n(fut.get('n_not_listed'))} tidak (tanpa nilai). "
                     f"Aturan: {rule}.")
            if fut.get("unchecked_rows_give_a_lift"):
                st.warning("Latihan rekayasa: baris rujukan yang belum diperiksa terhadap "
                           "laporannya ikut memberi nilai di sini. Bukan pernyataan laporan.")
            elif fut.get("reference_is_a_draft"):
                st.caption("Baris rujukan yang belum diperiksa terhadap laporannya tidak "
                           "memberi nilai dan tidak mengurutkan; ia ditampilkan sebagai label.")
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
                           f"prior eksternal) dihitung untuk {_n(pw['n_with_a_time_row'])} "
                           f"kompetensi yang punya data waktu; {_n(pw.get('n_with_a_prior'))} di "
                           f"antaranya mendapat bagian prior. Dilaporkan saja: tidak ada urutan "
                           f"yang membacanya.")
            if fut.get("sources"):
                st.dataframe([{"Sumber": k, "Baris rujukan": v.get("n_rows"),
                               "Sudah diperiksa terhadap laporan": v.get("n_rows_checked"),
                               "Peran": v.get("role")} for k, v in fut["sources"].items()],
                             hide_index=True, width="stretch")
            if fut.get("reference_is_a_draft"):
                st.caption("Berkas rujukan masih DRAF: barisnya belum diperiksa terhadap "
                           "laporannya dan nilainya bukan angka terbitan laporan. Belum boleh "
                           "dikutip.")
    elif key == "status":
        if num.get("by_status"):
            st.dataframe([{"Status": C.STATUS_LABEL.get(k, k), "Jumlah": v}
                          for k, v in num["by_status"].items()], hide_index=True)
        if num.get("blockers"):
            st.caption("Alasan yang menahan kompetensi di status eksploratif:")
            st.dataframe([{"Alasan": k, "Jumlah": v} for k, v in
                          sorted(num["blockers"].items(), key=lambda kv: -kv[1])], hide_index=True)
    elif key == "statements" and num:
        _metrics(st, num, ("n_entries", "n_written", "n_refused", "n_carried_over",
                           "n_with_a_standard_or_quality"))
        if num.get("marks"):
            st.dataframe([{"Tanda": _MARK.get(k, k), "Jumlah": v} for k, v in num["marks"].items()],
                         hide_index=True)
        if num.get("skkni_relation"):
            st.caption("Hubungan dengan unit SKKNI: " + ", ".join(
                f"{k} {v}" for k, v in num["skkni_relation"].items()))
    _recorded(st, step)


def _checks(st, checks: dict) -> None:
    st.subheader("Pemeriksaan kerangka")
    st.caption("Latihan metode pada run rekayasa, bukan temuan: ekstraktor belum diukur pada "
               "standar emas dan korpus nyata masih dikumpulkan (catatan eksperimen EXP-036, EXP-038).")
    prev = checks.get("previous_run")
    if prev and prev.get("paired_by_evidence_sentences"):
        p = prev["paired_by_evidence_sentences"]
        st.markdown("**Ketahanan terhadap perbaikan ekstraktor (run sebelumnya → run ini)**")
        st.write(f"{p.get('base_candidates_found', 0):.0%} kandidat run sebelumnya ditemukan lagi "
                 f"sebagai bukti yang sama; tumpang tindih 25/50/100 teratas "
                 f"{' / '.join(_n(v) for v in (p.get('top_k_overlap') or {}).values())}.")
    groups = checks.get("country_groups")
    if groups:
        st.markdown("**Kelompok negara: kerangka dijalankan pada satu kelompok saja**")
        st.dataframe([{"Kelompok": k, "Lowongan": v.get("n_part_postings"),
                       "Kandidat yang ada di dalam kandidat run semua lowongan terkumpul": f"{(v.get('part_candidates_inside_a_whole_run_candidate') or 0):.0%}",
                       "Tumpang tindih 25 teratas": (v.get("top_k_overlap_within_the_part") or {}).get("25"),
                       "Spearman pangsa": v.get("spearman_within_shares_candidate_pairs")}
                      for k, v in groups.items()], hide_index=True, width="stretch")
        between = (checks.get("between_country_groups") or {}).get("pairs") or {}
        if between:
            st.caption("Permintaan antarkelompok atas kandidat yang sama (Spearman / tumpang tindih "
                       "50 teratas): " + "; ".join(
                           f"{k}: {_n(v.get('spearman_within_shares'))} / {_n(v.get('top_50_overlap'))}"
                           for k, v in between.items()))
    settings = checks.get("settings")
    if settings:
        st.markdown("**Satu pengaturan diubah**")
        st.dataframe([{"Varian": k, "Kompetensi / kandidat": " / ".join(_n(x) for x in (v.get("n_competencies") or [])),
                       "Kandidat run ini ditemukan": f"{((v.get('paired_by_evidence_sentences') or {}).get('base_candidates_found') or 0):.0%}"}
                      for k, v in settings.items()], hide_index=True, width="stretch")
    t = (checks.get("time_check") or {}).get("all_dated_postings")
    if t and t.get("spearman_with_the_next_share"):
        sp, null = t["spearman_with_the_next_share"], t.get("no_change_null") or {}
        st.markdown("**Apakah bobot persistensi meramalkan jendela berikutnya?**")
        st.dataframe([
            {"Urutan": "Bobot persistensi", "Spearman": sp.get("persistence_weight"),
             "Bila tidak ada yang berubah": (null.get("persistence_weight") or {}).get("mean")},
            {"Urutan": "Pangsa terkini saja", "Spearman": sp.get("current_share"),
             "Bila tidak ada yang berubah": (null.get("current_share") or {}).get("mean")},
            {"Urutan": "Tren saja", "Spearman": sp.get("trend_alone"),
             "Bila tidak ada yang berubah": (null.get("trend_alone") or {}).get("mean")}],
            hide_index=True, width="stretch")
        st.caption("Selisih yang sama muncul bila tidak ada yang berubah: pada jendela ini tren belum "
                   "memberi sinyal; pemeriksaan ini diulang pada korpus nyata.")
    rc = checks.get("root_cause_sample")
    if rc:
        st.markdown(f"**Penelusuran akar masalah pada {rc['n']} kompetensi sampel**")
        st.write("Putusan: " + ", ".join(f"{k} {v}" for k, v in rc["verdicts"].items())
                 + ". Langkah pertama yang salah: "
                 + ", ".join(f"{k} {v}" for k, v in rc["first_faulty_stage"].items()) + ".")


def render(st, profile: dict, recs: list[dict]) -> None:
    fw = profile.get("framework")
    if not fw or fw.get("error"):
        st.info("Profil ini diterbitkan sebelum ringkasan langkah kerangka tersedia. Terbitkan "
                "versi baru dari run yang sama untuk melihatnya."
                + (f" ({fw['error']})" if fw and fw.get("error") else ""))
        return
    st.write("Kerangka ini mengubah korpus lowongan kerja menjadi rekomendasi kompetensi yang "
             "berbobot. Setiap langkah di bawah menyebut aturannya dan apa yang dilakukannya pada "
             f"run `{fw.get('source_run')}`.")
    if profile.get("identity", {}).get("notice"):
        st.caption("Run ini adalah latihan versi 1 pada lowongan yang terkumpul sampai sekarang, "
                   "bukan korpus akhir penelitian (korpus masih dikumpulkan setiap bulan). Angkanya "
                   "menunjukkan bahwa langkah-langkahnya bekerja, bukan temuan tentang pasar kerja.")
    meth = load_methods()
    by_key = {s["key"]: s for s in meth.get("steps", [])}
    steps = fw.get("steps", [])
    run_keys = {s["key"] for s in steps}
    before = [s for s in meth.get("steps", []) if s.get("stage") == "before" and s["key"] not in run_keys]
    if before:
        st.subheader("Sebelum run: data, standar emas, dan model")
        st.write("Langkah-langkah ini menyiapkan korpus dan alat ukur kerangka; hasilnya tidak "
                 "dihitung ulang setiap kali run dijalankan.")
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
        st.caption(f"Uraian alat, model, dan alasan: {meth.get('version', '')}, diperbarui {meth['updated']}; "
                   "dokumen lengkap di docs/FRAMEWORK_METHODS.md.")
    cand = [r for r in recs if r["contract"]["status"] != "eksploratif"]
    hidden = [r for r in cand if C.hidden_by_marks(r)]
    st.subheader(f"{len(steps) + 1}. Profil ini")
    st.write("Pernyataan yang ditandai terlalu umum, bukan pekerjaan, atau berulang tidak "
             "ditampilkan di daftar utama; tugas umum yang banyak diminta didaftar terpisah untuk "
             "dirinci ahli. Tidak ada yang dibuang.")
    a, b, c = st.columns(3)
    a.metric("Kandidat tinjauan", _n(len(cand)))
    b.metric("Ditampilkan", _n(len(cand) - len(hidden)))
    c.metric("Tugas umum untuk dirinci", _n(len(C.general_duties(recs))))
    _checks(st, fw.get("checks") or {})
