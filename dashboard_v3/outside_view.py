"""Admin page "Di luar daftar": what a run did NOT put into its working list, and why.

The researcher, 2026-12-13: postings that do not reach any recommended competency should be
shown on a page of their own, with the reasons and the statistics, "to make everything
clear". This page only READS the three side files that `python -m competency.outside build`
writes beside a finished run (outside_the_list.json, outside_units.parquet,
outside_postings.parquet); it computes no fate, no count and no status, and it changes
nothing. A posting's own sentences are read from the run's evidence table, which the chain
built through the hold-back guard; titles come from the corpus profile, which withholds them
for postings inside the hold-back window.

Text is formal Indonesian addressing the reader as "Anda"; the method's terms (SKILL_HARD,
status names, version strings) stay as printed, with a gloss. Every result has an
"ⓘ Penjelasan" button (the texts are in EXPLAIN below, as on the page "Jelajah data").
"""
from __future__ import annotations

import html
import json
from pathlib import Path

from competency import outside as O
from dashboard_v3 import common as C

PAGE = "Di luar daftar"

FATE_TEXT = {
    O.IN_LIST: "Ada frasanya yang masuk kompetensi di daftar kerja",
    O.HELD_BACK: "Frasanya hanya masuk kompetensi yang ditahan",
    O.FAMILY_ONLY: "Frasanya hanya masuk rumpun yang tidak menghasilkan kompetensi",
    O.NO_FAMILY: "Frasanya tidak masuk rumpun mana pun (kata-katanya langka)",
    O.OTHER_EVIDENCE_ONLY: "Tidak ada frasa keterampilan teknis; hanya bukti lain "
                           "(alat, pengetahuan, keterampilan nonteknis)",
    O.NO_EVIDENCE: "Tidak ada bukti sama sekali sesudah penyaring kalimat",
}
FATE_SHORT = {
    O.IN_LIST: "di daftar kerja", O.HELD_BACK: "kompetensi ditahan",
    O.FAMILY_ONLY: "rumpun tanpa kompetensi", O.NO_FAMILY: "kata-kata langka",
    O.OTHER_EVIDENCE_ONLY: "hanya bukti lain", O.NO_EVIDENCE: "tanpa bukti",
}
LEVEL_TOO_SMALL_TEXT = ("tingkat kognitif frasa ini diminta terlalu sedikit lowongan di dalam "
                        "rumpunnya")
FAMILY_STATUS_TEXT = {"split_required": "rumpunnya mencampur beberapa pekerjaan (perlu dipecah)",
                      "support_process_cluster": "rumpunnya penampung proses penunjang"}
KIND_TEXT = {"object": "objek pekerjaan", "work": "nama pekerjaan", "area": "bidang",
             "general": "kata benda umum", "tool": "alat", "none": "tidak terbaca"}
DIM_TEXT = {"site": "Portal", "stratum": "Kelompok negara", "pool_language": "Bahasa"}

_RUN = ("Angka ini berasal dari run rekayasa pada lowongan yang terkumpul sejauh ini, bukan "
        "temuan penelitian. Bukti di baliknya dihasilkan ekstraktor yang belum diukur terhadap "
        "standar emas (data acuan yang dianotasi para ahli).")
_SRC = ("competency.outside (outside-the-list-v1) membaca evidence.parquet, groups.json, dan "
        "competencies.json milik run, lalu menulis berkas samping di folder run; halaman ini "
        "hanya membaca berkas samping itu.")

EXPLAIN = {
    "ringkasan": {
        "what": "Berapa lowongan yang dibaca run memiliki sedikitnya satu frasa di dalam "
                "kompetensi daftar kerja, dan berapa yang tidak (di luar daftar).",
        "how": "Setiap frasa SKILL_HARD (keterampilan teknis) sebuah lowongan ditelusuri: "
               "masuk kompetensi di daftar kerja, masuk kompetensi yang ditahan, masuk rumpun "
               "yang tidak menghasilkan kompetensi, atau tidak masuk rumpun mana pun. Sebuah "
               "lowongan dihitung pada langkah terjauh yang dicapai salah satu frasanya. "
               "Daftar kerja adalah kompetensi yang tidak dihalangi syarat apa pun "
               "(competency.WORKING_STATUSES).",
        "source": _SRC,
        "limits": _RUN + " 'Di luar daftar' berarti metode belum dapat menempatkan kata-kata "
                  "lowongan itu; bukan berarti lowongan itu tidak meminta apa-apa atau tidak "
                  "penting.",
    },
    "nasib_lowongan": {
        "what": "Lowongan menurut langkah terjauh yang dicapai frasanya, dari daftar kerja "
                "sampai lowongan yang tidak memiliki bukti sama sekali.",
        "how": "Enam kelompok yang saling lepas dan berjumlah sama dengan lowongan yang "
               "dibaca. Dua kelompok terakhir adalah lowongan tanpa frasa SKILL_HARD sesudah "
               "penyaring kalimat: yang masih memiliki bukti lain (alat, pengetahuan, "
               "keterampilan nonteknis, perilaku kerja) dan yang tidak memiliki bukti apa pun.",
        "source": _SRC,
        "limits": _RUN + " Urutan langkahnya adalah urutan metode, bukan penilaian mutu "
                  "lowongan.",
    },
    "nasib_unit": {
        "what": "Semua frasa SKILL_HARD sesudah penyaring kalimat menurut tempat akhirnya.",
        "how": "Frasa yang dikreditkan ke lebih dari satu kompetensi (objek yang "
               "digabung dengan 'dan') dihitung pada kompetensi yang melangkah paling jauh. "
               "Frasa di dalam rumpun tetapi tanpa kompetensi diberi alasannya: rumpunnya "
               "tidak berstatus sahih, atau tingkat kognitif frasa itu diminta terlalu "
               "sedikit lowongan di rumpunnya untuk berdiri sebagai kompetensi.",
        "source": _SRC,
        "limits": _RUN + " Sebagian besar frasa berkata-kata langka: pengelompokan dua tahap "
                  "hanya membentuk rumpun dari frasa yang muncul di sedikitnya 3 lowongan, dan "
                  "frasa lain bergabung hanya bila cukup mirip.",
    },
    "penghalang": {
        "what": "Syarat kontrak status yang menahan kompetensi, dengan jumlah frasa dan "
                "lowongan di baliknya.",
        "how": "Penghalang disalin dari contract.blockers setiap kompetensi yang ditahan. "
               "Satu frasa dapat membawa beberapa penghalang dan satu lowongan beberapa "
               "frasa, sehingga baris-barisnya tidak saling lepas dan tidak dapat dijumlahkan. "
               "Kolom terakhir menghitung lowongan yang tidak memiliki apa pun di daftar "
               "kerja.",
        "source": _SRC + " Aturan statusnya: competency.contract "
                  "(versi aturannya tercatat pada berkas run atau profil).",
        "limits": _RUN + " Ambang kontrak (sedikitnya 5 lowongan, keterpautan 0,80) adalah "
                  "nilai awal yang belum disepakati.",
    },
    "ditahan": {
        "what": "Kompetensi yang ditahan dan paling banyak diminta lowongan di luar daftar.",
        "how": "Diurutkan menurut jumlah lowongan kompetensi itu yang tidak memiliki apa pun "
               "di daftar kerja. Pernyataannya adalah pernyataan aturan milik run.",
        "source": _SRC,
        "limits": _RUN + " Tugas umum yang ditahan ('Perform programming') tidak dibuang: ia "
                  "tercantum pada daftar tugas umum di dasbor publik.",
    },
    "kata_langka": {
        "what": "Pekerjaan yang disebut frasa yang tidak masuk rumpun mana pun, menurut "
                "jumlah lowongan.",
        "how": "Setiap frasa dibaca dengan pembaca pekerjaan milik pengelompokan "
               "(competency.grouping.WorkReader, pengaturan run itu sendiri): objek, nama "
               "pekerjaan, atau bidang yang disebutnya. Yang ditampilkan adalah pekerjaan yang "
               "disebut di sedikitnya 5 lowongan, diurutkan menurut lowongan di luar daftar. "
               "Lowongan yang menyebut dua pekerjaan dihitung pada keduanya.",
        "source": _SRC,
        "limits": _RUN + " Baris di sini bukan kompetensi: frasa-frasanya belum pernah dibaca "
                  "sebagai satu kelompok, dan satu kata objek dapat menampung pekerjaan yang "
                  "berbeda.",
    },
    "komposisi": {
        "what": "Lowongan di dalam dan di luar daftar kerja menurut portal, kelompok negara, "
                "dan bahasa.",
        "how": "Nasib setiap lowongan digabungkan dengan ringkasan korpus (satu baris per "
               "lowongan, tanpa teks). Porsi di luar daftar adalah lowongan di luar daftar "
               "dibagi semua lowongan pada baris itu.",
        "source": _SRC + " Ringkasan korpus: governance.corpus_profile.",
        "limits": _RUN + " Perbedaan antarportal atau antarbahasa mencerminkan cara ekstraktor "
                  "dan kamusnya membaca teks, bukan perbedaan kebutuhan pasar kerja.",
    },
    "saringan": {
        "what": "Berapa kalimat dan frasa yang dibuang penyaring kalimat sebelum apa pun "
                "dihitung.",
        "how": "Angka pokoknya disalin dari laporan run (zone_filter). Bila penelusuran "
               "penyaring dijalankan (--trace-filter), ekstraksi dan penyaring diulang pada "
               "kumpulan kalimat dan hasilnya harus sama persis dengan tabel bukti run; baru "
               "kemudian lowongan tanpa frasa SKILL_HARD dipilah: ekstraktor tidak menemukan "
               "frasa, atau semua kalimat yang memuat frasa dibuang penyaring.",
        "source": _SRC + " Penyaring: governance.zoning (zoning-v2).",
        "limits": _RUN + " Penyaring kalimat belum divalidasi; ambang pemotongnya ditetapkan "
                  "pengembang dari pembacaan 64 kalimat.",
    },
    "contoh": {
        "what": "Sampel acak lowongan di luar daftar, dengan frasa SKILL_HARD masing-masing dan "
                "apa yang terjadi padanya.",
        "how": "Sampel ditarik sekali dengan benih tetap saat berkas samping dibangun (paling "
               "banyak 25 lowongan per kelompok). Kalimat dan label yang ditampilkan dibaca "
               "dari tabel bukti run.",
        "source": _SRC,
        "limits": _RUN + " Sampel kecil untuk dibaca, bukan untuk dihitung. Judul lowongan di "
                  "dalam jendela tahan tidak ditampilkan.",
    },
}


def _exp(st, name: str) -> None:
    C.explain(st, EXPLAIN[name], key=f"outside::explain::{name}")


def _pct(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}%".replace(".", ",") if d else "-"


def _num(n) -> str:
    return f"{int(n):,}".replace(",", ".")


def load(run: Path) -> dict | None:
    path = Path(run) / O.FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _reason_text(code: str) -> str:
    out = []
    for c in filter(None, code.split(";")):
        if c == O.REASON_LEVEL_TOO_SMALL:
            out.append(LEVEL_TOO_SMALL_TEXT)
        elif c.startswith(O.REASON_FAMILY_STATUS + "="):
            status = c.split("=", 1)[1]
            out.append(FAMILY_STATUS_TEXT.get(status)
                       or f"rumpunnya belum berstatus sahih (status: {C.code_text(status)})")
        else:
            out.append(C.blocker_text(c))
    return "; ".join(out)


def _tab_summary(st, side):
    p = side["postings"]
    n = p["n_postings"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Lowongan yang dibaca run", _num(n))
    c2.metric("Memiliki frasa di daftar kerja", _num(p["n_in_working_list"]),
              _pct(p["n_in_working_list"], n), delta_color="off")
    c3.metric("Di luar daftar", _num(p["n_outside_the_list"]),
              _pct(p["n_outside_the_list"], n), delta_color="off")
    _exp(st, "ringkasan")
    st.markdown("#### Lowongan menurut langkah terjauh yang dicapai frasanya")
    st.dataframe([{"Kelompok": FATE_TEXT[f], "Lowongan": int(v), "Porsi": _pct(v, n)}
                  for f, v in p["by_fate"].items()], hide_index=True, width="stretch")
    _exp(st, "nasib_lowongan")
    u = side["units"]
    m = u["n_hard_skill_units"]
    st.markdown("#### Frasa SKILL_HARD (keterampilan teknis) menurut tempat akhirnya")
    st.dataframe([{"Tempat akhir": FATE_TEXT[f].replace("Frasanya hanya masuk", "Masuk")
                   .replace("Ada frasanya yang masuk", "Masuk")
                   .replace("Frasanya tidak", "Tidak"),
                   "Frasa": int(v), "Porsi": _pct(v, m)}
                  for f, v in u["by_fate"].items()], hide_index=True, width="stretch")
    why = u.get("in_a_family_without_a_competency_by_reason") or {}
    if why:
        st.caption("Frasa di dalam rumpun yang tidak menghasilkan kompetensi, menurut alasan: "
                   + "; ".join(f"{_reason_text(k)} ({_num(v)})" for k, v in why.items()) + ".")
    _exp(st, "nasib_unit")


def _tab_held_back(st, side):
    hb = side["held_back"]
    st.markdown(f"Run ini menahan **{_num(hb['n_held_back_competencies'])} kompetensi** yang "
                "memuat frasa. Tabel pertama menunjukkan syarat yang menahannya; tabel kedua "
                "menunjukkan kompetensi yang paling banyak diminta lowongan di luar daftar.")
    st.dataframe([{"Penghalang": C.blocker_text(b["blocker"]), "Frasa": b["n_units"],
                   "Lowongan": b["n_postings"],
                   "Lowongan di luar daftar": b["n_postings_outside_the_list"]}
                  for b in hb["by_blocker"]], hide_index=True, width="stretch")
    st.caption("Baris-baris ini tidak saling lepas dan tidak dapat dijumlahkan.")
    _exp(st, "penghalang")
    st.dataframe([{"Pernyataan (aturan)": c["statement"], "Tingkat": c["level"] or "-",
                   "Lowongan": c["n_postings"],
                   "Lowongan di luar daftar": c["n_postings_outside_the_list"],
                   "Mengapa ditahan": "; ".join(C.blocker_text(b) for b in c["blockers"])}
                  for c in hb["largest_held_back_competencies"]],
                 hide_index=True, width="stretch")
    _exp(st, "ditahan")


def _tab_rare(st, side):
    rw = side.get("rare_wording")
    if not rw:
        st.info("Bagian ini belum dihitung untuk run ini (berkas samping dibangun dengan "
                "--no-works).")
        return
    st.markdown(f"**{_num(rw['n_units_in_no_family'])} frasa** tidak masuk rumpun mana pun. "
                f"Frasa-frasa itu menyebut {_num(rw['n_works_named'])} pekerjaan berbeda; "
                f"{_num(rw['n_works_named_in_min_postings'])} di antaranya disebut di "
                f"sedikitnya {rw['min_work_postings']} lowongan.")
    st.caption("Yang disebut frasa-frasa itu: " + "; ".join(
        f"{KIND_TEXT.get(k, k)} {_num(v)}"
        for k, v in rw["n_units_by_what_the_phrase_names"].items()) + ".")
    st.dataframe([{"Pekerjaan yang disebut": w["work"], "Jenis": KIND_TEXT.get(w["kind"], w["kind"]),
                   "Lowongan": w["n_postings"],
                   "Lowongan di luar daftar": w["n_postings_outside_the_list"],
                   "Contoh frasa": " | ".join(w["phrases"])}
                  for w in rw["most_named_works"]], hide_index=True, width="stretch")
    _exp(st, "kata_langka")


def _tab_composition(st, side):
    comp = side.get("composition") or {}
    if not comp.get("available"):
        st.info("Ringkasan korpus belum dibangun pada saat berkas samping ditulis, sehingga "
                "komposisi tidak tersedia. Jalankan python -m governance.corpus_profile build, "
                "lalu bangun ulang berkas samping.")
        return
    dims = [d for d in DIM_TEXT if d in comp["by"]]
    dim = st.radio("Hitung menurut", dims, format_func=DIM_TEXT.get, horizontal=True,
                   key="outside::dim")
    rows = []
    for r in comp["by"][dim]:
        out = r["n_postings"] - r["n_in_working_list"]
        rows.append({DIM_TEXT[dim]: r["value"], "Lowongan": r["n_postings"],
                     "Di daftar kerja": r["n_in_working_list"], "Di luar daftar": out,
                     "Porsi di luar daftar": _pct(out, r["n_postings"]),
                     **{FATE_SHORT[f]: r.get(f, 0) for f in O.OUTSIDE_FATES}})
    st.dataframe(rows, hide_index=True, width="stretch")
    _exp(st, "komposisi")


def _tab_filter(st, side):
    z = side.get("sentence_filter") or {}
    if not z.get("n_sentences"):
        st.info("Run ini dibuat tanpa penyaring kalimat.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Kalimat yang dibaca", _num(z["n_sentences"]))
    c2.metric("Kalimat yang dibuang", _num(z["n_dropped"]),
              _pct(z["n_dropped"], z["n_sentences"]), delta_color="off")
    before, after = z.get("evidence_before") or {}, z.get("evidence_after") or {}
    sh_b, sh_a = before.get(O.HARD, 0), after.get(O.HARD, 0)
    c3.metric("Frasa SKILL_HARD yang ikut terbuang", _num(sh_b - sh_a), _pct(sh_b - sh_a, sh_b),
              delta_color="off")
    tr = z.get("trace")
    if tr:
        w, k = tr["postings_without_a_hard_skill_unit"], tr["postings_with_a_hard_skill_unit"]
        st.dataframe([
            {"Lowongan tanpa frasa SKILL_HARD sesudah penyaring": "Ekstraktor tidak menemukan "
             "frasa di kalimat mana pun", "Lowongan": w[O.TRACE_NO_UNIT_FOUND]},
            {"Lowongan tanpa frasa SKILL_HARD sesudah penyaring": "Semua kalimat yang memuat "
             "frasa dibuang penyaring", "Lowongan": w[O.TRACE_ALL_DROPPED]}],
            hide_index=True, width="stretch")
        st.caption(f"Dari {_num(k['n'])} lowongan yang masih memiliki frasa SKILL_HARD, "
                   f"{_num(k['n_that_lost_units_to_the_filter'])} kehilangan sebagian frasanya "
                   "karena penyaring.")
    else:
        st.caption("Penelusuran penyaring per lowongan belum dijalankan untuk run ini "
                   "(python -m competency.outside build --run <run> --trace-filter).")
    _exp(st, "saringan")


def _titles(ids: list[str]) -> dict[str, str]:
    """Titles from the corpus profile, withheld where the profile withholds them."""
    try:
        from governance import corpus_profile as CP
        df = CP.load_postings()
    except Exception:                                          # no profile on this machine
        return {}
    if df is None:
        return {}
    df = df[df["posting_id"].isin(ids)]
    return {r.posting_id: ("(judul ditahan)" if bool(getattr(r, "text_withheld", False))
                           else f"{r.title} · {r.site} · {r.country_iso}")
            for r in df.itertuples()}


def _tab_examples(st, side, run: Path):
    sample = side.get("sample") or {}
    fates = [f for f in O.OUTSIDE_FATES if sample.get(f)]
    if not fates:
        st.info("Tidak ada lowongan di luar daftar pada run ini.")
        return
    fate = st.selectbox("Kelompok", fates, format_func=FATE_TEXT.get, key="outside::fate")
    rows = sample[fate]
    titles = _titles([r["posting_id"] for r in rows])
    n = st.selectbox("Lowongan dalam sampel", list(range(len(rows))), key="outside::pick",
                     format_func=lambda i: f"{i + 1}. " + titles.get(
                         rows[i]["posting_id"], "(judul tidak tersedia)"))
    row = rows[n]
    if row["units"]:
        st.dataframe([{"Frasa SKILL_HARD": u["text"], "Tempat akhir": FATE_SHORT[u["fate"]],
                       "Alasan": _reason_text(u["reasons"])} for u in row["units"]],
                     hide_index=True, width="stretch")
        if row["n_units"] > len(row["units"]):
            st.caption(f"Ditampilkan {len(row['units'])} dari {row['n_units']} frasa.")
    else:
        st.caption("Lowongan ini tidak memiliki frasa SKILL_HARD sesudah penyaring kalimat.")
    if (run / "evidence.parquet").is_file():
        from dashboard_v3 import explorer_view as EV
        items = EV._sentences_with_spans(st, run, [("posting_id", "=", row["posting_id"])])
        if items:
            st.markdown("#### Kalimat lowongan ini yang membawa label")
            EV._show_sentences(st, items)
        else:
            st.caption("Tidak ada kalimat lowongan ini yang membawa label sesudah penyaring "
                       "kalimat.")
    _exp(st, "contoh")


def render(st, run: Path | None) -> None:
    st.markdown("Halaman ini menunjukkan apa yang **tidak** masuk daftar kerja sebuah run, dan "
                "mengapa: lowongan yang frasanya ditahan, tidak tertampung rumpun mana pun, "
                "atau tidak terbaca sama sekali. Setiap hasil memiliki tombol "
                "**ⓘ Penjelasan**.")
    if run is None:
        st.info("Belum ada run.")
        return
    side = load(run)
    if side is None:
        st.info("Berkas samping untuk run ini belum dibangun. Jalankan dari baris perintah: "
                f"python -m competency.outside build --run {html.escape(run.name)}")
        return
    st.caption(f"{side['version']}, dibangun {side['created_utc']} dari run {side['run']} "
               f"(pengelompokan {side.get('grouping_version') or '-'}). Semua angka "
               "menggambarkan lowongan yang terkumpul sejauh ini; korpus penelitian masih "
               "dikumpulkan.")
    if O.is_stale(run, side):
        st.warning("Berkas run berubah sesudah berkas samping ini dibangun. Untuk angka "
                   "terbaru, jalankan kembali python -m competency.outside build.")
    if not (side.get("pool") or {}).get("matches_the_run", True):
        st.warning("Kumpulan kalimat sudah berubah sejak run ini dibuat: lowongan tanpa bukti "
                   "tetap dihitung, tetapi tidak dapat ditampilkan satu per satu.")
    tabs = st.tabs(["Ringkasan", "Kompetensi yang ditahan", "Kata-kata langka", "Komposisi",
                    "Penyaring kalimat", "Contoh lowongan"])
    with tabs[0]:
        _tab_summary(st, side)
    with tabs[1]:
        _tab_held_back(st, side)
    with tabs[2]:
        _tab_rare(st, side)
    with tabs[3]:
        _tab_composition(st, side)
    with tabs[4]:
        _tab_filter(st, side)
    with tabs[5]:
        _tab_examples(st, side, run)
