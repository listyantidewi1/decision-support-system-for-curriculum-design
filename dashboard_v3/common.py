"""What the two dashboards share: where things are, how they are read, colours."""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def data_root() -> Path:
    """Read at call time, so a test (or a deployment) can point the dashboards
    at another folder with COMPETENCY_DATA_ROOT."""
    return Path(os.environ.get("COMPETENCY_DATA_ROOT", REPO_ROOT / "DATA" / "competency"))


def profiles_dir() -> Path:
    return data_root() / "profiles"


def runs_dir() -> Path:
    return data_root() / "runs"


STATUS_LABEL = {"eksploratif": "Eksploratif",
                # still "eksploratif" by Tabel 3.8: only the valid corpus is missing
                "eksploratif_menunggu_korpus": "Eksploratif · memenuhi syarat lain, menunggu korpus valid",
                "kandidat_tinjauan": "Kandidat tinjauan",
                "siap_ditelaah_formal": "Siap ditelaah formal"}
STATUS_ORDER = ["siap_ditelaah_formal", "kandidat_tinjauan", "eksploratif_menunggu_korpus",
                "eksploratif"]
# what the public list shows before the reader chooses: not the exploratory ones
DEFAULT_STATUSES = ["siap_ditelaah_formal", "kandidat_tinjauan", "eksploratif_menunggu_korpus"]
COVERAGE_LABEL = {"tercakup_jelas": "Tercakup jelas", "tercakup_sebagian": "Tercakup sebagian",
                  "belum_tercakup": "Belum tercakup",
                  "masukan_pembaruan": "Berpotensi menjadi masukan pembaruan"}
DELTA_LABEL = {"menambah": "Menambah", "memperdalam": "Memperdalam",
               "meninjau_ulang_jenjang": "Meninjau ulang jenjang",
               "mempertahankan": "Mempertahankan", "mengurangi_penekanan": "Mengurangi penekanan",
               "pemantauan": "Pemantauan saja"}
BLUE = "#2a78d6"
LEVEL_LABEL = {"remember": "mengingat", "understand": "memahami", "apply": "menerapkan",
               "analyze": "menganalisis", "evaluate": "mengevaluasi", "create": "mencipta"}


LEVEL_CODES = ["C6", "C5", "C4", "C3", "C2", "C1"]
NO_LEVEL = "tanpa kata kerja"


def level_text(cog: dict | None) -> str:
    """'C6 mencipta' for a level read from the postings, '' when there is none."""
    if not cog or not cog.get("level"):
        return ""
    return f"{cog['code']} {LEVEL_LABEL.get(cog['level'], cog['level'])}"


def statement_text(rec: dict) -> str:
    """The statement a reader sees: the SKKNI-style formulation when the
    profile has one, else the rule statement of the pipeline."""
    f = rec.get("formulated") or {}
    return f.get("pernyataan") or rec["statement"]["text"]


# How the list is ordered (the researcher asked on 2026-11-21 whether the order
# shows the highest demand: it does not quite, so both orders are offered).
ORDER_LABEL = {"prioritas": "Prioritas (status, lalu bobot persistensi)",
               "lowongan": "Jumlah lowongan terbanyak",
               # the second order (priority-v2), offered beside the first; the default
               # stays the first until the researcher and the promotors decide
               "prioritas_v2": "Prioritas v2 (status, lalu permintaan yang digabung dengan "
                               "relevansi masa depan)"}


def has_v2_order(recs: list[dict]) -> bool:
    """Does this profile carry the second order? Every profile published before 2026-12-03
    does not: its records have no rank_v2."""
    return any("rank_v2" in r for r in recs)


def order_options(recs: list[dict]) -> list[str]:
    """The orders this profile can be shown in. The second order is offered only when the
    profile carries it: offering it on an older profile showed the first order under a
    caption that described the second."""
    return [k for k in ORDER_LABEL if k != "prioritas_v2" or has_v2_order(recs)]


def sort_recommendations(recs: list[dict], order: str) -> list[dict]:
    """'prioritas': the profile's own order (status, then the persistence weight, then
    postings: competency.delta.priority_order). 'lowongan': most postings first,
    whatever the status; ties keep the priority order. 'prioritas_v2': status, then the
    demand combined with the future relevance (competency.delta.priority_order_v2, stored
    as rank_v2); a profile published before that order existed keeps the first order, and
    `order_caption` then says so."""
    if order == "lowongan":
        return sorted(recs, key=lambda r: (-r["n_postings"], r["rank"]))
    if order == "prioritas_v2" and has_v2_order(recs):
        return sorted(recs, key=lambda r: (r.get("rank_v2", r["rank"]), r["rank"]))
    return sorted(recs, key=lambda r: r["rank"])


def weight_text(rec: dict) -> str:
    w = (rec.get("temporal") or {}).get("persistence_weight")
    return f"{w:.2f}" if w is not None else "—"


def _v2_caption(profile: dict | None) -> str:
    """What the second order is IN THIS PROFILE: read from the profile, never from the
    defaults of today's code."""
    recs = (profile or {}).get("recommendations") or []
    first = "status, lalu bobot persistensi, lalu jumlah lowongan"
    if not has_v2_order(recs):
        return (f"Profil ini belum memuat urutan v2; yang tampil adalah urutan pertama "
                f"({first}).")
    fut = (profile or {}).get("future")
    stored = (fut or {}).get("priority") or ((profile or {}).get("method") or {}).get("priority_v2")
    tail = " Kolom # tetap menunjukkan peringkat menurut urutan prioritas pertama."
    if fut is None:
        return ("Urutan: status, lalu jumlah lowongan. Relevansi masa depan belum dihitung "
                "untuk profil ini, sehingga di sini urutan Prioritas v2 sama dengan urutan "
                "permintaan di dalam status yang sama." + tail)
    if not any((r.get("future") or {}).get("lift") is not None for r in recs):
        return ("Urutan: status, lalu jumlah lowongan. Tidak ada kompetensi profil ini yang "
                "mendapat nilai relevansi masa depan"
                + (": baris berkas rujukan belum diperiksa terhadap laporannya, dan baris yang "
                   "belum diperiksa tidak mengurutkan" if fut.get("reference_is_a_draft") else "")
                + ". Karena itu, di sini urutan Prioritas v2 sama dengan urutan permintaan di "
                  "dalam status yang sama." + tail)
    if not stored or stored.get("lambda_future") is None:
        score = ("peringkat permintaan yang digabung dengan relevansi masa depan; pembagian "
                 "keduanya tidak tercatat pada profil ini. Relevansi masa depan")
        split = ""
    else:
        lam = stored["lambda_future"] if stored.get("use_future", True) else 0.0
        score = (f"{1 - lam:.0%} peringkat permintaan (jumlah lowongan, di antara kompetensi "
                 f"yang statusnya sama) ditambah {lam:.0%} relevansi masa depan")
        split = (f" Pembagian {1 - lam:.0%} dan {lam:.0%} itu adalah nilai awal yang belum "
                 f"disepakati.")
    rule = ("rerata berbobot prevalensi atas semua keterampilan penyusun"
            if (fut.get("config") or {}).get("aggregation") == "prevalence_weighted_mean"
            else "nilai tertinggi di antara keterampilan penyusun yang memenuhi ambang")
    return (f"Urutan: status, lalu skor prioritas v2, lalu jumlah lowongan. Skor ini terdiri "
            f"atas {score} (bernilai 0 sampai 1, dihitung sebagai {rule}; kompetensi yang "
            f"tidak tercantum pada laporan tidak mendapat tambahan). Relevansi masa depan "
            f"adalah prior eksternal global, bukan bukti kebutuhan Indonesia; nilai ini hanya "
            f"mengurutkan di dalam status yang sama dan tidak menaikkan status. Arah di korpus "
            f"tidak ikut mengurutkan."
            + split
            + (" Berkas rujukan laporan masih draf." if fut.get("reference_is_a_draft") else "")
            + tail)


def order_caption(order: str, n_shown: int, n_all: int, profile: dict | None = None) -> str:
    """What the reader is told about the order, with the weights the time analysis uses.
    `profile`: the profile on screen; the caption of the second order is read from it."""
    from competency.temporal import TemporalConfig
    tc = TemporalConfig()
    head = f"{n_shown} dari {n_all} rekomendasi. "
    if order == "lowongan":
        return head + ("Urutan: jumlah lowongan yang meminta kompetensi, dari yang terbanyak; "
                       "semua status yang dipilih digabung. Kolom # tetap menunjukkan peringkat "
                       "menurut urutan prioritas.")
    if order == "prioritas_v2":
        return head + _v2_caption(profile)
    # the future-domain prior is not passed to the competencies' time analysis yet,
    # so its share is the same for every competency and orders nothing (EXP-036)
    # ("Bobot persistensi = ..." is pinned by tests/test_dashboard_v3.py)
    return head + (f"Urutan: status, lalu bobot persistensi, lalu jumlah lowongan. Bobot "
                   f"persistensi = {tc.weight_prevalence:.0%} peringkat pangsa lowongan pada "
                   f"periode terakhir dan {tc.weight_trend:.0%} peringkat laju kenaikannya. "
                   f"Bagian {tc.weight_prior:.0%} untuk bobot bidang masa depan (WEF, World "
                   f"Economic Forum) belum diterapkan pada kompetensi, sehingga nilainya sama "
                   f"untuk semua kompetensi dan tidak mengubah urutan. Pembagian ini adalah "
                   f"nilai awal yang belum disepakati. Bobot ini hanya mengurutkan dan tidak "
                   f"menaikkan status. Kompetensi yang belum memiliki bobot (karena data "
                   f"waktunya belum cukup) ditempatkan di akhir kelompok statusnya."
                   # said only where the option exists: an older profile has no second order
                   + (" Relevansi masa depan dari laporan eksternal ditampilkan terpisah pada "
                      "rincian tiap kompetensi dan hanya ikut mengurutkan pada pilihan "
                      "\"Prioritas v2\"."
                      if profile is None or has_v2_order(profile.get("recommendations") or [])
                      else ""))


# ---- the three signals of a recommendation, shown apart and each with its label
FUTURE_NOTE = ("Relevansi masa depan adalah prior eksternal global, bukan bukti kebutuhan "
               "Indonesia. Prior eksternal berarti petunjuk awal dari luar korpus lowongan: "
               "laporan internasional menyebut keterampilan tersebut sedang meningkat. Nilai ini "
               "tidak mengubah status dan hanya ikut mengurutkan pada pilihan \"Prioritas v2\".")
FUTURE_DRAFT_NOTE = ("Berkas rujukan laporan masih DRAF: baris-barisnya belum diperiksa "
                     "terhadap laporan aslinya, dan nilainya bukan angka yang diterbitkan "
                     "laporan. Baris yang belum diperiksa hanya ditampilkan sebagai label: ia "
                     "tidak memberi nilai dan tidak mengurutkan. Belum boleh dikutip.")
MATCH_LABEL = {"exact": "nama yang sama", "phrase": "frasa di dalam teks",
               "category": "kategori alat"}
DIRECTION_LABEL = {"naik": "naik", "turun": "turun", "datar": "datar"}
# shown wherever a direction is shown (the researcher, 2026-12-17). Whether the direction
# predicts anything is the registered question trend-check-v1, answered in July 2027.
DIRECTION_NOTE = ("Catatan: arah ini menggambarkan perubahan yang sudah terjadi pada lowongan yang "
                  "dianalisis. Label naik atau turun bukan perkiraan permintaan pada masa "
                  "mendatang.")


def direction_text(rec: dict) -> str:
    """Signal 2, the direction inside the corpus, always marked exploratory."""
    t = rec.get("temporal") or {}
    if not t.get("direction"):
        return ("belum dapat dibaca: lowongan bertanggal untuk kompetensi ini terlalu sedikit "
                "(eksploratif)")
    # the stored codes ("tidak_terdeteksi") are shown with spaces; display only
    return (f"{DIRECTION_LABEL.get(t['direction'], t['direction'])} (eksploratif) · volatilitas "
            f"{code_text(t.get('volatility'))} · uji tren: {code_text(t.get('trend'))}")


def code_text(value) -> str:
    """A stored code as a reader sees it: 'tidak_terdeteksi' -> 'tidak terdeteksi', and a
    dash when there is none. Display only; the stored value is unchanged."""
    return "—" if value in (None, "") else str(value).replace("_", " ")


def future_text(rec: dict) -> str:
    """Signal 3 in one sentence: which report skill, through which member skill, in what
    share of the competency's postings. It follows the VALUE: a competency that has a value
    is never called "tidak tercantum", and one without a value is never given a number."""
    f = rec.get("future")
    if f is None:
        return "belum dihitung untuk profil ini"
    if f.get("lift") is None:
        labels = f.get("other_listings") or []
        if not labels:
            return "tidak tercantum pada laporan yang dipakai untuk mengurutkan (tanpa nilai)"
        return ("tidak tercantum pada baris rujukan yang boleh mengurutkan (tanpa nilai); "
                "disebut sebagai label saja: " + "; ".join(
                    f"“{o['report_skill']}” ({o['source']}; {o['label_only_because']})"
                    for o in labels[:3]))
    d = f.get("decided_by")
    if not d:                    # a value whose member was not stored (never since v1.1)
        return (f"tercantum; nilai {f['lift']:.2f} (keterampilan penyusun yang menentukannya "
                f"tidak tercatat pada profil ini)")
    how = MATCH_LABEL.get(d.get("match"), d.get("match", ""))
    via = f" ({d['via']})" if d.get("via") else ""
    mean = f.get("aggregation") == "prevalence_weighted_mean"
    return (f"tercantum sebagai “{d['report_skill']}” ({d['source']}), melalui “{d['member']}” "
            f"yang disebut {d['share']:.0%} lowongan kompetensi ini"
            + (f" ({d['n_postings']} lowongan)" if d.get("n_postings") is not None else "")
            + f"; cara cocok: {how}{via}; nilai {f['lift']:.2f}"
            + (" (rerata berbobot prevalensi atas semua keterampilan penyusun; yang disebut "
               "di sini penyumbang terbesarnya)" if mean else "")
            + ("" if d.get("row_checked") else " (draf, belum diperiksa terhadap laporan)"))


def future_rows(rec: dict, rows: dict | None = None) -> list[dict]:
    """The basis of signal 3 as a table: every matched member skill with its source.
    `rows`: the reference rows the profile carries (`profile["future"]["rows"]`); a row's
    note is shown beside the member, so a doubt about the row is in front of the reader."""
    f = rec.get("future") or {}
    rows = rows or {}

    def takes_part(e: dict) -> str:
        if "counts" in e:
            counts = e["counts"]
        else:                              # a side file written before v1.1
            counts = e["orders"] and e["above_floor"]
        if counts:
            return "ya"
        if not e["orders"]:
            return f"tidak: {e['label_only_because']}"
        return "tidak: di bawah ambang (pangsa atau jumlah lowongan)"

    out = [{"Keterampilan penyusun": e["member"],
            "Lowongan": e.get("n_postings"),
            "Pangsa lowongan kompetensi": f"{e['share']:.0%}",
            "Keterampilan pada laporan": e["report_skill"], "Sumber": e["source"],
            "Cara cocok": MATCH_LABEL.get(e["match"], e["match"])
            + (f" ({e['via']})" if e.get("via") else ""),
            "Ikut mengurutkan": takes_part(e),
            "Baris sudah diperiksa terhadap laporan": "ya" if e.get("row_checked") else "belum",
            "Catatan baris rujukan": (rows.get(e.get("row_id")) or {}).get("note", "")}
           for e in f.get("basis") or []]
    if not any(r["Catatan baris rujukan"] for r in out):
        for r in out:
            del r["Catatan baris rujukan"]
    return out


def future_figures_text(rec: dict) -> str:
    """The figures behind signal 3, each under the name of what it is."""
    f = rec.get("future") or {}
    parts = []
    if f.get("max") is not None:
        parts.append(f"Nilai tertinggi di antara keterampilan penyusun yang memenuhi ambang: "
                     f"{f['max']:.2f}")
    if "mean_over_listed_members" in f:
        diluted, listed = f.get("prevalence_weighted_mean"), f["mean_over_listed_members"]
    else:        # written before v1.1: the figure of that name was the mean over the listed
        diluted, listed = None, f.get("prevalence_weighted_mean")
    if diluted is not None:
        parts.append(f"rerata berbobot prevalensi atas SEMUA keterampilan penyusun (yang tidak "
                     f"tercantum menyumbang nol): {diluted:.2f}")
    if listed is not None:
        parts.append(f"rerata hanya atas keterampilan yang tercantum: {listed:.2f}")
    if f.get("coverage") is not None and parts:
        parts.append(f"pangsa lowongan kompetensi ini yang menyebut keterampilan yang "
                     f"tercantum: {f['coverage']:.0%}")
    if "rank_v2" in rec and parts:
        parts.append(f"peringkat prioritas v2: {rec['rank_v2']}")
    return ("; ".join(parts) + ".") if parts else ""


def persistence_text(rec: dict) -> str:
    """The three-part persistence weight with the future relevance as its prior part: a
    reported quantity, never an order. "" when the profile has none for this competency."""
    p = (rec.get("future") or {}).get("persistence")
    if not p:
        return ""
    a = p["parts"]
    run = p.get("weight_of_the_run")
    return (f"Bobot persistensi tiga bagian (dilaporkan, tidak mengurutkan): "
            f"{a['prevalence']:.2f} dari permintaan terkini, ditambah {a['trend']:.2f} dari arah "
            f"di korpus, ditambah {a['prior']:.2f} dari prior eksternal"
            + ("" if p.get("prior") is not None else
               " (tidak tercantum pada laporan, sehingga tanpa bagian prior)")
            + f", sehingga berjumlah {p['weight_with_the_prior']:.2f}"
            + (f". Bobot yang tercatat pada run dan dipakai oleh urutan pertama adalah "
               f"{run:.2f} (di sana bagian prior bernilai tetap dan sama untuk semua kompetensi)"
               if run is not None else "")
            + ".")


def future_value_text(rec: dict) -> str:
    """For the list: the value, or a dash for a competency no report lists."""
    lift = (rec.get("future") or {}).get("lift")
    return f"{lift:.2f}" if lift is not None else "—"


# Marks the formulation puts beside a statement (competency.formulate). They
# change no status: the researcher decided on 2026-11-21 to mark such
# competencies, not to leave them out.
MARK_LABEL = {"bukan_pekerjaan": "Mungkin bukan pekerjaan", "keluarga_campuran": "Kelompok campuran",
              "kalimat_berulang": "Kalimat berulang", "terlalu_umum": "Terlalu umum",
              "fragmen": "Frasa terpotong",
              "pernyataan_sama": "Pernyataan sama dengan yang lain"}


# Marks that keep a statement out of the default list: it is no competency statement
# yet (the researcher on draft 8, 2026-11-21: "kurang tepat disebut sebagai competency
# statement. Too broad"). Shown on request; a mixed group stays visible, marked.
HIDDEN_MARKS = {"terlalu_umum", "bukan_pekerjaan", "kalimat_berulang"}


def rec_flags(rec: dict) -> list[str]:
    """A recommendation's marks: the profile's own list (every competency, since
    2026-11-21), or, in an older profile, those of its formulated statement."""
    if "flags" in rec:
        return list(rec["flags"] or [])
    return list((rec.get("formulated") or {}).get("flags", []))


def hidden_by_marks(rec: dict) -> bool:
    return any(f.partition(":")[0].strip() in HIDDEN_MARKS for f in rec_flags(rec))


def mark_keys(rec: dict) -> set[str]:
    return {f.partition(":")[0].strip() for f in rec_flags(rec)}


GENERAL_DUTY_BLOCKER = "statement_too_general"


def general_duties(recs: list[dict]) -> list[dict]:
    """The general duties the postings ask for, kept to be elaborated into competencies
    by the experts, never dropped (the researcher, 2026-11-21: "kompetensi yang penting
    tidak boleh dibuang"): those held back from the review candidates only for being too
    general (the researcher, 2026-11-23: "move them out"), and review candidates whose
    statement is marked too general. Not what is marked "not work" or "repeated
    sentence". Most demanded first."""
    def held_back(r):
        return (r.get("contract") or {}).get("blockers") == [GENERAL_DUTY_BLOCKER]
    out = [r for r in recs
           if (held_back(r) or ((r.get("contract") or {}).get("status") != "eksploratif"
                                and "terlalu_umum" in mark_keys(r)))
           and not mark_keys(r) & {"bukan_pekerjaan", "kalimat_berulang"}]
    return sorted(out, key=lambda r: (-r["n_postings"], r.get("rank", 0)))


def frequent_phrases(rec: dict, n: int = 4) -> list[str]:
    """The phrases of a recommendation's evidence that the most postings use: what
    the postings say, often more specifically than a general statement does."""
    members = (rec.get("evidence") or {}).get("members", [])
    return [m["text"] for m in sorted(members, key=lambda m: -m.get("n_postings", 0))[:n]]


def flag_text(flag: str) -> str:
    """'bukan_pekerjaan: slogan perusahaan' -> 'Mungkin bukan pekerjaan: slogan perusahaan'."""
    key, _, rest = flag.partition(":")
    label = MARK_LABEL.get(key.strip())
    if not label:
        return flag
    return f"{label}: {rest.strip()}" if rest.strip() else label


# What a reader is told for each reason that keeps a competency "eksploratif"
# (competency.contract.decide). Display only: the stored codes are unchanged, and an
# unknown code is shown as it is.
BLOCKER_LABEL = {
    "group_status": "kelompok buktinya belum berstatus sahih (status: {})",
    "postings": "diminta oleh kurang dari {} lowongan",
    "statement_is_a_fragment": "frasanya terpotong sebelum objeknya, sehingga tidak "
                               "menyebut pekerjaan",
    "statement_names_no_work": "pernyataannya tidak menyebut pekerjaan",
    "statement_too_general": "pernyataannya terlalu umum (tugas umum yang perlu dirinci)",
    "grounding": "keterpautan pernyataan pada bukti di bawah {}",
    "statement_evidence_filter_failed": "pernyataannya tidak lolos penyaring bukti dari "
                                        "penulis pernyataan",
    "okupasi_mapping_not_run": "pemetaan okupasi belum dijalankan",
    "okupasi_unmapped": "belum terpetakan ke okupasi mana pun"}


def blocker_text(code: str) -> str:
    """'postings<5' -> 'diminta oleh kurang dari 5 lowongan'; an unknown code as it is."""
    key, value = code, ""
    for sep in ("<", "="):
        if sep in code:
            key, _, value = code.partition(sep)
            break
    label = BLOCKER_LABEL.get(key)
    if not label:
        return code
    return label.format(code_text(value)) if "{}" in label else label


def mark_labels(rec: dict) -> list[str]:
    """The short names of a recommendation's marks, for the list."""
    out: list[str] = []
    for flag in rec_flags(rec):
        label = MARK_LABEL.get(flag.partition(":")[0].strip())
        if label and label not in out:
            out.append(label)
    return out


STRATUM_LABEL = {"indonesia": "Indonesia", "asean": "ASEAN lain", "oecd": "OECD"}


def stratum_text(rec: dict) -> str:
    """Demand per country group, each a share of THAT group's postings (the researcher,
    2026-12-03: separate Indonesian figures, no minimum). "" for a profile without them."""
    by = rec.get("by_stratum") or {}
    parts = []
    for key, label in STRATUM_LABEL.items():
        d = by.get(key)
        if d is None:
            continue
        ci = d.get("ci95") or [0.0, 0.0]
        parts.append(f"{label}: {d['n_postings']} lowongan ({d['share']:.1%} dari lowongan "
                     f"{label}; selang kepercayaan 95%: {ci[0]:.1%}–{ci[1]:.1%})")
    return " · ".join(parts)


def okupasi_text(rec: dict, n: int = 3) -> str:
    """The nearest okupasi, each labelled as official or community-defined (the
    researcher, 2026-12-03: a community okupasi counts, "but label them as such")."""
    return "; ".join(
        f"{o.get('occupation_en') or ''} ({'resmi' if o.get('is_official') else 'komunitas'})"
        for o in (rec.get("okupasi") or [])[:n])


# ---- the official references of the coverage audit: one column, one detail, one chart each
REFERENCE_LABEL = {"SKKNI": "SKKNI",
                   "SPEKTRUM_CP": "Spektrum Keahlian · Capaian Pembelajaran (CP)"}
REFERENCE_SHORT = {"SKKNI": "SKKNI", "SPEKTRUM_CP": "Spektrum/CP"}
PROPOSAL_NOTE = "usulan, belum divalidasi ahli"
UNVERIFIED_NOTE = "rujukan belum diperiksa peneliti"
CP_REFERENCE = "SPEKTRUM_CP"
ONLY_TITLE_COLUMN = "Hanya melalui judul atau bagian tanpa kata kerja"
MATCHED_ON_LABEL = {"judul elemen": "judul elemen", "kalimat capaian": "kalimat capaian",
                    "deskripsi elemen": "deskripsi elemen"}
SEEN_NOTE = ("Elemen yang tidak dijangkau kompetensi mana pun ditandai \"tidak terlihat pada "
             "lowongan\". Itu bukan tanda elemen tersebut usang: lowongan jarang menyebut hal "
             "dasar yang dianggap sudah dimiliki setiap pelamar, dan penilaian atas capaian "
             "pembelajaran nasional adalah wewenang ahli, bukan wewenang sistem ini.")


def official_references(profile: dict) -> list[dict]:
    """The official references this profile carries a coverage status for, SKKNI first:
    [{"name", "label", "short", "edition", "verified", "note"}]. A profile published before
    the second reference existed names none: SKKNI is then read from its records."""
    recs = profile.get("recommendations") or []
    listed = {r.get("name"): r for r in (profile.get("method") or {}).get("references") or []}
    names = list(listed) or (["SKKNI"] if any(
        ((r.get("coverage") or {}).get("SKKNI") or {}).get("proposed") for r in recs) else [])
    out = []
    for name in names:
        if not any(((r.get("coverage") or {}).get(name) or {}).get("proposed") for r in recs):
            continue
        ref = listed.get(name) or {}
        unverified = "verified" in ref and not ref["verified"]
        out.append({"name": name, "label": REFERENCE_LABEL.get(name, name),
                    "short": REFERENCE_SHORT.get(name, name), "edition": ref.get("edition", ""),
                    "verified": not unverified,
                    "note": PROPOSAL_NOTE + ("; " + UNVERIFIED_NOTE if unverified else "")})
    return out


def coverage_label(rec: dict, name: str) -> str:
    """The proposed status of one recommendation against one reference, '' when none."""
    return COVERAGE_LABEL.get(((rec.get("coverage") or {}).get(name) or {}).get("proposed", ""), "")


def coverage_columns(rec: dict, references: list[dict]) -> dict:
    """One list column per official reference."""
    return {f"Cakupan {ref['short']} (usulan)": coverage_label(rec, ref["name"])
            for ref in references}


def coverage_matches(rec: dict, name: str) -> list[dict]:
    """The nearest units of one reference, as table rows. For a CP element: its fase, the
    part that matched and the page of the document."""
    rows = []
    for m in ((rec.get("coverage") or {}).get(name) or {}).get("matches") or []:
        row = {"Unit rujukan": m["title"], "Kemiripan": m["similarity"]}
        if m.get("fase"):
            row["Fase"] = m["fase"]
            row["Mata pelajaran"] = m.get("group", "")
        if m.get("matched_text"):
            row["Bagian yang cocok"] = m["matched_text"]
            row["Jenis bagian"] = MATCHED_ON_LABEL.get(m.get("matched_on"), m.get("matched_on", ""))
        if "states_capability" in m:
            # capability-part-v1: only a part that states a capability can give "tercakup
            # jelas" or place a competency
            row["Bagian menyatakan kemampuan"] = ("ya" if m["states_capability"] else
                                                  "tidak (judul atau tanpa kata kerja)")
        if m.get("pages"):
            row["Halaman dokumen"] = ", ".join(str(p) for p in m["pages"])
        rows.append(row)
    return rows


def placement_text(rec: dict, name: str = CP_REFERENCE) -> str:
    """Where the nearest CP element places a recommendation ('' when the profile has none).
    Since reference-coverage-v2 the placement rests on a part of the outcome that states a
    capability, and the line names that element."""
    place = ((rec.get("coverage") or {}).get(name) or {}).get("placement")
    if not place:
        return ""
    if not place.get("code"):
        return ("tidak ditempatkan (tidak ada kalimat capaian yang menyatakan kemampuan dan "
                "cukup dekat dengan kompetensi ini)")
    via = (f" · lewat elemen \"{place['element']}\" (kemiripan {place['similarity']:.2f})"
           if place.get("element") and place.get("similarity") is not None else "")
    return f"{place['code']} {place['name']} · {place.get('level', '')}{via}"


def cp_map(profile: dict) -> dict | None:
    """The reference view of the CP coverage (per element), None when the profile has none."""
    block = (profile.get("reference_coverage") or {}).get(CP_REFERENCE)
    return block if block and block.get("elements") else None


def cp_map_rows(elements: list[dict], fase: list[str] | None = None,
                codes: list[str] | None = None, which: str = "working_list") -> list[dict]:
    """The elements as table rows, filtered by fase and by programme or konsentrasi code.
    `which`: "working_list" (the list experts are shown) or "all" (every competency)."""
    rows = []
    for e in elements:
        if fase and e["fase"] not in fase:
            continue
        if codes and e["spektrum_code"] not in codes:
            continue
        side = e[which]
        idn = ((side.get("by_stratum") or {}).get("indonesia") or {})
        row = {"Fase": e["fase"], "Mata pelajaran": e["subject"],
               "Elemen CP": f"{e['element_no']}. {e['element']}",
               "Pada lowongan": e["seen"],
               "Kompetensi yang menjangkau": side["n_competencies"],
               "Di antaranya tercakup jelas": side["tercakup_jelas"],
               "Di antaranya tercakup sebagian": side["tercakup_sebagian"]}
        if "n_postings" in side:
            row["Lowongan (gabungan)"] = side["n_postings"]
            if "share_of_postings" in side:
                row["Pangsa (gabungan)"] = f"{side['share_of_postings']:.1%}"
        if idn:
            row["Lowongan Indonesia"] = idn["n_postings"]
            row["Pangsa di Indonesia"] = f"{idn['share']:.1%}"
        only = side.get("only_title_or_verbless_part")
        if only is not None:
            # near only through the title or a part without a verb: a topic named, no
            # capability; counted apart, never in the figures before it
            row[ONLY_TITLE_COLUMN] = only["n_competencies"]
        row["Halaman dokumen"] = ", ".join(str(p) for p in e["pages"])
        rows.append(row)
    return rows


def level_code(rec: dict) -> str | None:
    """The filter value of a recommendation: its Bloom code, NO_LEVEL when its
    postings use no verb, None for a profile published before levels existed."""
    cog = rec.get("cognitive")
    if cog is None:
        return None
    return cog.get("code") or NO_LEVEL


def list_profiles() -> list[dict]:
    """Every published profile, releases first, newest version first."""
    out = []
    for kind in ("releases", "drafts"):
        folder = profiles_dir() / kind
        if folder.is_dir():
            for d in sorted(folder.iterdir(), reverse=True):
                if (d / "profile.json").is_file():
                    out.append({"kind": kind, "version": d.name, "path": d / "profile.json",
                                "label": f"{d.name}  ({'rilis' if kind == 'releases' else 'draf'})"})
    return out


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def list_runs() -> list[Path]:
    if not runs_dir().is_dir():
        return []
    return sorted((d for d in runs_dir().iterdir() if (d / "report.json").is_file()),
                  key=lambda d: d.stat().st_mtime, reverse=True)


def counts(rows, key) -> dict:
    out: dict = {}
    for r in rows:
        k = key(r)
        if k is not None and k != "":
            out[k] = out.get(k, 0) + 1
    return out


# ------------------------------------------------------------------ explanations
# "we do not want our pipeline too blackbox, so each result in the dashboard should have
# some view explanation feature as well" (the researcher, 2026-12-09). Every result a page
# shows (a number, a chart, a table) gets a small "Penjelasan" button beside it that says
# what is shown, how it is computed, which data and rule it comes from, and its limits.
# The text is written from the code and the documents that produce the result; it never
# claims more than the result is (an engineering run is not a finding).
EXPLAIN_PARTS = (("what", "Apa yang ditampilkan"), ("how", "Cara menghitungnya"),
                 ("source", "Sumber data dan aturan"), ("limits", "Batasan"))


def explain(st, entry: dict, *, label: str = "Penjelasan", key: str | None = None) -> None:
    """Draw the explanation of one result. `entry` has the keys of EXPLAIN_PARTS;
    "what", "how" and "source" are required, "limits" is optional."""
    missing = [k for k, _ in EXPLAIN_PARTS[:3] if not str(entry.get(k, "")).strip()]
    if missing:
        raise ValueError(f"explanation without {missing}")
    with st.popover(f"ⓘ {label}", key=key):
        for k, title in EXPLAIN_PARTS:
            if str(entry.get(k, "")).strip():
                st.markdown(f"**{title}.** {entry[k]}")
