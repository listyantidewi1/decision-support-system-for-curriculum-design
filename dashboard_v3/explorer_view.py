"""The "Jelajah data" page of the admin dashboard: explore the postings collected so far.

The researcher (2026-12-09): "a feature in the dashboard that let users explore our data,
including viewing the compositions (source wise, category wise, etc), the number, the
aggregate, and anything that might help them to understand our data (the raw and the
labelled ones)", and "each result in the dashboard should have some view explanation
feature as well". Every result on this page has a "Penjelasan" button (common.explain).

This page only reads:
  * the corpus profile written by `python -m governance.corpus_profile build`
    (one row per posting, no text);
  * the selected run's evidence table and report (the E0 extractor's labels);
  * ONE posting's text when a person asks for it, through the hold-back guard
    (governance.corpus_profile.posting_record).
It never reads the experts' annotations, starts nothing and writes nothing. It lives on
the admin page, which runs on this computer only: posting text and the extractor's
labels must not reach informants before their interviews or the annotators at all.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

from dashboard_v3 import common as C
from governance import corpus_profile as CP
from governance import warning_signs as WS

PAGE = "Jelajah data"
ALL = "Semua (tanpa saringan)"

OUTCOME_TEXT = {
    "lolos": "Lolos semua aturan",
    "duplikat_persis": "Duplikat: deskripsi sama persis",
    "duplikat_mirip": "Duplikat: deskripsi hampir sama",
    "bukan_domain_rpl": "Di luar bidang RPL",
    "bukan_lowongan": "Bukan lowongan kerja",
    "bahasa_di_luar_aturan": "Bahasa di luar aturan",
    "sumber_dikecualikan": "Sumber dikeluarkan oleh keputusan (SOURCE_AUDIT)",
    "metadata_atau_periode": "Metadata tidak lengkap atau di luar periode",
    "belum_diperiksa": "Belum diperiksa (terkumpul sesudah pemeriksaan terakhir)",
}
DOMAIN_TEXT = {
    "include_title": "Masuk: nama jabatan cocok dengan pola RPL",
    "include_function": "Masuk: deskripsi memuat cukup tanda kerja RPL",
    "include_boundary": "Masuk: jabatan perbatasan dengan cukup tanda kerja RPL",
    "exclude_title": "Keluar: nama jabatan di luar RPL dan tanda kerja RPL kurang",
    "exclude_boundary": "Keluar: jabatan perbatasan dengan tanda kerja RPL kurang",
    "exclude_no_signal": "Keluar: jabatan tidak cocok dan tanda kerja RPL kurang",
    "": "Tidak diperiksa (duplikat persis atau metadata tidak memenuhi)",
}
HOLDBACK_TEXT = {"development": "Boleh dibaca (masa pengembangan)",
                 "held_back": "Ditahan sampai dibuka Juli 2027",
                 "after_window": "Sesudah jendela tahan",
                 "between_development_and_window": "Di antara masa pengembangan dan jendela tahan"}
STRATUM_TEXT = {"indonesia": "Indonesia", "asean": "ASEAN (tanpa Indonesia)", "oecd": "OECD"}
TAG_TEXT = {"SH": "SKILL_HARD (keterampilan teknis)", "SS": "SKILL_SOFT (keterampilan nonteknis)",
            "KN": "KNOWLEDGE (pengetahuan)", "TT": "TOOL_TECHNOLOGY (alat dan teknologi)",
            "WB": "WORK_BEHAVIOR (perilaku kerja)"}
TAG_COLOR = {"SH": "#dbeafe", "SS": "#dcfce7", "KN": "#ede9fe", "TT": "#ffedd5", "WB": "#fce7f3"}

# The dimensions a person can count by: column, label, what the field is.
DIMS = {
    "site": ("Portal sumber", "Papan lowongan tempat lowongan itu dikumpulkan (misalnya indeed, "
             "jobstreet, glints). Sumber yang dipakai ditetapkan dalam audit sumber "
             "(docs/corpus/SOURCE_AUDIT.md, keputusan K1 sampai K12)."),
    "stratum": ("Strata wilayah", "Kelompok wilayah penelitian: Indonesia, ASEAN tanpa Indonesia, "
                "dan OECD (proposal 3.4.1). Ditetapkan oleh pengaturan pengumpulan, bukan oleh isi "
                "lowongan."),
    "country_iso": ("Negara", "Kode negara (ISO) dari pengaturan pencarian pada saat "
                    "pengumpulan."),
    "query_family": ("Kategori pencarian", "Keluarga kata kunci yang dipakai untuk menemukan "
                     "lowongan (misalnya software_developer, web_developer, qa_tester). "
                     "Keluarga yang namanya berakhiran _english_roles dan _akkasi_roles adalah "
                     "daftar kata kunci batch awal. Kategori ini menunjukkan cara lowongan ditemukan, bukan hasil "
                     "pengelompokan isi lowongan."),
    "query_term": ("Kata kunci pencarian", "Kata kunci persis yang mengembalikan lowongan itu "
                   "pada penampakan pertamanya."),
    "tabel39_outcome": ("Hasil aturan Tabel 3.9", "Aturan pertama yang tidak dilolosi lowongan, "
                        "menurut urutan pemeriksaan tangga (lihat tab Saringan Tabel 3.9)."),
    "domain_status": ("Keputusan bidang RPL", "Keputusan aturan bidang (governance/rules.py) "
                      "berdasarkan nama jabatan dan tanda kerja RPL dalam deskripsi."),
    "language": ("Bahasa (deteksi otomatis)", "Bahasa deskripsi menurut pendeteksi bahasa "
                 "(langdetect). Deteksi hanya dijalankan pada lowongan yang lolos aturan bidang; "
                 "yang lain tercatat skipped."),
    "pool_language": ("Bahasa lowongan dalam kumpulan kalimat", "Bahasa lowongan sebagaimana "
                      "dicatat pada kumpulan kalimat (hanya untuk lowongan yang masuk kumpulan "
                      "itu)."),
    "job_type": ("Jenis pekerjaan", "Jenis kontrak sebagaimana ditulis portal (fulltime, "
                 "contract, internship, dan sebagainya). Kosong bila portal tidak "
                 "mencantumkannya."),
    "is_remote": ("Kerja jarak jauh", "Tanda kerja jarak jauh dari portal (True atau False). "
                  "Kosong bila portal tidak mencantumkannya."),
    "month_posted": ("Bulan tayang", "Bulan tanggal tayang sebagaimana ditulis portal."),
    "month_collected": ("Bulan dikumpulkan", "Bulan ketika lowongan itu pertama kali "
                        "dikumpulkan."),
    "first_batch": ("Batch pengumpulan", f"Batch tempat lowongan itu pertama kali tersimpan "
                    f"({CP.SOURCES['batch']})."),
    "employer_known": ("Nama perusahaan tercantum", "Apakah portal mencantumkan nama "
                       "perusahaan. Nama perusahaannya sendiri tidak ditampilkan di halaman "
                       "ini."),
    "salary_given": ("Gaji tercantum", "Apakah portal mencantumkan angka gaji."),
    "desc_band": ("Panjang deskripsi", "Panjang teks deskripsi dalam karakter, dikelompokkan. "
                  "Teks lowongan yang ditahan tidak diukur."),
    "ws_summary": ("Tanda peringatan", f"Tanda peringatan ({WS.VERSION}) yang ditemukan pada "
                   "lowongan. Hanya penanda: tidak ada lowongan yang dibuang karenanya."),
    CP.WINDOW_COLUMN: ("Status jendela tahan", "Status menurut aturan tahan-sementara "
                       f"{CP.WINDOW_RULE}. Judul lowongan yang ditahan dikosongkan."),
}

# One explanation per result shown on this page.
EXPLAIN = {
    "ringkasan": {
        "what": "Angka pokok tentang lowongan yang terkumpul sejauh ini.",
        "how": "«Lowongan unik» menghitung setiap rekaman sumber satu kali walaupun "
               "terkumpul lebih dari sekali. «Penampakan» menghitung setiap kali sebuah "
               "lowongan terkumpul, termasuk pengumpulan ulang. «Lolos Tabel 3.9» adalah "
               "lowongan unik yang lolos semua aturan pada pemeriksaan tangga terakhir. "
               "«Kalimat» adalah jumlah kalimat dalam kumpulan kalimat yang dibaca rantai "
               "kompetensi.",
        "source": f"{CP.SOURCES['sightings']}, berkas record_flags dan "
                  "governance_ladder terakhir di results/corpus_audits (governance.ladder, "
                  "versi aturannya tercatat di berkas itu), dan kumpulan kalimat yang dibaca melalui penjaga "
                  f"jendela tahan ({CP.WINDOW_RULE}). Ringkasan disusun oleh "
                  "python -m governance.corpus_profile build (corpus-profile-v1).",
        "limits": "Lowongan yang terkumpul sesudah pemeriksaan tangga terakhir tercatat "
                  "«belum diperiksa» dan tidak dihitung lolos sampai governance.ladder "
                  "dijalankan lagi. Korpus penelitian masih dikumpulkan, jadi angka ini bukan "
                  "angka akhir.",
    },
    "target": {
        "what": "Jumlah lowongan unik yang lolos Tabel 3.9 per strata, dibandingkan dengan "
                "target korpus.",
        "how": "Lowongan lolos dihitung per strata. Persentase adalah jumlah lolos dibagi "
               "target.",
        "source": "Target dari proposal 3.4.1: Indonesia 10.000 sampai 20.000 lowongan unik "
                  "(10.000 sebagai batas bawah), sekurang-kurangnya 5.000 dari ASEAN tanpa "
                  "Indonesia dan 5.000 dari negara OECD yang lolos gerbang cakupan.",
        "limits": "Target hanya ditampilkan sebagai pembanding; tidak ada keputusan otomatis "
                  "yang bergantung padanya.",
    },
    "gerbang": {
        "what": "Gerbang cakupan per negara: apakah sebuah negara memiliki cukup lowongan "
                "lolos untuk disertakan dalam klaim perbandingan.",
        "how": "Lowongan lolos dihitung per negara dan dibandingkan dengan batas minimum.",
        "source": "governance.ladder, nilai min_unique_eligible_per_country pada "
                  "governance/configs/ (aturan Tabel 3.9, berversi); proposal 3.4.1 (coverage gate).",
        "limits": "Negara yang tidak lolos tetap dicatat dalam laporan akuisisi, tetapi tidak "
                  "dimasukkan dalam klaim perbandingan utama.",
    },
    "komposisi": {
        "what": "Jumlah lowongan menurut satu ciri (dimensi) yang Anda pilih.",
        "how": "Setiap lowongan unik dihitung sekali pada nilai cirinya, setelah saringan "
               "cakupan dan saringan strata, portal, serta negara diterapkan. Persentase "
               "dihitung terhadap jumlah lowongan yang tersisa setelah saringan. Nilai yang "
               "kosong ditampilkan sebagai «(kosong)».",
        "source": "Ringkasan korpus (DATA/corpus_profile/postings.parquet). Ciri diambil dari "
                  "penampakan pertama setiap lowongan; keterangan setiap ciri tertulis di bawah "
                  "pilihan dimensi.",
        "limits": "Komposisi menggambarkan lowongan yang terkumpul, bukan pasar kerja "
                  "seluruhnya: portal, kata kunci, dan negara yang dipilih membentuk komposisi "
                  "ini (proposal 3.4: lowongan daring adalah representasi parsial pasar kerja).",
    },
    "silang": {
        "what": "Tabulasi silang dua ciri: berapa lowongan untuk setiap pasangan nilai.",
        "how": "Lowongan dihitung pada setiap pasangan nilai. Bila «persen per baris» dipilih, "
               "setiap baris dibagi jumlah baris itu.",
        "source": "Ringkasan korpus (DATA/corpus_profile/postings.parquet).",
        "limits": "Hanya 25 nilai terbanyak dari setiap ciri yang ditampilkan; nilai lain "
                  "digabung sebagai «lainnya».",
    },
    "tangga": {
        "what": "Tangga penyebut (Gambar 3.7): berapa rekaman tersisa setelah setiap tahap "
                "aturan Tabel 3.9.",
        "how": "N_raw menghitung semua penampakan. N_valid_metadata menyisakan yang memiliki "
               "metadata inti dan berada dalam periode. N_unique_exact menyisakan satu "
               "penampakan (yang paling awal) per rekaman. N_unique_near_exact membuang "
               "deskripsi yang sama persis setelah dinormalkan. N_unique membuang deskripsi "
               "yang hampir sama (MinHash, ambang 0,85). N_domain menyisakan lowongan bidang "
               "RPL yang benar-benar lowongan. N_eligible menyisakan bahasa yang diizinkan.",
        "source": "governance/ladder.py dengan aturan governance/configs/ (aturan Tabel 3.9, berversi); "
                  "angka disalin dari berkas governance_ladder terakhir.",
        "limits": "Duplikat tidak dihapus: relasinya disimpan dan hanya satu wakil yang masuk "
                  "penyebut (Tabel 3.9, baris Duplikasi).",
    },
    "hasil39": {
        "what": "Untuk setiap nilai ciri yang dipilih: berapa lowongan lolos dan pada aturan "
                "mana yang lain berhenti.",
        "how": "Setiap lowongan diberi satu hasil, yaitu aturan pertama yang tidak dilolosinya "
               "dalam urutan tangga: duplikat persis, duplikat mirip, bidang RPL, isi "
               "lowongan, lalu bahasa. «Persen lolos» adalah lowongan lolos dibagi semua "
               "lowongan pada nilai itu.",
        "source": "record_flags terakhir (governance.ladder) yang digabungkan per lowongan oleh "
                  "governance.corpus_profile.",
        "limits": "Lowongan dengan metadata tidak lengkap atau di luar periode tidak memiliki "
                  "baris record_flags, sehingga semuanya tercatat sebagai satu hasil.",
    },
    "domain": {
        "what": "Keputusan aturan bidang RPL untuk lowongan unik.",
        "how": "Aturan bidang mengutamakan fungsi kerja daripada nama jabatan: jabatan yang "
               "cocok dengan pola RPL masuk; jabatan perbatasan (data, AI/ML, keamanan siber, "
               "cloud) masuk hanya bila deskripsinya memuat sekurang-kurangnya 2 tanda kerja "
               "pengembangan perangkat lunak yang berbeda; jabatan lain masuk bila deskripsinya "
               "memuat sekurang-kurangnya 2 tanda itu; jabatan yang cocok dengan pola di luar "
               "RPL keluar bila tandanya kurang.",
        "source": "governance/rules.py (apply_rules) dan pola pada "
                  "governance/configs/ (aturan Tabel 3.9, berversi); catatan di bawah Tabel 3.9 proposal "
                  "(fungsi di atas nama jabatan).",
        "limits": "Pola ditulis dengan tangan dan belum diukur terhadap penilaian manusia; "
                  "sebagian lowongan RPL yang ditulis dengan istilah tak lazim dapat terlewat.",
    },
    "bulan_tayang": {
        "what": "Jumlah lowongan per bulan tayang, per strata.",
        "how": "Bulan diambil dari tanggal tayang sebagaimana ditulis portal (tanpa "
               "konversi zona waktu). Lowongan tanpa tanggal yang dapat dibaca tidak "
               "dihitung pada grafik ini.",
        "source": f"{CP.SOURCES['dates'][0].upper()}{CP.SOURCES['dates'][1:]}.",
        "limits": "Sebagian portal hanya menampilkan lowongan yang masih aktif, jadi bulan-bulan "
                  "lama cenderung lebih sedikit. Ini ciri cara pengumpulan, bukan tanda "
                  "permintaan yang naik.",
    },
    "bulan_kumpul": {
        "what": "Jumlah lowongan per bulan ketika pertama kali dikumpulkan.",
        "how": "Bulan dari waktu penampakan pertama setiap lowongan.",
        "source": f"{CP.SOURCES['collected']}.",
        "limits": "Pengumpulan mengikuti jadwal bulanan dan batas sesi (configs/"
                  "monthly_roster.json), jadi lonjakan menunjukkan putaran pengumpulan, bukan "
                  "perubahan pasar.",
    },
    "tahan": {
        "what": "Status setiap lowongan menurut aturan tahan-sementara.",
        "how": "Lowongan bertanggal 1 Januari sampai 30 Juni 2027 ditahan dari setiap pembacaan "
               "pengembangan sampai dibuka satu kali pada Juli 2027. Lowongan tanpa tanggal "
               "dinilai dari tanggal pengumpulannya.",
        "source": f"{CP.SOURCES['window_code']}.",
        "limits": "Pengumpulan tetap menghitung lowongan yang ditahan; hanya teksnya yang tidak "
                  "boleh dibaca. Halaman ini menolak menampilkan teks lowongan yang ditahan.",
    },
    "zona": {
        "what": "Penyaring kalimat run ini: berapa kalimat dipertahankan sebagai kalimat tugas "
                "atau persyaratan dan berapa dibuang.",
        "how": "Kalimat di bawah judul bagian diberi label lemah (tugas, persyaratan, "
               "perusahaan, tunjangan, administrasi); sebuah pengklasifikasi kecil (tf-idf dan "
               "regresi logistik) dilatih dari label itu, dan kalimat perusahaan, tunjangan, "
               "serta hukum dibuang sebelum apa pun dihitung. Aturan isi juga membuang teks "
               "pemberi kerja dan administrasi tanpa judul.",
        "source": "governance/zoning.py; angka dari bagian zone_filter pada report.json run "
                  "yang dipilih.",
        "limits": "Penyaring ini belum divalidasi: ambang potongnya berasal dari pembacaan "
                  "pengembang atas 64 kalimat, dan angka kesesuaiannya dengan label lemah bukan "
                  "akurasi.",
    },
    "tag": {
        "what": "Jumlah label yang diberikan ekstraktor untuk setiap tag, dan berapa lowongan "
                "memiliki sekurang-kurangnya satu label tag itu.",
        "how": "Setiap span yang ditandai ekstraktor dihitung sekali. «Lowongan» menghitung "
               "lowongan berbeda yang memiliki sekurang-kurangnya satu span tag itu.",
        "source": "Berkas evidence.parquet run yang dipilih (DATA/competency/runs/<run>), "
                  "dihasilkan ekstraktor E0 (aturan dan leksikon) pada rantai "
                  "competency.pipeline.",
        "limits": "Ini label mesin, bukan anotasi ahli, dan ketepatannya belum diukur: belum ada "
                  "data acuan. Leksikon E0 ditulis dengan sebagian contoh pedoman dalam "
                  "pandangan, jadi kesan ketepatannya cenderung terlalu baik.",
    },
    "istilah": {
        "what": "Istilah yang paling sering ditandai ekstraktor untuk tag yang dipilih.",
        "how": "Span dikelompokkan menurut bentuk kuncinya (kolom key: teks yang dinormalkan). "
               "«Span» menghitung kemunculan; «Lowongan» menghitung lowongan berbeda; «Persen "
               "lowongan» adalah lowongan dibagi semua lowongan dalam saringan yang memiliki "
               "label apa pun.",
        "source": "evidence.parquet run yang dipilih, digabungkan dengan ringkasan korpus untuk "
                  "saringan strata dan portal.",
        "limits": "Satu lowongan yang diunggah berulang dengan templat sama dapat menaikkan "
                  "hitungan span; hitungan lowongan lebih tahan terhadap hal itu. Label belum "
                  "diukur ketepatannya.",
    },
    "contoh": {
        "what": "Contoh kalimat tempat istilah yang dipilih ditandai, dengan semua label "
                "ekstraktor pada kalimat itu.",
        "how": "Sampai 15 kalimat diambil dari evidence.parquet untuk istilah itu, diurutkan "
               "menurut kode kalimat. Warna dan kode di belakang setiap span menunjukkan tagnya.",
        "source": "evidence.parquet run yang dipilih (kolom sentence_text, start, end, tag).",
        "limits": "Bila dua span bertumpang tindih, hanya span yang lebih awal dan lebih panjang "
                  "yang diwarnai; semua span tetap tercantum pada tabel «Semua span».",
    },
    "tanda_ringkas": {
        "what": "Berapa lowongan yang memiliki setiap tanda peringatan, menurut strata.",
        "how": "Setiap lowongan yang teksnya boleh dibaca diperiksa dengan empat aturan: kolom "
               "perusahaan kosong atau berisi nama pengganti («Private Advertiser», «Confidential», "
               "«klien» tanpa nama); alamat surel di domain surel pribadi (gmail.com, yahoo, "
               "proton, dan sebagainya); lamaran lewat tautan WhatsApp atau Telegram, nomor ponsel "
               "Indonesia, atau aplikasi pesan yang disebut di samping kata melamar; dan permintaan "
               "membayar biaya atau jaminan dalam kalimat yang tidak menyangkalnya. Persen dihitung "
               "dari lowongan yang diperiksa dalam saringan Anda.",
        "source": f"governance/warning_signs.py ({WS.VERSION}); kolom ws_* pada ringkasan korpus "
                  "(python -m governance.corpus_profile build).",
        "limits": "Penanda, bukan putusan: perusahaan kecil yang asli pun dapat memakai surel pribadi "
                  "atau nomor ponsel. Daftar kata adalah nilai awal pengembang dari satu kali "
                  "penelusuran data, dalam bahasa Indonesia dan Inggris saja. Ketepatan setiap tanda "
                  "belum diukur; pemeriksaan manual yang didaftarkan akan mengukurnya.",
    },
    "tanda_portal": {
        "what": "Tanda peringatan menurut portal sumber.",
        "how": "Lowongan yang diperiksa dikelompokkan menurut portal; setiap kolom menghitung "
               "lowongan dengan tanda itu, dan «Persen bertanda» adalah porsi lowongan portal itu "
               "yang memiliki sedikitnya satu tanda.",
        "source": f"Kolom ws_* dan site pada ringkasan korpus ({WS.VERSION}).",
        "limits": "Portal berbeda dalam isi kolomnya: sebagian portal tidak pernah mengisi kolom "
                  "perusahaan atau surel, sehingga perbedaan antarportal sebagian adalah perbedaan "
                  "cara portal menampilkan data, bukan perbedaan kejujuran lowongan.",
    },
    "tanda_lowongan": {
        "what": "Tanda peringatan pada satu lowongan, dengan potongan teks yang memicunya.",
        "how": "Aturan yang sama dengan tab «Tanda peringatan», dijalankan pada lowongan ini saja. "
               "Alamat surel, angka telepon, dan nama perusahaan disamarkan.",
        "source": f"governance.corpus_profile.posting_warning_signs dan {WS.VERSION}.",
        "limits": "Tanda bukan bukti lowongan palsu. Nama perusahaan dan alamat surel dibaca untuk "
                  "memutuskan dua tanda, tetapi tidak pernah ditampilkan.",
    },
    "daftar": {
        "what": "Daftar lowongan yang cocok dengan saringan Anda.",
        "how": "Saringan diterapkan pada ringkasan korpus; paling banyak 300 lowongan pertama "
               "(diurutkan menurut tanggal tayang terbaru) ditampilkan.",
        "source": "Ringkasan korpus (DATA/corpus_profile/postings.parquet).",
        "limits": "Nama perusahaan, tautan, dan alamat surel tidak ditampilkan. Judul lowongan "
                  "yang ditahan oleh aturan jendela tahan dikosongkan dan tertulis «(judul "
                  "ditahan)».",
    },
    "teks": {
        "what": "Teks asli satu lowongan dan ciri-cirinya.",
        "how": f"Teks dibaca dari {CP.SOURCES['text']} setelah "
               "diperiksa penjaga jendela tahan. «Teks bersih» hanya menghapus tag HTML dan "
               "mengubah kode karakter HTML agar mudah dibaca; «Apa adanya» menampilkan teks "
               "persis seperti tersimpan. Teks yang tersimpan tidak pernah diubah.",
        "source": f"governance.corpus_profile.posting_record dan {CP.SOURCES['window_code']}.",
        "limits": "Teks yang ditahan tidak ditampilkan. Nama perusahaan, tautan, dan alamat "
                  "surel sengaja dihilangkan; teks deskripsinya sendiri bisa saja menyebut nama "
                  "perusahaan.",
    },
    "label_lowongan": {
        "what": "Label ekstraktor pada kalimat-kalimat lowongan ini.",
        "how": "Semua span evidence.parquet run yang dipilih untuk lowongan ini, per kalimat.",
        "source": "evidence.parquet run yang dipilih.",
        "limits": "Hanya kalimat yang lolos penyaring kalimat dan yang memiliki label yang "
                  "tampil. Lowongan di luar kumpulan kalimat tidak memiliki label.",
    },
}


def _exp(st, name: str) -> None:
    C.explain(st, EXPLAIN[name], key=f"explain::{name}")


def _ws_summary(r) -> str:
    if not bool(r.ws_checked):
        return "tidak diperiksa (teks ditahan)"
    found = [WS.SIGN_TEXT[s] for s in WS.SIGNS if bool(getattr(r, f"ws_{s}"))]
    return " + ".join(found) if found else "tanpa tanda"


def _desc_band(n: int) -> str:
    if n < 0:
        return "ditahan (tidak diukur)"
    if n <= 0:
        return "0: tanpa deskripsi"
    if n < 500:
        return "1-499 karakter"
    if n < 2000:
        return "500-1.999 karakter"
    if n < 5000:
        return "2.000-4.999 karakter"
    return "5.000 karakter atau lebih"


def _value_text(dim: str, v) -> str:
    v = "" if v is None else str(v)
    if dim == "tabel39_outcome":
        return OUTCOME_TEXT.get(v, v)
    if dim == "domain_status":
        return DOMAIN_TEXT.get(v, v)
    if dim == CP.WINDOW_COLUMN:
        return HOLDBACK_TEXT.get(v, v)
    if dim == "stratum":
        return STRATUM_TEXT.get(v, v)
    if dim in ("employer_known", "salary_given"):
        return "ya" if v == "True" else "tidak"
    return v if v.strip() else "(kosong)"


def _load(st):
    """The profile and its manifest, cached by the file's modification time."""
    path = CP.PROFILE_DIR / "postings.parquet"
    if not path.is_file():
        return None, None

    @st.cache_resource(show_spinner="Membaca ringkasan korpus …")
    def _read(p: str, mtime: float):
        df = CP.load_postings(Path(p).parent)
        df["desc_band"] = [_desc_band(int(n)) for n in df["desc_chars"]]
        if "ws_n" in df:
            df["ws_summary"] = [_ws_summary(r) for r in df[
                ["ws_checked"] + [f"ws_{s}" for s in WS.SIGNS]].itertuples()]
        else:
            df["ws_summary"] = "belum dihitung (bangun ulang ringkasan korpus)"
        return df

    return _read(str(path), path.stat().st_mtime), CP.load_manifest()


def _filters(st, df, key: str, scope_default: int = 1):
    scope = st.radio("Cakupan", ["Semua lowongan yang terkumpul", "Hanya yang lolos Tabel 3.9",
                                 "Hanya yang masuk kumpulan kalimat"], index=scope_default,
                     horizontal=True, key=f"{key}::scope")
    if scope.startswith("Hanya yang lolos"):
        df = df[df["eligible"]]
    elif scope.startswith("Hanya yang masuk"):
        df = df[df["in_pool"]]
    with st.expander("Saring menurut strata, portal, atau negara"):
        c1, c2, c3 = st.columns(3)
        s = c1.multiselect("Strata", sorted(df["stratum"].unique()), key=f"{key}::st", placeholder=ALL,
                           format_func=lambda v: STRATUM_TEXT.get(v, v))
        p = c2.multiselect("Portal", sorted(df["site"].unique()), key=f"{key}::site", placeholder=ALL)
        n = c3.multiselect("Negara", sorted(df["country_iso"].unique()), key=f"{key}::cty", placeholder=ALL)
    if s:
        df = df[df["stratum"].isin(s)]
    if p:
        df = df[df["site"].isin(p)]
    if n:
        df = df[df["country_iso"].isin(n)]
    return df, scope


def _counts(df, dim: str, top: int = 30):
    import pandas as pd
    vals = df[dim].astype(str).map(lambda v: _value_text(dim, v))
    vc = vals.value_counts()
    if len(vc) > top:
        vc = pd.concat([vc.head(top), pd.Series({"lainnya": int(vc.iloc[top:].sum())})])
    total = int(len(df)) or 1
    return pd.DataFrame({"Nilai": vc.index, "Lowongan": vc.values.astype(int),
                         "Persen": (vc.values / total * 100).round(1)})


# ------------------------------------------------------------------ tabs
def _tab_summary(st, df, man):
    c = st.columns(4)
    c[0].metric("Lowongan unik", f"{len(df):,}")
    c[1].metric("Penampakan (termasuk terkumpul ulang)",
                f"{man['inputs']['registry']['n_sightings']:,}")
    c[2].metric("Lolos Tabel 3.9", f"{int(df['eligible'].sum()):,}")
    pool = man["inputs"].get("pool", {})
    c[3].metric("Kalimat dalam kumpulan kalimat",
                f"{pool.get('n_sentences', 0):,}" if pool.get("available") else "tidak ada")
    _exp(st, "ringkasan")

    st.markdown("#### Kemajuan terhadap target korpus")
    rows = []
    for s, target in man.get("targets", CP.TARGETS).items():
        sub = df[df["stratum"] == s]
        n_el = int(sub["eligible"].sum())
        rows.append({"Strata": STRATUM_TEXT.get(s, s), "Terkumpul (unik)": len(sub),
                     "Lolos Tabel 3.9": n_el, "Target minimum": target,
                     "Persen target": round(n_el / target * 100, 1),
                     "Keadaan": "tercapai" if n_el >= target else "belum tercapai"})
    st.dataframe(rows, hide_index=True, width="stretch")
    _exp(st, "target")

    gate = man.get("coverage_gate", {})
    if gate.get("per_country"):
        st.markdown(f"#### Gerbang cakupan per negara (minimum "
                    f"{gate.get('min_unique_eligible_per_country', 0):,} lowongan lolos)")
        st.dataframe([{"Negara": k, "Lowongan lolos": v["n_eligible"],
                       "Lolos gerbang": "ya" if v["passes_gate"] else "tidak"}
                      for k, v in gate["per_country"].items()], hide_index=True, width="stretch")
        _exp(st, "gerbang")


def _tab_composition(st, df):
    sub, _ = _filters(st, df, "komp")
    dims = list(DIMS)
    dim = st.selectbox("Hitung menurut", dims, format_func=lambda d: DIMS[d][0], key="komp::dim")
    st.caption(DIMS[dim][1])
    table = _counts(sub, dim)
    st.markdown(f"**{len(sub):,} lowongan** dalam cakupan dan saringan ini.")
    if len(table):
        st.bar_chart(table, x="Nilai", y="Lowongan", horizontal=True, sort="-Lowongan")
        st.dataframe(table, hide_index=True, width="stretch")
    _exp(st, "komposisi")

    st.markdown("#### Tabulasi silang")
    dim2 = st.selectbox("Bandingkan dengan", ["—"] + [d for d in dims if d != dim],
                        format_func=lambda d: d if d == "—" else DIMS[d][0], key="komp::dim2")
    if dim2 != "—" and len(sub):
        import pandas as pd
        a = sub[dim].astype(str).map(lambda v: _value_text(dim, v))
        b = sub[dim2].astype(str).map(lambda v: _value_text(dim2, v))
        top_a = a.value_counts().head(25).index
        top_b = b.value_counts().head(25).index
        a = a.where(a.isin(top_a), "lainnya")
        b = b.where(b.isin(top_b), "lainnya")
        xt = pd.crosstab(a.rename(DIMS[dim][0]), b.rename(DIMS[dim2][0]))
        if st.toggle("Tampilkan persen per baris", key="komp::rowpct"):
            xt = (xt.div(xt.sum(axis=1), axis=0) * 100).round(1)
        st.dataframe(xt, width="stretch")
        _exp(st, "silang")


def _tab_filter(st, df, man):
    lad = man.get("ladder", {})
    if lad:
        names = {"N_raw": "Semua penampakan", "N_valid_metadata": "Metadata inti lengkap dan "
                 "dalam periode", "N_unique_exact": "Satu per rekaman (penampakan paling awal)",
                 "N_unique_near_exact": "Tanpa deskripsi yang sama persis",
                 "N_unique": "Tanpa deskripsi yang hampir sama (MinHash)",
                 "N_domain": "Bidang RPL dan benar-benar lowongan",
                 "N_excluded_by_source_decision": "Dikeluarkan karena keputusan sumber "
                 "(mis. K13), sesudah aturan bahasa",
                 "N_eligible": "Bahasa yang diizinkan: lolos (N_eligible)",
                 "N_eligible_excl_conditional_platforms": "Lolos, tanpa baris LinkedIn dan "
                 "Glassdoor historis (keputusan K5)"}
        st.markdown(f"#### Tangga penyebut (pemeriksaan {man['inputs'].get('ladder_day', '')})")
        st.dataframe([{"Tahap": names.get(k, k), "Kode": k, "Jumlah": v} for k, v in lad.items()],
                     hide_index=True, width="stretch")
        _exp(st, "tangga")

    st.markdown("#### Di mana lowongan berhenti, menurut ciri")
    dim = st.selectbox("Rinci menurut", ["site", "stratum", "country_iso", "query_family",
                                         "first_batch"],
                       format_func=lambda d: DIMS[d][0], key="sar::dim")
    import pandas as pd
    xt = pd.crosstab(df[dim].astype(str).map(lambda v: _value_text(dim, v)),
                     df["tabel39_outcome"].map(lambda v: OUTCOME_TEXT.get(v, v)))
    xt.insert(0, "Persen lolos", (xt.get(OUTCOME_TEXT["lolos"], 0) / xt.sum(axis=1) * 100).round(1))
    st.dataframe(xt.sort_values("Persen lolos", ascending=False), width="stretch")
    _exp(st, "hasil39")

    st.markdown("#### Keputusan aturan bidang RPL")
    st.dataframe(_counts(df[df["domain_status"] != ""], "domain_status"), hide_index=True,
                 width="stretch")
    _exp(st, "domain")


def _tab_time(st, df):
    import pandas as pd
    sub, _ = _filters(st, df, "waktu")
    dated = sub[sub["month_posted"] != ""]
    st.markdown("#### Lowongan per bulan tayang")
    if len(dated):
        t = pd.crosstab(dated["month_posted"], dated["stratum"].map(lambda v: STRATUM_TEXT.get(v, v)))
        st.bar_chart(t, stack=True)
        st.caption(f"{len(sub) - len(dated):,} lowongan tidak memiliki tanggal tayang yang "
                   f"dapat dibaca dan tidak masuk grafik ini.")
    _exp(st, "bulan_tayang")
    st.markdown("#### Lowongan per bulan pertama kali dikumpulkan")
    t = pd.crosstab(sub["month_collected"], sub["stratum"].map(lambda v: STRATUM_TEXT.get(v, v)))
    if len(t):
        st.bar_chart(t, stack=True)
    _exp(st, "bulan_kumpul")
    st.markdown("#### Status jendela tahan")
    st.dataframe(_counts(sub, CP.WINDOW_COLUMN), hide_index=True, width="stretch")
    _exp(st, "tahan")


def _evidence(st, run: Path, df):
    path = run / "evidence.parquet"
    if not path.is_file():
        return None

    @st.cache_resource(show_spinner="Membaca label ekstraktor …")
    def _read(p: str, mtime: float, n_profile: int):
        import pandas as pd
        ev = pd.read_parquet(p, columns=["posting_id", "sentence_id", "tag", "key"])
        info = df.set_index("posting_id")[["stratum", "site", "country_iso"]]
        ev = ev.join(info, on="posting_id")
        return ev

    return _read(str(path), path.stat().st_mtime, len(df))


_BLOCK_END = re.compile(r"(?i)<\s*(br\s*/?|/p|/li|/div|/h[1-6]|/tr)\s*>")
_LIST_ITEM = re.compile(r"(?i)<\s*li[^>]*>")
_TAG = re.compile(r"<[^>]+>")


def readable(text: str) -> str:
    """Display only: HTML tags removed and entities decoded so a person can read the
    description. The stored text is never changed; "apa adanya" shows it as it is."""
    t = _BLOCK_END.sub("\n", text or "")
    t = _LIST_ITEM.sub("\n• ", t)
    t = html.unescape(_TAG.sub("", t))
    lines = [ln.strip() for ln in t.splitlines()]
    out, blank = [], False
    for ln in lines:
        if ln:
            if ln.startswith("•") and out and out[-1] == "" and len(out) > 1 \
                    and out[-2].startswith("•"):
                out.pop()                      # list items stay together
            out.append(ln)
            blank = False
        elif not blank and out:
            out.append("")
            blank = True
    return "\n".join(out).strip()


def _highlight(sentence: str, spans: list[dict]) -> str:
    chosen, taken = [], []
    for s in sorted(spans, key=lambda s: (s["start"], -(s["end"] - s["start"]))):
        if any(not (s["end"] <= a or s["start"] >= b) for a, b in taken):
            continue
        chosen.append(s)
        taken.append((s["start"], s["end"]))
    out, pos = [], 0
    for s in chosen:
        out.append(html.escape(sentence[pos:s["start"]]))
        out.append(f"<mark style='background:{TAG_COLOR.get(s['tag'], '#eee')};padding:0 2px'>"
                   f"{html.escape(sentence[s['start']:s['end']])}</mark>"
                   f"<sup style='font-size:.7em'>{html.escape(s['tag'])}</sup>")
        pos = s["end"]
    out.append(html.escape(sentence[pos:]))
    return "".join(out)


def _sentences_with_spans(st, run: Path, filters: list) -> list[tuple[str, list[dict]]]:
    import pandas as pd
    ev = pd.read_parquet(run / "evidence.parquet",
                         columns=["sentence_id", "posting_id", "tag", "start", "end", "text",
                                  "key", "sentence_text"], filters=filters)
    out = []
    for sid, g in ev.sort_values("sentence_id").groupby("sentence_id", sort=False):
        out.append((g["sentence_text"].iloc[0], g.to_dict("records")))
    return out


def _show_sentences(st, items):
    legend = " ".join(f"<mark style='background:{TAG_COLOR[t]};padding:0 4px'>{t}</mark> "
                      f"{html.escape(TAG_TEXT[t])}" for t in TAG_TEXT)
    st.markdown(legend, unsafe_allow_html=True)
    rows = []
    for n, (sent, spans) in enumerate(items, 1):
        st.markdown(f"<div style='margin:.4rem 0;line-height:1.7'><b>{n}.</b> "
                    f"{_highlight(sent, spans)}</div>", unsafe_allow_html=True)
        rows += [{"Kalimat": n, "Span": s["text"], "Tag": TAG_TEXT.get(s["tag"], s["tag"])}
                 for s in sorted(spans, key=lambda s: s["start"])]
    with st.expander(f"Semua span dalam tabel ({len(rows)})"):
        st.dataframe(rows, hide_index=True, width="stretch")


def _tab_labels(st, df, run):
    if run is None:
        st.info("Pilih sebuah run di bilah samping untuk melihat label ekstraktornya.")
        return
    st.warning("Label pada bagian ini adalah keluaran ekstraktor mesin (E0, berbasis aturan), "
               "bukan anotasi ahli. Ketepatannya belum diukur, jadi gunakan hanya untuk "
               "memahami data, bukan sebagai temuan.")
    rep = C.load_json(run / "report.json") or {}
    if rep.get("evidence_source"):
        st.caption(f"Sumber label run ini: {rep['evidence_source']}")
    z = rep.get("zone_filter") or {}
    if z:
        st.markdown("#### Penyaring kalimat (zona)")
        c = st.columns(3)
        c[0].metric("Kalimat dibaca", f"{z.get('n_sentences', 0):,}")
        c[1].metric("Dipertahankan (tugas dan persyaratan)", f"{z.get('n_kept', 0):,}")
        c[2].metric("Dibuang", f"{z.get('n_dropped', 0):,}")
        share = z.get("evidence_dropped_share") or {}
        if share:
            st.dataframe([{"Tag": TAG_TEXT.get(k, k), "Label sebelum": z["evidence_before"].get(k),
                           "Label sesudah": z["evidence_after"].get(k),
                           "Persen dibuang": round(v * 100, 1)} for k, v in share.items()],
                         hide_index=True, width="stretch")
        _exp(st, "zona")

    ev = _evidence(st, run, df)
    if ev is None:
        st.info("Run ini tidak memiliki evidence.parquet.")
        return
    st.markdown("#### Label per tag")
    c1, c2 = st.columns(2)
    s = c1.multiselect("Strata", sorted(ev["stratum"].dropna().unique()), key="lab::st", placeholder=ALL,
                       format_func=lambda v: STRATUM_TEXT.get(v, v))
    p = c2.multiselect("Portal", sorted(ev["site"].dropna().unique()), key="lab::site", placeholder=ALL)
    sub = ev
    if s:
        sub = sub[sub["stratum"].isin(s)]
    if p:
        sub = sub[sub["site"].isin(p)]
    n_post = sub["posting_id"].nunique() or 1
    by = sub.groupby("tag").agg(span=("key", "size"), lowongan=("posting_id", "nunique"))
    st.dataframe([{"Tag": TAG_TEXT.get(t, t), "Span": int(r.span), "Lowongan": int(r.lowongan),
                   "Persen lowongan": round(r.lowongan / n_post * 100, 1)}
                  for t, r in by.iterrows()], hide_index=True, width="stretch")
    st.caption(f"{n_post:,} lowongan memiliki sekurang-kurangnya satu label dalam saringan ini.")
    _exp(st, "tag")

    st.markdown("#### Istilah yang paling sering ditandai")
    tag = st.selectbox("Tag", list(TAG_TEXT), format_func=lambda t: TAG_TEXT[t], key="lab::tag")
    t = (sub[sub["tag"] == tag].groupby("key")
         .agg(Span=("posting_id", "size"), Lowongan=("posting_id", "nunique"))
         .sort_values("Lowongan", ascending=False).head(40).reset_index()
         .rename(columns={"key": "Istilah"}))
    t["Persen lowongan"] = (t["Lowongan"] / n_post * 100).round(1)
    if len(t):
        st.bar_chart(t.head(25), x="Istilah", y="Lowongan", horizontal=True, sort="-Lowongan")
        st.dataframe(t, hide_index=True, width="stretch")
    _exp(st, "istilah")

    if len(t):
        st.markdown("#### Contoh kalimat")
        term = st.selectbox("Istilah", t["Istilah"].tolist(), key="lab::term")
        items = _sentences_with_spans(st, run, [("key", "=", term), ("tag", "=", tag)])
        ids = [sid for sid in dict.fromkeys(sp[0]["sentence_id"] for _, sp in items)][:15]
        full = _sentences_with_spans(st, run, [("sentence_id", "in", ids)]) if ids else []
        _show_sentences(st, full)
        _exp(st, "contoh")


def _title(r) -> str:
    if bool(getattr(r, "text_withheld", False)):
        return "(judul ditahan)"
    return r.title


def _tab_signs(st, df):
    st.warning("Tanda peringatan hanya **penanda**. Tidak ada lowongan yang dibuang atau diubah "
               "karenanya, dan belum diketahui seberapa sering lowongan bertanda memang meragukan: "
               "itu diukur oleh pemeriksaan manual yang didaftarkan sebelum datanya dibaca.")
    if "ws_n" not in df:
        st.info("Ringkasan korpus ini dibangun sebelum tanda peringatan ada. Jalankan "
                "python -m governance.corpus_profile build.")
        return
    sub, _ = _filters(st, df, "tanda", scope_default=1)
    chk = sub[sub["ws_checked"]]
    import pandas as pd
    c1, c2, c3 = st.columns(3)
    c1.metric("Lowongan diperiksa", f"{len(chk):,}")
    c2.metric("Dengan sedikitnya satu tanda", f"{int((chk['ws_n'] > 0).sum()):,}")
    c3.metric("Tidak diperiksa (teks ditahan)", f"{int((~sub['ws_checked']).sum()):,}")
    rows = []
    for sgn in WS.SIGNS:
        row = {"Tanda": WS.SIGN_TEXT[sgn], "Lowongan": int(chk[f"ws_{sgn}"].sum()),
               "Persen": round(float(chk[f"ws_{sgn}"].mean() * 100), 2) if len(chk) else 0.0}
        for stratum in ("indonesia", "asean", "oecd"):
            part = chk[chk["stratum"] == stratum]
            row[STRATUM_TEXT[stratum]] = int(part[f"ws_{sgn}"].sum())
        rows.append(row)
    st.dataframe(rows, hide_index=True, width="stretch")
    _exp(st, "tanda_ringkas")

    st.markdown("#### Menurut portal")
    if len(chk):
        g = chk.groupby("site")
        t = pd.DataFrame({"Diperiksa": g.size()})
        for sgn in WS.SIGNS:
            t[WS.SIGN_TEXT[sgn]] = g[f"ws_{sgn}"].sum().astype(int)
        t["Persen bertanda"] = (g["ws_n"].apply(lambda v: (v > 0).mean() * 100)).round(1)
        st.dataframe(t.sort_values("Diperiksa", ascending=False), width="stretch")
    _exp(st, "tanda_portal")


def _tab_postings(st, df, run):
    sub, _ = _filters(st, df, "low", scope_default=1)
    c1, c2 = st.columns(2)
    outc = c1.multiselect("Hasil Tabel 3.9", list(OUTCOME_TEXT), key="low::out", placeholder=ALL,
                          format_func=lambda v: OUTCOME_TEXT[v])
    q = c2.text_input("Cari pada nama jabatan", key="low::q")
    if outc:
        sub = sub[sub["tabel39_outcome"].isin(outc)]
    if "ws_n" in sub:
        signs = st.multiselect("Hanya lowongan dengan tanda peringatan", list(WS.SIGNS),
                               key="low::ws", placeholder="Semua (tanpa saringan tanda)",
                               format_func=lambda v: WS.SIGN_TEXT[v])
        for sgn in signs:
            sub = sub[sub[f"ws_{sgn}"]]
    if q.strip():
        sub = sub[sub["title"].str.contains(q.strip(), case=False, regex=False, na=False)]
    sub = sub.sort_values("date_posted", ascending=False).head(300)
    st.markdown(f"**{len(sub):,} lowongan** ditampilkan (paling banyak 300).")
    st.dataframe([{"Jabatan": _title(r), "Portal": r.site, "Negara": r.country_iso,
                   "Tayang": str(r.date_posted)[:10], "Hasil Tabel 3.9": OUTCOME_TEXT.get(
                       r.tabel39_outcome, r.tabel39_outcome), "Kalimat": int(r.n_sentences)}
                  for r in sub.itertuples()], hide_index=True, width="stretch")
    _exp(st, "daftar")
    if not len(sub):
        return
    rows = {r.posting_id: r for r in sub.itertuples()}
    pick = st.selectbox("Buka satu lowongan", list(rows), key="low::pick",
                        format_func=lambda i: f"{_title(rows[i])} · {rows[i].site} · "
                                              f"{rows[i].country_iso} · {str(rows[i].date_posted)[:10]}")
    r = rows[pick]
    rec = CP.posting_record(r.posting_id, r.first_batch)
    if rec.get("withheld"):
        st.error(f"Teks lowongan ini ditahan oleh aturan jendela tahan ({CP.WINDOW_RULE}) dan tidak "
                 "ditampilkan sampai jendela itu dibuka.")
    elif rec.get("missing"):
        st.warning("Teks lowongan ini tidak ditemukan pada batch mentahnya.")
    else:
        st.markdown(f"### {html.escape(rec.get('title', ''))}")
        parts = [rec.get("site", ""), rec.get("country_iso", ""), rec.get("location", ""),
                 f"tayang {rec['date_posted'][:10]}" if rec.get("date_posted") else "",
                 rec.get("job_type", ""),
                 f"kata kunci: {rec['query_term']}" if rec.get("query_term") else ""]
        st.caption(" · ".join(x for x in parts if x))
        st.markdown(f"Hasil Tabel 3.9: **{OUTCOME_TEXT.get(r.tabel39_outcome, r.tabel39_outcome)}**"
                    f" · keputusan bidang: {DOMAIN_TEXT.get(r.domain_status, r.domain_status)}"
                    f" · tanda kerja RPL dalam deskripsi: {int(r.desc_signals)}")
        raw = rec.get("description", "")
        view = st.radio("Tampilan deskripsi", ["Teks bersih (tag HTML dihapus untuk dibaca)",
                                               "Apa adanya (seperti tersimpan)"],
                        horizontal=True, key="low::view")
        body = readable(raw) if view.startswith("Teks bersih") else raw
        with st.container(height=380, border=True):
            st.markdown(f"<div style='white-space:pre-wrap;line-height:1.6'>{html.escape(body)}</div>",
                        unsafe_allow_html=True)
        _exp(st, "teks")
        st.markdown("#### Tanda peringatan pada lowongan ini")
        ev = CP.posting_warning_signs(r.posting_id, r.first_batch) or []
        if ev:
            st.dataframe([{"Tanda": e["text"], "Kode": e["code"], "Bukti (disamarkan)": e["snippet"]}
                          for e in ev], hide_index=True, width="stretch")
        else:
            st.caption("Tidak ada tanda peringatan pada lowongan ini.")
        _exp(st, "tanda_lowongan")
        if run is not None and (run / "evidence.parquet").is_file():
            st.markdown("#### Label ekstraktor pada lowongan ini")
            items = _sentences_with_spans(st, run, [("posting_id", "=", r.posting_id)])
            if items:
                _show_sentences(st, items)
            else:
                st.caption("Lowongan ini tidak memiliki label pada run yang dipilih.")
            _exp(st, "label_lowongan")


def render(st, run: Path | None) -> None:
    st.markdown("Halaman ini membantu Anda memahami data penelitian: berapa lowongan yang "
                "terkumpul, dari mana asalnya, berapa yang lolos aturan Tabel 3.9, kapan "
                "lowongan itu tayang dan dikumpulkan, label apa yang diberikan ekstraktor, dan "
                "seperti apa teks aslinya. Setiap hasil memiliki tombol **ⓘ Penjelasan** yang "
                "menerangkan cara menghitungnya, sumber datanya, dan batasannya.")
    df, man = _load(st)
    if df is None:
        st.info("Ringkasan korpus belum dibangun. Jalankan dari baris perintah: "
                "python -m governance.corpus_profile build")
        return
    st.caption(f"Ringkasan korpus {man.get('version', '')}, dibangun {man.get('created_utc', '')}"
               f" dari {len(df):,} lowongan; pemeriksaan Tabel 3.9 terakhir: "
               f"{man['inputs'].get('ladder_day', 'belum ada')}. Semua angka menggambarkan "
               f"lowongan yang terkumpul sejauh ini; korpus penelitian masih dikumpulkan.")
    stale = CP.is_stale(man)
    if stale:
        st.warning("Data mentah, pemeriksaan Tabel 3.9, atau versi aturan ringkasan berubah "
                   "sesudah ringkasan ini dibangun. "
                   "Untuk angka terbaru, jalankan python -m governance.corpus_profile build "
                   "(dan python -m governance.ladder bila ada lowongan baru yang belum "
                   "diperiksa).")
    tabs = st.tabs(["Ringkasan", "Komposisi", "Saringan Tabel 3.9", "Waktu", "Label ekstraktor",
                    "Tanda peringatan", "Lihat lowongan"])
    with tabs[0]:
        _tab_summary(st, df, man)
    with tabs[1]:
        _tab_composition(st, df)
    with tabs[2]:
        _tab_filter(st, df, man)
    with tabs[3]:
        _tab_time(st, df)
    with tabs[4]:
        _tab_labels(st, df, run)
    with tabs[5]:
        _tab_signs(st, df)
    with tabs[6]:
        _tab_postings(st, df, run)
