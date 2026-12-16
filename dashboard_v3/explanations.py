"""The explanation behind every result the dashboards show (the researcher, 2026-12-09:
"we do not want our pipeline too blackbox, so each result in the dashboard should have some
view explanation feature as well").

One entry per result, keyed "<page>.<result>": what the result shows, how it is computed,
where its numbers and rules come from (module, version string, file), and its limits. The
texts are written from the code that produces each number and from the project records
(CLAUDE.md, the experiment log); nothing here computes, orders or filters anything. A page
draws an entry with `explain(where, key)`, which puts the "ⓘ Penjelasan" button of
`common.explain` in the container `where` (the page itself or one of its columns).

The page "Jelajah data" keeps its own texts (explorer_view.EXPLAIN). The wording is formal
Indonesian; the method's terms (SKILL_HARD, Tabel 3.9, kandidat tinjauan,
eksploratif_menunggu_korpus, version strings) stay as printed, with a gloss. The texts never
speak of a "whole corpus": every run so far reads the postings collected so far.
"""
from __future__ import annotations

from dashboard_v3 import common as C

# Limits that hold for many results; each is a fact of the project records, said once here.
_RUN = ("Angka ini berasal dari run rekayasa pada lowongan yang terkumpul sejauh ini, bukan "
        "temuan penelitian. Bukti di baliknya dihasilkan ekstraktor yang belum diukur terhadap "
        "standar emas (data acuan yang dianotasi para ahli).")
_WAIT = ("Selama peneliti belum menyatakan korpus valid, kompetensi yang lolos semua syarat "
         "berstatus eksploratif_menunggu_korpus (Eksploratif · memenuhi syarat lain, menunggu "
         "korpus valid); belum ada kompetensi yang berstatus kandidat tinjauan.")
_ZONE = ("Penyaring kalimat (zoning-v2 sampai run v20; zoning-v3 sesudahnya) yang membuang kalimat profil perusahaan, tunjangan, dan "
         "administrasi sebelum apa pun dihitung belum divalidasi; ambang pemotongnya ditetapkan "
         "pengembang dari pembacaan 64 kalimat.")
_FUTURE = ("Relevansi masa depan adalah prior eksternal global (petunjuk dari laporan "
           "internasional), bukan bukti kebutuhan Indonesia. Ia tidak mengubah status dan tidak "
           "mengurutkan daftar utama; ia hanya ikut mengurutkan pada pilihan urutan kedua "
           "(priority-v2).")
_DRAFT_SCORE = ("Skor prioritas per golongan (class-priority-v1) masih rancangan yang belum "
                "disetujui peneliti maupun ahli: ia berdiri di samping urutan profil dan tidak "
                "pernah menjadi urutan bawaan. Bobotnya tidak boleh disetel pada jawaban lembar "
                "C-4.")
_CP = ("Angka cakupan terhadap rujukan Spektrum/CP bukan hasil penelitian dan belum boleh "
       "dikutip sebelum ahli menilai sampelnya. Setiap baris rujukan berstatus verified: false "
       "sampai peneliti mencocokkannya dengan dokumen sumber. Angkanya berubah besar mengikuti "
       "setiap pengaturan, dan model penyemat kadang mencocokkan klausa pendek dengan elemen "
       "yang keliru.")


EXPLAIN: dict[str, dict[str, str]] = {
    # ------------------------------------------------------------------ public: list
    "public.angka_pokok": {
        "what": "Empat angka pokok profil ini: lowongan yang dianalisis, unit bukti, kelompok "
                "bukti, dan rekomendasi kompetensi.",
        "how": "Lowongan yang dianalisis adalah jumlah lowongan berbeda yang kalimatnya dibaca "
               "run, dihitung sebelum penyaring kalimat. Unit bukti adalah frasa kelima tag "
               "(SKILL_HARD, SKILL_SOFT, KNOWLEDGE, TOOL_TECHNOLOGY, WORK_BEHAVIOR) yang tersisa "
               "sesudah penyaring kalimat. Kelompok bukti adalah rumpun frasa SKILL_HARD yang "
               "dibentuk pengelompokan, apa pun status kesahihannya. Rekomendasi kompetensi "
               "adalah satu kompetensi untuk setiap tingkat kognitif yang diminta sedikitnya 2 "
               "lowongan di dalam setiap rumpun berstatus sahih (frasa tanpa kata kerja "
               "membentuk bagian tersendiri), dari semua status kelayakan.",
        "source": "competency.profile.build (profile-v1) menyalin angka-angka ini dari "
                  "report.json dan competencies.json hasil competency.pipeline; pembagian per "
                  "tingkat kognitif dibuat oleh competency.structure.split_by_level.",
        "limits": _RUN + " " + _ZONE,
    },
    "public.tugas_umum": {
        "what": "Tugas yang banyak diminta lowongan tetapi objeknya umum (misalnya aplikasi, "
                "solusi, atau sistem), sehingga belum memenuhi definisi kompetensi dan perlu "
                "dirinci ahli.",
        "how": "Tabel memuat kompetensi yang ditahan hanya karena alasan statement_too_general, "
               "ditambah kompetensi daftar kerja yang pernyataannya ditandai terlalu_umum; yang "
               "ditandai bukan_pekerjaan atau kalimat_berulang tidak dimasukkan. Urutannya "
               "menurut jumlah lowongan. Kolom frasa memuat empat frasa yang dipakai paling "
               "banyak lowongan, dan kolom teknologi memuat empat alat yang muncul dalam kalimat "
               "yang sama. Semua saringan samping berlaku, kecuali saringan status.",
        "source": "Kontrak rekomendasi (competency/contract.py; versi aturannya tercatat pada berkas run atau profil) dan aturan terlalu "
                  "umum pada competency/formulate.py; daftar disusun oleh common.general_duties "
                  "dari profile.json. Keputusan peneliti 2026-11-23: tugas umum dipindahkan dari "
                  "kandidat, tidak dibuang.",
        "limits": "Aturan terlalu umum adalah aturan kata yang belum diuji ahli. " + _RUN,
    },
    "public.daftar": {
        "what": "Daftar rekomendasi kompetensi sesuai saringan dan urutan di samping. Setiap "
                "baris adalah satu kompetensi pada satu tingkat kognitif.",
        "how": "Kolom #: peringkat menurut urutan prioritas profil. Lowongan: jumlah lowongan "
               "yang buktinya masuk kompetensi ini; Pangsa: jumlah itu dibagi lowongan yang "
               "dianalisis. Kolom Indonesia: angka yang sama, dihitung terhadap lowongan "
               "Indonesia saja. Bobot persistensi = 0,50 × peringkat persentil pangsa pada "
               "jendela waktu terakhir + 0,25 × peringkat persentil laju kenaikannya + 0,25 × "
               "bagian prior; karena run tidak memberi prior, bagian ketiga sama untuk semua "
               "kompetensi dan tidak mengubah urutan. Tingkat kognitif dibaca dari kata kerja "
               "lowongan. KKNI, SKKNI, dan kolom cakupan adalah usulan sistem. Pada urutan "
               "Prioritas v2 muncul dua kolom tambahan: peringkatnya dan nilai relevansi masa "
               "depan.",
        "source": "profile.json (profile-v1). Urutan: competency.delta.priority_order (status, "
                  "lalu bobot persistensi, lalu jumlah lowongan); bobot: competency.temporal "
                  "(temporal-v3; run sampai v20: temporal-v2); pangsa per kelompok negara: competency.strata (strata-v1, "
                  "by_stratum.json); KKNI dan okupasi: competency.mapping; cakupan: "
                  "competency.coverage (coverage-v2) dan competency.reference_coverage.",
        "limits": _WAIT + " Pembagian bobot 50/25/25 adalah nilai awal yang belum disepakati, "
                  "dan bobot hanya mengurutkan, tidak menaikkan status. Jenjang KKNI, SKKNI, dan "
                  "cakupan menunggu validasi ahli. " + _RUN,
    },
    "public.tanda": {
        "what": "Tanda yang diberikan pada pernyataan kompetensi ini, misalnya mungkin bukan "
                "pekerjaan, kelompok campuran, kalimat berulang, terlalu umum, frasa terpotong, "
                "atau pernyataan sama dengan yang lain.",
        "how": "Bukan pekerjaan dan kelompok campuran diberikan oleh satu panggilan model "
               "penanda (MARK_MODEL) yang hanya diperlihatkan buktinya. Kalimat berulang "
               "diberikan tanpa model bila lowongan kompetensi itu memakai sangat sedikit "
               "kalimat berbeda (rasio kalimat berbeda per lowongan 0,3 atau kurang, sedikitnya "
               "5 lowongan). Terlalu umum diberikan aturan kata pada objek pernyataan. Frasa "
               "terpotong menandai frasa yang terpotong sebelum objeknya. Pernyataan sama "
               "menandai kompetensi daftar kerja pada tingkat yang sama yang pernyataannya "
               "kembar.",
        "source": "competency/formulate.py (formulate-v6), disimpan dalam formulated.json dan "
                  "disalin ke profile.json oleh competency.profile. Keputusan peneliti "
                  "2026-11-21: kompetensi seperti ini ditandai, tidak dibuang.",
        "limits": "Tanda tidak mengubah status. Penanda model melihat kira-kira separuh "
                  "kelompok campuran (catatan proyek), sehingga tidak adanya tanda belum berarti "
                  "pernyataan itu bersih. " + _RUN,
    },
    # ------------------------------------------------------------------ public: detail
    "public.rumusan": {
        "what": "Rumusan kompetensi bergaya judul SKKNI, standar atau mutu yang diminta "
                "lowongan, hubungannya dengan unit SKKNI terdekat, dan pernyataan aturan yang "
                "disusun tanpa model bahasa.",
        "how": "Model bahasa berbayar menulis satu baris dari bukti kompetensi itu sendiri. "
               "Standar masuk bila diminta sedikitnya 5% lowongannya, mutu bila sedikitnya 10%. "
               "Pemeriksa aturan menolak alat, angka, dan standar yang tidak disebut lowongan. "
               "Rumusan dibandingkan dengan 8 unit SKKNI terdekat; panggilan \"sama\" hanya "
               "dipertahankan bila model kedua dari keluarga lain menyetujuinya, dan bila "
               "tingkatnya berbeda, kalimat pasar tetap dipakai. Pernyataan aturan disusun dari "
               "kata kerja dan objek frasa lowongan tanpa model bahasa.",
        "source": "competency/formulate.py (formulate-v6), hasilnya dalam formulated.json; "
                  "pernyataan aturan: competency/statement.py (deterministic-v2.4); unit SKKNI "
                  "dari DATA/master_skkni/json/skkni.json.",
        "limits": "Rumusan belum ditelaah ahli. Ketepatan panggilan \"sama\" diperiksa terhadap "
                  "penilai acuan yang bukan ahli (EXP-032). " + _RUN,
    },
    "public.status": {
        "what": "Status kelayakan kompetensi ini dan alasan yang menahannya bila belum naik "
                "status.",
        "how": "Kontrak rekomendasi menahan kompetensi pada status eksploratif bila ada satu "
               "alasan: rumpunnya tidak sahih, kurang dari 5 lowongan, pernyataannya terpotong "
               "atau tidak menyebut pekerjaan, terlalu umum, keterpautannya pada bukti di bawah "
               "0,80, atau pemetaan okupasinya belum dijalankan. Okupasi yang belum ditemukan "
               "tidak menahan kompetensi; itu baru disyaratkan pada siap ditelaah formal "
               "(contract-v4). Kompetensi tanpa alasan penahan "
               "berstatus eksploratif_menunggu_korpus sampai peneliti menyatakan korpus valid; "
               "baru sesudah itu dapat menjadi kandidat tinjauan. Siap ditelaah formal "
               "memerlukan telaah ahli dan uji stabilitas yang ditetapkan orang. Jenjang KKNI "
               "tidak pernah ikut menentukan status.",
        "source": "competency/contract.py (contract-v4 sejak 16 Desember 2026; run sebelum itu "
                  "memakai contract-v3, yang menahan kompetensi tanpa okupasi), mengikuti "
                  "Tabel 3.8 proposal; status "
                  "disimpan pada competencies.json dan profile.json.",
        "limits": "Ambang 5 lowongan dan 0,80 adalah nilai awal yang belum disepakati. " + _WAIT,
    },
    "public.permintaan": {
        "what": "Sinyal permintaan: berapa lowongan meminta kompetensi ini, dari berapa kelompok "
                "pemberi kerja atau templat iklan, pangsanya, dan peringkatnya.",
        "how": "Pangsa = lowongan kompetensi ini dibagi lowongan yang dianalisis, dengan selang "
               "kepercayaan Wilson 95%. Kelompok pemberi kerja atau templat menggabungkan "
               "lowongan yang teksnya hampir sama. Rentang peringkat 90% berasal dari 200 kali "
               "pengambilan ulang lowongan secara acak (bootstrap, seed 20261120): persentil "
               "ke-5 sampai ke-95 dari peringkat yang diperoleh.",
        "source": "competency/smoothing.py (smoothing-v1); kelompok lowongan dibaca dari "
                  "leakage_groups.parquet; angka disimpan pada competencies.json dan "
                  "profile.json.",
        "limits": "Selang dan rentang ini hanya menggambarkan ketidakpastian pengambilan sampel; "
                  "keduanya tidak memperbaiki bukti yang keliru. " + _RUN,
    },
    "public.strata": {
        "what": "Pangsa lowongan kompetensi ini menurut kelompok negara: Indonesia, ASEAN lain, "
                "dan OECD.",
        "how": "Untuk setiap kelompok negara, jumlah lowongan kelompok itu yang meminta "
               "kompetensi ini dibagi semua lowongan kelompok itu dalam run, dengan selang "
               "kepercayaan Wilson 95%. Kelompok negara lowongan dibaca dari kolom stratum pada "
               "kumpulan kalimat.",
        "source": "competency/strata.py (strata-v1), berkas samping by_stratum.json, disalin ke "
                  "profile.json. Keputusan peneliti 2026-12-03: angka Indonesia diberikan "
                  "terpisah.",
        "limits": "Tidak ada batas minimum jumlah lowongan, dan tidak ada status yang bergantung "
                  "pada angka ini. Kelompok negara yang kecil memberi pangsa yang sangat tidak "
                  "pasti. " + _RUN,
    },
    "public.arah": {
        "what": "Sinyal arah: apakah pangsa lowongan kompetensi ini naik, datar, atau turun "
                "antarjendela waktu.",
        "how": "Lowongan dibagi ke jendela enam bulan menurut tanggal tayangnya; jendela dengan "
               "kurang dari 200 lowongan tidak dipakai, dan uji tren memerlukan sedikitnya tiga "
               "jendela. Arah dibaca dari kemiringan garis pangsa dibagi rata-rata pangsa: di "
               "atas 0,05 naik, di bawah -0,05 turun. Uji tren memakai regresi linear dengan "
               "koreksi Benjamini-Hochberg (FDR 0,05). Volatilitas dari koefisien variasi: "
               "0,25 ke atas sedang, 0,50 ke atas tinggi. Kompetensi dengan kurang dari 20 "
               "lowongan bertanggal tidak dianalisis.",
        "source": "competency/temporal.py (temporal-v3; run sampai v20: temporal-v2); tanggal tayang dibaca melalui aturan "
                  "penahanan data yang terdaftar, sehingga lowongan bertanggal 2027-01-01 sampai "
                  "2027-06-30 tidak ikut dibaca; hasil disimpan pada competencies.json dan "
                  "profile.json.",
        "limits": "Eksploratif: setiap jendela adalah satu putaran pengumpulan dengan campuran "
                  "negara, platform, dan kata kunci yang berbeda, sehingga perubahan pangsa dapat "
                  "berasal dari cara pengumpulan. Dengan tiga atau empat jendela, \"tidak "
                  "terdeteksi\" berarti belum dapat dikatakan, bukan stabil. Ambang-ambangnya "
                  "adalah nilai awal. " + _RUN,
    },
    "public.masa_depan": {
        "what": "Sinyal relevansi masa depan: apakah keterampilan penyusun kompetensi ini "
                "tercantum sebagai keterampilan yang meningkat pada laporan eksternal.",
        "how": "Keterampilan penyusun adalah frasa dan objek kompetensi itu sendiri, ditambah "
               "alat dan istilah pengetahuan yang muncul dalam kalimat yang sama. Penyusun "
               "dihitung bila disebut sedikitnya 10% lowongan kompetensi itu dan sedikitnya 3 "
               "lowongan. Setiap penyusun dicocokkan dengan berkas rujukan (nama sama, frasa, "
               "atau kategori); pada aturan bawaan nilainya adalah nilai tertinggi di antara "
               "penyusun yang cocok. "
               "Hanya baris WEF Future of Jobs 2027 yang sudah diperiksa terhadap laporannya "
               "yang memberi nilai. Bobot persistensi tiga bagian dengan nilai ini sebagai prior "
               "dihitung dan hanya dilaporkan.",
        "source": "competency/future.py (future-v2; profil lama memakai future-v1.1 dan edisi "
                  "2025), berkas samping future_relevance.json; berkas rujukan "
                  "competency/future/external_prior_v2.tsv dan concordance_v2.tsv.",
        "limits": _FUTURE + " Angkanya disalin dari Gambar 3.6 laporan edisi 2027 "
                  "dan belum diperiksa peneliti; baris yang belum diperiksa hanya tampil sebagai "
                  "label. Tautan dari alat ke keterampilan laporan adalah penilaian penyusun "
                  "kerangka dan belum ditelaah ahli.",
    },
    "public.masa_depan_dasar": {
        "what": "Dasar nilai relevansi masa depan: setiap keterampilan penyusun yang cocok "
                "dengan baris rujukan, sumbernya, pangsanya di antara lowongan kompetensi ini, "
                "dan apakah baris itu boleh mengurutkan.",
        "how": "Satu baris per penyusun yang cocok, dengan cara cocoknya (nama sama, frasa, "
               "atau kategori) dan catatan baris rujukan. Baris yang belum diperiksa terhadap "
               "laporan ditandai tidak ikut mengurutkan.",
        "source": "future_relevance.json (competency.future) yang disalin ke "
                  "profile.json; tabel disusun oleh common.future_rows.",
        "limits": _FUTURE + " Alat disebut di sini sebagai bukti, sedangkan pernyataan "
                  "kompetensi tetap tidak menyebut alat.",
    },
    "public.tingkat": {
        "what": "Tingkat kognitif (taksonomi Bloom, C1 sampai C6) kompetensi ini dan seberapa "
                "banyak lowongan memintanya.",
        "how": "Tingkat dibaca dari kata kerja frasa lowongan melalui tabel kata kerja; kata "
               "benda bentukan kata kerja (misalnya \"development\" atau \"pengujian\") diberi "
               "tingkat kata kerjanya. Satu rumpun dipecah menjadi satu kompetensi per tingkat; "
               "tingkat yang diminta kurang dari 2 lowongan tidak membentuk kompetensi, dan "
               "frasa tanpa kata kerja membentuk bagian tanpa tingkat. Kata kerja bawaan metode "
               "seperti \"perform\" tidak pernah menentukan tingkat. Pada profil lama, tingkat "
               "tertinggi ditampilkan bila diminta sedikitnya seperlima lowongan.",
        "source": "competency/structure.py (split_by_level dan cognitive_profile); tabel "
                  "competency/verbs/bloom_verbs_v2.tsv dan deverbal_nouns_v1.tsv dengan "
                  "SOURCES.md; hasil disimpan pada competencies.json dan profile.json.",
        "limits": "Tabel kata kerja belum ditelaah ahli; satu baris yang berubah menjadi versi "
                  "baru. Satu lowongan dapat meminta lebih dari satu tingkat. " + _RUN,
    },
    "public.rumpun": {
        "what": "Kompetensi lain dalam rumpun yang sama: pekerjaan yang sama pada tingkat "
                "kognitif yang berbeda.",
        "how": "Rumpun adalah satu kelompok frasa SKILL_HARD yang menyebut satu pekerjaan; "
               "setiap tingkat kognitif di dalamnya menjadi satu kompetensi dengan pernyataan "
               "dan jumlah lowongannya sendiri. Karena satu frasa dapat masuk dua tingkat, "
               "jumlah lowongannya dapat melebihi jumlah lowongan rumpun.",
        "source": "competency/structure.py (split_by_level) dan competency/grouping.py "
                  "(grouping-v2.4); blok family pada profile.json.",
        "limits": "Pernyataan pada tabel ini adalah pernyataan aturan. Uraian rumpun yang ditulis "
                  "model bahasa mencampur tingkat dan bukan pernyataan kompetensi. " + _RUN,
    },
    "public.keterpautan": {
        "what": "Kata kerja pernyataan dan skor keterpautannya pada bukti.",
        "how": "Keterpautan adalah porsi kata isi pernyataan yang ditemukan dalam bukti rumpun "
               "itu sendiri (0 sampai 1); kata kerja bawaan metode tidak dihitung. Kontrak "
               "menahan pernyataan dengan keterpautan di bawah 0,80; untuk pernyataan dari "
               "penulis v2 dipakai saringan bukti penulis itu.",
        "source": "competency/statement.py (grounding-lexical-v1, deterministic-v2.4) dan "
                  "competency/contract.py (versi aturannya tercatat pada berkas run atau profil).",
        "limits": "Ini pencocokan kata, bukan penilaian makna: kalimat yang memakai kata bukti "
                  "dapat tetap keliru maknanya. Ambang 0,80 adalah nilai awal.",
    },
    "public.kkni": {
        "what": "Jenjang KKNI (Kerangka Kualifikasi Nasional Indonesia) yang diusulkan sistem "
                "untuk kompetensi ini.",
        "how": "Pernyataan dan lima frasa terseringnya dibandingkan dengan deskriptor jenjang 3 "
               "sampai 7 melalui kemiripan kosinus; jenjang terdekat diusulkan, dan bila dua "
               "jenjang selisihnya di bawah 0,05 dipilih yang lebih rendah. Usulan disebut yakin "
               "bila kemiripannya sedikitnya 0,45.",
        "source": "competency/mapping.py (kkni-nearest-descriptor-v1), memakai "
                  "competency_kkni_labeller.py; hasil disimpan pada competencies.json.",
        "limits": "Usulan saja, menunggu telaah ahli; jenjang yang tidak yakin adalah titik awal "
                  "bagi ahli, bukan penempatan. KKNI tidak pernah menentukan status atau urutan.",
    },
    "public.okupasi": {
        "what": "Okupasi (jabatan kerja) yang paling dekat dengan kompetensi ini.",
        "how": "Pernyataan dan sepuluh frasa terseringnya dibandingkan dengan uraian okupasi; "
               "paling banyak tiga okupasi dengan kemiripan kosinus sedikitnya 0,40 ditampilkan. "
               "Okupasi resmi berasal dari skema okupasi nasional; okupasi komunitas dari daftar "
               "tambahan komunitas dan diberi label komunitas.",
        "source": "competency/mapping.py memakai occupation_mapper.py; rujukan "
                  "DATA/skema_okupasi_indonesia_with_desc.csv dan "
                  "DATA/skema_okupasi_community_additions.csv.",
        "limits": "Pemetaan eksploratif yang belum divalidasi ahli; okupasi komunitas belum "
                  "divalidasi sama sekali.",
    },
    "public.cakupan_skkni": {
        "what": "Usulan cakupan kompetensi ini oleh unit SKKNI dan unit-unit terdekatnya.",
        "how": "Pernyataan aturan dan lima frasa tersering kompetensi dibandingkan dengan teks "
               "setiap unit SKKNI melalui kemiripan kosinus penyematan kalimat multibahasa. "
               "Kemiripan 0,65 ke atas: tercakup jelas; 0,45 ke atas: tercakup sebagian; di "
               "bawahnya belum tercakup, atau berpotensi menjadi masukan pembaruan bila "
               "kompetensinya ada pada daftar kerja. Tiga unit terdekat ditampilkan.",
        "source": "competency/coverage.py (coverage-v2, pengaturan bawaan sama dengan v1), "
                  "model sentence-transformers paraphrase-multilingual-MiniLM-L12-v2; unit dari "
                  "DATA/master_skkni/json/skkni.json.",
        "limits": "Usulan saja (validated_by_expert: false). Ambang 0,65 dan 0,45 adalah nilai "
                  "awal yang belum dikalibrasi dengan penilaian ahli; kemiripan menunjukkan "
                  "topik yang serupa, belum tentu kedalaman yang sama.",
    },
    "public.cakupan_cp": {
        "what": "Usulan cakupan kompetensi ini oleh elemen Capaian Pembelajaran (CP) Spektrum "
                "Keahlian, penempatannya menurut elemen terdekat, dan bagian rujukan yang "
                "paling mirip.",
        "how": "Pernyataan berbahasa Indonesia yang diterima (bila ada) dibandingkan dengan "
               "setiap bagian elemen CP (judul, kalimat, atau bagian titik koma) melalui "
               "kemiripan kosinus. Tercakup jelas hanya boleh bertumpu pada bagian yang "
               "menyatakan kemampuan (kata kerja beserta objeknya); ambangnya 0,65 dan 0,45. "
               "Masukan pembaruan hanya diusulkan untuk kompetensi berstatus kandidat tinjauan "
               "atau lebih tinggi.",
        "source": "competency/reference_coverage.py (reference-coverage-v2) dengan rujukan "
                  "spektrum-cp-v1 (DATA/spektrum_keahlian/reference_v1/), berkas samping "
                  "coverage_spektrum_cp.json; profil menolak berkas yang sudah basi.",
        "limits": _CP,
    },
    "public.frasa": {
        "what": "Frasa lowongan yang menjadi bukti kompetensi ini (paling banyak 15), dengan "
                "tag dan jumlah lowongannya.",
        "how": "Frasa inti rumpun didahulukan, lalu frasa lain menurut jumlah lowongan yang "
               "memakainya. Tag mengikuti lima tag pedoman anotasi; kompetensi dibangun dari "
               "frasa SKILL_HARD saja.",
        "source": "competency/grouping.py (grouping-v2.4) dan competency/structure.py; blok "
                  "evidence pada competencies.json dan profile.json.",
        "limits": "Frasa dan tagnya dihasilkan ekstraktor yang belum diukur terhadap standar "
                  "emas. " + _ZONE,
    },
    "public.susunan": {
        "what": "Susunan kompetensi: kata kerja yang dipakai lowongan dan objek pengetahuan "
                "yang dikerjakan.",
        "how": "Kata kerja dibaca dari awal frasa SKILL_HARD beserta jumlah lowongannya "
               "(paling banyak enam ditampilkan). Objek pengetahuan adalah objek bersama frasa; "
               "pangsanya adalah lowongan yang menyebut objek itu dibagi lowongan kompetensi. "
               "Pernyataan kompetensi tidak menyebut alat.",
        "source": "competency/structure.py (verb-knowledge-v2.1); keputusan peneliti "
                  "2026-11-20: kompetensi adalah kata kerja ditambah pengetahuan.",
        "limits": "Pengetahuan tidak dicari melalui tag KNOWLEDGE, karena ekstraktor menandai "
                  "frasa benda yang mengikuti kata kerja sebagai bagian keterampilan. " + _RUN,
    },
    "public.teknologi": {
        "what": "Alat dan teknologi yang paling sering muncul bersama kompetensi ini.",
        "how": "Frasa TOOL_TECHNOLOGY yang berada dalam kalimat yang sama dengan frasa "
               "SKILL_HARD kompetensi ini, disebut sedikitnya 2 lowongan, paling banyak 8. Pada "
               "run sejak 17 Desember 2026, alat yang pangsanya naik turun tajam antarperiode "
               "(volatilitas tinggi) disarankan pada tingkat kelompok induknya menurut ESCO, "
               "dengan alat itu sebagai contoh (proposal 3.3.4).",
        "source": "competency/grouping.py (grouping-v2.4) dan competency/temporal.py "
                  "(temporal-v3), blok evidence.technologies pada competencies.json.",
        "limits": "Alat ditampilkan di samping kompetensi, tidak di dalam pernyataannya. "
                  "Pengenalan alat bergantung pada leksikon ekstraktor E0. " + _RUN,
    },
    "public.pendamping": {
        "what": "Pengetahuan lain, keterampilan nonteknis, dan perilaku kerja yang diminta "
                "lowongan yang sama dengan kompetensi ini.",
        "how": "Diambil dari lowongan yang sama (bukan kalimat yang sama), disebut sedikitnya 2 "
               "lowongan, paling banyak 8 per jenis. Pangsa = lowongan yang menyebutnya dibagi "
               "lowongan kompetensi. Kolom \"Dibanding seluruh lowongan\" (lift) = pangsa itu "
               "dibagi pangsanya di antara semua lowongan run.",
        "source": "competency/grouping.py (grouping-v2.4), blok evidence.knowledge, "
                  "soft_skills, dan work_behaviours pada competencies.json.",
        "limits": "Kemunculan bersama dalam satu lowongan tidak berarti keterampilan itu bagian "
                  "dari kompetensi ini; pembacaan lift adalah pembacaan pengembang. " + _RUN,
    },
    "public.contoh": {
        "what": "Contoh kalimat lowongan yang memuat bukti kompetensi ini.",
        "how": "Satu kalimat per lowongan, paling banyak lima disimpan dan tiga ditampilkan.",
        "source": "competency/grouping.py, blok evidence.samples pada competencies.json dan "
                  "profile.json.",
        "limits": "Contoh untuk penelusuran, bukan sampel yang mewakili semua lowongan "
                  "kompetensi ini.",
    },
    "public.grafik_waktu": {
        "what": "Pangsa lowongan kompetensi ini pada setiap jendela waktu yang dipakai.",
        "how": "Untuk setiap jendela enam bulan yang memuat sedikitnya 200 lowongan: lowongan "
               "bertanggal yang meminta kompetensi ini dibagi semua lowongan jendela itu. Arah, "
               "volatilitas, dan uji tren di bawahnya dihitung dari deret yang sama.",
        "source": "competency/temporal.py (temporal-v3; run sampai v20: temporal-v2), blok temporal pada competencies.json "
                  "dan profile.json.",
        "limits": "Setiap jendela adalah putaran pengumpulan dengan campuran sumber yang "
                  "berbeda; grafik ini eksploratif dan belum dapat dibaca sebagai tren pasar.",
    },
    # ------------------------------------------------------------------ public: summary
    "public.ringkasan_status": {
        "what": "Jumlah rekomendasi pada setiap status kelayakan dalam profil ini.",
        "how": "Setiap rekomendasi profil dihitung satu kali menurut statusnya, tanpa saringan "
               "samping.",
        "source": "Status dari competency/contract.py (versi aturannya tercatat pada berkas run atau profil) pada profile.json.",
        "limits": _WAIT + " " + _RUN,
    },
    "public.ringkasan_kkni": {
        "what": "Jumlah rekomendasi pada setiap jenjang KKNI yang diusulkan.",
        "how": "Rekomendasi yang memiliki usulan jenjang dihitung menurut jenjangnya; yang "
               "tidak memiliki usulan tidak dihitung.",
        "source": "competency/mapping.py (kkni-nearest-descriptor-v1) pada profile.json.",
        "limits": "Usulan yang menunggu telaah ahli; KKNI tidak menentukan status atau urutan. "
                  "Sebaran yang condong ke satu jenjang bukan cacat sistem.",
    },
    "public.ringkasan_cakupan_skkni": {
        "what": "Jumlah rekomendasi menurut usulan cakupan oleh SKKNI.",
        "how": "Setiap rekomendasi dihitung menurut status cakupan yang diusulkan "
               "(tercakup jelas, tercakup sebagian, belum tercakup, atau berpotensi menjadi "
               "masukan pembaruan).",
        "source": "competency/coverage.py (coverage-v2) pada profile.json.",
        "limits": "Usulan dengan ambang awal 0,65 dan 0,45 yang belum dikalibrasi dengan "
                  "penilaian ahli.",
    },
    "public.ringkasan_cakupan_cp": {
        "what": "Jumlah rekomendasi menurut usulan cakupan oleh elemen CP Spektrum Keahlian.",
        "how": "Setiap rekomendasi dihitung menurut status cakupan yang diusulkan terhadap "
               "rujukan Spektrum/CP.",
        "source": "competency/reference_coverage.py (reference-coverage-v2), "
                  "coverage_spektrum_cp.json, rujukan spektrum-cp-v1.",
        "limits": _CP,
    },
    # ------------------------------------------------------------------ public: curriculum
    "public.kurikulum_grafik": {
        "what": "Jumlah rekomendasi untuk setiap usulan tindakan terhadap dokumen kurikulum "
                "yang Anda unggah.",
        "how": "Bagian dokumen dibandingkan dengan rumusan Indonesia setiap rekomendasi (bila "
               "belum ada, dengan pernyataan aturan dan frasa lowongannya) dengan metode cakupan "
               "yang sama (ambang 0,65 dan 0,45). Lalu, untuk kompetensi yang sudah berstatus "
               "kandidat tinjauan atau lebih: tidak tercakup = menambah; tercakup sebagian = "
               "memperdalam. Selama statusnya masih eksploratif, termasuk yang menunggu korpus "
               "dinyatakan valid, keduanya menjadi pemantauan saja (Tabel 3.8 proposal). "
               "Selanjutnya: tercakup tetapi pangsanya turun di setiap "
               "jendela (sedikitnya tiga) dan turunnya cukup besar untuk disebut \"turun\" oleh "
               "analisis waktu = mengurangi penekanan; tercakup tetapi jenjang KKNI "
               "yang yakin berbeda dari jenjang dokumen = meninjau ulang jenjang; selain itu "
               "mempertahankan.",
        "source": "competency/coverage.py (coverage-v2, sebagai rujukan tidak resmi) dan "
                  "competency/delta.py (delta-v3), dijalankan di komputer ini; dokumen tidak "
                  "disimpan.",
        "limits": "Semua tindakan adalah usulan: cakupan belum divalidasi ahli, dan mengurangi "
                  "penekanan tidak pernah melebihi status eksploratif tanpa telaah ahli. "
                  + _WAIT,
    },
    "public.kurikulum_tabel": {
        "what": "Usulan tindakan untuk setiap rekomendasi terhadap dokumen kurikulum Anda, "
                "dengan statusnya dan dasar usulan.",
        "how": "Mengikuti urutan daftar yang Anda pilih. Pada urutan Prioritas: menurut status "
               "efektif (status sesudah batas usulan mengurangi penekanan), "
               "lalu bobot persistensi, lalu jumlah lowongan. "
               "Kolom 'Bila korpus dinyatakan valid' menunjukkan usulan yang akan berlaku "
               "setelah korpus dinyatakan valid; kolom itu pratinjau, bukan usulan. "
               "Kolom dasar usulan menyebut kemiripan terbaik dan alasan aturan dalam bahasa "
               "Inggris, sebagaimana ditulis modulnya.",
        "source": "competency/delta.py (delta-v3, priority_order) dan competency/coverage.py "
                  "(coverage-v2).",
        "limits": "Usulan, bukan keputusan kurikulum; teks dokumen yang terbaca buruk (misalnya "
                  "PDF hasil pindaian) memberi cakupan yang keliru.",
    },
    # ------------------------------------------------------------------ public: changes
    "public.perubahan": {
        "what": "Pernyataan yang naik status, turun status, masuk daftar, atau keluar dari "
                "daftar dibandingkan dengan versi profil sebelumnya.",
        "how": "Dua kompetensi dianggap sama bila frasa anggotanya bertumpang tindih dengan "
               "Jaccard sedikitnya 0,5, atau bila pernyataannya identik dan unik serta berbagi "
               "frasa. Naik dan turun mengikuti urutan status; yang tidak memiliki pasangan "
               "masuk atau keluar. Alasan disusun dari perbedaan alasan penahan, dalam bahasa "
               "Inggris.",
        "source": "competency/profile.py (profile-v1), blok changelog pada profile.json.",
        "limits": "Perubahan dapat berasal dari perbaikan aturan atau ekstraktor, bukan dari "
                  "perubahan pasar kerja. " + _RUN,
    },
    # ------------------------------------------------------------------ admin
    "admin.run.angka": {
        "what": "Empat angka pokok run yang dipilih: lowongan, unit bukti, kelompok bukti, dan "
                "pernyataan kompetensi.",
        "how": "Lowongan: lowongan berbeda yang kalimatnya dibaca run, sebelum penyaring "
               "kalimat. Unit bukti: frasa kelima tag sesudah penyaring. Kelompok bukti: rumpun "
               "SKILL_HARD apa pun statusnya. Pernyataan kompetensi: satu per tingkat kognitif "
               "(yang diminta sedikitnya 2 lowongan) di dalam setiap rumpun sahih, semua "
               "status.",
        "source": "report.json run ini, ditulis oleh competency.pipeline.",
        "limits": _RUN + " " + _ZONE,
    },
    "admin.run.json": {
        "what": "Ringkasan teknis run: bukti per tag, sebaran status rumpun, ambang kontrak, "
                "pemetaan KKNI dan okupasi, analisis waktu, dan cakupan.",
        "how": "Ditampilkan apa adanya dari bagian-bagian report.json, tanpa diolah.",
        "source": "report.json, ditulis oleh competency.pipeline (bagian contract dari "
                  "competency.contract, temporal dari competency.temporal, coverage dari coverage-v2).",
        "limits": _RUN,
    },
    "admin.run.gambar": {
        "what": "Gambar-gambar run: bukti per tag, status rumpun, status kontrak, alasan "
                "penahan, kompetensi dan teknologi teratas, jenjang KKNI, peta istilah, dan "
                "cakupan.",
        "how": "Setiap gambar digambar dari berkas keluaran run, bukan dari memori; kompetensi "
               "teratas adalah 15 kompetensi dengan lowongan terbanyak. Setiap gambar mencetak "
               "status datanya di sudut kiri bawah.",
        "source": "competency/figures.py (figures_for_run), dibuat dengan perintah python -m "
                  "competency.figures run; berkas di folder figures run.",
        "limits": "Gambar tidak diperbarui sendiri: setelah run berubah, gambar perlu dibuat "
                  "ulang. " + _RUN,
    },
    "admin.audit.grafik": {
        "what": "Jumlah rumpun pada setiap status kesahihan run ini.",
        "how": "Setiap rumpun dihitung satu kali menurut statusnya: sahih, perlu dipecah, "
               "bercampur domain, penampung proses penunjang, di luar bidang, atau berfrekuensi "
               "rendah. Hanya rumpun sahih yang menjadi kompetensi.",
        "source": "groups.json run ini; status dari pipeline_scientific_audits.audit_cluster_"
                  "validity yang dipakai ulang oleh competency/grouping.py (grouping-v2.4).",
        "limits": "Ambang audit (misalnya kohesi di bawah 0,62 atau 35 frasa ke atas) berasal "
                  "dari modul audit yang dipakai ulang dari tahap sebelum persetujuan proposal. "
                  + _RUN,
    },
    "admin.audit.tabel": {
        "what": "Rumpun dengan status yang dipilih: label, lowongan, kohesi, catatan audit, dan "
                "enam frasa anggota pertama.",
        "how": "Kohesi adalah rata-rata kemiripan kosinus antarpasangan frasa di dalam rumpun. "
               "Catatan adalah kode tanda audit, misalnya large_cluster, low_cohesion, "
               "cross_domain_contamination, weak_low_frequency, atau catch_all.",
        "source": "groups.json run ini (competency/grouping.py, grouping-v2.4, dan "
                  "pipeline_scientific_audits.py).",
        "limits": _RUN,
    },
    "admin.konflik.lembar": {
        "what": "Lembar konflik D1/D2: frasa yang tagnya diperselisihkan dua pengklasifikasi "
                "dan diserahkan kepada penelaah.",
        "how": "Setiap konflik lebih dahulu diputus model adjudikator. Konflik masuk lembar ini "
               "bila frasanya menjadi bukti kompetensi berstatus menunggu korpus valid, kandidat "
               "tinjauan, atau siap "
               "ditelaah formal (risiko tinggi), bila termasuk sampel audit acak 150 konflik "
               "(seed 20261119), atau bila jawaban model tidak dapat dipakai. Konflik lain "
               "diputus model.",
        "source": "fivetag/conflict_routing.py (d3-routing-v2), aturan yang terdaftar pada "
                  "docs/experiments/PREREG_d3_conflict_routing.md; lembar "
                  "d3_conflicts_for_human_review.csv di samping run.",
        "limits": "Status eksploratif_menunggu_korpus tidak termasuk dua status risiko tinggi "
                  "yang disebut aturan ini. Keputusan yang disimpan di sini tidak mengubah hasil "
                  "run yang sudah ada.",
    },
    "admin.telaah.lembar": {
        "what": "Daftar kerja internal untuk menelaah setiap pernyataan kompetensi run ini.",
        "how": "Satu baris per kompetensi dari competencies.json, dengan keputusan, perbaikan, "
               "dan catatan yang pernah disimpan.",
        "source": "competencies.json run ini; keputusan disimpan pada review_statements.csv di "
                  "samping run.",
        "limits": "Bukan telaah ahli: telaah ahli memakai lembar C-1 sampai C-4 paket instrumen "
                  "C v3.0. Keputusan di sini tidak mengubah status.",
    },
    "admin.paket.daftar": {
        "what": "Paket telaah ahli yang sudah dibekukan, dengan run sumbernya dan jumlah "
                "butirnya per lembar.",
        "how": "C-3: jumlah rumpun pada lembar C-3 (rumpun yang memuat kompetensi daftar kerja "
               "ditambah sampel acak rumpun lain, dalam urutan acak ber-seed). C-1 dan C-2: "
               "sampel pernyataan yang tersebar menurut okupasi dan tingkat kognitif, sama "
               "untuk ketiga penelaah. C-4: K butir teratas per okupasi menurut urutan prioritas "
               "pertama, dijumlahkan. Buku kerja: jumlah berkas yang sudah ditulis.",
        "source": "FROZEN.json dan sheets.json setiap paket, ditulis oleh "
                  "competency/review_package.py (review-package-v2) melalui baris perintah.",
        "limits": "Paket dari run rekayasa atau dari korpus yang belum dinyatakan valid adalah "
                  "GLADI (latihan prosedur) dan tidak dikirim kepada penelaah; saat ini setiap "
                  "run demikian.",
    },
    "admin.paket.rincian": {
        "what": "Versi, pilihan butir, sidik formulir, dan daftar tema paket yang dipilih.",
        "how": "Ditampilkan apa adanya dari FROZEN.json; sidik formulir adalah 16 karakter "
               "pertama SHA-256 formulir.",
        "source": "FROZEN.json paket (competency/review_package.py, review-package-v2).",
        "limits": "Paket dibekukan satu kali; koreksi dilakukan dengan membekukan rilis baru.",
    },
    "admin.paket.buku_kerja": {
        "what": "Buku kerja paket yang sudah ditulis, jumlah sel yang diperiksa, dan jumlah "
                "isian yang disamarkan per jenis.",
        "how": "Sebelum buku kerja mana pun disimpan, setiap teks dari run disamarkan oleh "
               "pemeriksa kebocoran bersama dan setiap sel diperiksa; jumlahnya dicatat per "
               "berkas.",
        "source": "sheets.json paket (competency/review_package.py, review-package-v2), "
                  "penyamaran oleh governance/leak_check.py.",
        "limits": "Pemeriksaan otomatis tidak menggantikan pembacaan: setiap buku kerja perlu "
                  "dibaca sebelum dikirim.",
    },
    "admin.paket.dacum_angka": {
        "what": "Angka pokok bagan DACUM run ini: tugas, area tugas, okupasi resmi dan "
                "komunitas, serta tugas umum.",
        "how": "Area tugas adalah satu rumpun (satu pekerjaan); tugas adalah setiap kompetensi "
               "daftar kerja dalam rumpun itu, satu per tingkat kognitif. Okupasi adalah "
               "okupasi teratas kompetensinya, diberi label resmi atau komunitas. Tugas umum "
               "adalah kompetensi yang ditahan hanya karena terlalu umum.",
        "source": "competency/dacum.py (dacum-chart-v2), berkas samping dacum_chart.json.",
        "limits": "Bagan disusun dari run rekayasa dan pemetaan okupasi yang belum divalidasi. "
                  + _WAIT,
    },
    "admin.paket.dacum_okupasi": {
        "what": "Bagan DACUM per okupasi: jenis okupasi, jumlah area tugas, tugas, dan "
                "lowongan.",
        "how": "Rumpun yang tugasnya menunjuk beberapa okupasi ditempatkan pada okupasi dengan "
               "lowongan terbanyak dan disebut \"juga pada\" di okupasi lain.",
        "source": "competency/dacum.py (dacum-chart-v2), dacum_chart.json.",
        "limits": "Okupasi komunitas belum divalidasi ahli. " + _RUN,
    },
    "admin.paket.tema": {
        "what": "Audit tema permintaan: apakah setiap tema penanda didukung bukti dalam "
                "lowongan atau dipaksakan.",
        "how": "Setiap tema ditelusuri tahap demi tahap: lowongan yang menyebutnya di kalimat "
               "mana pun, lalu lowongan yang menyebutnya dalam frasa SKILL_HARD. Putusan: "
               "didukung sebagai pekerjaan, hanya alat atau pengetahuan, didukung korpus tetapi "
               "hilang di rantai, lemah atau tersebar, atau tidak terdeteksi; ambang dukungan "
               "memakai jumlah lowongan dan jumlah kelompok pemberi kerja. Hanya dua putusan "
               "terakhir berarti tidak direkomendasikan dari korpus ini.",
        "source": "competency/themes.py (theme-audit-v2), daftar tema "
                  "competency/themes/marker_themes_v1.tsv, berkas samping theme_audit.json.",
        "limits": "Daftar tema adalah daftar gladi. Tema yang didukung lowongan tetapi hilang "
                  "di rantai adalah temuan tentang rantai pengolahan, bukan tentang lowongan. "
                  + _RUN,
    },
    "admin.terbit.daftar": {
        "what": "Profil yang sudah diterbitkan, dengan nomor versi dan jenisnya (draf atau "
                "rilis).",
        "how": "Setiap versi ditulis satu kali. Profil menjadi rilis hanya bila kotak \"Sah "
               "untuk dirilis\" dicentang.",
        "source": "competency/profile.py (profile-v1), folder profil drafts dan releases.",
        "limits": "Centang \"Sah untuk dirilis\" adalah keputusan peneliti tentang studi, bukan "
                  "pengaturan bawaan. Profil draf bukan temuan.",
    },
    "admin.log.gambar": {
        "what": "Gambar dari eksperimen pengembangan yang tercatat dalam catatan eksperimen.",
        "how": "Setiap gambar digambar dari berkas hasil eksperimen yang tersimpan, misalnya "
               "perbandingan versi prompt (EXP-005, EXP-006), pelatihan model (EXP-015), dan "
               "ketepatan adjudikator (EXP-020). Status datanya tercetak di sudut gambar.",
        "source": "competency/figures.py (figures_for_experiments), dibuat dengan python -m "
                  "competency.figures experiments; berkas di docs/experiments/figures.",
        "limits": "Eksperimen pengembangan, bukan hasil konfirmasi. Rincian dan batasan setiap "
                  "eksperimen ada pada entrinya di catatan eksperimen.",
    },
    "admin.koleksi.status": {
        "what": "Status pengumpulan lowongan bulanan: sumber yang sudah jatuh tempo dan sumber "
                "yang masih dalam masa jeda.",
        "how": "Tombol menjalankan perintah python -m acquisition.monthly status, yang menyusun "
               "rencana dari jadwal dan riwayat batch lalu mencetaknya; perintah ini tidak "
               "mengambil lowongan.",
        "source": "acquisition/monthly.py dengan jadwal configs/monthly_roster.json.",
        "limits": "Batas tetap: paling banyak 25 kata kunci per sesi dan jeda sedikitnya 24 jam "
                  "untuk platform yang halaman rinciannya diambil. Pengumpulan sendiri hanya "
                  "dijalankan dari baris perintah pada tanggal jatuh temponya.",
    },
    # ------------------------------------------------------------------ classes (public tab)
    "classes.inti": {
        "what": "Kompetensi teknis inti: pekerjaan teknis dengan hasil kerjanya sendiri.",
        "how": "Golongan bawaan: kompetensi masuk golongan ini bila kurang dari separuh "
               "lowongannya menyebut, dalam frasa SKILL_HARD-nya sendiri, istilah segi proses "
               "yang aktif. Porsi itu ditampilkan pada kolom porsi frasa proses; porsi 25% sampai "
               "di bawah 50% diberi tanda golongan campuran. Urutan bawaan sama dengan daftar "
               "utama.",
        "source": "competency/classes.py (classes-v1), daftar istilah "
                  "competency/classes/process_terms_v1.tsv, berkas samping classes.json.",
        "limits": "Golongan hanya label: tidak mengubah status dan tidak mengubah urutan daftar "
                  "utama. Cara membaca golongan, daftar istilah, dan batasnya masih nilai awal "
                  "yang belum disetujui peneliti. " + _RUN,
    },
    "classes.proses": {
        "what": "Kompetensi proses rekayasa: cara pekerjaan direncanakan, ditelaah, "
                "didokumentasikan, dikendalikan versinya, dan dikoordinasikan.",
        "how": "Kompetensi masuk golongan ini bila sedikitnya separuh lowongannya menyebut "
               "istilah proses dalam frasanya. Segi yang dihitung sebagai proses: perencanaan "
               "dan metode, telaah, dokumentasi, kontrol versi, dan koordinasi; pengujian, "
               "penerapan, dan pemeliharaan tidak dihitung sebagai proses.",
        "source": "competency/classes.py (classes-v1), competency/classes/process_terms_v1.tsv, "
                  "classes.json.",
        "limits": "Pilihan segi proses adalah nilai awal; tabel \"Apa yang berubah bila batas "
                  "golongan digeser\" menunjukkan pengaruhnya. " + _RUN,
    },
    "classes.skor": {
        "what": "Skor prioritas per golongan dan persentil setiap komponennya.",
        "how": "Tujuh komponen proposal 3.6.5: prevalensi (pangsa lowongan Indonesia), jumlah "
               "lowongan sumber (kelompok pemberi kerja), kualitas bukti (kelompok dibagi "
               "lowongan), skor grounding, koherensi cluster, bobot masa depan, dan penerimaan "
               "ahli (belum ada). Setiap komponen diubah menjadi persentil di dalam sel status "
               "dan golongan. Bentuk demand_product: skor = persentil prevalensi × rata-rata "
               "komponen lain (adjust_share 1,0, bobot sama). Kompetensi tanpa angka "
               "prevalensinya sendiri tidak dinilai dan ditempatkan sesudah yang dinilai.",
        "source": "competency/priority.py (class-priority-v1), berkas samping "
                  "class_priority.json; rancangan pra-registrasi "
                  "docs/experiments/drafts/PREREG_priority_score_DRAFT.md.",
        "limits": _DRAFT_SCORE + " Pada bentuk demand_product dengan adjust_share 1,0, "
                  "komponen lain berbobot sama dengan permintaan, sehingga skor ini tidak "
                  "dipimpin permintaan.",
    },
    "classes.pendukung": {
        "what": "Keterampilan pendukung: istilah keterampilan lunak dan sikap kerja yang disebut "
                "lowongan.",
        "how": "Istilah SKILL_SOFT dan WORK_BEHAVIOR yang disebut sedikitnya 5 lowongan, paling "
               "banyak 60 per tag. Porsi = lowongan yang menyebutnya dibagi semua lowongan run. "
               "Lift = porsinya di antara lowongan kompetensi daftar kerja dibagi porsinya di "
               "antara semua lowongan.",
        "source": "competency/classes.py (classes-v1), classes.json.",
        "limits": "Daftar istilah, bukan pernyataan kompetensi, dan tidak diberi peringkat. "
                  "Apakah sikap kerja termasuk golongan ini masih menunggu keputusan peneliti. "
                  + _RUN,
    },
    "classes.tugas_umum": {
        "what": "Tugas umum yang ditahan dari daftar kerja karena terlalu umum.",
        "how": "Kompetensi yang ditahan hanya oleh alasan statement_too_general, dengan "
               "jumlah lowongannya.",
        "source": "competency/classes.py (classes-v1, bagian sinyal_lain), dari status "
                  "competency.contract.",
        "limits": "Aturan terlalu umum belum diuji ahli. Tugas ini perlu dirinci ahli, bukan "
                  "dibuang.",
    },
    "classes.penampung": {
        "what": "Rumpun frasa yang dikeluarkan audit kelompok sebagai penampung proses "
                "penunjang, dengan golongan yang akan diberikan daftar istilah.",
        "how": "Rumpun berstatus penampung_proses_penunjang dari audit kelompok; kolom \"Menurut "
               "daftar istilah\" menunjukkan golongan dan porsi frasa prosesnya bila rumpun itu "
               "dibaca sebagai kompetensi.",
        "source": "groups.json (audit kelompok yang dipakai ulang oleh competency/grouping.py) "
                  "dan competency/classes.py (classes-v1).",
        "limits": "Apakah rumpun proses yang padu seharusnya menjadi kompetensi proses rekayasa "
                  "masih menunggu keputusan peneliti. " + _RUN,
    },
    "classes.geser": {
        "what": "Berapa kompetensi daftar kerja yang berpindah golongan bila satu batas golongan "
                "diubah.",
        "how": "Setiap baris menyalakan atau mematikan satu segi proses (misalnya pengujian "
               "dihitung sebagai proses) lalu menghitung kompetensi yang masuk atau keluar dari "
               "proses rekayasa, atau yang hanya tandanya berubah.",
        "source": "competency/classes.py (classes-v1), ringkasan switches pada classes.json.",
        "limits": "Batas yang berlaku adalah usulan awal; peneliti yang menetapkannya.",
    },
    # ------------------------------------------------------------------ ranking ablation (admin)
    "ablasi.tanpa_komponen": {
        "what": "Seberapa jauh urutan skor golongan berubah bila satu komponen skor dihapus.",
        "how": "Untuk setiap komponen: urutan tanpa komponen itu dibandingkan dengan urutan "
               "lengkap melalui Jaccard sepuluh dan dua puluh teratas, Kendall tau, dan "
               "pergeseran peringkat terbesar. Komponen yang tidak dapat mengubah urutan "
               "ditandai tidak berpengaruh (inert).",
        "source": "competency/ranking_ablation.py (ranking-ablation-v1), berkas samping "
                  "ranking_ablation.json, dari class_priority.json.",
        "limits": "Komponen inert tidak menunjukkan kestabilan. " + _DRAFT_SCORE + " " + _RUN,
    },
    "ablasi.pembanding": {
        "what": "Kemiripan urutan skor golongan dengan urutan pembanding lain.",
        "how": "Pembanding meliputi bentuk skor yang lain, adjust_share 0,5 dan 0,25, "
               "prevalensi gabungan semua negara, jumlah berbobot dengan bobot prevalensi 0,4, "
               "0,6, dan 0,8, urutan permintaan, urutan profil saat ini, dan priority-v2; "
               "diukur dengan Jaccard sepuluh dan dua puluh teratas serta Kendall tau.",
        "source": "competency/ranking_ablation.py (ranking-ablation-v1), ranking_ablation.json.",
        "limits": _DRAFT_SCORE,
    },
    "ablasi.teratas": {
        "what": "Dua puluh kompetensi teratas golongan ini menurut skor golongan (nilai awal).",
        "how": "Diurutkan menurut status, lalu skor bentuk yang dipilih, lalu jumlah lowongan.",
        "source": "competency/ranking_ablation.py dan competency/priority.py "
                  "(class-priority-v1), ranking_ablation.json.",
        "limits": _DRAFT_SCORE,
    },
    "ablasi.geser": {
        "what": "Pengaruh menggeser batas golongan pada ukuran golongan dan jumlah kompetensi "
                "yang berpindah.",
        "how": "Setiap baris mengubah satu segi proses dan menghitung ulang ukuran golongan "
               "teknis inti dan proses rekayasa pada daftar kerja.",
        "source": "competency/ranking_ablation.py (ranking-ablation-v1, bagian class_switches).",
        "limits": "Batas golongan masih nilai awal yang belum disetujui peneliti.",
    },
    "ablasi.sel": {
        "what": "Jumlah kompetensi daftar kerja pada setiap sel okupasi dan golongan.",
        "how": "Kompetensi daftar kerja dihitung per okupasi teratasnya dan per golongan; "
               "lembar C-4 meminta sepuluh atau dua puluh teratas per sel.",
        "source": "competency/ranking_ablation.py (ranking-ablation-v1, bagian cell_sizes).",
        "limits": "Okupasi berlabel komunitas belum divalidasi. NDCG@K dan P@K baru dapat "
                  "dihitung setelah lembar C-4 diisi ahli.",
    },
    # ------------------------------------------------------------------ term map
    "termmap.peta": {
        "what": "Peta istilah pengetahuan dan alat atau teknologi: setiap titik satu istilah, "
                "ukurannya jumlah lowongan, dan titik berdekatan bila lowongan yang sama "
                "meminta keduanya.",
        "how": "Istilah KNOWLEDGE dan TOOL_TECHNOLOGY yang disebut sedikitnya 5 lowongan, "
               "paling banyak 250 per tag. Kemunculan bersama dalam lowongan diubah menjadi "
               "PPMI, diringkas dengan SVD menjadi 32 dimensi, lalu dikelompokkan secara "
               "aglomeratif (average linkage, jarak kosinus); jumlah kelompok adalah akar "
               "jumlah istilah yang dibulatkan, paling banyak 20. Letak titik dihitung dengan t-SNE (seed 20261120, "
               "perplexity 30).",
        "source": "competency/termmap.py (termmap-v1), berkas term_map.json yang disalin ke "
                  "samping profil.",
        "limits": "Kelompok dibentuk dari kemunculan bersama, bukan kemiripan makna; letak dan "
                  "jarak pada gambar hanya alat bantu menggambar. " + _RUN,
    },
    "termmap.kelompok": {
        "what": "Daftar kelompok istilah: jumlah istilah, jumlah pengetahuan dan alat, serta "
                "istilah yang paling sering diminta.",
        "how": "Kelompok diberi nomor menurut jumlah lowongan istilah-istilahnya; labelnya tiga "
               "istilah tersering.",
        "source": "competency/termmap.py (termmap-v1), term_map.json.",
        "limits": "Label kelompok dibuat otomatis dan bukan nama bidang yang disepakati.",
    },
    "termmap.istilah": {
        "what": "Istilah dalam kelompok yang disorot, dengan jumlah dan pangsa lowongannya.",
        "how": "Pangsa = lowongan yang menyebut istilah itu dibagi lowongan yang dianalisis "
               "run.",
        "source": "competency/termmap.py (termmap-v1), term_map.json.",
        "limits": "Pengenalan istilah bergantung pada ekstraktor dan leksikon yang belum diukur "
                  "terhadap standar emas.",
    },
    "termmap.kompetensi": {
        "what": "Kompetensi yang alat atau pengetahuannya memuat istilah kelompok ini (paling "
                "banyak 15).",
        "how": "Istilah kelompok dicocokkan (huruf kecil, nama sama) dengan teknologi, objek "
               "pengetahuan, dan pengetahuan pendamping setiap kompetensi; diurutkan menurut "
               "jumlah istilah yang cocok, lalu jumlah lowongan.",
        "source": "termmap_view.related_competencies, dari term_map.json dan profile.json.",
        "limits": "Pencocokan nama saja; kemunculan bersama tidak berarti istilah itu bagian "
                  "kompetensi.",
    },
    # ------------------------------------------------------------------ CP map
    "cp.tabel": {
        "what": "Setiap elemen Capaian Pembelajaran (CP) dalam cakupan, dengan jumlah kompetensi "
                "yang menjangkaunya dan lowongan di belakangnya.",
        "how": "Sebuah kompetensi menjangkau elemen bila kemiripannya dengan bagian elemen itu "
               "mencapai ambang cakupan sebagian; dengan aturan capability-part, hanya "
               "bagian yang menyatakan kemampuan (kata kerja beserta objeknya) yang dihitung. "
               "Satu lowongan dihitung "
               "sekali per elemen. Pangsa Indonesia dihitung terhadap lowongan Indonesia saja. "
               "Kolom \"Hanya melalui judul\" menghitung kompetensi yang dekat hanya melalui "
               "judul atau bagian tanpa kata kerja.",
        "source": "competency/reference_coverage.py (reference-coverage-v2), rujukan "
                  "spektrum-cp-v1 di DATA/spektrum_keahlian/reference_v1/, disalin ke "
                  "profile.json.",
        "limits": _CP,
    },
    "cp.tidak_terlihat": {
        "what": "Elemen CP yang tidak dijangkau kompetensi mana pun pada pilihan ini.",
        "how": "Elemen dengan nol kompetensi yang menjangkaunya diberi keterangan \"tidak "
               "terlihat pada lowongan\".",
        "source": "competency/reference_coverage.py (reference-coverage-v2).",
        "limits": "Keterangan ini tidak menilai elemen tersebut: lowongan jarang menyebut hal "
                  "dasar yang dianggap sudah dimiliki pelamar, dan penilaian atas capaian "
                  "pembelajaran nasional adalah wewenang ahli. " + _CP,
    },
    "cp.elemen": {
        "what": "Teks satu elemen CP dan lowongan di balik kompetensi yang menjangkaunya, per "
                "kelompok negara.",
        "how": "Teks dikutip dari dokumen rujukan dengan nomor halamannya. Lowongan dihitung "
               "sekali per elemen, per kelompok negara, dengan pangsa terhadap lowongan "
               "kelompok itu.",
        "source": "competency/reference_coverage.py (reference-coverage-v2), rujukan "
                  "spektrum-cp-v1.",
        "limits": _CP,
    },
    "cp.kompetensi_terdekat": {
        "what": "Kompetensi daftar kerja yang paling dekat dengan elemen ini (paling banyak 25), "
                "dengan kemiripan dan usulan cakupannya.",
        "how": "Kemiripan kosinus antara teks kompetensi dan bagian elemen; tercakup jelas pada "
               "0,65 ke atas dengan bagian yang menyatakan kemampuan, tercakup sebagian pada "
               "0,45 ke atas.",
        "source": "competency/reference_coverage.py (reference-coverage-v2).",
        "limits": "Kemiripan menunjukkan topik yang serupa, belum tentu kedalaman yang sama. "
                  + _CP,
    },
    # ------------------------------------------------------------------ framework steps
    "framework.corpus": {
        "what": "Korpus lowongan run ini: jumlah lowongan, kalimat, dan kelompok pemberi kerja "
                "atau templat, serta jendela waktunya.",
        "how": "Lowongan yang lolos aturan kelayakan korpus dipecah menjadi kalimat; lowongan "
               "yang teksnya hampir sama dihitung sebagai satu kelompok pemberi kerja atau "
               "templat. Jendela waktu berukuran enam bulan; jendela dengan kurang dari 200 "
               "lowongan tidak dipakai untuk analisis tren.",
        "source": "competency/framework.py (framework-summary-v1) dari bagian denominators "
                  "report.json dan jendela competency/temporal.py (temporal-v3; run sampai v20: temporal-v2).",
        "limits": "Korpus penelitian masih dikumpulkan setiap bulan; ini lowongan yang "
                  "terkumpul sejauh ini, dan lowongan bertanggal 2027-01-01 sampai 2027-06-30 "
                  "ditahan dari setiap pembacaan pengembangan.",
    },
    "framework.filter": {
        "what": "Unit bukti sebelum dan sesudah penyaring kalimat, per tag, dan porsi yang "
                "dibuang.",
        "how": "Kalimat diberi label lemah dari judul bagian lowongan; pengklasifikasi kecil "
               "(regresi logistik atas kata dan pasangan kata) dilatih pada label itu, ditambah "
               "aturan isi, lalu kalimat profil perusahaan, tunjangan, dan administrasi atau "
               "hukum dibuang. Kesesuaian pada keterangan teknis diukur terhadap label lemah "
               "pada lowongan yang tidak dipakai melatih.",
        "source": "governance/zoning.py (zoning-v2), bagian zone_filter pada report.json.",
        "limits": _ZONE + " Kesesuaian dengan label lemah bukan akurasi; berapa bukti ahli yang "
                  "terbuang baru dapat diukur setelah standar emas ada.",
    },
    "framework.extraction": {
        "what": "Jumlah unit bukti per tag yang dihasilkan ekstraktor.",
        "how": "Setiap kalimat yang lolos penyaring diberi rentang lima tag menurut pedoman "
               "anotasi; kompetensi dibangun dari SKILL_HARD saja.",
        "source": "Sumber bukti tertulis pada versi langkah ini (ekstraktor fivetag E0: aturan "
                  "dan leksikon); angka dari report.json.",
        "limits": "Ekstraktor belum diukur terhadap standar emas, sehingga belum diketahui "
                  "berapa rentang yang terlewat atau salah tag. " + _ZONE,
    },
    "framework.grouping": {
        "what": "Pengelompokan frasa SKILL_HARD menjadi rumpun: unit yang dapat dikelompokkan, "
                "yang masuk rumpun, yang tertinggal, jumlah rumpun, dan status audit rumpun.",
        "how": "Frasa disematkan dengan model kalimat multibahasa dan dikelompokkan dengan "
               "HDBSCAN. Pada korpus yang besar pengelompokan berjalan dua tahap: frasa yang "
               "cukup sering membentuk inti, lalu frasa lain ditempelkan ke inti terdekat bila "
               "cukup dekat; yang tidak cukup dekat tertinggal. Pekerjaan yang disebut setiap "
               "frasa dibaca untuk memecah rumpun penampung dan menggabungkan rumpun dengan "
               "pekerjaan yang sama; bila ambang penggabungan dipakai, rumpun yang berkemiripan "
               "kosinus sedikitnya 0,90 juga digabung. Setiap rumpun lalu diaudit.",
        "source": "competency/grouping.py (grouping-v2.4) dengan clustering/ dan "
                  "pipeline_scientific_audits.py; bagian grouping pada report.json.",
        "limits": "Penelusuran akar masalah (EXP-038) paling sering menemukan kesalahan pertama "
                  "pada tahap ini. " + _RUN,
    },
    "framework.structure": {
        "what": "Jumlah rumpun, kompetensi, rumpun dengan lebih dari satu tingkat, dan jumlah "
                "kompetensi per tingkat kognitif (grafik).",
        "how": "Kata kerja frasa dibaca ke tingkat Bloom; setiap tingkat yang diminta sedikitnya "
               "2 lowongan dalam satu rumpun menjadi satu kompetensi; \"none\" pada grafik "
               "adalah bagian tanpa kata kerja.",
        "source": "competency/structure.py (split_by_level), tabel "
                  "competency/verbs/bloom_verbs_v2.tsv; bagian levels pada report.json.",
        "limits": "Tabel kata kerja belum ditelaah ahli. " + _RUN,
    },
    "framework.weighting": {
        "what": "Kecukupan data waktu dan jumlah kompetensi menurut hasil uji tren.",
        "how": "Uji tren memakai regresi linear per kompetensi atas pangsa per jendela, dengan "
               "koreksi Benjamini-Hochberg (FDR 0,05); kurang dari tiga jendela berarti "
               "eksploratif. Bobot persistensi = 0,50 × peringkat pangsa terkini + 0,25 × "
               "peringkat tren + 0,25 × bagian prior yang sama untuk semua.",
        "source": "competency/temporal.py (temporal-v3; run sampai v20: temporal-v2) dan competency/smoothing.py "
                  "(smoothing-v1); bagian temporal pada report.json.",
        "limits": "Dengan sedikit jendela, \"tidak terdeteksi\" berarti belum dapat dikatakan. "
                  "Bobotnya nilai awal dan hanya mengurutkan di dalam satu status.",
    },
    "framework.future": {
        "what": "Berapa kompetensi daftar kerja mendapat nilai relevansi masa depan, apa yang "
                "menentukan nilainya, dan sumber rujukannya.",
        "how": "Keterampilan penyusun kompetensi dicocokkan dengan baris rujukan laporan "
               "eksternal; hanya baris yang boleh mengurutkan memberi nilai. Tabel sumber "
               "menyebut jumlah baris setiap sumber dan berapa yang sudah diperiksa terhadap "
               "laporannya.",
        "source": "competency/future.py (future-v1.1), future_relevance.json, diringkas oleh "
                  "competency/framework.py.",
        "limits": _FUTURE + " Berkas rujukannya masih rancangan yang belum diperiksa baris "
                  "demi baris.",
    },
    "framework.status": {
        "what": "Jumlah kompetensi per status kelayakan dan alasan yang menahan kompetensi "
                "pada status eksploratif.",
        "how": "Status diputuskan kontrak rekomendasi dari alasan penahan (rumpun tidak sahih, "
               "kurang dari 5 lowongan, terpotong, tidak menyebut pekerjaan, terlalu umum, "
               "keterpautan di bawah 0,80, okupasi belum terpetakan). Satu kompetensi dapat "
               "memiliki beberapa alasan.",
        "source": "competency/contract.py (versi aturannya tercatat pada berkas run atau profil); status_distribution pada report.json "
                  "dan alasan dari competencies.json.",
        "limits": _WAIT + " Ambang-ambangnya nilai awal.",
    },
    "framework.statements": {
        "what": "Hasil perumusan pernyataan: jumlah yang dirumuskan, diterima, ditolak, dibawa "
                "dari run sebelumnya, yang menyebut standar atau mutu, dan jumlah tanda.",
        "how": "Model bahasa menulis pernyataan dari bukti pasar; pemeriksa aturan dan model "
               "kedua memeriksanya; tanda diberikan oleh model penanda, aturan terlalu umum, "
               "dan aturan kalimat berulang.",
        "source": "competency/formulate.py (formulate-v6), formulated.json, diringkas oleh "
                  "competency/framework.py.",
        "limits": "Pernyataan belum ditelaah ahli; tanda tidak mengubah status. " + _RUN,
    },
    "framework.cek_run_sebelumnya": {
        "what": "Ketahanan daftar kandidat terhadap perbaikan ekstraktor: berapa kandidat run "
                "sebelumnya ditemukan lagi, dan tumpang tindih 25, 50, dan 100 teratas.",
        "how": "Kompetensi kedua run dipasangkan menurut kalimat asal buktinya (Jaccard "
               "sedikitnya 0,5). Kandidat adalah kompetensi daftar kerja, diurutkan menurut "
               "pangsa lowongan.",
        "source": "competency/robustness.py (robustness-v2), berkas robustness_v*_vs_v*.json "
                  "di samping run.",
        "limits": "Latihan metode pada run rekayasa (EXP-036), bukan temuan.",
    },
    "framework.cek_negara": {
        "what": "Kerangka dijalankan pada satu kelompok negara saja, lalu dibandingkan dengan run "
                "atas semua lowongan yang terkumpul.",
        "how": "Kompetensi run bagian dipasangkan dengan kompetensi run penuh yang memuat "
               "sebagian besar kalimat buktinya; pangsa dihitung ulang di dalam lowongan bagian "
               "itu. Dilaporkan porsi kandidat yang juga kandidat, tumpang tindih 25 teratas, dan "
               "korelasi Spearman pangsa.",
        "source": "competency/robustness.py (robustness-v2), robustness_country_groups.json.",
        "limits": "Latihan metode pada run rekayasa (EXP-036), bukan temuan.",
    },
    "framework.cek_pengaturan": {
        "what": "Pengaruh mengubah satu pengaturan (misalnya tanpa penyaring kalimat atau tanpa "
                "penggabungan rumpun) pada jumlah kompetensi dan kandidat.",
        "how": "Run varian dibandingkan dengan run ini; kandidat dipasangkan menurut kalimat "
               "asal buktinya.",
        "source": "competency/robustness.py (robustness-v2), "
                  "robustness_strata_settings_part1.json dan robustness_setting_core2.json.",
        "limits": "Latihan metode pada run rekayasa, bukan temuan.",
    },
    "framework.cek_waktu": {
        "what": "Apakah bobot persistensi meramalkan pangsa pada jendela waktu berikutnya lebih "
                "baik daripada pangsa terkini saja atau tren saja.",
        "how": "Jendela terakhir dipotong, bobot dihitung dari jendela sebelumnya, lalu "
               "korelasi Spearman dengan pangsa pada jendela yang dipotong. Kolom pembanding "
               "adalah hasil rata-rata pada data tiruan yang pangsanya tidak berubah.",
        "source": "competency/robustness.py (robustness-v2, time_check dan no_change_null), "
                  "robustness_time_v2.json.",
        "limits": "Satu titik asal ramalan, dan jendela adalah putaran pengumpulan yang berbeda "
                  "isinya; pemeriksaan diulang pada korpus penelitian yang sebenarnya.",
    },
    "framework.cek_akar": {
        "what": "Penelusuran akar masalah pada sampel kompetensi: penilaian baik, meragukan, "
                "atau buruk, dan tahap pertama yang keliru.",
        "how": "Setiap kompetensi sampel dinilai, dan kesalahan pertamanya ditelusuri ke tahap "
               "ekstraksi, pengelompokan, penyaring kalimat, penulisan pernyataan, atau tahap "
               "lain.",
        "source": "rootcause/final.json di samping run (EXP-038), diringkas oleh "
                  "competency/framework.py.",
        "limits": "Penilaian dilakukan oleh subagen model bahasa (Claude), bukan oleh ahli "
                  "(EXP-038). Sampelnya dipilih per lapisan, sehingga jumlah per tahap "
                  "menggambarkan sampel ini, bukan porsi setiap penyebab dalam daftar.",
    },
    "framework.profil_ini": {
        "what": "Jumlah kompetensi daftar kerja, yang ditampilkan di daftar utama, dan tugas "
                "umum yang perlu dirinci.",
        "how": "Daftar kerja adalah kompetensi yang statusnya bukan eksploratif biasa. Yang "
               "ditandai terlalu umum, bukan pekerjaan, atau berulang disembunyikan dari daftar "
               "utama. Tugas umum dihitung seperti pada daftar \"Tugas umum yang banyak "
               "diminta\".",
        "source": "profile.json; status dari competency.contract, tanda dari formulate-v6, tugas umum "
                  "dari common.general_duties.",
        "limits": _WAIT,
    },
}


def explain(where, key: str, *, suffix: str = "") -> None:
    """Draw the explanation `key` in `where`: the streamlit module (the page or the
    container it is in) or a container such as a column. `suffix` keeps the popover key
    unique when one entry is drawn more than once on a page."""
    import streamlit
    entry = EXPLAIN[key]                     # an unknown key fails before anything is drawn
    k = f"explain::{key}" + (f"::{suffix}" if suffix else "")
    if where is streamlit:
        C.explain(streamlit, entry, key=k)
    else:
        with where:
            C.explain(streamlit, entry, key=k)
