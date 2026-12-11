# DRAF KEPUTUSAN K13 — Mengeluarkan LinkedIn dari penelitian

**Status: DRAF, belum berlaku.** Disusun 11 Desember 2026 atas permintaan peneliti.
Keputusan ini baru berlaku setelah peneliti memutuskannya dan promotor menyetujuinya,
lalu dicatat sebagai K13 di `docs/corpus/SOURCE_AUDIT.md` §5. Selama status ini masih
draf, tidak ada data yang dikeluarkan dan tidak ada angka yang berubah.

**Rujukan:** `SOURCE_AUDIT.md` §2 butir 6, §3.3, §5 (K1, K5); proposal §3.4.1, §3.7,
Tabel 3.9, Tabel 3.10; `PREREG_pilot_gate.md`; `split_spec_v1.md`.

---

## 1. Keputusan yang diusulkan

> LinkedIn dikeluarkan dari penelitian ini. Tidak ada lagi pengumpulan dari LinkedIn.
> Lowongan LinkedIn yang sudah terkumpul tidak dihitung dalam N_eligible dan tidak
> dipakai dalam analisis apa pun. Sampel utama standar emas tidak memuat kalimat dari
> LinkedIn. Dua kalimat LinkedIn yang sudah masuk sampel pilot tetap di tempatnya
> karena sampel yang sudah di tangan anotator tidak boleh ditarik ulang, tetapi teks dan
> labelnya tidak pernah dirilis. Berkas mentah LinkedIn disimpan terpisah dari analisis
> dan hanya dihapus bila promotor menyetujuinya, dengan catatan berkas yang dihapus.

Keputusan ini **mencabut K1** (29 Oktober 2026: LinkedIn dipertahankan dengan pagar
operasional) dan **mengubah K5 untuk LinkedIn** (baris historis ikut N_eligible).
Untuk Glassdoor, K5 tidak berubah (lihat §6).

## 2. Alasan

1. **Ketentuan LinkedIn melarang pengambilan otomatis, dan LinkedIn menegakkannya di
   pengadilan.** Audit sumber sendiri mencatat ini di §3.3 (perkara *hiQ v. LinkedIn*
   berakhir dengan larangan permanen bagi hiQ pada 2022).
2. **K1 bertentangan dengan prinsip audit itu sendiri.** Prinsip 6 di §2 berbunyi:
   sumber yang ketentuannya melarang *scraping* secara eksplisit dan menegakkannya
   secara hukum (LinkedIn) tidak dipakai. K1 mempertahankan LinkedIn tanpa mengubah
   prinsip tersebut. Kedua bagian dokumen itu tidak bisa sama-sama benar.
3. **Izin sudah diminta dua kali dan tidak dijawab.** Peneliti menulis kepada LinkedIn
   untuk meminta izin pada [[TANGGAL SURAT PERTAMA]] dan tidak menerima jawaban. Surat
   kedua (`docs/etik/07_Letter_to_LinkedIn_permission`) dikirim pada [[TANGGAL SURAT
   KEDUA]] melalui [[SALURAN]], dengan batas jawaban [[BATAS JAWABAN]]. Surat itu
   menjelaskan apa yang sudah terkumpul, berjanji tidak mengumpulkan lagi tanpa izin
   tertulis, dan menyatakan bahwa tanpa jawaban sampai batas itu data LinkedIn tidak
   dipakai. Tidak adanya jawaban bukan izin. Pagar operasional K1 butir (d) sendiri meminta
   kanal ini ditinjau ulang bila ada keberatan dari platform.

   **Bila LinkedIn menjawab sebelum batas itu,** keputusan ini disesuaikan dengan
   jawabannya: bila LinkedIn mengizinkan, K13 tidak diperlukan (atau hanya mencakup
   pengumpulan baru); bila LinkedIn meminta data dihapus, §8 menjadi "hapus" tanpa
   pilihan lain. Sampel utama sebaiknya tetap ditarik tanpa LinkedIn bila penarikannya
   jatuh sebelum ada jawaban: kalimat yang tidak diambil tidak merugikan apa pun,
   sedangkan kalimat yang sudah dianotasi tidak bisa ditarik kembali.
4. **Biayanya kecil.** Angka di §3 menunjukkan LinkedIn menyumbang sedikit, dan sampel
   utama tetap memenuhi kuota dan batas minimum bahasa Indonesia tanpa LinkedIn.
5. **Penelitian ini akan dipublikasikan dengan data terbuka.** Artikel dataset akan
   merilis anotasi dengan cara SkillSpan (teks hanya dari sumber yang ketentuannya
   mengizinkan). Sumber yang ketentuannya paling tegas melarang lebih baik tidak ada di
   dalam data sejak awal daripada dijelaskan pengecualiannya kepada penelaah jurnal dan
   komisi etik.

## 3. Apa yang terdampak (diukur 11 Desember 2026)

Semua angka dihitung dari berkas di disk pada tanggal ini (catatan eksperimen EXP-066).

**Data mentah.** Lowongan LinkedIn ada di dua batch:

| Batch | Waktu pengumpulan | Baris | Dengan deskripsi | Lolos Tabel 3.9 (N_eligible) |
|---|---|---|---|---|
| `batch-000` (arsip lama, sebelum K1) | 29 Nov – 5 Des 2025 | 19.491 (Indonesia 1.832; ASEAN 1.304; OECD 16.355) | 0 | 0 (gagal syarat metadata) |
| `batch-002c` (dengan K1) | 29 Okt 2026 | 600 baris, 397 lowongan unik, Indonesia saja | 525 | **263** |

(Audit §3.3 menyebut "±10,5 ribu baris" LinkedIn di batch-000; hitungan berkas
sekarang 19.491 baris.)

**N_eligible** (tangga 9 Desember 2026, `governance_ladder_20261209T165817Z`):
Indonesia 6.280, termasuk 263 dari LinkedIn (4,2%; 238 berbahasa Inggris, 25 berbahasa
Indonesia). Tanpa LinkedIn: **6.017**. Target proposal untuk Indonesia adalah 10.000;
target itu memang belum tercapai, dengan atau tanpa LinkedIn. ASEAN dan OECD tidak
berubah (tidak ada lowongan LinkedIn yang lolos di sana).

**Kumpulan kalimat** (`sentence_pool.parquet`, dibangun 16 November 2026): 235 lowongan
LinkedIn, 5.974 kalimat dari 662.248 (0,9%), semuanya strata Indonesia.

**Sampel pilot** (`pilot_100`): 2 dari 100 kalimat berasal dari LinkedIn (keduanya strata
Indonesia, keduanya dari iklan berbahasa Inggris). **Sampel latihan** (`practice_10`):
tidak ada.

**Sampel utama** (`main_1200`, belum ditarik): dua tarikan uji di memori, dengan benih
dan aturan yang sama, tanpa menulis berkas:

| | Tanpa keputusan | Dengan K13 |
|---|---|---|
| Jumlah kalimat | 1.200 | 1.200 |
| Indonesia / ASEAN / OECD | 540 / 240 / 420 | 540 / 240 / 420 |
| Kalimat berbahasa Indonesia atau campuran di strata Indonesia | 326 (60,4%) | 326 (60,4%) |
| Batas minimum rancangan untuk strata Indonesia | 60% | 60% |
| Kalimat dari LinkedIn | 15 | 0 |
| Kalimat kandidat yang dikeluarkan | — | 160 (dari 95 lowongan) |

Jadi tanpa keputusan ini, sampel utama akan memuat 15 kalimat LinkedIn. Dengan
keputusan ini, kuota strata dan batas minimum bahasa Indonesia tetap terpenuhi.

**Yang tidak berubah:** tidak ada lowongan LinkedIn yang pernah ada di repositori publik.
Pemeriksaan riwayat sebelum pembersihan 17 November 2026 (bundel cadangan) menemukan
bahwa berkas data yang pernah tersimpan di sana mencatat Indeed sebagai sumber; kata
"LinkedIn" di dalamnya adalah nama pemberi kerja atau teks iklan. Tiga berkas CSV
sumber batch-000 yang memuat baris LinkedIn tidak pernah masuk ke git.

## 4. Cara melaksanakannya

Kode untuk keputusan ini sudah disiapkan dan **dalam keadaan mati**. Satu sakelar
mengendalikan tiga akibat:

- Register: `governance/configs/source_exclusions.json` (`source-exclusions-v1`), yang
  sekarang memuat LinkedIn dengan status `draft`. Status draf tidak mengeluarkan apa pun.
- Akibat 1, pengumpulan: `acquisition/run_batch.py` menolak batch yang mengambil dari
  sumber yang dikeluarkan, sebelum kueri pertama.
- Akibat 2, kelayakan: `governance/ladder.py` (versi tata kelola 1.1.0) tidak menghitung
  lowongan dari sumber itu dalam N_eligible. Laporan tangga menuliskan berapa yang
  dikeluarkan (`N_excluded_by_source_decision`) dan keputusan mana yang diterapkan.
  Profil korpus memberinya hasil "Sumber dikeluarkan oleh keputusan".
- Akibat 3, sampel utama: `gold_standard/sample.py` tidak mengambil kalimat dari sumber
  itu untuk `main_1200`. Sampel pilot dan latihan tidak ditarik ulang. Manifes sampel
  utama mencatat keputusan dan jumlah kalimat yang dikeluarkan.
- Uji: `tests/test_source_exclusions.py` (10 uji).

**Langkah setelah keputusan disetujui:**

1. Di `source_exclusions.json`, ubah entri LinkedIn: `status` menjadi `"agreed"`,
   `agreed_on` menjadi tanggal persetujuan (format TTTT-BB-HH), dan `agreed_by` menjadi
   siapa yang menyetujui (misalnya "peneliti; promotor, lisan"). Kode menolak status
   `agreed` tanpa tanggal dan nama.
2. Catat K13 di `SOURCE_AUDIT.md` (teksnya di §7 dokumen ini).
3. Jalankan ulang tangga: `.\run.ps1 -m governance.ladder` (atau
   `.venv-ml\Scripts\python.exe -m governance.ladder`). N_eligible Indonesia akan turun
   dari 6.280 menjadi 6.017 bila tidak ada batch baru sejak 9 Desember.
4. Bangun ulang profil korpus: `python -m governance.corpus_profile build`.
5. Tarik sampel utama seperti yang direncanakan: `python -m gold_standard.sample --main`.
   Sampel pilot dan latihan diperiksa sama dengan yang di disk, lalu sampel utama
   ditarik tanpa LinkedIn.
6. Perbarui `docs/CONFIG_REGISTRY.md` (`python -m governance.config_registry`) dan catat
   langkah ini di `EXPERIMENT_LOG.md`.

**Batasan yang perlu diketahui.** Kumpulan kalimat (`sentence_pool.parquet`) tidak
dibangun ulang sebelum sampel utama ditarik (`split_spec_v1.md`, bagian 2 butir 1).
Kalimat LinkedIn karenanya tetap ada di berkas itu sampai pembangunan ulang berikutnya,
tetapi sampel utama tidak mengambilnya. Run kompetensi yang sudah ada adalah run
rekayasa (bukan temuan) yang masih memuat LinkedIn. Run yang dikutip di disertasi atau
artikel harus dijalankan pada kumpulan yang dibangun ulang dari tangga baru.

## 5. Dua kalimat LinkedIn di sampel pilot

Sampel pilot sudah ditarik pada 16 November 2026 dan sudah berada di tangan anotator. Aturan
penelitian ini melarang menarik ulang sampel yang mungkin sudah dianotasi, dan aturan gerbang
pilot (`PREREG_pilot_gate.md`) sudah didaftarkan sebelum anotasi dimulai.

**Usulan (direkomendasikan):** kedua kalimat tetap di sampel pilot dan ikut dihitung di
gerbang pilot seperti yang didaftarkan. Teks dan label keduanya tidak pernah dirilis.
Hal ini dilaporkan sebagai penyimpangan di disertasi dan di artikel dataset: "Dua dari
100 kalimat pilot berasal dari sumber yang kemudian dikeluarkan (K13); keduanya
dihitung dalam gerbang pilot sesuai pendaftaran, tetapi tidak dirilis."

**Alternatif:** gerbang pilot dihitung pada 98 kalimat. Ini juga penyimpangan dari
pendaftaran (n berubah setelah data ada) dan tidak dianjurkan. Dua kalimat tidak
mengubah arah keputusan gerbang secara berarti, tetapi mengubah n yang didaftarkan
adalah penyimpangan yang lebih besar daripada mempertahankannya.

Pilihan peneliti: [ ] usulan  [ ] alternatif

## 6. Yang tidak termasuk keputusan ini

- **Glassdoor.** Baris Glassdoor historis (batch-000, 5.560 baris, 1.021 lowongan lolos
  di strata OECD; 5 kalimat di pilot, 2 di sampel latihan) tetap mengikuti K5.
  Ketentuan Glassdoor juga melarang pengambilan otomatis, tetapi prinsip 6 audit
  memakai dua syarat: melarang secara eksplisit **dan** menegakkannya secara hukum.
  Untuk Glassdoor, syarat kedua belum diperiksa. Bila promotor menanyakannya, jawaban
  yang jujur adalah bahwa Glassdoor belum tercatat di audit (temuan EXP-051) dan perlu
  diaudit tersendiri. Keputusan untuk Glassdoor, bila ada, menjadi K14 dan memakai
  register yang sama.
- **Indeed** (K2) tidak berubah.
- **Pengambil lama** di `job_scraping/` (sebelum persetujuan proposal) masih memuat
  LinkedIn di daftar situsnya. Modul itu berstatus ADAPT dan tidak dijalankan oleh
  pengumpulan bulanan. Register ini tidak mengendalikannya; bila modul itu dipakai lagi,
  ia harus dibaca ulang lebih dahulu.

## 7. Teks yang dimasukkan ke `SOURCE_AUDIT.md` setelah disetujui

**Baris baru di tabel §5:**

| K13 | Mengeluarkan LinkedIn dari penelitian (mencabut K1; mengubah K5 untuk LinkedIn): tidak ada pengumpulan lagi; lowongan LinkedIn tidak dihitung dalam N_eligible dan tidak dipakai dalam analisis; sampel utama tanpa LinkedIn; 2 kalimat pilot tetap (tidak ditarik ulang), tidak dirilis, dilaporkan sebagai penyimpangan; berkas mentah dipisahkan dan hanya dihapus dengan persetujuan promotor | Diminta peneliti [[TANGGAL]] setelah permintaan izin kepada LinkedIn tidak dijawab | **SETUJU ([[TANGGAL]] — promotor OK, [[lisan/tertulis]])** — `governance/configs/source_exclusions.json` (`source-exclusions-v1`); N_eligible Indonesia 6.280 → 6.017 (tangga [[STEMPEL]]) |

**Ubah baris K1** di kolom keputusan: tambahkan "— **dicabut oleh K13 ([[TANGGAL]])**".

**Ubah baris LinkedIn** di tabel §1 menjadi: "**DIKELUARKAN** (K13, [[TANGGAL]]) —
mencabut K1; tidak ada pengumpulan; tidak ada lowongan LinkedIn dalam analisis."

**Tambahkan di akhir §3.3:** "**KEPUTUSAN (K13, [[TANGGAL]]): DIKELUARKAN.** K1 dicabut.
Permintaan izin peneliti kepada LinkedIn ([[TANGGAL SURAT]]) tidak dijawab; prinsip 6
berlaku. Lowongan batch-002c (263 lolos) dan batch-000 (tanpa deskripsi, 0 lolos)
tidak dipakai; berkas mentah disimpan terpisah dari analisis."

**Status dokumen:** naikkan ke v1.9 dan tambahkan baris riwayat:
"| 1.9 | [[TANGGAL]] | +K13: LinkedIn dikeluarkan (mencabut K1; K5 berubah untuk
LinkedIn). Register `source-exclusions-v1`. 2 kalimat pilot tetap, tidak dirilis. |"

**Sesuaikan juga** `governance/configs/tabel_3_9_v1.json`, catatan `conditional_platforms`
(kalimat "K1 was also decided: LinkedIn stays..."), dan `ACQUISITION_CADENCE.md` baris
LinkedIn/Glassdoor.

## 8. Berkas mentah LinkedIn

Berkas mentah (`DATA/corpus_raw/batch-000/` sebagian, `DATA/corpus_raw/batch-002c/`
seluruhnya, dan tiga CSV sumber batch-000 di `DATA/preprocessing/`) tidak dibaca oleh
analisis mana pun setelah keputusan ini berlaku, karena tangga sudah mengeluarkannya.
Prinsip lapisan mentah kekal (audit §4 butir 1) menyatakan berkas mentah tidak diubah.

**Usulan:** berkas disimpan apa adanya sampai promotor memutuskan penghapusan. Bila
dihapus, catatan penghapusan memuat nama berkas, ukuran, hash SHA-256, tanggal, dan
siapa yang menyetujui, dan disimpan di `EXPERIMENT_LOG.md`. batch-000 juga memuat
sumber lain (Indeed, Glassdoor), sehingga yang dihapus hanya baris LinkedIn dan berkas
batch itu ditulis ulang dengan manifes baru. Itu perubahan pada lapisan mentah yang
harus dicatat sebagai penyimpangan dari prinsip kekal.

Pilihan peneliti: [ ] simpan terpisah sampai akhir studi  [ ] hapus setelah persetujuan
promotor  [ ] lainnya: ____________

## 9. Yang perlu diperbarui di dokumen lain setelah disetujui

- **Proposal / disertasi §3.7 (etika):** satu paragraf tentang K13 dan alasannya.
- **Paket etik** (`docs/etik/05_Rencana_Pengelolaan_Data`): tabel ketentuan per sumber
  mencatat LinkedIn sebagai "dikeluarkan (K13)".
- **Artikel dataset (artikel 2):** bagian sumber data dan ketersediaan data menyebut
  bahwa satu sumber dikeluarkan setelah penarikan pilot, bahwa 2 kalimat pilot berasal
  darinya, dan bahwa teks serta labelnya tidak dirilis.

## 10. Catatan persetujuan

Persetujuan promotor dalam penelitian ini diberikan secara lisan (keputusan peneliti, 3
Desember 2026). Catatan di bawah ini cukup diisi oleh peneliti.

- Diputuskan oleh peneliti pada: [[TANGGAL]]
- Disetujui promotor pada: [[TANGGAL]] ([[lisan/tertulis]])
- Pilihan §5 (pilot): [[usulan/alternatif]]
- Pilihan §8 (berkas mentah): [[pilihan]]
- Dicatat di `SOURCE_AUDIT.md` v1.9 pada: [[TANGGAL]]
