"""Admin dashboard: the operator's view of runs, audits and human review queues.

    .venv-ml\\Scripts\\streamlit.exe run dashboard_v3/admin.py --server.port 8502 --server.address 127.0.0.1

(on this computer only; see the note in public.py)

What an operator can do here:
  * look at every competency run: its counts, its figures, the validity status
    of each evidence group;
  * work through the two human review queues the pipeline produces — the D1/D2
    conflicts routed to a person, and the competency statements — and save the
    decisions next to the run;
  * publish a versioned profile from a run (as a draft unless the box "sah untuk
    dirilis" is ticked: that box is a person's decision about the study, never
    a default);
  * read the experiment log and see what the monthly collection would do;
  * explore the postings collected so far, by source, category, time and Tabel 3.9
    outcome, open one posting's text (through the hold-back guard) and see the
    extractor's labels ("Jelajah data", explorer_view.py);
  * see what a run did NOT put into its working list and why: postings whose phrases
    are held back, sit in no family or were not read at all ("Di luar daftar",
    outside_view.py; read-only, from the side files of competency.outside);
  * see market demand against coverage in the national CP on a four-box chart (a DRAFT,
    quadrant_view.py; read-only, it proposes nothing);
  * look at the frozen expert-review packages and at the DACUM chart and the
    demand-theme audit of a run (read-only: a package is frozen and its
    workbooks are written from the command line, never from here).

What it deliberately cannot do: start a collection round, call a paid model,
touch the gold standard, or freeze or write a review package. Those are run
from the command line by a person who has read what they do.
"""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard_v3 import common as C                                       # noqa: E402
from dashboard_v3 import explanations as EX                               # noqa: E402

st.set_page_config(page_title="Dasbor Admin, Profil Kompetensi RPL", layout="wide")
st.title("Dasbor Admin")
# The page's wording is natural and formal Indonesian (the researcher, 2026-12-03: "it is
# better to make every text in the UI more humanized, but formal"). The page names below are
# compared in the code and by the tests, so they stay as they are.
st.caption("Halaman ini untuk pengelola penelitian. Di sini Anda dapat melihat hasil setiap run "
           "(satu kali pengolahan data oleh kerangka), mengisi dua antrean telaah, melihat paket "
           "telaah ahli, dan menerbitkan profil. Dasbor ini tidak menjalankan pengumpulan "
           "lowongan, tidak memanggil model berbayar, tidak menyentuh standar emas (data acuan "
           "anotasi ahli), dan tidak membekukan atau menulis paket telaah.")

runs = C.list_runs()
from dashboard_v3 import explorer_view                                     # noqa: E402
from dashboard_v3 import outside_view                                      # noqa: E402
from dashboard_v3 import quadrant_view                                     # noqa: E402
page = st.sidebar.radio("Halaman", ["Run", "Audit kelompok", "Telaah konflik D1/D2",
                                    "Telaah pernyataan", "Paket telaah ahli",
                                    "Terbitkan profil", "Log eksperimen", "Koleksi lowongan",
                                    explorer_view.PAGE, outside_view.PAGE, quadrant_view.PAGE,
                                    "Pemeringkatan per golongan"])
run = st.sidebar.selectbox("Pilih run", runs, format_func=lambda p: p.name) if runs else None


# what the workbooks mask, as a reader sees it (display only; an unknown name as it is)
MASKED_LABEL = {"posting_id": "kode lowongan", "internal_id": "kode internal",
                "url": "alamat tautan", "email": "alamat surel", "phone": "nomor telepon",
                "employer": "nama perusahaan"}


def need_run():
    if run is None:
        st.info("Belum ada run yang tersimpan.")
        st.caption("Keterangan teknis: buat run dengan perintah "
                   "python -m competency.pipeline e0 --tag <nama>.")
        st.stop()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if page == "Run":
    need_run()
    report = C.load_json(run / "report.json")
    # the run's own notice, word for word, after an Indonesian explanation of the notice
    # competency.pipeline writes on an engineering run (ENGINEERING_NOTICE)
    st.warning(("Run ini adalah run rekayasa: buktinya berasal dari ekstraktor yang akurasinya "
                "belum diukur terhadap standar emas, sehingga kompetensi yang dihasilkan bukan "
                "temuan. " if str(report["notice"]).startswith("ENGINEERING RUN") else "")
               + "Catatan pada run ini: " + report["notice"])
    a, b, c, d = st.columns(4)
    a.metric("Lowongan", f"{report['denominators']['n_postings']:,}")
    b.metric("Unit bukti", f"{report['n_evidence']:,}")
    c.metric("Kelompok bukti", f"{report['grouping']['n_groups']:,}")
    d.metric("Pernyataan kompetensi", f"{report['n_competencies']:,}")
    EX.explain(st, "admin.run.angka")
    st.write(f"Sumber bukti: {report['evidence_source']}. Lama pemrosesan: "
             f"{report['seconds']:.0f} detik.")
    st.caption("Keterangan teknis: ringkasan angka dari laporan run (report.json).")
    st.json({k: report[k] for k in ("n_evidence_by_tag", "status_distribution", "contract",
                                    "mapping", "temporal", "coverage") if k in report},
            expanded=False)
    EX.explain(st, "admin.run.json")
    figs = sorted((run / "figures").glob("*.png")) if (run / "figures").is_dir() else []
    if figs:
        EX.explain(st, "admin.run.gambar")
        for f in figs:
            st.image(str(f))
    else:
        st.info("Belum ada gambar untuk run ini.")
        st.caption(f"Keterangan teknis: buat gambarnya dengan perintah "
                   f"python -m competency.figures run {run}.")

elif page == "Audit kelompok":
    need_run()
    groups = C.load_json(run / "groups.json")
    st.write("Halaman ini menampilkan status kesahihan setiap kelompok bukti pada run yang "
             "dipilih. Kelompok yang berstatus sahih tidak ditampilkan dalam tabel pada awalnya; "
             "Anda dapat memilihnya pada saringan status.")
    st.bar_chart(C.counts(groups, lambda g: C.code_text(g["status"])), horizontal=True,
                 color=C.BLUE)
    EX.explain(st, "admin.audit.grafik")
    pick = st.multiselect("Status kelompok", sorted({g["status"] for g in groups}),
                          default=sorted({g["status"] for g in groups} - {"sahih"}),
                          format_func=C.code_text)
    st.dataframe([{"Kelompok": g["group_id"], "Status": C.code_text(g["status"]),
                   "Label": g["label"],
                   "Lowongan": g["n_postings"], "Kohesi": round(g["cohesion"], 2),
                   "Catatan": ", ".join(g["status_flags"]),
                   "Anggota": "; ".join(m["text"] for m in g["members"][:6])}
                  for g in groups if g["status"] in pick], hide_index=True,
                 width="stretch")
    EX.explain(st, "admin.audit.tabel")

elif page == "Telaah konflik D1/D2":
    need_run()
    sheet = run / "d3_conflicts_for_human_review.csv"
    if not sheet.is_file():
        st.info("Belum ada lembar konflik D1/D2 untuk run ini.")
        st.caption(f"Keterangan teknis: buat lembarnya dengan perintah "
                   f"python -m fivetag.conflict_routing {run}.")
        st.stop()
    rows = read_csv(sheet)
    final = [k for k in rows[0] if k.startswith("FINAL")][0]
    done = sum(1 for r in rows if r[final].strip())
    st.write(f"Sebanyak {len(rows)} konflik antara D1 dan D2 (dua pengklasifikasi yang "
             f"menentukan tag sebuah frasa) menunggu keputusan penelaah; {done} di antaranya "
             f"sudah diisi. Pilihan pada kolom keputusan adalah kode lima tag (SH, SS, KN, TT, WB) "
             f"atau NONE bila frasa tidak termasuk tag mana pun.")
    st.caption("Keterangan teknis: aturan risiko yang menentukan konflik mana yang diserahkan "
               "kepada penelaah tercatat dalam docs/experiments/PREREG_d3_conflict_routing.md.")
    EX.explain(st, "admin.konflik.lembar")
    edited = st.data_editor(rows, hide_index=True, width="stretch",
                            disabled=[k for k in rows[0] if k not in (final, "note")],
                            column_config={final: st.column_config.SelectboxColumn(
                                options=["", "SH", "SS", "KN", "TT", "WB", "NONE"])})
    if st.button("Simpan keputusan"):
        write_csv(sheet, edited)
        st.success("Keputusan sudah disimpan.")

elif page == "Telaah pernyataan":
    need_run()
    comps = C.load_json(run / "competencies.json")
    path = run / "review_statements.csv"
    old = {r["competency_id"]: r for r in read_csv(path)} if path.is_file() else {}
    rows = [{"competency_id": c["competency_id"], "pernyataan": c["statement"]["text"],
             "status": c["contract"]["status"], "lowongan": c["n_postings"],
             "keputusan": old.get(c["competency_id"], {}).get("keputusan", ""),
             "perbaikan": old.get(c["competency_id"], {}).get("perbaikan", ""),
             "catatan": old.get(c["competency_id"], {}).get("catatan", "")} for c in comps]
    st.info("Halaman ini adalah daftar kerja internal, bukan telaah ahli. Telaah ahli memakai "
            "lembar C-1 sampai C-4 dari paket instrumen C v3.0; paket itu dibekukan dan ditulis "
            "melalui baris perintah (lihat halaman 'Paket telaah ahli').")
    st.write("Keputusan yang Anda isi disimpan di samping run dan tidak mengubah hasil run. "
             "Status 'siap ditelaah formal' tetap memerlukan telaah ahli yang tercatat. Pilihan "
             "keputusan: terima, perbaiki (tuliskan perbaikannya), atau tolak.")
    EX.explain(st, "admin.telaah.lembar")
    # the column keys are the stored CSV header; only the shown title of the id changes
    edited = st.data_editor(rows, hide_index=True, width="stretch",
                            disabled=["competency_id", "pernyataan", "status", "lowongan"],
                            column_config={"competency_id": st.column_config.TextColumn(
                                               "kode kompetensi"),
                                           "keputusan": st.column_config.SelectboxColumn(
                                               options=["", "terima", "perbaiki", "tolak"])})
    if st.button("Simpan telaah"):
        write_csv(path, edited)
        st.success(f"Telaah sudah disimpan dalam berkas {path.name}.")

elif page == "Paket telaah ahli":
    # read-only: the files of competency/review_package.py, read as plain JSON
    st.write("Halaman ini hanya untuk melihat. Paket telaah ahli dibekukan, dan buku kerjanya "
             "ditulis, melalui baris perintah, masing-masing satu kali. Paket yang berasal dari "
             "run rekayasa, atau yang dibuat sebelum korpus dinyatakan valid, adalah GLADI "
             "(latihan prosedur, bukan telaah yang sebenarnya) dan tidak dikirim kepada penelaah.")
    st.caption("Keterangan teknis: python -m competency.review_package freeze --run <run> "
               "--release <kode>, lalu python -m competency.review_package sheets --release <kode>.")
    pkg_root = C.data_root() / "review_packages"
    manifests = sorted(pkg_root.glob("*/FROZEN.json")) if pkg_root.is_dir() else []
    if not manifests:
        st.info("Belum ada paket telaah ahli.")
    else:
        pkgs = []
        for f in manifests:
            m = C.load_json(f)
            log = C.load_json(f.parent / "sheets.json") if (f.parent / "sheets.json").is_file() \
                else None
            sel = m.get("selection") or {}
            pkgs.append({"Rilis": m["release"], "Jenis": m.get("kind", ""),
                         "Tanggal dibekukan": m.get("frozen_on", ""),
                         "Run sumber": m.get("source_run", ""),
                         "C-3 (kelompok)": sel.get("n_families_c3"),
                         "C-1 dan C-2 (pernyataan)": sel.get("n_statements_c1_c2"),
                         "C-4 (butir)": sel.get("n_items_c4"),
                         "Buku kerja yang sudah ditulis": len((log or {}).get("written") or []),
                         "_m": m, "_log": log})
        st.dataframe([{k: v for k, v in p.items() if not k.startswith("_")} for p in pkgs],
                     hide_index=True, width="stretch")
        EX.explain(st, "admin.paket.daftar")
        i = st.selectbox("Pilih paket", list(range(len(pkgs))),
                         format_func=lambda i: pkgs[i]["Rilis"])
        m, log = pkgs[i]["_m"], pkgs[i]["_log"]
        if m.get("gladi"):
            st.warning("Paket ini adalah GLADI (latihan prosedur), bukan paket telaah ahli. Mohon "
                       "paket ini tidak dikirim kepada penelaah. Alasannya: "
                       + "; ".join(m.get("gladi_reasons") or []))
        cfg = m.get("config") or {}
        st.write(f"Kalimat lowongan apa adanya: "
                 f"{'disertakan (dengan izin peneliti)' if cfg.get('allow_verbatim_sentences') else 'tidak disertakan'}"
                 f". Frasa yang hanya berasal dari satu kelompok pemberi kerja: "
                 f"{'disertakan (dengan izin peneliti)' if cfg.get('allow_unique_phrases') else 'tidak disertakan'}"
                 f". Status sistem pada lembar C-3: {'ditampilkan' if cfg.get('show_system_status_c3') else 'tidak ditampilkan'}.")
        st.caption(f"Keterangan teknis: seed {cfg.get('seed')}, K {cfg.get('c4_k')}; versi, "
                   f"pilihan, sidik formulir, dan daftar tema paket ini ada di bawah.")
        st.json({"versi": m.get("versions"), "pilihan": m.get("selection"),
                 "sidik formulir (SHA-256, 16 karakter pertama)": (m.get("forms_sha256") or "")[:16],
                 "daftar tema": m.get("inputs", {}).get("theme_list")}, expanded=False)
        EX.explain(st, "admin.paket.rincian")
        if log:
            st.dataframe([{"Berkas": w["file"], "Langkah": w.get("step", ""),
                           "Sel yang diperiksa": w["n_cells_checked"],
                           **{f"Disamarkan: {MASKED_LABEL.get(k, k)}": v
                              for k, v in (w.get("masked") or (
                               log.get("masked") or {}).get(
                               w["file"].rsplit("_", 1)[-1].split(".")[0], {})).items()}}
                          for w in log.get("written") or []], hide_index=True, width="stretch")
            EX.explain(st, "admin.paket.buku_kerja")
            cov = log.get("employer_coverage") or {}
            st.caption(f"Nama perusahaan yang terbaca: {log.get('employer_names_read')}. Lowongan "
                       f"yang ditampilkan tanpa nama perusahaan tercatat: "
                       f"{log.get('postings_shown_without_a_recorded_employer')}"
                       + (f" (cakupan {cov['share']:.0%})" if cov.get("share") is not None
                          else "") + ". Lembar C-3 (langkah 2) diberikan lebih dahulu; paket "
                       "langkah 3 diberikan setelah lembar C-3 dikembalikan. Mohon baca setiap "
                       "buku kerja sebelum dikirim.")
        else:
            st.info("Buku kerja paket ini belum ditulis.")
    if run is not None:
        st.subheader(f"Bagan DACUM dan audit tema untuk run {run.name}")
        st.caption("DACUM (Developing A Curriculum) menyusun tugas-tugas sebuah okupasi ke dalam "
                   "area tugas; audit tema memeriksa tema permintaan terhadap korpus ini.")
        chart_f, audit_f = run / "dacum_chart.json", run / "theme_audit.json"
        if chart_f.is_file():
            ch = C.load_json(chart_f)
            n = ch.get("counts") or {}
            a, b, c, d = st.columns(4)
            a.metric("Tugas", n.get("n_tasks", 0))
            b.metric("Area tugas", n.get("n_duty_areas", 0))
            c.metric("Okupasi (resmi / komunitas)",
                     f"{n.get('n_okupasi_official', 0)} / {n.get('n_okupasi_community', 0)}")
            d.metric("Tugas umum", n.get("n_general_duties") or 0)
            EX.explain(st, "admin.paket.dacum_angka")
            if ch.get("okupasi"):
                st.dataframe([{"Okupasi": o["okupasi"], "Jenis": o["label"],
                               "Area tugas": len(o["duty_areas"]), "Tugas": o["n_tasks"],
                               "Lowongan": o["n_postings"]} for o in ch["okupasi"]],
                             hide_index=True, width="stretch")
                EX.explain(st, "admin.paket.dacum_okupasi")
        else:
            st.info("Belum ada bagan DACUM untuk run ini.")
            st.caption(f"Keterangan teknis: buat bagannya dengan perintah "
                       f"python -m competency.dacum --run {run}.")
        if audit_f.is_file():
            au = C.load_json(audit_f)
            st.warning(au.get("list_label", ""))
            st.dataframe([{"Tema": t["label"], "Putusan": t["verdict_label"],
                           "Lowongan yang menyebut tema": t["postings"]["mentioned"]["n_postings"],
                           "Lowongan yang menyebutnya dalam frasa keterampilan teknis":
                               t["postings"]["in_hard_skill_phrase"]["n_postings"],
                           "Direkomendasikan dari korpus ini?": t.get("recommended_label", "")}
                          for t in au.get("themes") or []], hide_index=True, width="stretch")
            EX.explain(st, "admin.paket.tema")
        else:
            st.info("Belum ada audit tema untuk run ini.")
            st.caption(f"Keterangan teknis: buat auditnya dengan perintah "
                       f"python -m competency.themes --run {run}.")

elif page == "Terbitkan profil":
    need_run()
    profiles = C.list_profiles()
    st.write("Setiap versi profil hanya ditulis satu kali. Bila ada koreksi, silakan terbitkan "
             "sebagai versi baru. Tanpa centang \"Sah untuk dirilis\", profil diterbitkan sebagai "
             "draf.")
    version = st.text_input("Nomor versi (misalnya 2026-2)")
    previous = st.selectbox("Bandingkan dengan versi sebelumnya", [None] + profiles,
                            format_func=lambda p: "tidak dibandingkan" if p is None else p["label"])
    valid = st.checkbox("Sah untuk dirilis (korpus sah, telaah ahli selesai, dan stabilitas "
                        "sudah diuji)", value=False,
                        help="Centang hanya bila ketiga syarat itu benar-benar terpenuhi. "
                             "Keputusan ini adalah keputusan peneliti tentang studi, bukan "
                             "pengaturan bawaan.")
    if st.button("Terbitkan") and version.strip():
        from competency import profile as PF
        try:
            p = PF.build(run, version.strip(), previous=previous["path"] if previous else None,
                         valid_for_release=valid, profiles_dir=C.profiles_dir())
            kind = {"drafts": "draf", "releases": "rilis"}.get(p["identity"]["kind"],
                                                                p["identity"]["kind"])
            st.success(f"Profil sudah diterbitkan sebagai {kind}.")
            st.caption(f"Keterangan teknis: lokasi berkas {p['out_dir']}")
        except PF.ProfileError as exc:
            st.error("Profil belum dapat diterbitkan. Penyebab dan langkah perbaikannya "
                     "dijelaskan pada keterangan teknis di bawah ini.")
            st.caption(f"Keterangan teknis: {exc}")
    st.dataframe([{"Versi": p["version"],
                   "Jenis": {"drafts": "draf", "releases": "rilis"}.get(p["kind"], p["kind"])}
                  for p in profiles], hide_index=True)
    EX.explain(st, "admin.terbit.daftar")

elif page == "Log eksperimen":
    path = C.REPO_ROOT / "docs" / "experiments" / "EXPERIMENT_LOG.md"
    st.markdown(path.read_text(encoding="utf-8") if path.is_file()
                else "Catatan eksperimen tidak ditemukan.")
    figs = sorted((C.REPO_ROOT / "docs" / "experiments" / "figures").glob("*.png"))
    EX.explain(st, "admin.log.gambar")
    for f in figs:
        st.image(str(f))

elif page == "Koleksi lowongan":
    st.write("Halaman ini hanya untuk melihat. Pengumpulan lowongan dijalankan melalui baris "
             "perintah, tidak dari halaman ini. Tombol di bawah hanya menampilkan status "
             "pengumpulan bulanan.")
    st.caption("Keterangan teknis: perintah pengumpulannya adalah "
               "python -m acquisition.monthly run --go.")
    EX.explain(st, "admin.koleksi.status")
    if st.button("Lihat status pengumpulan bulanan"):
        out = subprocess.run([sys.executable, "-m", "acquisition.monthly", "status"],
                             cwd=C.REPO_ROOT, capture_output=True, text=True, encoding="utf-8",
                             errors="replace")
        st.code(out.stdout or out.stderr)

elif page == explorer_view.PAGE:
    # explore the postings collected so far and the extractor's labels (read only; every
    # result has an explanation button). The researcher's request of 2026-12-09.
    explorer_view.render(st, run)

elif page == outside_view.PAGE:
    # what a run did NOT put into its working list, and why (read only: the side files of
    # competency.outside). The researcher's request of 2026-12-13.
    outside_view.render(st, run)

elif page == quadrant_view.PAGE:
    # demand against coverage in the national CP, four boxes (a draft; read only). The
    # researcher's request of 2026-12-18.
    quadrant_view.render(st, run)

elif page == "Pemeringkatan per golongan":
    # the ranking ablation of proposal 3.6.5 (competency.ranking_ablation), read from the
    # run's side file only: this page computes nothing
    need_run()
    from dashboard_v3 import classes_view
    classes_view.render_admin(st, run)
