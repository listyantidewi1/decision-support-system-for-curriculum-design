"""Admin page "Peta permintaan dan cakupan": market demand against coverage in the national CP.

A four-box chart (DRAFT, the researcher's request of 2026-12-18). The idea of the form comes
from Padovano and Cardamone (2024, doi 10.1016/j.caeai.2024.100256), who set the maturity of
a field in the scientific literature against the number of existing courses. Here the two
axes are this study's own: the share of postings that ask for a competency, and how close
the competency is to an element of the Capaian Pembelajaran.

The page only READS a finished run: competencies.json, by_stratum.json and the side file of
`competency.reference_coverage`. It refuses a side file that is missing or stale. It decides
nothing: a box is a POSITION on the chart and comes with a question for the reviewer, never
with one of the five recommendations of `competency.delta`, whose conditions (Tabel 3.8, a
fall in every window) a position does not meet. It prints no number of competencies per box,
because the coverage has not been scored by the experts and swings with every setting.
"""
from __future__ import annotations

import json
from pathlib import Path

from competency import WORKING_STATUSES
from competency import reference_coverage as RC
from dashboard_v3 import common as C

PAGE = "Peta permintaan dan cakupan"
QUADRANT_VERSION = "quadrant-view-v1"
NEAR = 0.03          # starting value: a similarity this close to the line is "dekat garis"
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a"]          # the first three of figures.SERIES
MUTED, RULE = "#6f7680", "#898781"

GROUPS = {"all": "Semua lowongan yang dibaca", "indonesia": "Indonesia", "asean": "ASEAN lain",
          "oecd": "OECD"}
# (demand at or above the line, similarity at or above the line) -> name, question
BOXES = {
    (True, False): ("Banyak diminta, belum terlihat di CP",
                    "Apakah kompetensi ini layak dipertimbangkan untuk ditambahkan, atau "
                    "memang di luar jenjang SMK?"),
    (True, True): ("Banyak diminta, berkaitan dengan CP",
                   "Apakah kedalaman dan konteksnya di CP sudah cukup?"),
    (False, False): ("Sedikit diminta, belum terlihat di CP",
                     "Apakah ini kebutuhan khusus yang cukup dipantau?"),
    (False, True): ("Sedikit diminta, berkaitan dengan CP",
                    "Apakah ini dasar yang tetap diperlukan walaupun jarang ditulis dalam "
                    "lowongan?"),
}

_RUN = ("Angka ini berasal dari run rekayasa pada lowongan yang terkumpul sejauh ini, bukan "
        "temuan penelitian. Bukti di baliknya dihasilkan ekstraktor yang belum diukur terhadap "
        "standar emas (data acuan yang dianotasi para ahli).")
_SRC = ("competencies.json, by_stratum.json, dan coverage_spektrum_cp.json milik run "
        "(competency.reference_coverage); halaman ini hanya membaca berkas-berkas itu.")
EXPLAIN = {
    "peta": {
        "what": "Setiap titik adalah satu kompetensi di daftar kerja. Makin ke atas, makin "
                "banyak lowongan yang memintanya; makin ke kanan, makin mirip isinya dengan "
                "salah satu bagian Capaian Pembelajaran (CP).",
        "how": "Sumbu tegak adalah pangsa lowongan kelompok negara yang dipilih (skala "
               "logaritma); garis datarnya adalah median kompetensi yang digambar, sehingga "
               "'banyak' dan 'sedikit' bersifat relatif. Sumbu datar adalah kemiripan makna "
               "tertinggi dengan bagian elemen CP; garis tegaknya adalah batas yang dipakai audit "
               "cakupan antara 'belum tercakup' dan 'tercakup sebagian'.",
        "source": _SRC + " Bentuk petanya terinspirasi oleh Padovano dan Cardamone (2024).",
        "limits": _RUN + " Kemiripan dihitung oleh model bahasa dan dapat keliru, terutama pada "
                  "bagian CP yang pendek. Batasnya adalah nilai awal yang belum dinilai para "
                  "ahli, dan letak titik berubah bila pengaturannya berubah. CP memuat capaian "
                  "umum, bukan isi pelajaran sekolah tertentu.",
    },
    "daftar": {
        "what": "Kompetensi pada kotak yang dipilih, dari yang paling banyak diminta.",
        "how": f"Kolom 'Dekat garis' menandai kemiripan yang berjarak paling jauh "
               f"{NEAR:.2f}".replace(".", ",") +
               " dari garis tegak: kompetensi itu mudah berpindah kotak, jadi periksalah lebih "
               "dahulu. Kolom 'Bagian CP terdekat' menunjukkan teks yang menjadi dasar "
               "kemiripannya.",
        "source": _SRC,
        "limits": _RUN + " Kotak hanya menyatakan letak pada peta, bukan rekomendasi untuk "
                  "menambah atau mengurangi isi kurikulum.",
    },
}


def _median(values: list[float]) -> float:
    v = sorted(values)
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2


def build(comps: list[dict], side: dict, strata: dict | None, group: str = "all",
          statements: dict | None = None) -> dict:
    """The points of the chart and its two lines. Competencies without a posting in the
    chosen country group have no place on a logarithmic axis: they are counted, not drawn."""
    cut_x = float(side["config"]["partial_at"])
    rows, n_zero = [], 0
    for c in comps:
        cid = c["competency_id"]
        if c["contract"]["status"] not in WORKING_STATUSES or cid not in side["competencies"]:
            continue
        if group == "all":
            n, share = c["n_postings"], c["share_of_postings"]
        else:
            cell = ((strata or {}).get("competencies", {}).get(cid) or {}).get(group) or {}
            n, share = cell.get("n_postings", 0), cell.get("share", 0.0)
        if not n:
            n_zero += 1
            continue
        cov = side["competencies"][cid]
        best = (cov.get("matches") or [{}])[0]
        rows.append({"id": cid,
                     "Kompetensi": (statements or {}).get(cid) or c["statement"]["text"],
                     "Tingkat": (c.get("cognitive") or {}).get("code") or C.NO_LEVEL,
                     "Lowongan": int(n), "share": float(share),
                     "sim": float(cov.get("best_similarity") or 0.0),
                     "Cakupan": C.COVERAGE_LABEL.get(cov["proposed"], cov["proposed"]),
                     "Elemen CP terdekat": best.get("title") or "",
                     "Bagian CP terdekat": best.get("matched_text") or ""})
    cut_y = _median([r["share"] for r in rows]) if rows else None
    for r in rows:
        key = (r["share"] >= cut_y, r["sim"] >= cut_x)
        r["Kotak"] = BOXES[key][0]
        r["Dekat garis"] = abs(r["sim"] - cut_x) <= NEAR
    rows.sort(key=lambda r: (-r["share"], r["id"]))
    return {"rows": rows, "cut_x": cut_x, "cut_y": cut_y, "n_without_posting": n_zero}


def chart(data: dict, focus: str | None = None):
    import altair as alt
    import pandas as pd
    df = pd.DataFrame(data["rows"])
    cx, cy = data["cut_x"], data["cut_y"]
    xlo, xhi = min(df["sim"].min(), cx) - 0.03, max(df["sim"].max(), cx) + 0.03
    ylo, yhi = df["share"].min() / 1.9, df["share"].max() * 1.9
    xs = alt.Scale(domain=[xlo, xhi], nice=False, zero=False)
    ys = alt.Scale(type="log", domain=[ylo, yhi], nice=False)
    x = alt.X("sim:Q", scale=xs,
              axis=alt.Axis(title="Kemiripan dengan bagian CP terdekat  →  makin berkaitan",
                            grid=False, format=".2f"))
    y = alt.Y("share:Q", scale=ys,
              axis=alt.Axis(title="Pangsa lowongan  →  makin banyak diminta", grid=False,
                            format=".1%", tickCount=5))
    order = ["Belum tercakup", "Tercakup sebagian", "Tercakup jelas"]
    if (df["Cakupan"] == C.COVERAGE_LABEL["masukan_pembaruan"]).any():
        df["Cakupan"] = df["Cakupan"].replace(C.COVERAGE_LABEL["masukan_pembaruan"], order[0])
    points = alt.Chart(df).mark_point(filled=True, size=75, stroke="white", strokeWidth=0.8).encode(
        x=x, y=y,
        color=alt.Color("Cakupan:N", scale=alt.Scale(domain=order, range=COLOURS),
                        legend=alt.Legend(title="Usulan audit cakupan", orient="bottom")),
        shape=alt.Shape("Cakupan:N", scale=alt.Scale(domain=order,
                                                     range=["circle", "square", "triangle-up"])),
        opacity=(alt.condition(alt.datum.Kotak == focus, alt.value(0.9), alt.value(0.12))
                 if focus else alt.value(0.75)),
        tooltip=[alt.Tooltip("Kompetensi:N"), alt.Tooltip("Tingkat:N"),
                 alt.Tooltip("Lowongan:Q", format=","),
                 alt.Tooltip("share:Q", title="Pangsa lowongan", format=".2%"),
                 alt.Tooltip("sim:Q", title="Kemiripan", format=".2f"),
                 alt.Tooltip("Cakupan:N"), alt.Tooltip("Elemen CP terdekat:N")])
    lines = (alt.Chart(pd.DataFrame({"x": [cx]})).mark_rule(color=RULE, strokeDash=[5, 4])
             .encode(x=alt.X("x:Q", scale=xs)),
             alt.Chart(pd.DataFrame({"y": [cy]})).mark_rule(color=RULE, strokeDash=[5, 4])
             .encode(y=alt.Y("y:Q", scale=ys)))
    names = [alt.Chart(pd.DataFrame([{"x": xhi if right else xlo, "y": yhi if high else ylo,
                                      "t": name}]))
             .mark_text(align="right" if right else "left", baseline="top" if high else "bottom",
                        dx=-6 if right else 6, dy=6 if high else -6, fontSize=13,
                        fontWeight="bold", color=MUTED)
             .encode(x=alt.X("x:Q", scale=xs), y=alt.Y("y:Q", scale=ys), text="t:N")
             for (high, right), (name, _) in BOXES.items()]
    layers = [*lines, points, *names]
    out = layers[0]
    for layer in layers[1:]:
        out = out + layer
    return out.properties(height=560)


def render(st, run: Path | None) -> None:
    st.header(PAGE)
    if run is None:
        st.info("Belum ada run yang dapat ditampilkan.")
        return
    run = Path(run)
    side, why = RC.load_current(run)
    if side is None:
        st.info(("Berkas cakupan run ini sudah tidak sesuai dengan isi run: " + why if why else
                 "Run ini belum memiliki berkas cakupan terhadap CP.")
                + " Pilih run lain, atau buat berkasnya dengan perintah: `"
                + RC.recompute_hint(run, RC.load(run)) + "`")
        return
    st.warning("DRAF, hanya untuk pengelola penelitian. Cakupan di halaman ini adalah usulan "
               "sistem yang belum dinilai para ahli"
               + ("" if (side.get("reference") or {}).get("verified")
                  else ", dan rujukan CP-nya belum diperiksa peneliti")
               + ". Gunakan peta ini untuk memilih apa yang perlu ditelaah lebih dahulu; jangan "
                 "mengutip jumlah titik di setiap kotak.")
    f = run / "by_stratum.json"
    strata = C.load_json(f) if f.is_file() else None
    groups = [g for g in GROUPS if g == "all" or (strata or {}).get("denominators", {}).get(g)]
    a, b = st.columns(2)
    group = a.selectbox("Permintaan dari", groups, format_func=GROUPS.get, key="quadrant::group")
    names = [n for n, _ in BOXES.values()]
    focus = b.selectbox("Kotak yang dilihat", names, key="quadrant::box")
    comps = json.loads((run / "competencies.json").read_text(encoding="utf-8"))
    data = build(comps, side, strata, group, RC.formulated_statements(run))
    if not data["rows"]:
        st.info("Tidak ada kompetensi di daftar kerja yang dapat digambar untuk pilihan ini.")
        return
    st.altair_chart(chart(data, focus), width="stretch")
    C.explain(st, EXPLAIN["peta"], key="quadrant::explain::peta")
    if data["n_without_posting"]:
        st.caption("Kompetensi yang tidak diminta satu pun lowongan pada kelompok negara ini "
                   "tidak digambar.")
    st.subheader(focus)
    st.markdown("**Pertanyaan bagi penelaah.** " + dict(BOXES.values())[focus])
    shown = [r for r in data["rows"] if r["Kotak"] == focus]
    if not shown:
        st.info("Tidak ada kompetensi di kotak ini.")
        return
    st.dataframe([{"Kompetensi": r["Kompetensi"], "Tingkat": r["Tingkat"],
                   "Lowongan": r["Lowongan"], "Pangsa (%)": round(100 * r["share"], 2),
                   "Kemiripan": round(r["sim"], 2), "Dekat garis": r["Dekat garis"],
                   "Cakupan (usulan)": r["Cakupan"], "Elemen CP terdekat": r["Elemen CP terdekat"],
                   "Bagian CP terdekat": r["Bagian CP terdekat"]} for r in shown],
                 hide_index=True, width="stretch")
    C.explain(st, EXPLAIN["daftar"], key="quadrant::explain::daftar")
