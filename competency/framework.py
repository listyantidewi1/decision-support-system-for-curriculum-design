"""The framework, step by step, as one run carried it out.

The researcher, 2026-11-22: the study develops a framework that takes a corpus
of online job postings and recommends competencies from it, with all the
weightings; "the dashboard is to visualize and prove that the framework works".
`summary(run_dir)` reads what each step recorded (the run's `report.json`, the
formulation's `formulated.json`, the robustness outputs, the root-cause trace)
and returns the chain as a list of steps: what goes in, what comes out, the rule
the step applies, and what it changed. `profile.build` stores it in the profile,
so the public dashboard can show it without reading the run folder.

Everything is read defensively: a step that did not record a number shows
nothing for it, and anything a step records beyond the fields named here is kept
under `recorded`, so a new count reaches the dashboard without a code change.
No corpus text enters the summary: only counts, versions and settings.
"""
from __future__ import annotations

import json
from pathlib import Path

FRAMEWORK_SUMMARY_VERSION = "framework-summary-v1"


def _load(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _pick(d: dict | None, keys) -> dict:
    d = d or {}
    return {k: d[k] for k in keys if k in d}


def _rest(d: dict | None, known) -> dict:
    """What a step recorded beyond the fields this summary names."""
    d = d or {}
    return {k: v for k, v in d.items() if k not in known}


def _windows(temporal: dict | None) -> list[dict]:
    return [{"start": w.get("start"), "n_postings": w.get("n_postings"), "included": w.get("included")}
            for w in (temporal or {}).get("windows", [])]


def _formulation(run_dir: Path) -> dict | None:
    store = _load(run_dir / "formulated.json")
    if not store:
        return None
    entries = list(store.get("statements", {}).values())
    marks: dict[str, int] = {}
    for e in entries:
        keys = {f.partition(":")[0].strip() for f in e.get("flags", [])}
        keys |= {k for k in ("bukan_pekerjaan", "keluarga_campuran") if (e.get("tanda") or {}).get(k)}
        for k in keys:
            marks[k] = marks.get(k, 0) + 1
    skkni: dict[str, int] = {}
    for e in entries:
        rel = (e.get("skkni") or {}).get("hubungan") if e.get("accepted") else None
        if rel:
            skkni[rel] = skkni.get(rel, 0) + 1
    info = store.get("info", {})
    return {"version": info.get("formulate_version"), "model": info.get("model"),
            "confirm_model": info.get("confirm_model"), "mark_model": info.get("mark_model"),
            "n_entries": len(entries),
            "n_written": sum(1 for e in entries if e.get("accepted")),
            "n_refused": sum(1 for e in entries if not e.get("accepted")),
            "n_carried_over": sum(1 for e in entries if e.get("carried_from")),
            "n_with_a_standard_or_quality": sum(1 for e in entries if e.get("accepted")
                                                and e.get("kualifikasi")),
            "skkni_relation": skkni, "marks": dict(sorted(marks.items())),
            "flags_recomputed": info.get("flags_recomputed")}


def _future(run_dir: Path) -> dict | None:
    """The future-relevance step of the run (competency.future): counts and settings only."""
    f = _load(run_dir / "future_relevance.json")
    if not f:
        return None
    work = (f.get("summary") or {}).get("working_list") or {}
    cfg = f.get("config") or {}
    return {"version": f.get("version"), "reference_is_a_draft": f.get("reference_is_a_draft"),
            "unchecked_rows_give_a_lift": f.get("unchecked_rows_give_a_lift"),
            "files": f.get("files"), "sources": f.get("sources"),
            **{k: cfg.get(k) for k in ("aggregation", "min_member_share", "min_member_postings",
                                       "mean_honours_floor", "checked_rows_only")},
            "n_working_list": work.get("n"), "n_with_a_lift": work.get("n_with_a_lift"),
            "n_not_listed": work.get("n_not_listed"),
            "competencies_per_source": work.get("competencies_per_source"),
            "competencies_per_match_kind": work.get("competencies_per_match_kind"),
            "lifted_per_deciding_scope": work.get("lifted_per_deciding_scope"),
            "persistence_with_the_prior": f.get("persistence_with_the_prior")}


def _checks(run_dir: Path) -> dict:
    out: dict = {}
    # the comparison of this run with an earlier one, whatever their numbers (it read
    # only "robustness_v8_vs_v9.json" until run v13)
    earlier = sorted(run_dir.glob("robustness_v*_vs_v*.json"))
    v = _load(earlier[-1]) if earlier else None
    if v:
        comp = next(iter(v.get("comparisons", {}).values()), {})
        out["previous_run"] = {k: comp.get(k) for k in (
            "n_competencies", "n_candidates", "paired_by_evidence_sentences",
            "paired_by_phrases_only")}
        out["previous_run"]["file"] = earlier[-1].name
        out["previous_run"]["base"] = Path(str(v.get("base", "")).replace("\\", "/")).name
    c = _load(run_dir / "robustness_country_groups.json")
    if c:
        out["country_groups"] = {
            name: {k: w.get(k) for k in ("n_part_postings", "n_candidates",
                                          "part_candidates_inside_a_whole_run_candidate",
                                          "top_k_overlap_within_the_part",
                                          "spearman_within_shares_candidate_pairs")}
            for name, w in c.get("within", {}).items()}
        out["between_country_groups"] = c.get("between_parts")
    settings = {}
    for name in ("robustness_strata_settings_part1.json", "robustness_setting_core2.json"):
        s = _load(run_dir / name)
        for path, comp in (s or {}).get("comparisons", {}).items():
            label = Path(str(path).replace("\\", "/")).name
            if any(x in label for x in ("nozone", "nomerge", "core2")):
                settings[label] = {k: comp.get(k) for k in ("n_competencies", "n_candidates")}
                settings[label]["paired_by_evidence_sentences"] = comp.get(
                    "paired_by_evidence_sentences")
    if settings:
        out["settings"] = settings
    t = _load(run_dir / "robustness_time_v2.json")
    if t:
        out["time_check"] = {k: {x: (t.get(k) or {}).get(x) for x in (
            "forecast_origin", "n_items", "spearman_with_the_next_share",
            "spearman_trend_with_the_next_change", "no_change_null")}
            for k in ("all_dated_postings", "indeed_only")}
    final = _load(run_dir / "rootcause" / "final.json")
    if final:
        verdicts: dict[str, int] = {}
        origins: dict[str, int] = {}
        for c_ in final.values():
            verdicts[c_.get("verdict")] = verdicts.get(c_.get("verdict"), 0) + 1
            origins[c_.get("origin")] = origins.get(c_.get("origin"), 0) + 1
        out["root_cause_sample"] = {"n": len(final), "verdicts": verdicts,
                                    "first_faulty_stage": dict(sorted(origins.items(),
                                                                      key=lambda kv: -kv[1]))}
    return out


METHODS_FILE = Path(__file__).resolve().parent / "framework_methods.json"
METHODS_DOC = Path(__file__).resolve().parents[1] / "docs" / "FRAMEWORK_METHODS.md"
_METHOD_FIELDS = (("apa", "Apa yang dilakukan"), ("alat", "Alat dan pustaka"), ("model", "Model"),
                  ("algoritma", "Algoritma dan parameter"), ("alasan", "Mengapa"),
                  ("belum_divalidasi", "Belum divalidasi / kelemahan yang diketahui"),
                  ("berkas", "Berkas"))


def methods_markdown(methods: dict | None = None) -> str:
    """docs/FRAMEWORK_METHODS.md, written from framework_methods.json (the same text the
    dashboard shows), so the document and the dashboard cannot drift apart."""
    m = methods if methods is not None else (_load(METHODS_FILE) or {})
    lines = [f"# {m.get('title', 'Kerangka: alat, model, algoritma, dan alasannya')}", "",
             f"Versi {m.get('version', '')}, diperbarui {m.get('updated', '')}. Dokumen ini "
             "DIBANGKITKAN dari `competency/framework_methods.json` "
             "(`python -m competency.framework methods-doc`); ubah berkas JSON itu, bukan "
             "dokumen ini.", ""]
    if m.get("intro"):
        lines += [m["intro"], ""]
    for i, s in enumerate(m.get("steps", []), 1):
        lines += [f"## {i}. {s.get('title', s['key'])}", ""]
        if s.get("ringkas"):
            lines += [s["ringkas"], ""]
        for c in s.get("components", []):
            lines += [f"### {c.get('nama', '')}", ""]
            lines += [f"- **{title}:** {c[key]}" for key, title in _METHOD_FIELDS if c.get(key)]
            lines.append("")
    return "\n".join(lines)


def summary(run_dir: Path, report: dict | None = None) -> dict:
    run_dir = Path(run_dir)
    report = report if report is not None else (_load(run_dir / "report.json") or {})
    comps = _load(run_dir / "competencies.json") or []
    comps = comps.get("competencies", []) if isinstance(comps, dict) else comps
    blockers: dict[str, int] = {}
    for c in comps:
        for b in (c.get("contract") or {}).get("blockers", []):
            blockers[b] = blockers.get(b, 0) + 1
    zone = report.get("zone_filter") or {}
    grouping = report.get("grouping") or {}
    structure = report.get("structure") or {}
    levels = report.get("levels") or {}
    temporal = report.get("temporal") or {}
    future = _future(run_dir)
    steps = [
        {"key": "corpus", "title": "Korpus lowongan",
         "rule": "Lowongan dari sumber yang sudah diaudit; kalimat dari setiap lowongan; lowongan "
                 "yang teksnya hampir sama dihitung sebagai satu kelompok pemberi kerja/templat.",
         "numbers": _pick(report.get("denominators"), ("n_postings", "n_sentences",
                                                       "n_posting_groups")),
         "windows": _windows(temporal)},
        {"key": "filter", "title": "Penyaring kalimat (tugas dan persyaratan saja)",
         "version": zone.get("zoning_version"),
         "rule": "Kalimat profil perusahaan, tunjangan, dan administrasi/hukum dibuang sebelum "
                 "apa pun dihitung; hanya kalimat tugas dan persyaratan yang dipakai.",
         "numbers": {"evidence_before": zone.get("evidence_before"),
                     "evidence_after": zone.get("evidence_after"),
                     "evidence_dropped_share": zone.get("evidence_dropped_share"),
                     "agreement_with_header_labels": zone.get(
                         "agreement_with_weak_labels_on_held_out_postings")},
         "recorded": _rest(zone, {"zoning_version", "evidence_before", "evidence_after",
                                  "evidence_dropped_share",
                                  "agreement_with_weak_labels_on_held_out_postings"})},
        {"key": "extraction", "title": "Ekstraksi bukti lima tag",
         "version": report.get("evidence_source"),
         "rule": "Setiap kalimat diberi rentang SH (keterampilan teknis), SS, KN, TT, WB menurut "
                 "pedoman anotasi; kompetensi dibangun dari SH saja.",
         "numbers": {"n_evidence": report.get("n_evidence"),
                     "n_evidence_by_tag": report.get("n_evidence_by_tag")}},
        {"key": "grouping", "title": "Pengelompokan frasa menjadi rumpun",
         "version": grouping.get("grouping_version"),
         "rule": "Frasa SH yang maknanya dekat dikelompokkan menjadi rumpun; rumpun yang hampir "
                 "sama digabung; setiap rumpun diaudit (sahih, perlu dipecah, …).",
         "numbers": _pick(grouping, ("n_evidence_groupable", "n_evidence_grouped",
                                     "n_evidence_left_ungrouped", "n_groups",
                                     "status_distribution", "merge", "two_stage")),
         "recorded": _rest(grouping, {"grouping_version", "n_evidence_groupable",
                                      "n_evidence_grouped", "n_evidence_left_ungrouped",
                                      "n_groups", "status_distribution", "merge", "two_stage",
                                      "embedder_model", "clusterer"})},
        {"key": "structure", "title": "Kompetensi: kata kerja + pengetahuan, satu per tingkat kognitif",
         "version": structure.get("structure_version"),
         "rule": "Dari frasa rumpun dibaca kata kerja (tingkat Bloom dari kata kerja lowongan) dan "
                 "objek pengetahuan bersama; setiap tingkat kognitif dalam rumpun menjadi satu "
                 "kompetensi; pernyataan tidak menyebut alat.",
         "numbers": {"n_families": report.get("n_families"),
                     "n_competencies": report.get("n_competencies"),
                     "by_level": levels.get("by_level"),
                     "n_families_with_more_than_one_level": levels.get(
                         "n_families_with_more_than_one_level")},
         "recorded": _rest(structure, {"structure_version"})},
        {"key": "weighting", "title": "Bobot: permintaan dan persistensi",
         "version": temporal.get("version") or (report.get("smoothing") or {}).get("version"),
         "rule": "Permintaan = pangsa lowongan yang meminta kompetensi itu (dengan selang "
                 "kepercayaan). Bobot persistensi = 0,50 × peringkat pangsa terkini + 0,25 × "
                 "peringkat tren + 0,25 × bobot bidang masa depan; bobot bidang masa depan "
                 "belum diterapkan pada kompetensi, sehingga bagian itu sama untuk semua."
                 + (f" Relevansi masa depan dihitung terpisah ({future.get('version')}): "
                    "keterampilan penyusun "
                    "kompetensi dicocokkan dengan berkas rujukan laporan eksternal; nilainya "
                    "prior eksternal global, bukan bukti kebutuhan Indonesia, tidak mengubah "
                    "status, dan hanya ikut mengurutkan pada urutan kedua (priority-v2). Bobot "
                    "persistensi tiga bagian dengan nilai itu sebagai prior dihitung dan "
                    "dilaporkan di samping bobot run; ia tidak mengurutkan apa pun."
                    if future else ""),
         "numbers": {"adequacy": temporal.get("adequacy"),
                     "adequacy_reason": temporal.get("adequacy_reason"),
                     "trend_counts": temporal.get("trend_counts"),
                     "trend_test_note": temporal.get("trend_test_note"),
                     **({"future": future} if future else {})}},
        {"key": "status", "title": "Status kelayakan (kontrak rekomendasi)",
         "rule": "Eksploratif bila bukti belum cukup (misalnya kurang dari 5 lowongan, frasa "
                 "terpotong, okupasi belum terpetakan); kandidat tinjauan bila layak ditelaah "
                 "ahli; siap ditelaah formal hanya setelah syarat yang ditetapkan orang.",
         "numbers": {"by_status": report.get("status_distribution"), "blockers": blockers,
                     "thresholds": report.get("contract")}},
        {"key": "statements", "title": "Rumusan pernyataan (gaya judul SKKNI)",
         "rule": "Model bahasa menulis pernyataan dari bukti pasar, diperiksa aturan dan model "
                 "kedua; standar atau mutu yang diminta lowongan ditulis; yang bukan pekerjaan, "
                 "campuran, terlalu umum, atau berulang ditandai, tidak dibuang.",
         "numbers": _formulation(run_dir)},
    ]
    return {"version": FRAMEWORK_SUMMARY_VERSION, "source_run": run_dir.name,
            "pipeline": report.get("pipeline"), "steps": steps, "checks": _checks(run_dir)}


def main(argv=None) -> int:
    import argparse
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary", help="the framework step by step for one run (JSON)")
    s.add_argument("--run", required=True)
    sub.add_parser("methods-doc", help="write docs/FRAMEWORK_METHODS.md from framework_methods.json")
    args = ap.parse_args(argv)
    if args.cmd == "summary":
        print(json.dumps(summary(Path(args.run)), indent=1, ensure_ascii=False, default=str))
    else:
        METHODS_DOC.write_text(methods_markdown(), encoding="utf-8")
        print(f"-> {METHODS_DOC}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
