"""The versioned competency profile and its change log (proposal §3.3.7).

A release such as "Profil Kompetensi RPL 2026-2" carries, as the proposal
lists them: the version identity, a summary of the corpus and its
denominators, the recommendations with their status and delta type, and a
change log against the previous version naming what rose, fell, entered or
left the list, with reasons.

Rules this module enforces:

  * A version is written ONCE. Publishing over an existing version is refused;
    a correction is a new version.
  * A profile built from an engineering run says so in its first lines and in
    its metadata, and is written under `drafts/`, not `releases/`. Only a run
    marked as valid for release (by the caller, a person's decision) goes to
    `releases/`.
  * Competencies are matched across versions by what they are made of, not by
    their internal id (cluster ids change between runs): two competencies are
    the same when their member phrases overlap enough, or their statements are
    identical.

Output: `profile.json` (everything, for the dashboards) and `profile.md` (for
a reader).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

from . import (COMPETENCY_VERSION, STATUS_AWAITING, STATUS_CANDIDATE, STATUS_EXPLORATORY,
               STATUS_RANK, STATUS_READY)
from .delta import priority_order

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILES_DIR = REPO_ROOT / "DATA" / "competency" / "profiles"
PROFILE_VERSION = "profile-v1"
MATCH_JACCARD = 0.5
_RANK = STATUS_RANK
_STATUS_ID = {STATUS_EXPLORATORY: "Eksploratif",
              STATUS_AWAITING: "Eksploratif (memenuhi syarat lain, menunggu korpus valid)",
              STATUS_CANDIDATE: "Kandidat tinjauan",
              STATUS_READY: "Siap ditelaah formal"}


_REFERENCE_TITLE = {"SPEKTRUM_CP": "Spektrum Keahlian dan Capaian Pembelajaran"}


class ProfileError(RuntimeError):
    pass


def _member_keys(c: dict) -> set[str]:
    return {m["text"].lower() for m in c["evidence"]["members"]}


def match_detail(old: Sequence[dict], new: Sequence[dict]) -> dict[str, tuple[str, float, str]]:
    """new competency_id -> (old competency_id, phrase Jaccard, how). Each old one is
    used at most once; the best overlaps are paired first, ties going to the larger
    number of shared phrases.

    how = "phrases": the member phrases overlap at MATCH_JACCARD or more.
    how = "statement": failing that, the two carry the same statement, that statement
    occurs once in each list, and they share at least one phrase. Until 2026-11-21 an
    identical statement counted as a full overlap, so a generic statement repeated
    within a run ("Develop applications") paired families with no phrase in common
    (133 of 752 pairs between runs v8 and v9; EXP-036, independent review)."""
    import collections
    count_old = collections.Counter(o["statement"]["text"].lower() for o in old)
    count_new = collections.Counter(n["statement"]["text"].lower() for n in new)
    keys_old = [(o, _member_keys(o)) for o in old]
    pairs = []
    for n in new:
        nk, ns = _member_keys(n), n["statement"]["text"].lower()
        for o, ok in keys_old:
            shared = len(nk & ok)
            j = shared / len(nk | ok) if nk | ok else 0.0
            if j >= MATCH_JACCARD:
                pairs.append((0, -j, -shared, n["competency_id"], o["competency_id"], j, "phrases"))
            elif (shared and o["statement"]["text"].lower() == ns
                  and count_old[ns] == 1 and count_new[ns] == 1):
                pairs.append((1, -j, -shared, n["competency_id"], o["competency_id"], j,
                              "statement"))
    out: dict[str, tuple[str, float, str]] = {}
    used: set[str] = set()
    for _tier, _j, _s, n_id, o_id, j, how in sorted(pairs):
        if n_id not in out and o_id not in used:
            out[n_id] = (o_id, round(j, 4), how)
            used.add(o_id)
    return out


def match(old: Sequence[dict], new: Sequence[dict]) -> dict[str, str]:
    """new competency_id -> old competency_id (see match_detail)."""
    return {n: o for n, (o, _j, _how) in match_detail(old, new).items()}


def changelog(old_profile: dict | None, new: Sequence[dict]) -> dict:
    """What rose, fell, entered or left, with the reason read from the blockers."""
    if old_profile is None:
        return {"previous_version": None, "note": "first version: no change log",
                "naik": [], "turun": [], "masuk": [c["competency_id"] for c in new], "keluar": []}
    old = old_profile["recommendations"]
    pairing = match(old, new)
    old_by = {c["competency_id"]: c for c in old}
    naik, turun, masuk = [], [], []
    for c in new:
        o = old_by.get(pairing.get(c["competency_id"], ""))
        if o is None:
            masuk.append({"competency_id": c["competency_id"], "statement": c["statement"]["text"],
                          "status": c["contract"]["status"],
                          "reason": "no competency in the previous version is made of the same evidence"})
            continue
        a, b = o["contract"]["status"], c["contract"]["status"]
        if _RANK[b] == _RANK[a]:
            continue
        gone = sorted(set(o["contract"]["blockers"]) - set(c["contract"]["blockers"]))
        came = sorted(set(c["contract"]["blockers"]) - set(o["contract"]["blockers"]))
        row = {"competency_id": c["competency_id"], "previous_id": o["competency_id"],
               "statement": c["statement"]["text"], "from": a, "to": b,
               "reason": ("no longer blocked by: " + ", ".join(gone) if _RANK[b] > _RANK[a]
                          else "now blocked by: " + ", ".join(came)) or "status changed"}
        (naik if _RANK[b] > _RANK[a] else turun).append(row)
    kept = set(pairing.values())
    keluar = [{"competency_id": o["competency_id"], "statement": o["statement"]["text"],
               "status": o["contract"]["status"],
               "reason": "no competency in this version is made of the same evidence"}
              for o in old if o["competency_id"] not in kept]
    return {"previous_version": old_profile["identity"]["version"], "naik": naik, "turun": turun,
            "masuk": masuk, "keluar": keluar}


def build(run_dir: Path, version: str, *, previous: Path | None = None,
          valid_for_release: bool = False, profiles_dir: Path = PROFILES_DIR,
          title: str = "Profil Kompetensi RPL") -> dict:
    """Publish a profile from a finished `competency.pipeline` run."""
    run_dir = Path(run_dir)
    comps = json.loads((run_dir / "competencies.json").read_text(encoding="utf-8"))
    # statements formulated in the SKKNI style (competency.formulate), when the run has them
    formulated: dict = {}
    if (run_dir / "formulated.json").is_file():
        formulated = {k: v for k, v in json.loads((run_dir / "formulated.json").read_text(
            encoding="utf-8"))["statements"].items() if v.get("accepted")}
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    kind = "releases" if valid_for_release else "drafts"
    out_dir = Path(profiles_dir) / kind / version
    if out_dir.exists():
        raise ProfileError(f"{out_dir} already exists. A version is written once; publish a "
                           f"correction as a new version.")
    old = json.loads(Path(previous).read_text(encoding="utf-8")) if previous else None
    ordered = priority_order(comps)
    from .formulate import too_general
    from . import strata as _strata
    by_stratum = _strata.load(run_dir) or {}
    # the future relevance of the run (competency.future), when it has been computed, and
    # the second order that uses it. `rank` stays what it was; `rank_v2` stands beside it,
    # so nothing a reader sees changes until the default order is decided
    from dataclasses import asdict
    from . import future as _future
    from .delta import PriorityConfig, priority_order_v2
    fut = _future.load(run_dir) or {}
    if fut.get("unchecked_rows_give_a_lift"):
        # an exercise on rows nobody compared with the report must never reach a reader as
        # an order (competency.future.write refuses to write it under this name)
        raise ProfileError(f"{run_dir.name}/{_future.FILE_NAME} lets unchecked rows of a draft "
                           f"reference give a lift. A profile does not carry that; compute "
                           f"the side file again with the default settings.")
    fut_by = fut.get("competencies") or {}
    priority_cfg = PriorityConfig()
    # coverage against the second official reference (Spektrum Keahlian with the national
    # Capaian Pembelajaran), when the run has the side file of competency.reference_coverage.
    # A run without it gives the profile it gave before
    from . import reference_coverage as _refcov
    refcov = _refcov.load(run_dir) or {}
    stale = _refcov.staleness(refcov, run_dir) if refcov else None
    if stale:
        # a side file computed from other files would be joined by competency id onto
        # competencies it was not computed for (or on the rule text where an Indonesian
        # statement now exists): never carried, the reason said
        raise ProfileError(
            f"{run_dir.name}/{_refcov.FILE_NAME} is not this run's current coverage: {stale}. "
            f"Compute it again ({_refcov.recompute_hint(run_dir, refcov)}) or remove it.")
    if refcov and valid_for_release and not (refcov.get("reference") or {}).get("verified"):
        raise ProfileError(
            f"{run_dir.name}/{_refcov.FILE_NAME} rests on a reference nobody has compared "
            f"with the PDF ({(refcov.get('reference') or {}).get('label')}). A profile for "
            f"release does not carry that: have the researcher check and sign the reference, "
            f"then compute the side file again without --allow-unverified.")
    refcov_by = refcov.get("competencies") or {}
    # the class of each competency and its priority score per class (classes-v1,
    # class-priority-v1), when the run has those side files. Carried as extra fields only:
    # `rank` stays the default order. A stale side file is refused, never joined by id
    from . import classes as _classes, priority as _priority
    cls_side = _classes.load(run_dir) or {}
    pri_side = _priority.load(run_dir) or {}
    for _mod, _side in ((_classes, cls_side), (_priority, pri_side)):
        _stale = _mod.staleness(_side, run_dir) if _side else None
        if _stale:
            raise ProfileError(f"{run_dir.name}/{_mod.FILE_NAME} is not current: {_stale}. "
                               f"Compute it again (python -m {_mod.__name__} --run {run_dir}) "
                               f"or remove it.")
    cls_by = cls_side.get("competencies") or {}
    pri_by = pri_side.get("competencies") or {}
    rank_v2 = {c["competency_id"]: i for i, c in enumerate(priority_order_v2(
        comps, priority_cfg, future={k: (v or {}).get("lift") for k, v in fut_by.items()}), 1)}
    recs = []
    for rank, c in enumerate(ordered, 1):
        fm = formulated.get(c["competency_id"])
        # the run's own reading (with the qualifiers its postings offer) when it has one
        general = c["general_duty"]["mark"] if "general_duty" in c else too_general(c)
        recs.append({
            "rank": rank, "rank_v2": rank_v2[c["competency_id"]],
            # None when the run has no future relevance file; a record with lift None when
            # no report lists the competency ("tidak tercantum": no value)
            "future": fut_by.get(c["competency_id"]),
            "competency_id": c["competency_id"], "statement": c["statement"],
            "stream": c["stream"], "contract": c["contract"], "delta": c.get("delta"),
            "cognitive": c.get("cognitive"), "family": c.get("family"),
            "formulated": fm,
            # every competency's marks: those of its formulation, or, when it has none
            # (refused, or not written yet), the free "too general" mark of its rule
            # statement, so a broad duty is not shown as a competency for lack of a call
            "flags": list(fm.get("flags", [])) if fm else ([general] if general else []),
            "coverage": _coverage_of(c, refcov_by, _refcov.REFERENCE_NAME),
            "kkni": c.get("kkni"), "okupasi": c.get("okupasi"),
            "temporal": c.get("temporal"), "n_postings": c["n_postings"],
            # the pooled demand with its interval and rank range (the audit of EXP-051: the
            # profile had dropped it), and the demand per country group (2026-12-03)
            "demand": c.get("demand"),
            "by_stratum": (by_stratum.get("competencies") or {}).get(c["competency_id"]),
            "n_posting_groups": c.get("n_posting_groups"),
            "share_of_postings": c["share_of_postings"],
            "evidence": {k: c["evidence"].get(k, []) for k in (
                "members", "verbs", "knowledge_objects", "technologies", "knowledge_context",
                "knowledge", "soft_skills", "work_behaviours", "samples")},
            **({"golongan": _class_record(cls_by.get(c["competency_id"]))} if cls_side else {}),
            **({"class_priority": pri_by.get(c["competency_id"])} if pri_side else {})})
    counts: dict[str, int] = {}
    for r in recs:
        counts[r["contract"]["status"]] = counts.get(r["contract"]["status"], 0) + 1
    profile = {
        "identity": {"title": f"{title} {version}", "version": version, "kind": kind,
                     "valid_for_release": valid_for_release,
                     "created": time.strftime("%Y-%m-%d"), "profile_version": PROFILE_VERSION,
                     "competency_version": COMPETENCY_VERSION, "source_run": run_dir.name,
                     "notice": "" if valid_for_release else
                     "DRAFT built from an engineering run. Not a released profile; not a finding.",
                     },
        "corpus": {"evidence_source": report["evidence_source"],
                   "denominators": report["denominators"],
                   "strata": ({k: by_stratum[k] for k in ("version", "rule", "denominators",
                                                           "denominator_basis", "summary")
                               if k in by_stratum} or None),
                   "n_evidence": report["n_evidence"],
                   "n_evidence_by_tag": report["n_evidence_by_tag"],
                   "grouping": {k: report["grouping"][k] for k in (
                       "n_groups", "status_distribution", "n_evidence_grouped",
                       "n_evidence_left_ungrouped")}},
        "method": {**{k: report.get(k) for k in ("statement_method", "verb_table_version",
                                                  "grounding_version", "contract", "pipeline")},
                   # the settings that gave `rank_v2`, stored with the profile so that a
                   # later change of the defaults cannot mislabel this version
                   "priority_v2": asdict(priority_cfg),
                   # the official references the coverage statuses rest on, each with its
                   # edition and whether a person has checked the keyed reference
                   **({"references": _references(report, refcov, comps)} if refcov else {})},
        # which external reference and which rule gave the future relevance, and the rule of
        # the second order; None for a run without the side file
        "future": ({**{k: fut.get(k) for k in ("version", "notice", "evidence_status",
                                              "reference_is_a_draft",
                                              "unchecked_rows_give_a_lift", "rule", "config",
                                              "files", "sources", "rows",
                                              "persistence_with_the_prior")},
                    "priority": asdict(priority_cfg),
                    "summary": {k: (fut.get("summary") or {}).get("working_list", {}).get(k)
                                for k in ("n", "n_with_a_lift", "n_not_listed")}}
                   if fut else None),
        "summary": {"n_recommendations": len(recs), "by_status": counts,
                    "by_delta": _count(recs, lambda r: (r["delta"] or {}).get("type")),
                    **({"by_coverage": _by_coverage(recs)} if refcov else {})},
        "recommendations": recs,
        # the other direction of the coverage audit (proposal 3.3.5): per element of the
        # reference, which competencies reach it and the postings behind them
        **({"reference_coverage": {
            _refcov.REFERENCE_NAME: {k: refcov.get(k) for k in (
                "version", "coverage_version", "notice", "label", "validated_by_expert",
                "reference", "config", "capability_rule", "verb_table_version", "rule",
                "scope", "summary", "elements", "denominators", "computed_from")}}}
           if refcov else {}),
        # the classes of proposal Tabel 1.2 and the score per class (2026-12-04), when the run
        # has the side files: the two non-competency lists travel with them
        **({"classes": {k: cls_side.get(k) for k in (
            "version", "notice", "rule", "labels", "config", "terms_file", "summary",
            "pendukung", "sinyal_lain", "computed_from")}} if cls_side else {}),
        **({"class_priority": {k: pri_side.get(k) for k in (
            "version", "notice", "rule", "config", "inputs", "summary", "computed_from")}}
           if pri_side else {}),
        "changelog": changelog(old, ordered),
        # the framework step by step, as this run carried it out (counts only), so the
        # dashboard can show that each step works (the researcher, 2026-11-22)
        "framework": _framework(run_dir, report),
    }
    out_dir.mkdir(parents=True)
    (out_dir / "profile.json").write_text(json.dumps(profile, indent=1, ensure_ascii=False,
                                                     default=str), encoding="utf-8")
    (out_dir / "profile.md").write_text(to_markdown(profile), encoding="utf-8")
    if (run_dir / "term_map.json").is_file():     # the cluster map travels with the profile
        (out_dir / "term_map.json").write_bytes((run_dir / "term_map.json").read_bytes())
    profile["out_dir"] = str(out_dir)
    return profile


def _class_record(rec: dict | None) -> dict | None:
    """The part of a classes.json record a reader needs (competency.classes)."""
    if rec is None:
        return None
    return {k: rec.get(k) for k in ("class", "content_class", "mark", "general_duty",
                                    "class_share", "class_terms", "would_change_with")}


def _coverage_of(c: dict, side: dict, name: str) -> dict | None:
    """The competency's coverage block, with the entry of the side file beside the run's
    own (the run's block is copied, never changed)."""
    if c["competency_id"] not in side:
        return c.get("coverage")
    return {**(c.get("coverage") or {}), name: side[c["competency_id"]]}


def _references(report: dict, refcov: dict, comps: Sequence[dict] = ()) -> list[dict]:
    """The official references of this profile, SKKNI first. SKKNI is listed when the run
    audited it (its competencies carry the status); the report adds the edition's figures."""
    out = []
    skkni = (report.get("coverage") or {}).get("SKKNI") or {}
    if skkni or any((c.get("coverage") or {}).get("SKKNI") for c in comps):
        out.append({"name": "SKKNI", "official": True,
                    "edition": "judul unit SKKNI (DATA/master_skkni/json/skkni.json)",
                    "n_units": skkni.get("n_reference_units"),
                    "coverage_version": skkni.get("coverage_version"),
                    "thresholds": skkni.get("thresholds"), "validated_by_expert": False})
    ref = refcov.get("reference") or {}
    out.append({"name": ref.get("name"), "official": True, "edition": ref.get("edition"),
                "version": ref.get("version"), "verified": bool(ref.get("verified")),
                "label": ref.get("label", ""), "files": ref.get("files"),
                "n_units": (refcov.get("scope") or {}).get("n_units"),
                "coverage_version": refcov.get("coverage_version"),
                "thresholds": [(refcov.get("config") or {}).get("partial_at"),
                               (refcov.get("config") or {}).get("covered_at")],
                "validated_by_expert": False})
    return out


def _by_coverage(recs: Sequence[dict]) -> dict:
    """reference -> {"all": status -> n, "working_list": status -> n}."""
    from . import WORKING_STATUSES
    out: dict[str, dict] = {}
    for r in recs:
        for name, cov in (r.get("coverage") or {}).items():
            if not isinstance(cov, dict) or not cov.get("proposed"):
                continue
            block = out.setdefault(name, {"all": {}, "working_list": {}})
            block["all"][cov["proposed"]] = block["all"].get(cov["proposed"], 0) + 1
            if r["contract"]["status"] in WORKING_STATUSES:
                block["working_list"][cov["proposed"]] = block["working_list"].get(
                    cov["proposed"], 0) + 1
    return out


def _framework(run_dir: Path, report: dict) -> dict | None:
    from .framework import summary
    try:
        return summary(run_dir, report)
    except Exception as exc:                       # a summary must never block a profile
        return {"error": f"{type(exc).__name__}: {exc}"}


def _count(rows, key) -> dict:
    out: dict[str, int] = {}
    for r in rows:
        k = key(r)
        if k:
            out[k] = out.get(k, 0) + 1
    return out


def to_markdown(profile: dict, top: int = 40) -> str:
    i, c, s, log = profile["identity"], profile["corpus"], profile["summary"], profile["changelog"]
    lines = [f"# {i['title']}", ""]
    if i["notice"]:
        lines += [f"> **{i['notice']}**", ""]
    lines += [f"Dibuat: {i['created']} · sumber: run `{i['source_run']}` · {i['profile_version']}",
              "", "## Korpus dan denominator", "",
              f"- Sumber bukti: {c['evidence_source']}",
              f"- Lowongan: {c['denominators']['n_postings']} · kalimat: "
              f"{c['denominators']['n_sentences']} · unit bukti: {c['n_evidence']}",
              f"- Kelompok bukti: {c['grouping']['n_groups']} "
              f"({c['grouping']['status_distribution']})", "",
              "## Ringkasan", "",
              "| Status kelayakan | Jumlah |", "|---|---|"]
    lines += [f"| {_STATUS_ID.get(k, k)} | {v} |" for k, v in sorted(
        s["by_status"].items(), key=lambda kv: -_RANK.get(kv[0], 0))]
    if s["by_delta"]:
        lines += ["", "| Jenis rekomendasi delta | Jumlah |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in sorted(s["by_delta"].items())]
    refs = {r["name"]: r for r in (profile.get("method") or {}).get("references") or []}
    for name, block in (s.get("by_coverage") or {}).items():
        ref = refs.get(name) or {}
        lines += ["", f"### Cakupan oleh rujukan resmi: {_REFERENCE_TITLE.get(name, name)} "
                      f"(usulan, belum divalidasi ahli)", ""]
        if ref.get("edition"):
            lines.append(f"Rujukan: {ref['edition']}"
                         + (f" · **{ref['label']}**" if ref.get("label") else ""))
            lines.append("")
        lines += ["| Status cakupan (usulan) | Semua | Daftar kerja |", "|---|---|---|"]
        lines += [f"| {k} | {block['all'].get(k, 0)} | {block['working_list'].get(k, 0)} |"
                  for k in ("tercakup_jelas", "tercakup_sebagian", "belum_tercakup",
                            "masukan_pembaruan")]
    lines += ["", f"## Rekomendasi (teratas {min(top, len(profile['recommendations']))})", "",
              "| # | Pernyataan kompetensi | Status | Delta | Lowongan | KKNI |", "|---|---|---|---|---|---|"]
    for r in profile["recommendations"][:top]:
        kkni = r["kkni"] or {}
        level = f"{kkni.get('level')}{'' if kkni.get('confident') else ' (?)'}" if kkni.get(
            "level") else ""
        lines.append(f"| {r['rank']} | {r['statement']['text']} | "
                     f"{_STATUS_ID.get(r['contract']['status'], r['contract']['status'])} | "
                     f"{(r['delta'] or {}).get('type', '')} | {r['n_postings']} | {level} |")
    lines += ["", "## Catatan perubahan", ""]
    if log["previous_version"] is None:
        lines.append("Versi pertama: belum ada catatan perubahan.")
    else:
        lines.append(f"Dibandingkan dengan versi {log['previous_version']}: "
                     f"{len(log['naik'])} naik, {len(log['turun'])} turun, "
                     f"{len(log['masuk'])} masuk, {len(log['keluar'])} keluar.")
        for name in ("naik", "turun", "masuk", "keluar"):
            for row in log[name][:15]:
                move = f" ({row['from']} → {row['to']})" if "from" in row else ""
                lines.append(f"- **{name}**{move}: {row['statement']} — {row['reason']}")
    lines += ["", "KKNI bertanda (?) adalah usulan dengan keyakinan rendah dan menunggu telaah ahli.",
              ""]
    return "\n".join(lines)
