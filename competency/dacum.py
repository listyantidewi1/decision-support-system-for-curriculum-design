"""The DACUM chart of a finished run (proposal §2.4.2 and §2.19), step "dacum-chart-v2".

Pages: the proposal is a .docx without fixed pages; a page below is the page on which the
section begins by the document's own table of contents (§2.4.2 p. 33, §2.19 p. 71).

The proposal's chain (§2.19, p. 71, Gambar 2.5): "dari skema okupasi atau Spektrum Keahlian, ke area
tugas (duty area), ke bukti tugas dari lowongan kerja (task evidence), ke keterampilan dan
pengetahuan, ke pernyataan kompetensi, dan akhirnya ke rekomendasi". §2.4.2 asks for "lembar
kerja telaah ahli yang sesuai kerangka DACUM"; instrument C-5 asks the curriculum expert
whether "struktur kelompok dapat dipetakan ke bagan DACUM" (E4). This module lays a run out
in that chain, read-only, so the review package can show it beside the sheets:

    okupasi       the top okupasi of the competencies, labelled "resmi" or "komunitas"
                  (the researcher, 2026-12-03: a community okupasi counts, labelled)
    duty area     one FAMILY: one piece of work (the researcher's rule that a family is one
                  work). Its name is the object its most demanded task acts on, with every
                  tool word of the family taken out: no tool enters a duty name. The name is
                  English and need not be unique (counts: n_duty_names_shared)
    task          each competency of the family, one per cognitive level, in the written
                  Indonesian wording of formulated.json, verbatim; where none was accepted,
                  the rule statement, marked "belum ditulis". A statement (written or rule)
                  that names one of its own tools is kept verbatim and MARKED (it is the
                  chain's frozen output; K9 of sheet C-1 asks the reviewer about it)

A tool term is found in its surface forms (v2): as recorded, without leading or trailing
punctuation when at least two letters remain (".NET" is also "NET", which is how the
upstream text writes it; "C#" is not reduced to "C"), and each part of "X (Y)" ("Amazon Web
Services (AWS)" is also "Amazon Web Services" and "AWS").
    task evidence the most frequent phrases of the competency and three to five source
                  sentences from different postings (they stay in this local side file; what
                  leaves the computer is decided by competency.review_package)
    K, S, A       the knowledge, tools, soft skills and work behaviours the run attaches
    demand        pooled and per country group (by_stratum.json, copied, never recomputed)
    status        the contract status; the KKNI level is printed and never orders or filters

A family whose tasks point to several okupasi is placed under the okupasi with the most
postings and listed as "juga pada" under the others. General duties HELD BACK from the
working list only for being too general (blocker statement_too_general) go on a list of
their own (v2). A competency on the working list that is marked too general is a task like
any other and is never listed twice; its ids are kept in `working_marked_too_general` of the
local side file, for the comparison after the review (v1 listed it in both places).

Switches (DacumConfig): `duty_level` ("okupasi": okupasi, then family; "family": one flat
list of duty areas), `statuses` (default the working list; None = every competency),
`include_general_duties`. Each off gives the plainer layout.

    python -m competency.dacum --run DATA/competency/runs/<tag>

writes `<run>/dacum_chart.json` (a side file: the run's own files are not changed).
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

from . import (STATUS_AWAITING, STATUS_CANDIDATE, STATUS_EXPLORATORY, STATUS_READY,
               WORKING_STATUSES)

DACUM_VERSION = "dacum-chart-v2"
FILE_NAME = "dacum_chart.json"
GENERAL_DUTY_BLOCKER = "statement_too_general"
UNMAPPED = "(okupasi belum terpetakan)"
STATUS_LABEL = {STATUS_EXPLORATORY: "Eksploratif",
                STATUS_AWAITING: "Eksploratif (memenuhi syarat lain, menunggu korpus valid)",
                STATUS_CANDIDATE: "Kandidat tinjauan",
                STATUS_READY: "Siap ditelaah formal"}
_LEVEL_ORDER = {f"C{i}": i for i in range(1, 7)}


@dataclass(frozen=True)
class DacumConfig:
    """Every value is a STARTING VALUE (registered); the researcher has not decided them."""
    version: str = DACUM_VERSION
    # "okupasi": okupasi -> duty area -> task; "family": duty area -> task, no okupasi level
    duty_level: str = "okupasi"
    # the competencies shown; None = all of them
    statuses: tuple | None = WORKING_STATUSES
    # general duties on a list of their own; False = no such list
    include_general_duties: bool = True
    n_phrases: int = 5
    n_sentences: int = 5
    n_listed: int = 8


MIN_FORM_LETTERS = 2


def term_forms(term: str) -> list[str]:
    """The surface forms of a tool term: as recorded; without leading or trailing punctuation
    when at least MIN_FORM_LETTERS letters remain (".NET" -> "NET", but "C#" stays "C#"); and
    each part of "X (Y)"."""
    t = re.sub(r"\s+", " ", str(term or "")).strip()
    if not t:
        return []
    parts = [t]
    m = re.fullmatch(r"(.+?)\s*\((.+)\)", t)
    if m:
        parts += [m.group(1).strip(), m.group(2).strip()]
    out: list[str] = []
    for p in parts:
        bare = re.sub(r"^[^\w]+|[^\w]+$", "", p)
        if sum(ch.isalpha() for ch in bare) < MIN_FORM_LETTERS or \
                bare.count("(") != bare.count(")"):
            bare = ""
        for f in (p, bare):
            if f and f.lower() not in {o.lower() for o in out}:
                out.append(f)
    return out


def _has_term(text: str, term: str) -> bool:
    low = str(text or "").lower()
    return any(re.search(rf"(?<![\w]){re.escape(f.lower())}(?![\w])", low) is not None
               for f in term_forms(term))


def strip_tools(name: str, tools: Sequence[str]) -> str:
    """`name` with every tool term (whole words, case-insensitive, in each surface form)
    taken out, spaces tidied."""
    out = str(name or "")
    forms = {f for x in tools for f in term_forms(x)}
    for t in sorted(forms, key=len, reverse=True):
        out = re.sub(rf"(?i)(?<![\w]){re.escape(t)}(?![\w])", " ", out)
    out = re.sub(r"\s+", " ", out).strip(" ,;/-")
    return re.sub(r"\b(and|or|dan|atau|with|using|dengan)\s*$", "", out).strip(" ,;/-")


def written_statement(c: dict, formulated: Mapping[str, dict]) -> tuple[str, str]:
    """(text, source): the accepted Indonesian statement ("ditulis"), else the rule statement
    ("belum_ditulis")."""
    fm = formulated.get(c["competency_id"]) or {}
    if fm.get("accepted") and fm.get("pernyataan"):
        return fm["pernyataan"], "ditulis"
    return c["statement"]["text"], "belum_ditulis"


def marks(c: dict, formulated: Mapping[str, dict]) -> list[str]:
    """The marks of the competency (its formulation's, else the free 'too general' mark)."""
    fm = formulated.get(c["competency_id"])
    if fm:
        return list(fm.get("flags") or [])
    mark = (c.get("general_duty") or {}).get("mark")
    return [mark] if mark else []


def _mark_keys(flags: Sequence[str]) -> set[str]:
    return {str(f).split(":", 1)[0].strip() for f in flags}


def is_general_duty(c: dict, formulated: Mapping[str, dict]) -> bool:
    """Held back from the working list ONLY for being too general (blocker
    statement_too_general), and not marked not work or repeated sentence (v2; the dashboards'
    list, dashboard_v3.common.general_duties, also takes working competencies marked too
    general, which on the chart are tasks)."""
    keys = _mark_keys(marks(c, formulated))
    held = (c.get("contract") or {}).get("blockers") == [GENERAL_DUTY_BLOCKER]
    return held and not keys & {"bukan_pekerjaan", "kalimat_berulang"}


def is_marked_too_general(c: dict, formulated: Mapping[str, dict]) -> bool:
    """On the working list and marked too general: a task, recorded for the local key."""
    return (c.get("contract") or {}).get("status") in WORKING_STATUSES and \
        "terlalu_umum" in _mark_keys(marks(c, formulated))


def _okupasi(c: dict) -> tuple[str, bool | None]:
    top = (c.get("okupasi") or [None])[0]
    if not top:
        return UNMAPPED, None
    return str(top.get("occupation_en") or top.get("occupation_id") or UNMAPPED), \
        bool(top.get("is_official"))


def _texts(items, n) -> list[str]:
    return [str(x.get("text")) for x in (items or [])[:n] if x.get("text")]


def _sentences(c: dict, n: int) -> list[dict]:
    """Up to n sample sentences of the competency, one per posting."""
    out, seen = [], set()
    for s in (c.get("evidence") or {}).get("samples") or []:
        pid = str(s.get("evidence_id") or "").split("#")[0]
        if not pid or pid in seen or not s.get("sentence_text"):
            continue
        seen.add(pid)
        out.append({"evidence_id": s.get("evidence_id"), "posting_id": pid,
                    "phrase": s.get("text"), "sentence": s.get("sentence_text")})
        if len(out) >= n:
            break
    return out


def task(c: dict, formulated: Mapping[str, dict], by_stratum: Mapping[str, dict],
         cfg: DacumConfig) -> dict:
    text, source = written_statement(c, formulated)
    ev = c.get("evidence") or {}
    tools = _texts(ev.get("technologies"), cfg.n_listed)
    members = sorted(ev.get("members") or [], key=lambda m: (-m.get("n_postings", 0), m["text"]))
    okupasi, official = _okupasi(c)
    kkni = c.get("kkni") or {}
    return {
        "competency_id": c["competency_id"],
        "level_code": (c.get("cognitive") or {}).get("code"),
        "level": (c.get("cognitive") or {}).get("level"),
        "text": text, "text_source": source, "rule_statement": c["statement"]["text"],
        "names_a_tool": [t for t in _texts(ev.get("technologies"), 1000) if _has_term(text, t)],
        "status": c["contract"]["status"],
        "status_label": STATUS_LABEL.get(c["contract"]["status"], c["contract"]["status"]),
        "blockers": list(c["contract"].get("blockers") or []),
        "marks": marks(c, formulated),
        # printed for the reader; never orders, never filters (the researcher, 2026-11-19)
        "kkni": {"level": kkni.get("level"), "confident": bool(kkni.get("confident"))},
        "okupasi": okupasi, "okupasi_official": official,
        "n_postings": c.get("n_postings", 0),
        "n_posting_groups": c.get("n_posting_groups"),
        "demand": c.get("demand"),
        "by_stratum": by_stratum.get(c["competency_id"]),
        "phrases": [m["text"] for m in members[:cfg.n_phrases]],
        "sentences": _sentences(c, cfg.n_sentences),
        "work_objects": _texts(ev.get("knowledge_objects"), 3),
        "knowledge": _texts(ev.get("knowledge"), cfg.n_listed),
        "tools": tools,
        "soft_skills": _texts(ev.get("soft_skills"), cfg.n_listed),
        "work_behaviours": _texts(ev.get("work_behaviours"), cfg.n_listed),
        "grounding": c["statement"].get("grounding"),
    }


def _task_key(t: dict):
    return (_LEVEL_ORDER.get(t["level_code"] or "", 99), -t["n_postings"], t["competency_id"])


def duty_area(family_id: str, tasks: list[dict], group: dict | None, comps_by_id: Mapping[str, dict]
              ) -> dict:
    """One family as a duty area; its name is the object of its most demanded task, without
    any tool word of the family."""
    tasks = sorted(tasks, key=_task_key)
    tools = sorted({t for c_id in (x["competency_id"] for x in tasks)
                    for t in _texts((comps_by_id[c_id].get("evidence") or {}).get("technologies"),
                                    1000)}
                   | set(_texts((group or {}).get("technologies"), 1000)))
    top = max(tasks, key=lambda t: (t["n_postings"], t["competency_id"]))
    obj = comps_by_id[top["competency_id"]]["statement"].get("object") or ""
    name, source = strip_tools(obj, tools), "objek tugas yang paling banyak diminta"
    if not name:
        main = ((group or {}).get("work_profile") or {}).get("main") or ""
        name, source = strip_tools(main, tools), "pekerjaan utama rumpun"
    if not name:
        name, source = "(tanpa nama)", "tidak ada objek tanpa nama alat"
    by_okupasi: dict[str, int] = {}
    official: dict[str, bool | None] = {}
    for t in tasks:
        by_okupasi[t["okupasi"]] = by_okupasi.get(t["okupasi"], 0) + t["n_postings"]
        official[t["okupasi"]] = t["okupasi_official"]
    main_okupasi = sorted(by_okupasi.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    fam = (comps_by_id[top["competency_id"]].get("family") or {})
    return {"family_id": family_id, "name": name, "name_source": source,
            "group_status": (group or {}).get("status"),
            "n_postings": fam.get("n_postings") or (group or {}).get("n_postings")
            or max(t["n_postings"] for t in tasks),
            "okupasi": main_okupasi, "okupasi_official": official[main_okupasi],
            "also_under": sorted(k for k in by_okupasi if k != main_okupasi),
            "n_postings_by_okupasi": dict(sorted(by_okupasi.items())),
            "tasks": tasks}


def family_name(group: Mapping) -> str:
    """The name of a family that has no task on the chart (C-3 shows such families too):
    its most frequent knowledge object, else its main work, without any tool word."""
    tools = _texts(group.get("technologies"), 1000)
    for cand in (((group.get("knowledge_objects") or [{}])[0]).get("text") or "",
                 (group.get("work_profile") or {}).get("main") or ""):
        name = strip_tools(cand, tools)
        if name:
            return name
    return "(tanpa nama)"


def build(comps: Sequence[dict], groups: Sequence[dict], formulated: Mapping[str, dict] | None = None,
          by_stratum: Mapping | None = None, cfg: DacumConfig | None = None,
          report: Mapping | None = None) -> dict:
    """The chart (a pure function of the run's files). `formulated`: the "statements" block
    of formulated.json; `by_stratum`: by_stratum.json."""
    cfg = cfg or DacumConfig()
    if cfg.duty_level not in ("okupasi", "family"):
        raise ValueError(f"duty_level must be 'okupasi' or 'family', not {cfg.duty_level!r}")
    formulated = formulated or {}
    strata = (by_stratum or {}).get("competencies") or {}
    groups_by = {g["group_id"]: g for g in groups}
    comps_by = {c["competency_id"]: c for c in comps}
    shown = [c for c in comps if cfg.statuses is None or c["contract"]["status"] in cfg.statuses]
    by_family: dict[str, list[dict]] = {}
    for c in shown:
        fid = (c.get("family") or {}).get("id") or (c.get("evidence") or {}).get("group_id") \
            or c["competency_id"]
        by_family.setdefault(fid, []).append(task(c, formulated, strata, cfg))
    duties = [duty_area(fid, ts, groups_by.get(fid), comps_by) for fid, ts in by_family.items()]
    duties.sort(key=lambda d: (-d["n_postings"], d["family_id"]))
    chart = {"version": cfg.version, "config": {**asdict(cfg), "statuses": None if cfg.statuses
                                                 is None else list(cfg.statuses)},
             "notice": ("DRAF dari run rekayasa: bukan temuan." if str((report or {}).get(
                 "notice", "")).startswith("ENGINEERING") else ""),
             "rule": "okupasi -> area tugas (satu rumpun = satu pekerjaan) -> tugas (satu "
                     "kompetensi per tingkat kognitif, pernyataan tertulis apa adanya) -> bukti "
                     "tugas (frasa dan kalimat lowongan) -> pengetahuan, alat, sikap -> status; "
                     "KKNI dicetak, tidak mengurutkan dan tidak menyaring"}
    if cfg.duty_level == "okupasi":
        okus: dict[str, dict] = {}
        for d in duties:
            o = okus.setdefault(d["okupasi"], {"okupasi": d["okupasi"],
                                               "official": d["okupasi_official"],
                                               "duty_areas": [], "also": []})
            o["duty_areas"].append(d)
            for other in d["also_under"]:
                okus.setdefault(other, {"okupasi": other, "official": None, "duty_areas": [],
                                        "also": []})["also"].append(d["family_id"])
        for d in duties:                       # an okupasi seen only through "juga pada"
            for t in d["tasks"]:
                if okus[t["okupasi"]]["official"] is None:
                    okus[t["okupasi"]]["official"] = t["okupasi_official"]
        for o in okus.values():
            o["n_postings"] = sum(d["n_postings"] for d in o["duty_areas"])
            o["n_tasks"] = sum(len(d["tasks"]) for d in o["duty_areas"])
            o["label"] = ("belum terpetakan" if o["okupasi"] == UNMAPPED else
                          "resmi" if o["official"] else "komunitas")
        chart["okupasi"] = sorted(okus.values(), key=lambda o: (-o["n_postings"], o["okupasi"]))
        chart["duty_areas"] = None
    else:
        chart["okupasi"] = None
        chart["duty_areas"] = duties
    general = None
    on_chart = {c["competency_id"] for c in shown}
    if cfg.include_general_duties:
        # never a competency that is already a task (statuses None shows every competency)
        general = [task(c, formulated, strata, cfg) for c in comps
                   if is_general_duty(c, formulated) and c["competency_id"] not in on_chart]
        general.sort(key=lambda t: (-t["n_postings"], t["competency_id"]))
    chart["general_duties"] = general
    # local only: working tasks the system marked too general (never printed for reviewers)
    chart["working_marked_too_general"] = sorted(
        c["competency_id"] for c in shown if is_marked_too_general(c, formulated))
    tasks = [t for d in duties for t in d["tasks"]]
    per_duty: dict[int, int] = {}
    for d in duties:
        per_duty[len(d["tasks"])] = per_duty.get(len(d["tasks"]), 0) + 1
    name_count: dict[str, int] = {}
    for d in duties:
        name_count[d["name"].lower()] = name_count.get(d["name"].lower(), 0) + 1
    chart["counts"] = {
        "n_tasks": len(tasks), "n_duty_areas": len(duties),
        "n_okupasi": len({d["okupasi"] for d in duties}),
        "n_okupasi_named_by_tasks": len({t["okupasi"] for t in tasks}),
        "n_okupasi_official": len({d["okupasi"] for d in duties if d["okupasi_official"]}),
        "n_okupasi_community": len({d["okupasi"] for d in duties
                                    if d["okupasi_official"] is False}),
        "tasks_per_duty_area": dict(sorted(per_duty.items())),
        "n_duty_areas_under_several_okupasi": sum(1 for d in duties if d["also_under"]),
        "n_tasks_written": sum(1 for t in tasks if t["text_source"] == "ditulis"),
        "n_tasks_not_written": sum(1 for t in tasks if t["text_source"] == "belum_ditulis"),
        "n_tasks_whose_statement_names_a_tool": sum(1 for t in tasks if t["names_a_tool"]),
        "n_written_statements_naming_a_tool": sum(1 for t in tasks if t["names_a_tool"]
                                                  and t["text_source"] == "ditulis"),
        "n_rule_statements_naming_a_tool": sum(1 for t in tasks if t["names_a_tool"]
                                               and t["text_source"] == "belum_ditulis"),
        "n_tasks_kkni_confident": sum(1 for t in tasks if t["kkni"]["confident"]),
        "n_tasks_community_okupasi": sum(1 for t in tasks if t["okupasi_official"] is False),
        "n_duty_names_distinct": len(name_count),
        "n_duty_areas_sharing_a_name": sum(n for n in name_count.values() if n > 1),
        "n_duty_names_shared": sum(1 for n in name_count.values() if n > 1),
        "n_working_marked_too_general": len(chart["working_marked_too_general"]),
        "n_general_duties": None if general is None else len(general)}
    return chart


def write(run_dir: Path, cfg: DacumConfig | None = None) -> dict:
    """Build the chart of a finished run and write `<run>/dacum_chart.json`."""
    run_dir = Path(run_dir)
    load_json = lambda name: json.loads((run_dir / name).read_text(encoding="utf-8"))  # noqa: E731
    form = load_json("formulated.json")["statements"] if (run_dir / "formulated.json").is_file() \
        else {}
    strata = load_json("by_stratum.json") if (run_dir / "by_stratum.json").is_file() else None
    chart = build(load_json("competencies.json"), load_json("groups.json"), form, strata, cfg,
                  load_json("report.json"))
    chart["run"] = run_dir.name
    (run_dir / FILE_NAME).write_text(json.dumps(chart, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    return chart


def load(run_dir: Path) -> dict | None:
    f = Path(run_dir) / FILE_NAME
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def main(argv=None) -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--duty-level", choices=("okupasi", "family"), default="okupasi")
    ap.add_argument("--all-statuses", action="store_true",
                    help="show every competency, not only the working list")
    ap.add_argument("--no-general-duties", action="store_true")
    a = ap.parse_args(argv)
    cfg = DacumConfig(duty_level=a.duty_level,
                      statuses=None if a.all_statuses else WORKING_STATUSES,
                      include_general_duties=not a.no_general_duties)
    chart = write(Path(a.run), cfg)
    print(json.dumps({"version": chart["version"], "run": chart["run"],
                      "counts": chart["counts"]}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
