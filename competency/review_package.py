"""The expert review package (proposal §2.4.2, §2.19, §3.2; instrument package C v3.0),
step "review-package-v2".

The proposal: "lembar kerja telaah ahli yang sesuai kerangka DACUM disiapkan agar praktisi
dapat menilai apakah kumpulan bukti sudah tepat, apakah pernyataan kompetensi sudah dapat
dinilai, dan apakah pemetaan jenjang serta okupasinya layak" (§2.4.2, section from p. 33); model
output is "dibekukan sebelum intervensi manusia agar performa model dan performa model dengan
human-in-the-loop dapat dilaporkan secara terpisah" (§3.2, section from p. 80; the .docx has no
fixed pages, a page is where the section begins by its table of contents). Package C (cited by
sheet and part: the instrument's .docx numbers its pages only when rendered), C-0 part 2 "Alur
Kerja Tahap Develop": step 2 "Telaah koherensi pengelompokan | C-3"; step 3 "Telaah pernyataan
kompetensi, berkas bukti, pemetaan, peringkat atas, dan risiko rekomendasi; setiap penelaah
menerima satu paket telaah | C-1, C-2, dan C-4"; C-0 part 3 gives C-3 the time "Sebelum C-1".
R1, R2 and R3 work independently.

Two commands, in this order, after the DACUM chart and the theme audit of the run exist:

    python -m competency.dacum  --run DATA/competency/runs/<tag>
    python -m competency.themes --run DATA/competency/runs/<tag>
    python -m competency.review_package freeze --run DATA/competency/runs/<tag> --release <code>
    python -m competency.review_package sheets --release <code>

freeze   writes ONCE, under DATA/competency/review_packages/<release>/ (ignored by git):
         FROZEN.json      the manifest: date, the checksum of every run file and side file
                          and of the read-only inputs (sentence pool, employer groups), every
                          version, the registry's checksum, the settings, the researcher's
                          permissions, the GLADI flag with its reasons, the size of each
                          selection
         kunci_lokal.json the local key: release code -> internal id, with the system's own
                          judgements (group status, marks) kept for the comparison after the
                          review. It never leaves the computer
         A second freeze of the same release is refused. It refuses a DACUM chart or a theme
         audit that is not current (the chart is rebuilt and compared; the audit's recorded
         input checksums are compared with the files), and an audit made without employer
         groups. Items get release codes, valid for this package only: G-001 for a family on
         C-3, A-001 for a duty area of the DACUM chart, K-001 for a competency.
sheets   refuses when a run file or a read-only input no longer has the checksum of the
         manifest, then writes, once, under keluar/, TWO workbooks per reviewer, following
         the instrument's two steps:
           <release>_langkah2_C-3_<R>.xlsx    Petunjuk, C-3 (step 2)
           <release>_langkah3_paket_<R>.xlsx  Petunjuk, C-1 ringkas, C-1 bukti, C-2, C-4,
                                              Bagan DACUM, Audit tema (step 3, handed out
                                              after C-3 is returned)
         Every reviewer gets the same items in the same order. Every sheet carries the
         release code, the freeze date and the manifest hash. Every string from the run is
         masked by the shared leak check (governance.leak_check) and every workbook is
         scanned before ANY workbook is saved; the builder refuses when the employer names
         cannot be read or cover too few of the postings shown.

C-3 is blind to the system (v2): the families are put in a seeded random order and numbered
in that order, so a code says nothing about whether the system turned a family into working
competencies or how it judged it; the family's name is the grouping's own label for every
family alike (`c3_name`); the step-3 package uses other codes (A-…) for its duty areas.

GLADI: a package frozen from an engineering run, or from a run whose corpus is not declared
valid, is a REHEARSAL. Its release code must begin with "GLADI" and every sheet says
"GLADI — bukan paket telaah ahli; jangan dikirim kepada penelaah". Today every run is one.

What the sheets show by default (all switches of ReviewPackageConfig, starting values):
  * C-3: every family that carries a competency of the working list, plus a seeded sample of
    the other families; WITHOUT the system's group status (`show_system_status_c3`).
  * C-1 and C-2: a seeded sample spread over okupasi and cognitive level, the same for all
    three reviewers (`c1_sample_n`).
  * C-4: the top K per okupasi in the run's first priority order (the class-aware ranking the
    form names is not built; the sheet says so).
  * Posting text, two levels, both the researcher's permission (recorded in the manifest):
    an extracted phrase is a verbatim span of a posting, so by default only phrases that
    occur in at least `min_phrase_groups` employer/template groups are shown (on C-1 bukti,
    C-3 and Bagan DACUM); `allow_unique_phrases` shows every phrase. Whole posting sentences
    are shown only with `allow_verbatim_sentences` (which shows their phrases too).
  * Fields the chain cannot fill yet print "belum tersedia" (golongan, delta, the future
    weight, a Spektrum element when no coverage against it was computed).

The status "eksploratif_menunggu_korpus" is printed under the form's box "Eksploratif" with
its sub-label. KKNI is printed with its confidence and never orders anything.

Not built here (step 8 of the design, later): reading the filled workbooks back.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

from . import STATUS_AWAITING, STATUS_CANDIDATE, STATUS_READY, WORKING_STATUSES
from . import dacum as DC
from . import review_forms as RF
from . import themes as TH

REVIEW_PACKAGE_VERSION = "review-package-v2"
REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES_DIR = REPO_ROOT / "DATA" / "competency" / "review_packages"
GS_DIR = REPO_ROOT / "DATA" / "gold_standard"
REGISTRY_JSON = REPO_ROOT / "docs" / "config_registry.json"
RUN_FILES = ("competencies.json", "groups.json", "formulated.json", "by_stratum.json",
             "report.json", "evidence.parquet")
SIDE_FILES = (DC.FILE_NAME, TH.FILE_NAME)
OPTIONAL_SIDE_FILES = ("coverage_spektrum_cp.json", "future_relevance.json")
GS_INPUTS = ("sentence_pool.parquet", "leakage_groups.parquet")
MANIFEST, KEY, OUT_DIR, SHEETS_LOG = "FROZEN.json", "kunci_lokal.json", "keluar", "sheets.json"
GLADI_BANNER = "GLADI — bukan paket telaah ahli; jangan dikirim kepada penelaah"
NOT_YET = "belum tersedia"
CONFIDENTIAL = ("Tidak untuk disebarkan. Tanpa id lowongan, kode internal, atau nama "
                "perusahaan; hanya untuk penelaah yang namanya tercatat.")
STRATUM_NAME = {"indonesia": "Indonesia", "asean": "ASEAN", "oecd": "OECD"}
COVERAGE_BOX = {"tercakup_jelas": "Tercakup", "tercakup_sebagian": "Tercakup sebagian",
                "belum_tercakup": "Belum tercakup", "masukan_pembaruan": "Belum tercakup"}
# the instrument's step 2 (C-3, before C-1) and step 3 ("satu paket telaah": C-1, C-2, C-4)
STEP2_SHEETS = ("Petunjuk", "C-3", "Pilihan")
STEP3_SHEETS = ("Petunjuk", "C-1 ringkas", "C-1 bukti", "C-2", "C-4", "Bagan DACUM",
                "Audit tema", "Pilihan")
SHEET_NAMES = STEP2_SHEETS[:-1] + STEP3_SHEETS[1:]
WORKBOOK_NAME = {2: "{release}_langkah2_C-3_{reviewer}.xlsx",
                 3: "{release}_langkah3_paket_{reviewer}.xlsx"}
C3_NAMES = ("grouping_label", "main_work")
PHRASE_WITHHELD = "frasa hanya dari satu kelompok pemberi kerja, tidak disertakan"


class PackageError(RuntimeError):
    pass


@dataclass(frozen=True)
class ReviewPackageConfig:
    """Every value is a STARTING VALUE (registered). The numbers of items are the
    researcher's and the promotors' to set before a real freeze."""
    version: str = REVIEW_PACKAGE_VERSION
    reviewers: tuple = ("R1", "R2", "R3")
    seed: int = 20261203
    # C-3: the families of the working list, plus this many of the others (seeded)
    c3_other_families_n: int = 40
    # C-1 and C-2: this many statements, spread over okupasi and cognitive level (seeded)
    c1_sample_n: int = 120
    # C-4: the top K per okupasi (the form offers 10 or 20)
    c4_k: int = 10
    # C-3 shows the system's group status (False: blind, as the validated layout)
    show_system_status_c3: bool = False
    # the name of a family on C-3, the same rule for every family: "grouping_label" (the
    # grouping's own label) or "main_work" (the work the grouping reads in it)
    c3_name: str = "grouping_label"
    # posting text that may leave the computer, two levels (the researcher's permission):
    # every extracted phrase, also one seen in a single employer/template group ...
    allow_unique_phrases: bool = False
    # ... and whole posting sentences (they show their phrases too)
    allow_verbatim_sentences: bool = False
    # without the first permission, a phrase is shown from this many employer/template groups
    min_phrase_groups: int = 2
    n_sentences: int = 5
    n_members_c3: int = 6


# --------------------------------------------------------------------------------- freeze
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def gladi_reasons(report: Mapping, comps: Sequence[dict]) -> list[str]:
    """Why a package from this run is a rehearsal; [] only for a run made on a corpus a
    person has declared valid, by a measured extractor."""
    out = []
    if str(report.get("notice", "")).upper().startswith("ENGINEERING"):
        out.append("run rekayasa (report.json: ENGINEERING RUN)")
    if any(c["contract"]["status"] == STATUS_AWAITING for c in comps):
        out.append("korpus belum dinyatakan valid (status eksploratif_menunggu_korpus)")
    if any("corpus_not_yet_valid_for_indonesian_claim"
           in (c["contract"].get("blockers_to_formal_review") or []) for c in comps):
        out.append("korpus belum dinyatakan valid untuk klaim Indonesia (StudyFacts)")
    return out


def _chart_tasks(chart: Mapping) -> list[tuple[dict, dict]]:
    """(duty area, task) in chart order."""
    duties = ([d for o in chart["okupasi"] for d in o["duty_areas"]]
              if chart.get("okupasi") is not None else chart["duty_areas"])
    return [(d, t) for d in duties for t in d["tasks"]]


def _stratified(keys: Mapping[str, tuple], n: int, rng: random.Random) -> list[str]:
    """`n` ids spread over the cells of `keys` (id -> cell) in proportion to the cells'
    sizes (largest remainder, ties by the seeded generator), drawn at random in a cell."""
    ids = sorted(keys)
    if n >= len(ids):
        return ids
    cells: dict[tuple, list[str]] = {}
    for i in ids:
        cells.setdefault(keys[i], []).append(i)
    order = sorted(cells, key=lambda k: tuple(str(x) for x in k))
    quota = {k: n * len(cells[k]) / len(ids) for k in order}
    take = {k: int(quota[k]) for k in order}
    rest = n - sum(take.values())
    tie = {k: rng.random() for k in order}
    for k in sorted(order, key=lambda k: (-(quota[k] - take[k]), tie[k]))[:rest]:
        take[k] += 1
    out = []
    for k in order:
        out += rng.sample(cells[k], take[k])
    return out


def c3_order(family_ids, seed: int) -> list[str]:
    """The C-3 families in a seeded random order. It depends only on the SET of family ids
    and the seed: never on the chart, the group status or the order the ids came in."""
    order = sorted(set(family_ids))
    random.Random(f"{seed}:C-3").shuffle(order)
    return order


def select(chart: Mapping, comps: Sequence[dict], groups: Sequence[dict],
           cfg: ReviewPackageConfig) -> dict:
    """Release codes and the items of every sheet (seeded, the same for every reviewer)."""
    from .delta import priority_order
    rng = random.Random(cfg.seed)
    pairs = _chart_tasks(chart)
    comp_code, duty_code = {}, {}
    for d, t in pairs:
        duty_code.setdefault(d["family_id"], f"A-{len(duty_code) + 1:03d}")
        comp_code.setdefault(t["competency_id"], f"K-{len(comp_code) + 1:03d}")
    for t in chart.get("general_duties") or []:
        comp_code.setdefault(t["competency_id"], f"K-{len(comp_code) + 1:03d}")
    others = sorted(g["group_id"] for g in groups if g["group_id"] not in duty_code)
    picked = rng.sample(others, min(cfg.c3_other_families_n, len(others)))
    # C-3: the chart's families and the sampled others, shuffled, numbered in that order (v2;
    # v1 numbered the chart's families first, which told the system's judgement)
    c3 = c3_order(list(duty_code) + picked, cfg.seed)
    fam_code = {fid: f"G-{i:03d}" for i, fid in enumerate(c3, 1)}
    cells = {t["competency_id"]: (t["okupasi"], t["level_code"] or "-") for _d, t in pairs}
    c1 = _stratified(cells, cfg.c1_sample_n, rng)
    c1.sort(key=lambda cid: comp_code[cid])
    working = [c for c in comps if c["competency_id"] in cells]
    by_oku: dict[str, list[dict]] = {}
    for c in working:
        by_oku.setdefault(cells[c["competency_id"]][0], []).append(c)
    weight = {o: sum(c["n_postings"] for c in cs) for o, cs in by_oku.items()}
    c4 = {o: [c["competency_id"] for c in priority_order(cs)[:cfg.c4_k]]
          for o, cs in sorted(by_oku.items(), key=lambda kv: (-weight[kv[0]], kv[0]))}
    return {"comp_code": comp_code, "fam_code": fam_code, "duty_code": duty_code,
            "c3": c3, "c1": c1, "c4": c4}


def freeze(run_dir: Path, release: str, cfg: ReviewPackageConfig | None = None,
           packages_dir: Path = PACKAGES_DIR, today: str | None = None,
           gs_dir: Path = GS_DIR) -> dict:
    """Freeze a finished run as a candidate release (written once)."""
    cfg = cfg or ReviewPackageConfig()
    run_dir = Path(run_dir)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", release or ""):
        raise PackageError(f"release code {release!r}: letters, digits, '.', '_' and '-' only")
    out = Path(packages_dir) / release
    if out.exists():
        raise PackageError(f"{out} already exists. A package is frozen once; freeze a new "
                           f"release instead.")
    missing = [n for n in RUN_FILES + SIDE_FILES if not (run_dir / n).is_file()]
    if missing:
        raise PackageError(f"{run_dir.name} lacks {missing}. Write the side files first: "
                           f"python -m competency.dacum --run {run_dir} ; "
                           f"python -m competency.themes --run {run_dir}")
    load = lambda n: json.loads((run_dir / n).read_text(encoding="utf-8"))  # noqa: E731
    report, comps, groups = load("report.json"), load("competencies.json"), load("groups.json")
    form = load("formulated.json").get("statements") or {}
    chart, audit = load(DC.FILE_NAME), load(TH.FILE_NAME)
    if chart.get("run") != run_dir.name or chart.get("version") != DC.DACUM_VERSION:
        raise PackageError(f"{DC.FILE_NAME} is not this run's chart of {DC.DACUM_VERSION}: "
                           f"compute it again")
    cfg_chart = DC.DacumConfig(**{**chart["config"], "statuses": None if chart["config"][
        "statuses"] is None else tuple(chart["config"]["statuses"])})
    again = json.loads(json.dumps(DC.build(comps, groups, form, load("by_stratum.json"),
                                           cfg_chart, report)))
    if json.dumps(again, sort_keys=True) != json.dumps(
            {k: v for k, v in chart.items() if k != "run"}, sort_keys=True):
        raise PackageError(f"{DC.FILE_NAME} was computed from other files than the run holds "
                           f"now: compute it again")
    again_cmd = f"python -m competency.themes --run {run_dir}"
    theme_file = REPO_ROOT / (audit.get("theme_file") or {}).get("path", "")
    if audit.get("run") != run_dir.name or audit.get("version") != TH.THEME_AUDIT_VERSION \
            or not theme_file.is_file() \
            or TH.theme_list_sha256(theme_file) != (audit.get("theme_file") or {}).get("sha256"):
        raise PackageError(f"{TH.FILE_NAME} is not this run's audit of {TH.THEME_AUDIT_VERSION} "
                           f"on the current theme list: compute it again ({again_cmd})")
    stale = TH.stale_inputs(audit, run_dir, gs_dir)
    if stale:
        raise PackageError(f"{TH.FILE_NAME} was computed from other files than {stale} hold "
                           f"now: compute it again ({again_cmd})")
    if not audit.get("employer_groups_read"):
        raise PackageError(f"{TH.FILE_NAME} was made without the employer/template groups "
                           f"(the ablation): its verdicts cannot go to reviewers. Compute it "
                           f"again with the groups ({again_cmd})")
    if cfg.c3_name not in C3_NAMES:
        raise PackageError(f"c3_name must be one of {C3_NAMES}, not {cfg.c3_name!r}")
    reasons = gladi_reasons(report, comps)
    if reasons and not release.upper().startswith("GLADI"):
        raise PackageError(f"this package is a rehearsal ({'; '.join(reasons)}): its release "
                           f"code must begin with 'GLADI'")
    sel = select(chart, comps, groups, cfg)
    comps_by = {c["competency_id"]: c for c in comps}
    groups_by = {g["group_id"]: g for g in groups}
    key = {"release": release, "source_run": run_dir.name,
           "families": {code: {"family_id": fid,
                               "group_status": groups_by.get(fid, {}).get("status"),
                               "status_flags": groups_by.get(fid, {}).get("status_flags"),
                               "label": groups_by.get(fid, {}).get("label")}
                        for fid, code in sel["fam_code"].items()},
           "competencies": {code: {"competency_id": cid,
                                   "family_id": (comps_by[cid].get("family") or {}).get("id"),
                                   "status": comps_by[cid]["contract"]["status"],
                                   "blockers": comps_by[cid]["contract"].get("blockers"),
                                   "marks": DC.marks(comps_by[cid], form),
                                   "kkni": comps_by[cid].get("kkni")}
                            for cid, code in sel["comp_code"].items()},
           "duty_areas": {code: fid for fid, code in sel["duty_code"].items()},
           "c3": [sel["fam_code"][f] for f in sel["c3"]],
           "c1": [sel["comp_code"][c] for c in sel["c1"]],
           "c4": {o: [sel["comp_code"][c] for c in cs] for o, cs in sel["c4"].items()},
           # the working tasks the system marked too general: shown as tasks, never as such
           "working_marked_too_general": sorted(
               sel["comp_code"][c] for c in chart.get("working_marked_too_general") or []
               if c in sel["comp_code"])}
    files = {n: _sha256(run_dir / n) for n in RUN_FILES + SIDE_FILES}
    files.update({n: _sha256(run_dir / n) for n in OPTIONAL_SIDE_FILES
                  if (run_dir / n).is_file()})
    rd = run_dir.resolve()
    manifest = {
        "release": release, "version": cfg.version, "kind": "GLADI" if reasons else "rilis kandidat",
        "gladi": bool(reasons), "gladi_reasons": reasons,
        "frozen_on": today or time.strftime("%Y-%m-%d"),
        "source_run": run_dir.name,
        "source_run_path": rd.relative_to(REPO_ROOT).as_posix() if rd.is_relative_to(REPO_ROOT)
        else str(rd),
        "run_files": files,
        "inputs": {**{n: _sha256(Path(gs_dir) / n) if (Path(gs_dir) / n).is_file() else None
                      for n in GS_INPUTS},
                   "theme_list": {"path": audit["theme_file"]["path"],
                                  "sha256": audit["theme_file"]["sha256"],
                                  "list_label": audit.get("list_label")}},
        # what posting text may leave the computer: the researcher's permission, not the
        # developer's (both off unless she set them for this release)
        "permissions": {"unique_phrases": cfg.allow_unique_phrases,
                        "verbatim_sentences": cfg.allow_verbatim_sentences,
                        "min_phrase_groups": cfg.min_phrase_groups,
                        "note": "izin peneliti; mati kecuali peneliti menyalakannya untuk "
                                "rilis ini"},
        "versions": {"review_package": cfg.version, "review_forms": RF.FORMS_VERSION,
                     "dacum_chart": chart["version"], "theme_audit": audit.get("version"),
                     "contract": (report.get("contract") or {}).get("version"),
                     "grouping": (report.get("grouping") or {}).get("grouping_version"),
                     "instrument": f"{RF.INSTRUMENT['code']} v{RF.INSTRUMENT['version']}"},
        "forms_sha256": RF.forms_sha256(),
        "registry_sha256": _sha256(REGISTRY_JSON) if REGISTRY_JSON.is_file() else None,
        "config": asdict(cfg),
        "selection": {"n_families_c3": len(key["c3"]),
                      "n_families_c3_with_working_competency": sum(
                          1 for f in sel["c3"] if f in {d["family_id"] for d, _ in
                                                        _chart_tasks(chart)}),
                      "n_statements_c1_c2": len(key["c1"]),
                      "n_okupasi_c4": len(key["c4"]),
                      "n_items_c4": sum(len(v) for v in key["c4"].values()),
                      "n_competencies_coded": len(key["competencies"]),
                      "n_duty_areas_coded": len(key["duty_areas"]),
                      "n_working_competencies": len(_chart_tasks(chart)),
                      "n_working_marked_too_general": len(key["working_marked_too_general"])},
        "notice": (GLADI_BANNER if reasons else "Rilis kandidat untuk telaah ahli.")}
    out.mkdir(parents=True)
    key_bytes = json.dumps(key, ensure_ascii=False, indent=1).encode("utf-8")
    (out / KEY).write_bytes(key_bytes)
    manifest["key_sha256"] = hashlib.sha256(key_bytes).hexdigest()
    (out / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                encoding="utf-8")
    manifest["manifest_hash"] = manifest_hash(out)
    manifest["out_dir"] = str(out)
    return manifest


def manifest_hash(package_dir: Path) -> str:
    return _sha256(Path(package_dir) / MANIFEST)[:16]


def verify(package_dir: Path, run_dir: Path | None = None, gs_dir: Path = GS_DIR
           ) -> tuple[dict, Path]:
    """The manifest, after checking that every file it rests on (the run's files and the
    read-only inputs of DATA/gold_standard/) still has its checksum."""
    package_dir = Path(package_dir)
    if not (package_dir / MANIFEST).is_file():
        raise PackageError(f"{package_dir} holds no {MANIFEST}: freeze it first")
    m = json.loads((package_dir / MANIFEST).read_text(encoding="utf-8"))
    run_dir = Path(run_dir) if run_dir else REPO_ROOT / m["source_run_path"]
    changed = [n for n, sha in m["run_files"].items()
               if not (run_dir / n).is_file() or _sha256(run_dir / n) != sha]
    for n in GS_INPUTS:
        if n in (m.get("inputs") or {}):
            p = Path(gs_dir) / n
            if (_sha256(p) if p.is_file() else None) != m["inputs"][n]:
                changed.append(n)
    if changed:
        raise PackageError(f"the files {changed} no longer have the checksums of "
                           f"{MANIFEST}; the package cannot be filled from them")
    key_sha = hashlib.sha256((package_dir / KEY).read_bytes()).hexdigest()
    if key_sha != m.get("key_sha256"):
        raise PackageError(f"{KEY} was changed after the freeze")
    return m, run_dir


def _norm_phrase(text) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().casefold()


def phrase_spread(run_dir: Path, gs_dir: Path = GS_DIR) -> dict[str, tuple[int, int]]:
    """Normalised phrase text -> (postings, employer/template groups) over every extracted
    phrase of the run (evidence.parquet; groups from DATA/gold_standard/, read-only; a posting
    without a group counts as a group of its own). Raises PackageError when the groups cannot
    be read."""
    import pandas as pd
    ev = pd.read_parquet(Path(run_dir) / "evidence.parquet", columns=["posting_id", "text"])
    try:
        lg = pd.read_parquet(Path(gs_dir) / "leakage_groups.parquet",
                             columns=["posting_id", "group_id"])
    except Exception as exc:                                                # noqa: BLE001
        raise PackageError(f"the employer/template groups cannot be read "
                           f"({type(exc).__name__}): a phrase of one employer cannot be told "
                           f"from a shared one. Nothing was written.") from exc
    ev["posting_id"] = ev["posting_id"].astype(str)
    grp = dict(zip(lg["posting_id"].astype(str), lg["group_id"].astype(str)))
    ev["g"] = ev["posting_id"].map(grp).fillna("posting:" + ev["posting_id"])
    ev["k"] = ev["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip() \
        .str.casefold()
    agg = ev.groupby("k").agg(n_p=("posting_id", "nunique"), n_g=("g", "nunique"))
    return {k: (int(p), int(g)) for k, p, g in zip(agg.index, agg["n_p"], agg["n_g"])}


def _phrases(ctx: dict, sheet: str, texts, n: int | None = None) -> tuple[list[str], int]:
    """The phrases of `texts` that may leave the computer (in order, at most n), and how many
    of those looked at were withheld; counted per sheet for sheets.json."""
    cfg, spread = ctx["cfg"], ctx["spread"]
    free = cfg.allow_unique_phrases or cfg.allow_verbatim_sentences
    log = ctx["phrase_counts"].setdefault(sheet, {"shown": 0, "withheld": 0,
                                                  "withheld_one_posting": 0})
    shown, withheld = [], 0
    for t in texts:
        if n is not None and len(shown) >= n:
            break
        if not t:
            continue
        n_p, n_g = spread.get(_norm_phrase(t), (0, 0))
        if free or n_g >= cfg.min_phrase_groups:
            shown.append(t)
            log["shown"] += 1
        else:
            withheld += 1
            log["withheld"] += 1
            log["withheld_one_posting"] += n_p <= 1
    return shown, withheld


# --------------------------------------------------------------------------------- sheets
def posting_meta_from_pool(posting_ids, gs_dir: Path = GS_DIR) -> dict[str, dict]:
    """posting id -> platform, country, stratum and date, read from the sentence pool."""
    import pandas as pd
    df = pd.read_parquet(Path(gs_dir) / "sentence_pool.parquet",
                         columns=["posting_id", "site", "country_iso", "stratum", "date_posted"]
                         ).drop_duplicates("posting_id")
    want = set(map(str, posting_ids))
    df = df[df["posting_id"].astype(str).isin(want)]
    return {str(r.posting_id): {"site": str(r.site), "country_iso": str(r.country_iso),
                                "stratum": str(r.stratum), "date_posted": str(r.date_posted)}
            for r in df.itertuples(index=False)}


def _month(date: str | None) -> str:
    return str(date)[:7] if date and str(date)[:4].isdigit() else ""


def _pct(x) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def _postings_of(c: dict) -> set[str]:
    return {str(e).split("#")[0] for e in (c.get("evidence") or {}).get("evidence_ids") or []}


class _Book:
    """One reviewer's workbook: every value from the run passes the scrubber; the
    instrument's own text is written verbatim and marked as such."""

    def __init__(self, scrubber, stamp: list[str]):
        from openpyxl import Workbook
        self.wb = Workbook()
        self.wb.remove(self.wb.active)
        self.s, self.stamp = scrubber, stamp
        self.form_cells: set[str] = set()

    def sheet(self, title: str):
        from openpyxl.styles import Font, PatternFill
        ws = self.wb.create_sheet(title)
        for i, line in enumerate(self.stamp, 1):
            c = ws.cell(i, 1, line)
            c.font = Font(bold=i == 1, color="C00000" if i == 1 and "GLADI" in line else "000000")
            if i == 1 and "GLADI" in line:
                c.fill = PatternFill("solid", fgColor="FFF2CC")
        ws.column_dimensions["A"].width = 16
        ws.row = len(self.stamp) + 2
        return ws

    def put(self, ws, row: int, col: int, value, *, form: bool = False, posting_id=None,
            bold: bool = False, wrap: bool = True, fill: str | None = None):
        from openpyxl.styles import Alignment, Font, PatternFill
        if not form and isinstance(value, str):
            value = self.s.scrub(value, posting_id=posting_id)
        c = ws.cell(row, col, value)
        if form:
            self.form_cells.add(f"{ws.title}!{c.coordinate}")
        c.alignment = Alignment(wrap_text=wrap, vertical="top")
        if bold:
            c.font = Font(bold=True)
        if fill:
            c.fill = PatternFill("solid", fgColor=fill)
        return c

    def line(self, ws, values, *, form=False, bold=False, fill=None, posting_id=None):
        for j, v in enumerate(values, 1):
            if v is not None:
                self.put(ws, ws.row, j, v, form=form if not isinstance(form, (list, tuple))
                         else form[j - 1], bold=bold, fill=fill, posting_id=posting_id)
        ws.row += 1
        return ws.row - 1

    def strings(self):
        from governance.leak_check import workbook_strings
        return [(w, v) for w, v in workbook_strings(self.wb) if w not in self.form_cells]


_HEAD = "D9E1F2"
_GREY = "E7E6E6"


def _dv(ws, ref: str, rng: str):
    from openpyxl.worksheet.datavalidation import DataValidation
    dv = DataValidation(type="list", formula1=ref, allow_blank=True)
    dv.add(rng)
    ws.add_data_validation(dv)


def _status_boxes(status: str) -> str:
    ticked = {STATUS_CANDIDATE: "Kandidat tinjauan", STATUS_READY: "Siap ditelaah formal"}.get(
        status, "Eksploratif")
    out = RF.boxes(RF.CONTRACT_BOXES, ticked)
    if status == STATUS_AWAITING:
        out += ("\nEksploratif: memenuhi syarat lain, menunggu korpus valid (korpus belum "
                "dinyatakan valid; Tabel 3.8 proposal)")
    return out


def _coverage_line(name: str, cov: Mapping | None) -> str:
    if not cov or not cov.get("proposed"):
        return f"{name}: " + RF.boxes(RF.C2["coverage_boxes"], "Tidak dapat dipetakan") + \
            " (belum dibandingkan)"
    box = COVERAGE_BOX.get(cov["proposed"], "Tidak dapat dipetakan")
    out = f"{name}: " + RF.boxes(RF.C2["coverage_boxes"], box)
    if cov["proposed"] == "masukan_pembaruan":
        out += " (berpotensi menjadi masukan pembaruan)"
    return out


def _best_unit(cov: Mapping | None) -> str:
    m = ((cov or {}).get("matches") or [None])[0]
    if not m:
        return NOT_YET
    return f"{m.get('ref_id')} {m.get('title')} (kemiripan {m.get('similarity', 0):.2f})"


def _kkni_text(k: Mapping | None) -> str:
    k = k or {}
    if not k.get("level"):
        return NOT_YET
    return f"{k['level']} ({'yakin' if k.get('confident') else 'tidak yakin'}; usulan, informasi saja)"


def sheets(release: str, packages_dir: Path = PACKAGES_DIR, *, run_dir: Path | None = None,
           employers: Mapping[str, str] | None = None,
           posting_meta: Mapping[str, Mapping] | None = None, raw_root: Path | None = None,
           gs_dir: Path = GS_DIR) -> dict:
    """Write one workbook per reviewer (once). `employers` / `posting_meta`: given by tests;
    otherwise read locally (raw batches, sentence pool)."""
    from governance import leak_check as LC
    package_dir = Path(packages_dir) / release
    m, run_dir = verify(package_dir, run_dir, gs_dir)
    out_dir = package_dir / OUT_DIR
    if out_dir.exists() and any(out_dir.iterdir()):
        raise PackageError(f"{out_dir} already holds workbooks. They are written once; freeze "
                           f"a new release instead.")
    if m.get("version") != REVIEW_PACKAGE_VERSION:
        raise PackageError(f"{release} was frozen by {m.get('version')}; this builder writes "
                           f"{REVIEW_PACKAGE_VERSION}. Freeze a new release.")
    cfg = ReviewPackageConfig(**{**m["config"], "reviewers": tuple(m["config"]["reviewers"])})
    key = json.loads((package_dir / KEY).read_text(encoding="utf-8"))
    load = lambda n: json.loads((run_dir / n).read_text(encoding="utf-8"))  # noqa: E731
    comps = {c["competency_id"]: c for c in load("competencies.json")}
    groups = {g["group_id"]: g for g in load("groups.json")}
    form = load("formulated.json").get("statements") or {}
    report = load("report.json")
    chart, audit = load(DC.FILE_NAME), load(TH.FILE_NAME)
    cp = load("coverage_spektrum_cp.json") if "coverage_spektrum_cp.json" in m["run_files"] else {}
    code_of = {v["competency_id"]: k for k, v in key["competencies"].items()}
    fam_of = {v["family_id"]: k for k, v in key["families"].items()}
    duty_of = {fid: code for code, fid in key["duty_areas"].items()}
    cid_of = {k: v["competency_id"] for k, v in key["competencies"].items()}
    tasks = {t["competency_id"]: (d, t) for d, t in _chart_tasks(chart)}
    for t in chart.get("general_duties") or []:
        tasks.setdefault(t["competency_id"], (None, t))
    c1_ids = [cid_of[k] for k in key["c1"]]
    shown_sentences = {cid: tasks[cid][1]["sentences"][:cfg.n_sentences] for cid in c1_ids}
    sample_postings = {s["posting_id"] for ss in shown_sentences.values() for s in ss}
    if employers is None:
        employers = LC.employer_names(sample_postings, raw_root=raw_root)
    # fail closed when the names read do not cover the postings the cards show
    coverage = LC.require_employer_coverage(sample_postings, employers)
    spread = phrase_spread(run_dir, gs_dir) if not (cfg.allow_unique_phrases
                                                     or cfg.allow_verbatim_sentences) else {}
    all_postings = set().union(*(_postings_of(comps[c]) for c in c1_ids)) | sample_postings
    if posting_meta is None:
        posting_meta = posting_meta_from_pool(all_postings, gs_dir)
    # a company named like a technology the postings ask for, or like a platform, is masked in
    # its own posting's sentences only (governance.leak_check)
    exempt = {x["text"] for c in comps.values()
              for x in (c.get("evidence") or {}).get("technologies") or [] if x.get("text")}
    exempt |= {str(v.get("site")) for v in posting_meta.values() if v.get("site")}
    mh = manifest_hash(package_dir)
    stamp = [GLADI_BANNER if m["gladi"] else "Paket telaah ahli (rilis kandidat)",
             f"Rilis: {release} · dibekukan: {m['frozen_on']} · manifes: {mh} · instrumen "
             f"{RF.INSTRUMENT['code']} v{RF.INSTRUMENT['version']}",
             CONFIDENTIAL]
    ctx = {"m": m, "cfg": cfg, "key": key, "comps": comps, "groups": groups, "form": form,
           "report": report, "chart": chart, "audit": audit, "cp": cp, "code_of": code_of,
           "fam_of": fam_of, "duty_of": duty_of, "cid_of": cid_of, "tasks": tasks,
           "meta": posting_meta, "release": release, "spread": spread}
    log = {"release": release, "manifest_hash": mh, "version": REVIEW_PACKAGE_VERSION,
           "written": [], "masked": {},
           "employer_names_read": len(employers),
           "employer_coverage": coverage,
           "postings_shown_without_a_recorded_employer": len(sample_postings - set(employers)),
           "verbatim_sentences": cfg.allow_verbatim_sentences,
           "unique_phrases": cfg.allow_unique_phrases,
           "handing_out": "langkah 2 (C-3) lebih dahulu; paket langkah 3 diberikan setelah "
                          "lembar C-3 dikembalikan"}
    books = []
    for reviewer in cfg.reviewers:
        masked = {k: 0 for k in LC.MASKS}
        for step in (2, 3):
            scrub = LC.Scrubber(employers, exempt=exempt)
            book = _Book(scrub, stamp)
            ctx["card_rows"], ctx["phrase_counts"] = {}, {}
            if step == 2:
                _petunjuk_c3(book, ctx, reviewer)
                _c3(book, ctx, reviewer)
                names = STEP2_SHEETS
            else:
                _petunjuk(book, ctx, reviewer)
                _c1_cards(book, ctx, reviewer)    # first: the compact sheet averages its E rows
                _c1_compact(book, ctx, reviewer)
                _c2(book, ctx, reviewer)
                _c4(book, ctx, reviewer)
                _dacum_tab(book, ctx)
                _theme_tab(book, ctx)
                names = STEP3_SHEETS
            _choices(book)
            for i, name in enumerate(names):
                book.wb.move_sheet(name, offset=i - book.wb.sheetnames.index(name))
            # fail closed: nothing is saved when anything of a forbidden shape is left in ANY
            # workbook (all are checked before the first is saved)
            n = LC.assert_clean(book.strings(), scrub._package or ())
            path = out_dir / WORKBOOK_NAME[step].format(release=release, reviewer=reviewer)
            books.append((path, book))
            log["written"].append({"file": path.name, "step": step, "reviewer": reviewer,
                                   "n_cells_checked": n, "masked": dict(scrub.counts),
                                   "phrases": dict(ctx["phrase_counts"]),
                                   "sheets": {ws.title: ws.max_row for ws in book.wb.worksheets}})
            for k, v in scrub.counts.items():
                masked[k] += v
            log["employer_names_too_short_to_search"] = scrub.n_names_too_short
        log["masked"][reviewer] = masked
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for (path, book), entry in zip(books, log["written"]):
        book.wb.save(path)
        entry["sha256"] = _sha256(path)
        paths.append(path)
    (package_dir / SHEETS_LOG).write_text(json.dumps(log, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    log["paths"] = [str(p) for p in paths]
    return log


# --------------------------------------------------------------------------- the sheets
def _petunjuk_head(b: _Book, ctx: dict, reviewer: str, title: str):
    ws = b.sheet("Petunjuk")
    ws.column_dimensions["B"].width = 110
    m = ctx["m"]
    who, focus = RF.REVIEWERS.get(reviewer, ("", ""))
    b.line(ws, [title], bold=True)
    b.line(ws, ["Instrumen", f"{RF.INSTRUMENT['title']} ({RF.INSTRUMENT['code']} versi "
                             f"{RF.INSTRUMENT['version']}, {RF.INSTRUMENT['date']})"])
    b.line(ws, ["Kode penelaah", reviewer])
    b.line(ws, ["Penelaah", f"{who}: {focus}"], form=(True, True))
    if m["gladi"]:
        b.line(ws, ["GLADI", "Paket ini gladi: " + "; ".join(m["gladi_reasons"])
                    + ". Paket gladi tidak dikirim kepada penelaah yang sesungguhnya."],
               fill="FFF2CC")
    ws.row += 1
    b.line(ws, ["Urutan", "Lembar dipakai menurut Peta Instrumen paket C:"], bold=True)
    b.line(ws, RF.SHEET_ORDER_HEADER, form=True, bold=True, fill=_HEAD)
    for r in RF.SHEET_ORDER:
        b.line(ws, r, form=True)
    ws.row += 1
    b.line(ws, ["Prinsip"], bold=True)
    for p in RF.PRINCIPLES:
        b.line(ws, ["", p], form=(False, True))
    ws.row += 1
    return ws


_FILLING = ("Pengisian", "Skor dipilih dari daftar (1–5 atau TD; relevansi 0–3). Keputusan "
                         "dipilih dari daftar yang sama dengan lembar instrumen.")


def _petunjuk_c3(b: _Book, ctx: dict, reviewer: str):
    """Step 2 of the instrument's workflow: C-3 alone, before C-1."""
    ws = _petunjuk_head(b, ctx, reviewer, "Telaah koherensi pengelompokan (langkah 2) — petunjuk")
    sel = ctx["m"]["selection"]
    notes = [
        ("Langkah", "Lembar ini langkah 2 alur kerja paket C: C-3 dipakai sebelum C-1. Paket "
                    "langkah 3 (C-1, C-2, dan C-4) diberikan setelah lembar ini dikembalikan."),
        ("Jumlah butir", f"C-3: {sel['n_families_c3']} kelompok. Ketiga penelaah menerima "
                         f"kelompok yang sama dengan urutan yang sama."),
        ("Kode dan urutan", "Kelompok disusun dalam urutan acak dan diberi kode (G-…) menurut "
                            "urutan itu; kode dan urutan tidak berarti apa pun dan hanya "
                            "berlaku untuk lembar ini."),
        ("Nama kelompok", _c3_name_note(ctx["cfg"])),
        ("Anggota utama", _phrase_note(ctx["cfg"])),
        _FILLING]
    for a, t in notes:
        b.line(ws, [a, t], form=(False, False))


def _phrase_note(cfg) -> str:
    if cfg.allow_unique_phrases or cfg.allow_verbatim_sentences:
        return ("Frasa lowongan ditampilkan apa adanya (izin peneliti), dengan nama perusahaan, "
                "tautan, surel, dan nomor telepon ditutup.")
    return (f"Frasa lowongan ditampilkan bila muncul pada setidaknya {cfg.min_phrase_groups} "
            f"kelompok pemberi kerja; frasa dari satu kelompok pemberi kerja tidak disertakan "
            f"karena izin peneliti untuk membagikannya belum diberikan.")


def _petunjuk(b: _Book, ctx: dict, reviewer: str):
    """Step 3: "setiap penelaah menerima satu paket telaah" (C-1, C-2, C-4)."""
    ws = _petunjuk_head(b, ctx, reviewer, "Paket telaah ahli (langkah 3) — petunjuk")
    m, cfg = ctx["m"], ctx["cfg"]
    sel = m["selection"]
    notes = [
        ("Langkah", "Paket ini langkah 3 alur kerja paket C dan diberikan setelah lembar C-3 "
                    "(langkah 2) dikembalikan."),
        ("Lembar", "C-1 ringkas (skor pernyataan), C-1 bukti (kartu bukti per pernyataan, "
                   "dengan butir E1–E5), C-2 (pemetaan), C-4 (peringkat atas dan risiko). Bagan "
                   "DACUM dan Audit tema hanya untuk dibaca."),
        ("Jumlah butir", f"C-1 dan C-2: {sel['n_statements_c1_c2']} pernyataan; C-4: "
                         f"{sel['n_okupasi_c4']} okupasi, K = {cfg.c4_k}. Ketiga penelaah "
                         f"menerima butir yang sama dengan urutan yang sama."),
        ("Kode", "Kode area tugas (A-…) dan kode pernyataan (K-…) hanya berlaku untuk paket ini; "
                 "kode area tugas tidak sama dengan kode kelompok pada lembar C-3."),
        ("Status", "Status 'Eksploratif (memenuhi syarat lain, menunggu korpus valid)' termasuk "
                   "Eksploratif menurut Tabel 3.8 proposal: korpus belum dinyatakan valid."),
        ("KKNI", "Jenjang KKNI adalah usulan sistem untuk informasi saja, dicetak bersama "
                 "keyakinannya; jenjang tidak mengurutkan dan tidak menyaring apa pun."),
        ("Kalimat sumber", "Kalimat lowongan ditampilkan apa adanya (izin peneliti), dengan nama "
                           "perusahaan, tautan, surel, dan nomor telepon ditutup."
                           if cfg.allow_verbatim_sentences else
                           "Kalimat lowongan tidak disertakan karena izin peneliti untuk "
                           "membagikannya belum diberikan; kartu bukti menampilkan platform, "
                           "negara, dan bulan lowongan beserta frasanya."),
        ("Frasa lowongan", _phrase_note(cfg)),
        ("Belum tersedia", "Kolom yang belum dapat diisi sistem bertuliskan 'belum tersedia': "
                           "golongan kompetensi, delta kurikulum, bobot masa depan, dan elemen "
                           "rujukan yang belum dibandingkan."),
        _FILLING]
    for a, t in notes:
        b.line(ws, [a, t], form=(False, False))


def _c3(b: _Book, ctx: dict, reviewer: str):
    ws = b.sheet("C-3")
    cfg, key, groups, chart = ctx["cfg"], ctx["key"], ctx["groups"], ctx["chart"]
    for col, w in zip("ABCDEFGHIJ", (12, 70, 6, 6, 6, 6, 6, 14, 40, 22)):
        ws.column_dimensions[col].width = w
    b.line(ws, [RF.C3["title"]], form=True, bold=True)
    b.line(ws, [RF.C3["purpose"]], form=True)
    ws.merge_cells(start_row=ws.row - 1, start_column=1, end_row=ws.row - 1, end_column=9)
    ws.row_dimensions[ws.row - 1].height = 75
    b.line(ws, [RF.C3["identity"][0], reviewer], form=(True, False))
    grouping = (ctx["report"].get("grouping") or {}).get("grouping_version") or NOT_YET
    b.line(ws, [RF.C3["identity"][1], f"{ctx['release']}; {grouping}; dibekukan "
                                      f"{ctx['m']['frozen_on']}"], form=(True, False))
    ws.row += 1
    header = list(RF.C3["header"]) + (["Status sistem"] if cfg.show_system_status_c3 else [])
    first = b.line(ws, header, form=True, bold=True, fill=_HEAD) + 1
    for code in key["c3"]:
        fid = key["families"][code]["family_id"]
        g = groups.get(fid, {})
        ordered = [x["text"] for x in sorted(g.get("members") or [],
                                             key=lambda x: (-x.get("n_postings", 0), x["text"]))]
        members, withheld = _phrases(ctx, "C-3", ordered, cfg.n_members_c3)
        cell = f"{_guard_name(ctx, c3_name(g, cfg.c3_name))} — anggota utama: " + (
            "; ".join(members) or "—")
        if withheld:
            cell += f" ({withheld} frasa dari satu kelompok pemberi kerja tidak disertakan)"
        row = [code, cell] + [None] * 7
        if cfg.show_system_status_c3:
            row.append(g.get("status") or "")
        b.line(ws, row)
    last = ws.row - 1
    if last >= first:
        _dv(ws, "=Pilihan!$A$6:$A$11", f"C{first}:G{last}")
        _dv(ws, "=Pilihan!$B$6:$B$9", f"H{first}:H{last}")
    ws.freeze_panes = ws.cell(first, 3)
    ws.row += 1
    b.line(ws, [_c3_name_note(cfg)])
    b.line(ws, [RF.C3["scoring_note"]], form=True)
    b.line(ws, RF.C3["g_header"], form=True, bold=True, fill=_HEAD)
    for code, text in RF.C3["g_items"]:
        b.line(ws, [code, text], form=True)
    ws.row += 1
    b.line(ws, [RF.C3["pattern_field"]], form=True)


def c3_name(g: Mapping, how: str) -> str:
    """The name of a family on C-3, by one rule for every family: the grouping's own label
    ("grouping_label"), or the work the grouping reads in the family ("main_work")."""
    if how == "grouping_label" and g.get("label"):
        return str(g["label"])
    wp = g.get("work_profile") or {}
    return str(wp.get("compound") or wp.get("main") or DC.family_name(g))


def _guard_name(ctx: dict, name: str) -> str:
    """The phrase rule applied to a family's name: the grouping's label quotes phrases
    ("<terms>: <phrase>, <phrase>"); a part that is an extracted phrase of fewer than
    min_phrase_groups employer groups becomes "…". Parts that are no extracted phrase (joined
    keywords) stay."""
    cfg = ctx["cfg"]
    if cfg.allow_unique_phrases or cfg.allow_verbatim_sentences:
        return name
    log = ctx["phrase_counts"].setdefault("C-3 nama", {"shown": 0, "withheld": 0,
                                                       "withheld_one_posting": 0})
    head, sep, tail = str(name).partition(": ")
    parts = [head] + (tail.split(", ") if sep else [])
    out = []
    for p in parts:
        n_p, n_g = ctx["spread"].get(_norm_phrase(p), (0, 0))
        if n_p and n_g < cfg.min_phrase_groups:
            out.append("…")
            log["withheld"] += 1
            log["withheld_one_posting"] += n_p <= 1
        else:
            out.append(p)
            log["shown"] += 1
    return out[0] + (sep + ", ".join(out[1:]) if sep else "")


def _c3_name_note(cfg) -> str:
    how = ("label pengelompokan: kata-kata teratas kelompok yang dibentuk oleh pengelompok "
           "(bahasa Inggris)" if cfg.c3_name == "grouping_label" else
           "pekerjaan utama yang dibaca pengelompok pada kelompok itu (bahasa Inggris)")
    out = (f"Nama kelompok adalah {how}, dibentuk dengan aturan yang sama untuk setiap "
           f"kelompok; butir G3 menilai apakah nama itu mewakili seluruh anggotanya.")
    if not (cfg.allow_unique_phrases or cfg.allow_verbatim_sentences):
        out += (" Bagian nama yang mengutip frasa dari satu kelompok pemberi kerja ditampilkan "
                "sebagai '…'.")
    return out


def _statement(ctx: dict, cid: str) -> tuple[str, str]:
    text, source = DC.written_statement(ctx["comps"][cid], ctx["form"])
    return text, ("" if source == "ditulis" else "pernyataan aturan, belum ditulis")


def _c1_compact(b: _Book, ctx: dict, reviewer: str):
    ws = b.sheet("C-1 ringkas")
    widths = [10, 60] + [5] * 9 + [10, 30, 30]
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = w
    b.line(ws, [RF.C1["title"]], form=True, bold=True)
    b.line(ws, [RF.C1["purpose"]], form=True)
    ws.merge_cells(start_row=ws.row - 1, start_column=1, end_row=ws.row - 1, end_column=14)
    ws.row_dimensions[ws.row - 1].height = 75
    b.line(ws, [RF.IDENTITY[0], reviewer], form=(True, False))
    b.line(ws, [RF.IDENTITY[2], f"{ctx['release']}; tanggal telaah: ____"], form=(True, False))
    b.line(ws, [RF.SCALE_1_5], form=True)
    ws.row += 1
    b.line(ws, [RF.C1["compact_heading"]], form=True, bold=True)
    first = b.line(ws, RF.C1["compact_header"], form=True, bold=True, fill=_HEAD) + 1
    for code in ctx["key"]["c1"]:
        text, note = _statement(ctx, ctx["cid_of"][code])
        card_row = ctx["card_rows"].get(code)
        mean = (f"=IFERROR(AVERAGE('C-1 bukti'!C{card_row[0]}:C{card_row[1]}),\"\")"
                if card_row else None)
        b.line(ws, [code, text + (f" ({note})" if note else "")] + [None] * 9 + [mean])
    last = ws.row - 1
    if last >= first:
        _dv(ws, "=Pilihan!$A$6:$A$11", f"C{first}:K{last}")
        _dv(ws, "=Pilihan!$C$6:$C$10", f"M{first}:M{last}")
    ws.freeze_panes = ws.cell(first, 3)
    ws.row += 1
    b.line(ws, ["Kolom 'Rerata E1–E5' dihitung dari skor E1–E5 pada kartu di lembar 'C-1 bukti'."])
    b.line(ws, RF.C1["k_header"][:2], form=True, bold=True, fill=_HEAD)
    for code, text in RF.C1["k_items"]:
        b.line(ws, [code, text], form=True)
    b.line(ws, [RF.C1["part3"]], form=True, bold=True)
    for d in RF.C1["decisions"]:
        b.line(ws, ["", f"{RF.BOX} {d}"], form=(False, True))


def _c1_cards(b: _Book, ctx: dict, reviewer: str):
    """One evidence card per statement, in the order of C-1 ringkas. The compact sheet is
    written first and reads the E rows from here, so the rows are planned before writing."""
    ws = b.sheet("C-1 bukti")
    for col, w in zip("ABCD", (34, 90, 10, 30)):
        ws.column_dimensions[col].width = w
    cfg, comps, meta = ctx["cfg"], ctx["comps"], ctx["meta"]
    b.line(ws, [RF.C1["title"]], form=True, bold=True)
    b.line(ws, [RF.C1["part1"] + " dan butir E1–E5 dari " + RF.C1["part2"]], bold=True)
    for code in ctx["key"]["c1"]:
        cid = ctx["cid_of"][code]
        c, (duty, task) = comps[cid], ctx["tasks"][cid]
        ws.row += 1
        b.line(ws, [f"{code}"], bold=True, fill=_HEAD)
        b.line(ws, [RF.IDENTITY[0], reviewer], form=(True, False))
        b.line(ws, [RF.IDENTITY[1], code], form=(True, False))
        b.line(ws, [RF.IDENTITY[2], f"{ctx['release']}; tanggal telaah: ____"],
               form=(True, False))
        area = ctx["duty_of"].get((duty or {}).get("family_id"), "")
        b.line(ws, [RF.IDENTITY[3], f"Area tugas {area} ({(duty or {}).get('name', '')}); "
                                    f"golongan: {NOT_YET}"], form=(True, False))
        b.line(ws, [RF.IDENTITY[4], _status_boxes(c["contract"]["status"])], form=(True, False))
        text, note = _statement(ctx, cid)
        b.line(ws, [RF.C1["statement_heading"], text + (f"\n({note})" if note else "")],
               form=(True, False), bold=False)
        posts = _postings_of(c)
        months = sorted(_month((meta.get(p) or {}).get("date_posted")) for p in posts
                        if _month((meta.get(p) or {}).get("date_posted")))
        bs = task.get("by_stratum") or {}
        countries = ", ".join(f"{STRATUM_NAME[s]} {(bs.get(s) or {}).get('n_postings', 0)}"
                              for s in STRATUM_NAME) if bs else NOT_YET
        grounding = c["statement"].get("grounding")
        summary = (f"Jumlah lowongan: {c['n_postings']}; jumlah perusahaan: "
                   f"{c.get('n_posting_groups', NOT_YET)} kelompok pemberi kerja/templat; "
                   f"negara: {countries}; jendela waktu: "
                   f"{(months[0] + ' s.d. ' + months[-1]) if months else NOT_YET}; penautan ke "
                   f"bukti (grounding): {'—' if grounding is None else f'{grounding:.2f}'} "
                   f"({c['contract'].get('grounding_check', '')}); status audit korpus: korpus "
                   f"belum dinyatakan valid"
                   + (" (run rekayasa)" if ctx["m"]["gladi"] else ""))
        b.line(ws, [RF.C1["summary_label"], summary], form=(True, False))
        sents = task["sentences"][:cfg.n_sentences]
        b.line(ws, [RF.C1["sentences_label"],
                    f"{len(sents)} kalimat dari {len({s['posting_id'] for s in sents})} lowongan"
                    + ("" if len(sents) >= 3 else " (kurang dari tiga)")], form=(True, False))
        for i, s in enumerate(sents, 1):
            mt = meta.get(s["posting_id"]) or {}
            origin = (f"[{mt.get('site') or '?'} · {mt.get('country_iso') or '?'} · "
                      f"{_month(mt.get('date_posted')) or '?'}]")
            if cfg.allow_verbatim_sentences:
                body = s["sentence"]
            else:
                ok, _w = _phrases(ctx, "C-1 bukti", [s["phrase"]])
                body = (f"(kalimat tidak disertakan; frasa: “{ok[0]}”)" if ok else
                        f"(kalimat tidak disertakan; {PHRASE_WITHHELD})")
            b.put(ws, ws.row, 1, f"{i}. {origin}")
            b.put(ws, ws.row, 2, body, posting_id=s["posting_id"])
            ws.row += 1
        b.line(ws, RF.C1["e_header"], form=True, bold=True)
        start = ws.row
        for e_code, e_text in RF.C1["e_items"]:
            b.line(ws, [e_code, e_text], form=(True, True))
        ctx["card_rows"][code] = (start, ws.row - 1)
        _dv(ws, "=Pilihan!$A$6:$A$11", f"C{start}:C{ws.row - 1}")


def _c2(b: _Book, ctx: dict, reviewer: str):
    ws = b.sheet("C-2")
    widths = (10, 45, 30, 70, 6, 6, 6, 6, 6, 30, 34, 30)
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = w
    b.line(ws, [RF.C2["title"]], form=True, bold=True)
    b.line(ws, [RF.C2["purpose"]], form=True)
    ws.merge_cells(start_row=ws.row - 1, start_column=1, end_row=ws.row - 1, end_column=12)
    ws.row_dimensions[ws.row - 1].height = 60
    b.line(ws, [RF.IDENTITY[0], reviewer], form=(True, False))
    b.line(ws, [RF.IDENTITY[2], f"{ctx['release']}; tanggal telaah: ____"], form=(True, False))
    b.line(ws, [RF.SCALE_1_5], form=True)
    ws.row += 1
    header = ["Kode", "Pernyataan kompetensi", RF.IDENTITY[4], RF.C2["mapping_label"],
              "M1", "M2", "M3", "M4", "M5", RF.C2["m_header"][3], RF.C2["decision_heading"],
              RF.C2["note_field"]]
    first = b.line(ws, header, form=True, bold=True, fill=_HEAD) + 1
    cp = (ctx["cp"].get("competencies") or {})
    cp_label = ((ctx["cp"].get("reference") or {}).get("label") or "") if ctx["cp"] else ""
    for code in ctx["key"]["c1"]:
        cid = ctx["cid_of"][code]
        c, (duty, task) = ctx["comps"][cid], ctx["tasks"][cid]
        text, note = _statement(ctx, cid)
        skkni = (c.get("coverage") or {}).get("SKKNI")
        cp_cov = cp.get(cid) if ctx["cp"] else None
        unit = f"SKKNI: {_best_unit(skkni)}; Spektrum/CP: " + (
            _best_unit(cp_cov) + (f" ({cp_label})" if cp_label else "") if ctx["cp"] else NOT_YET)
        mapping = (f"Jenjang KKNI: {_kkni_text(c.get('kkni'))}; okupasi: {task['okupasi']} "
                   f"({'resmi' if task['okupasi_official'] else 'komunitas' if task['okupasi_official'] is False else 'belum terpetakan'}); "
                   f"unit SKKNI, elemen Spektrum Keahlian, atau capaian pembelajaran: {unit}\n"
                   f"Status cakupan: {_coverage_line('SKKNI', skkni)}"
                   + (f"\n{_coverage_line('Spektrum/CP', cp_cov)}" if ctx["cp"] else
                      f"\nSpektrum/CP: {NOT_YET}")
                   + "\nDasar pemetaan yang ditampilkan sistem: kemiripan kosinus dengan unit "
                     "rujukan terdekat (usulan, belum divalidasi ahli)")
        r = b.line(ws, [code, text + (f" ({note})" if note else ""),
                        _status_boxes(c["contract"]["status"]), mapping])
        if reviewer == "R2":                  # C-2: R2 fills M2 and M5 only
            for col, item in zip(range(5, 10), ("M1", "M2", "M3", "M4", "M5")):
                if item not in RF.C2["r2_items"]:
                    b.put(ws, r, col, "—", form=True, fill=_GREY)
    last = ws.row - 1
    if last >= first:
        _dv(ws, "=Pilihan!$A$6:$A$11", f"E{first}:I{last}")
        _dv(ws, "=Pilihan!$D$6:$D$8", f"K{first}:K{last}")
    ws.freeze_panes = ws.cell(first, 3)
    ws.row += 1
    b.line(ws, RF.C2["m_header"][:2], form=True, bold=True, fill=_HEAD)
    for code, text in RF.C2["m_items"]:
        b.line(ws, [code, text], form=True)
    b.line(ws, [RF.C2["decision_heading"]], form=True, bold=True)
    for d in RF.C2["decisions"]:
        b.line(ws, ["", f"{RF.BOX} {d}"], form=(False, True))
    b.line(ws, ["", "Status cakupan 'masukan pembaruan' sistem dicentang sebagai 'Belum "
                    "tercakup' dengan catatan 'berpotensi menjadi masukan pembaruan'; 'Tidak "
                    "dapat dipetakan' hanya bila tidak ada rujukan yang dibandingkan."])


def _c4(b: _Book, ctx: dict, reviewer: str):
    ws = b.sheet("C-4")
    for col, w in zip("ABCDEF", (12, 70, 30, 14, 16, 30)):
        ws.column_dimensions[col].width = w
    cfg, key, m = ctx["cfg"], ctx["key"], ctx["m"]
    b.line(ws, [RF.C4["title"]], form=True, bold=True)
    b.line(ws, [RF.C4["purpose"]], form=True)
    ws.merge_cells(start_row=ws.row - 1, start_column=1, end_row=ws.row - 1, end_column=6)
    ws.row_dimensions[ws.row - 1].height = 75
    den = (ctx["report"].get("denominators") or {}).get("n_postings")
    windows = [w for w in (ctx["report"].get("temporal") or {}).get("windows") or []
               if w.get("included")]
    span = f"{windows[0]['start']} s.d. {windows[-1]['end']}" if windows else NOT_YET
    b.line(ws, ["Catatan sistem", f"Golongan: {NOT_YET} (pemeringkatan sadar-golongan belum "
                                  f"dibangun; urutan di bawah adalah urutan prioritas pertama "
                                  f"run). Bobot masa depan: {NOT_YET} (rujukan eksternal belum "
                                  f"diperiksa). Delta kurikulum: {NOT_YET}."])
    b.line(ws, [RF.C4["relevance_scale"]], form=True)
    first_rows = []
    for oku, codes in key["c4"].items():
        ws.row += 1
        b.line(ws, [RF.C4["identity"][0], reviewer], form=(True, False), fill=_HEAD)
        official = next((ctx["tasks"][ctx["cid_of"][c]][1]["okupasi_official"] for c in codes), None)
        kind = "resmi" if official else "komunitas" if official is False else "belum terpetakan"
        b.line(ws, [RF.C4["identity"][1], f"{oku} ({kind}); korpus: {den} lowongan yang "
                                          f"terkumpul sejauh ini; jendela waktu: {span}"],
               form=(True, False))
        b.line(ws, [RF.C4["identity"][2], RF.boxes(RF.C4["golongan_boxes"]) +
                    f"  ({NOT_YET})"], form=(True, False))
        b.line(ws, [RF.C4["identity"][3], RF.boxes(RF.C4["k_values"], str(cfg.c4_k))
                    if str(cfg.c4_k) in RF.C4["k_values"] else f"K = {cfg.c4_k}"],
               form=(True, False))
        start = b.line(ws, RF.C4["topk_header"], form=True, bold=True) + 1
        for i, code in enumerate(codes, 1):
            cid = ctx["cid_of"][code]
            text, note = _statement(ctx, cid)
            status = DC.STATUS_LABEL.get(ctx["comps"][cid]["contract"]["status"], "")
            b.line(ws, [i, f"{code} · {text}" + (f" ({note})" if note else ""), status])
        first_rows.append((start, ws.row - 1))
        b.line(ws, [RF.C4["missing_field"]], form=True)
    for a, z in first_rows:
        if z >= a:
            _dv(ws, "=Pilihan!$E$6:$E$9", f"D{a}:D{z}")
            _dv(ws, "=Pilihan!$F$6:$F$7", f"E{a}:E{z}")
    ws.row += 1
    b.line(ws, [RF.C4["part2"]], form=True, bold=True)
    b.line(ws, RF.C4["risk_header"], form=True, bold=True, fill=_HEAD)
    start = ws.row
    for code, text in RF.C4["risks"]:
        b.line(ws, [code, text], form=True)
    _dv(ws, "=Pilihan!$F$6:$F$7", f"C{start}:C{ws.row - 1}")
    ws.row += 1
    b.line(ws, [RF.C4["part3"]], form=True, bold=True)
    b.line(ws, RF.C4["status_header"], form=True, bold=True, fill=_HEAD)
    ws.row += 10


def _list(items) -> str:
    return "; ".join(str(x) for x in items if x) or "—"


def _dacum_tab(b: _Book, ctx: dict):
    ws = b.sheet("Bagan DACUM")
    chart, code_of, duty_of = ctx["chart"], ctx["code_of"], ctx["duty_of"]
    b.line(ws, ["Bagan DACUM (dibaca saja)"], bold=True)
    b.line(ws, ["Satu area tugas = satu rumpun (satu pekerjaan); tugas = satu kompetensi per "
                "tingkat kognitif, dengan pernyataan tertulis apa adanya. Nama area tugas dan "
                "pernyataan tidak menyebut alat; alat dicantumkan pada kolomnya. KKNI dicetak "
                "untuk informasi saja: tidak mengurutkan dan tidak menyaring. Rumpun yang "
                "tugasnya menunjuk beberapa okupasi ditempatkan pada okupasi dengan lowongan "
                "terbanyak, dan okupasi lain disebut pada kolom 'Juga pada okupasi'. Nama area "
                "tugas adalah objek tugas yang paling banyak diminta (bahasa Inggris) dan "
                "dapat sama untuk beberapa area. " + _phrase_note(ctx["cfg"])])
    ws.merge_cells(start_row=ws.row - 1, start_column=1, end_row=ws.row - 1, end_column=10)
    ws.row_dimensions[ws.row - 1].height = 45
    if chart.get("notice"):
        b.line(ws, [chart["notice"]])
    header = ["Okupasi", "Jenis okupasi", "Kode area tugas", "Area tugas", "Juga pada okupasi",
              "Kode tugas", "Tingkat kognitif", "Tugas (pernyataan kompetensi)", "Asal rumusan",
              "Status", "KKNI (usulan, informasi saja)", "Bukti tugas: frasa lowongan teratas",
              "Pengetahuan", "Alat dan teknologi", "Keterampilan lunak", "Perilaku kerja",
              "Lowongan (gabungan)", "Indonesia", "ASEAN", "OECD"]
    for j, w in enumerate([24, 12, 10, 26, 22, 9, 9, 46, 14, 26, 18, 46, 30, 30, 26, 26, 10, 10,
                           10, 10], 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = w
    first = b.line(ws, header, bold=True, fill=_HEAD) + 1

    def task_row(oku, kind, d, t):
        bs = t.get("by_stratum") or {}
        n = lambda s: (bs.get(s) or {}).get("n_postings", "")                # noqa: E731
        phrases, withheld = _phrases(ctx, "Bagan DACUM", t["phrases"])
        return [oku, kind, duty_of.get(d["family_id"], "") if d else "", d["name"] if d else "",
                _list(d["also_under"]) if d else "", code_of.get(t["competency_id"], ""),
                t["level_code"] or "—", t["text"],
                "ditulis" if t["text_source"] == "ditulis" else "belum ditulis",
                t["status_label"], _kkni_text(t["kkni"]),
                _list(phrases) + (f" (+{withheld} frasa dari satu kelompok pemberi kerja tidak "
                                  f"disertakan)" if withheld else ""),
                _list(t["knowledge"]), _list(t["tools"]), _list(t["soft_skills"]),
                _list(t["work_behaviours"]), t["n_postings"], n("indonesia"), n("asean"),
                n("oecd")]
    if chart.get("okupasi") is not None:
        for o in chart["okupasi"]:
            for d in o["duty_areas"]:
                for t in d["tasks"]:
                    b.line(ws, task_row(o["okupasi"], o["label"], d, t))
    else:
        for d in chart["duty_areas"]:
            for t in d["tasks"]:
                b.line(ws, task_row(t["okupasi"], "", d, t))
    ws.freeze_panes = ws.cell(first, 4)
    # only the duties HELD BACK for being too general (dacum-chart-v2); a working task the
    # system marked too general stays a task above and its mark stays in the local key
    on_chart = {t["competency_id"] for _d, t in _chart_tasks(chart)}
    general = [t for t in chart.get("general_duties") or [] if t["competency_id"] not in on_chart
               and t["status"] not in WORKING_STATUSES]
    if general:
        ws.row += 1
        b.line(ws, [f"Tugas umum yang banyak diminta ({len(general)}): ditahan dari daftar "
                    f"kerja hanya karena terlalu umum; dicantumkan untuk dirinci ahli, tidak "
                    f"dibuang."], bold=True)
        for t in general:
            b.line(ws, task_row(t["okupasi"], "", None, t))


def _theme_tab(b: _Book, ctx: dict):
    ws = b.sheet("Audit tema")
    audit, code_of = ctx["audit"], ctx["code_of"]
    b.line(ws, ["Audit tema permintaan (dibaca saja)"], bold=True)
    b.line(ws, [audit.get("list_label", "")], bold=True, fill="FFF2CC")
    b.line(ws, [f"Penyebut: {audit['denominators'].get('all')} lowongan. Ambang: "
                f"{(audit['themes'][0]['bar']['postings'] if audit['themes'] else '')} lowongan "
                f"dan {audit['config']['min_employer_groups']} kelompok pemberi kerja (nilai "
                f"awal). Sumber 'menyebut': {audit.get('mention_basis_label') or NOT_YET}."])
    header = ["Tema", "Istilah yang dicari", "Lowongan yang menyebut", "Frasa keterampilan teknis",
              "Hanya frasa alat/pengetahuan", "Hanya frasa lain", "Hanya teks kalimat",
              "Kelompok pemberi kerja (frasa teknis)", "Indonesia (menyebut)", "ASEAN (menyebut)",
              "OECD (menyebut)", "Unit frasa teknis di luar rumpun",
              "Kompetensi daftar kerja yang menamainya", "Putusan",
              "Direkomendasikan dari korpus ini?", "Alasan"]
    for j, w in enumerate([26, 30, 16, 16, 16, 12, 12, 14, 14, 14, 14, 16, 30, 30, 18, 50], 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = w
    b.line(ws, header, bold=True, fill=_HEAD)

    def cell(d):
        return f"{d['n_postings']} ({_pct(d['share'])}; 95%: {_pct(d['ci95'][0])}–{_pct(d['ci95'][1])})"
    for t in audit["themes"]:
        p, bs = t["postings"], t.get("by_stratum") or {}
        units = t["hard_skill_units"]
        naming = [code_of.get(x["competency_id"], "") for x in t["carried_by"]
                  if x["statement_names_it"]]
        b.line(ws, [t["label"], " | ".join(t["terms"]), cell(p["mentioned"]),
                    cell(p["in_hard_skill_phrase"]), cell(p["in_tool_or_knowledge_only"]),
                    p["in_other_tags_only"]["n_postings"], p["in_text_only"]["n_postings"],
                    t["employer_groups"]["in_hard_skill_phrase"],
                    *[cell(bs[s]["mentioned"]) if s in bs else "—" for s in STRATUM_NAME],
                    f"{units['ungrouped']} dari {units['total']}",
                    _list(sorted(x for x in naming if x)),
                    t["verdict_label"],
                    t.get("recommended_label") or TH.RECOMMENDED_LABEL[t["verdict"]],
                    t["reason"]])
    ws.row += 1
    b.line(ws, ["Tema adalah penguji, bukan benih: daftar ini tidak dibaca oleh langkah "
                "pengelompokan atau perumusan pernyataan."])


def _choices(b: _Book):
    ws = b.sheet("Pilihan")
    cols = [list(RF.SCORE_OPTIONS), [c for c, _ in RF.C3["status_codes"]],
            list(RF.C1["decisions"]), list(RF.C2["decisions"]), list(RF.C4["relevance_options"]),
            list(RF.C4["yes_no"])]
    for j, values in enumerate(cols, 1):
        for i, v in enumerate(values, 6):
            b.put(ws, i, j, v, form=True)
    ws.sheet_state = "hidden"


# ------------------------------------------------------------------------------- listing
def list_packages(packages_dir: Path = PACKAGES_DIR) -> list[dict]:
    """Every frozen package: its manifest summary and whether its workbooks exist."""
    out = []
    for d in sorted(Path(packages_dir).glob("*/" + MANIFEST)):
        m = json.loads(d.read_text(encoding="utf-8"))
        out.append({"release": m["release"], "frozen_on": m["frozen_on"], "gladi": m["gladi"],
                    "source_run": m["source_run"], "selection": m["selection"],
                    "workbooks": sorted(p.name for p in (d.parent / OUT_DIR).glob("*.xlsx"))})
    return out


def main(argv=None) -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze", help="freeze a finished run as a candidate release (once)")
    f.add_argument("--run", required=True)
    f.add_argument("--release", required=True)
    f.add_argument("--c1-sample", type=int, default=ReviewPackageConfig.c1_sample_n)
    f.add_argument("--c3-others", type=int, default=ReviewPackageConfig.c3_other_families_n)
    f.add_argument("--k", type=int, default=ReviewPackageConfig.c4_k)
    f.add_argument("--show-system-status-c3", action="store_true")
    f.add_argument("--c3-name", choices=C3_NAMES, default=ReviewPackageConfig.c3_name)
    f.add_argument("--min-phrase-groups", type=int, default=ReviewPackageConfig.min_phrase_groups)
    f.add_argument("--allow-unique-phrases", action="store_true",
                   help="ONLY with the researcher's permission: every extracted phrase goes to "
                        "reviewers, also one seen in a single employer group")
    f.add_argument("--allow-verbatim-sentences", action="store_true",
                   help="ONLY with the researcher's permission: posting sentences go to reviewers")
    s = sub.add_parser("sheets", help="write the reviewers' workbooks of a frozen release (once)")
    s.add_argument("--release", required=True)
    sub.add_parser("list", help="the frozen packages")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "freeze":
            cfg = ReviewPackageConfig(c1_sample_n=a.c1_sample, c3_other_families_n=a.c3_others,
                                      c4_k=a.k, show_system_status_c3=a.show_system_status_c3,
                                      c3_name=a.c3_name, min_phrase_groups=a.min_phrase_groups,
                                      allow_unique_phrases=a.allow_unique_phrases,
                                      allow_verbatim_sentences=a.allow_verbatim_sentences)
            m = freeze(Path(a.run), a.release, cfg)
            print(json.dumps({k: m[k] for k in ("release", "kind", "gladi_reasons", "frozen_on",
                                                "manifest_hash", "selection", "out_dir")},
                             indent=1, ensure_ascii=False))
        elif a.cmd == "sheets":
            log = sheets(a.release)
            print(json.dumps({k: log[k] for k in ("release", "manifest_hash", "masked",
                                                  "employer_names_read", "employer_coverage",
                                                  "postings_shown_without_a_recorded_employer",
                                                  "paths")}, indent=1, ensure_ascii=False))
        else:
            print(json.dumps(list_packages(), indent=1, ensure_ascii=False))
    except PackageError as exc:
        print(f"REFUSED: {exc}")
        return 2
    except Exception as exc:                                                # noqa: BLE001
        from governance.leak_check import EmployerListUnavailable, LeakError
        if isinstance(exc, (EmployerListUnavailable, LeakError)):
            print(f"REFUSED: {exc}")
            return 2
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
