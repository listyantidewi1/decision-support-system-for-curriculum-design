"""The demand-theme audit of a finished run (proposal §3.3.1, §3.6.3, Tabel 3.13), step
"theme-audit-v2".

The proposal: "Audit tema permintaan kemudian dilakukan untuk menguji apakah suatu tema memang
didukung bukti dalam korpus atau justru dipaksakan" (§3.3.1, section from p. 86); "Audit tema
permintaan dipakai untuk memastikan tema penanda tidak dipaksakan muncul ... kompetensi tanpa
bukti memadai ditandai sebagai tidak direkomendasikan dari korpus tersebut" (§3.6.3, section
from p. 125). The .docx has no fixed pages: a page is where the section begins by the
document's own table of contents.

A dated list of marker themes (`competency/themes/marker_themes_v1.tsv`, each row with its
source; see `SOURCES.md`) is traced through the run, stage by stage, with the run's own
denominators:

    mentioned          postings in which any sentence names the theme (the sentence pool,
                       every sentence of the posting, also those the sentence filter dropped)
    hard-skill phrase  postings in which a SKILL_HARD phrase names it (what competencies are
                       built from)
    tool or knowledge  postings in which it is named only in a TOOL_TECHNOLOGY or KNOWLEDGE
                       phrase
    other tags only    ... only in a soft-skill or work-behaviour phrase
    text only          ... only in sentence text outside every extracted phrase
                       (the four parts add up to "mentioned"; "mentioned" and "not mentioned"
                       add up to the run's postings: a test holds it)
    employer groups    the employer/template groups behind those postings
    country groups     each stage per country group, as a share of that group's postings
    lost to grouping   the hard-skill units naming the theme that stayed outside every family
                       (43% of all hard-skill evidence did in the latest runs), and those in
                       families without a working competency
    carried by         EVERY working competency whose evidence holds such a unit (a unit that
                       sits in several competencies counts for each), and whether its
                       statement names the theme

Each stage has a 95% Wilson interval. The verdict per theme (rule theme-audit-v2):

    didukung_sebagai_pekerjaan    hard-skill phrases name it in at least the bar of postings
                                  and of employer groups, AND a working competency that
                                  carries that evidence names it in its statement
    hanya_alat_atau_pengetahuan   not that, but tool or knowledge phrases name it above the
                                  bars AND it is listed beside a working competency: by the
                                  rule that a statement names no tool, it never becomes a
                                  statement (the reason says what became of its hard-skill
                                  evidence when that too is above the bars)
    didukung_korpus_hilang_di_rantai
                                  hard-skill or tool/knowledge phrases name it above both
                                  bars, but the working list carries it in no form: no
                                  working statement names it and no working competency lists
                                  it. The corpus supports it; the loss is in the chain, and
                                  the reason says where (outside every family, in a family
                                  without a competency, in a competency off the working
                                  list, or carried but not named)
    lemah_atau_tersebar           named somewhere, but below the bars; the reason gives each
                                  count beside its bar
    tidak_terdeteksi              named nowhere in the run

Only the last two are "tidak direkomendasikan dari korpus ini" (proposal §3.6.3: "tanpa bukti
memadai"); a theme the corpus supports and the chain lost is a finding about the chain, not
about the corpus. `chain_loss_verdict` off gives the v1 cascade (such a theme falls to
"lemah_atau_tersebar"). A theme no hard-skill phrase names can never be "supported as work"
(a test holds it).

The employer/template groups must be readable and cover the run's postings
(`min_employer_group_coverage`): without them no theme can pass the group bar and every theme
would be called unsupported by the corpus, so `write` refuses (`require_employer_groups` off
is the ablation; the review package refuses an audit made that way). The audit records the
SHA-256 of every file it read, so a later step can tell whether it is still current
(`stale_inputs`).

Themes are PROBES, never seeds: the grouping, structure, statement, formulation and
qualifier code never read the list (a test reads their sources). Version 1 of the list is a
REHEARSAL list, the developer's nine old probes; every output says so until the researcher
names the real sources.

    python -m competency.themes --run DATA/competency/runs/<tag>

writes `<run>/theme_audit.json` (a side file: the run's own files are not changed). It reads
the run's evidence.parquet and, read-only, the sentence pool and the employer/template groups
of `DATA/gold_standard/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from . import WORKING_STATUSES
from .smoothing import demand

THEME_AUDIT_VERSION = "theme-audit-v2"
FILE_NAME = "theme_audit.json"
# the files the audit reads: of the run, and of DATA/gold_standard/ (read-only)
RUN_INPUTS = ("evidence.parquet", "competencies.json", "groups.json", "formulated.json",
              "report.json")
GS_INPUTS = ("sentence_pool.parquet", "leakage_groups.parquet")
THEMES_DIR = Path(__file__).resolve().parent / "themes"
THEME_FILE = THEMES_DIR / "marker_themes_v1.tsv"
COLUMNS = ("theme_id", "label_id", "label_en", "terms_en", "terms_id", "list", "source",
           "added_on", "note")
LISTS = {"gladi": "Daftar GLADI pengembang (sembilan probe lama dari "
                  "pipeline_scientific_audits.THEME_PROBES), bukan daftar tema penanda penelitian",
         "penelitian": "Daftar tema penanda penelitian"}
REPO_ROOT = Path(__file__).resolve().parents[1]
GS_DIR = REPO_ROOT / "DATA" / "gold_standard"

WORK, TOOL, WEAK, NONE = ("didukung_sebagai_pekerjaan", "hanya_alat_atau_pengetahuan",
                          "lemah_atau_tersebar", "tidak_terdeteksi")
CHAIN = "didukung_korpus_hilang_di_rantai"
VERDICTS = (WORK, TOOL, CHAIN, WEAK, NONE)
VERDICT_LABEL = {
    WORK: "Didukung sebagai pekerjaan",
    CHAIN: "Didukung korpus, hilang di rantai (bukti di atas ambang tidak dibawa daftar kerja "
           "dalam bentuk apa pun)",
    TOOL: "Didukung hanya sebagai alat atau pengetahuan (dicantumkan di samping kompetensi, "
          "tidak menjadi pernyataan)",
    WEAK: "Lemah atau tersebar",
    NONE: "Tidak terdeteksi"}
NOT_RECOMMENDED = (WEAK, NONE)
NOT_RECOMMENDED_LABEL = "tidak direkomendasikan dari korpus ini"
RECOMMENDED_LABEL = {WORK: "ya, sebagai pekerjaan",
                     CHAIN: "didukung korpus; belum menjadi kompetensi daftar kerja (temuan "
                            "tentang rantai, bukan tentang korpus)",
                     TOOL: "ya, sebagai alat atau pengetahuan di samping kompetensi",
                     WEAK: NOT_RECOMMENDED_LABEL, NONE: NOT_RECOMMENDED_LABEL}


class EmployerGroupsUnavailable(RuntimeError):
    """The employer/template groups cannot be read or do not cover the run's postings."""
MENTION_BASIS = {"pool": ("every sentence of the run's postings (sentence pool)",
                          "semua kalimat lowongan run (kumpulan kalimat)"),
                 "evidence": ("the sentences that hold an extracted phrase",
                              "hanya kalimat yang memuat frasa terekstraksi")}
HARD, TOOL_TAGS, OTHER_TAGS = "SH", ("TT", "KN"), ("SS", "WB")
STAGES = ("in_hard_skill_phrase", "in_tool_or_knowledge_only", "in_other_tags_only",
          "in_text_only")


@dataclass(frozen=True)
class ThemeAuditConfig:
    """Every value is a STARTING VALUE (registered); none is agreed."""
    version: str = THEME_AUDIT_VERSION
    # a stage supports a theme from max(min_postings, ceil(min_share x run postings))
    # postings AND min_employer_groups employer/template groups
    min_postings: int = 20
    min_share_of_postings: float = 0.005
    min_employer_groups: int = 10
    # the competencies that count as carrying a theme: the working list
    statuses: tuple = WORKING_STATUSES
    # read a theme in the accepted written (Indonesian) statement too, not only the rule one
    read_written_statements: bool = True
    # where "mentioned" is read: "pool" = every sentence of the run's postings (the sentence
    # pool); "evidence" = only the sentences that hold an extracted phrase
    mention_source: str = "pool"
    # v2: a theme the corpus supports and the chain lost gets its own verdict (off: v1)
    chain_loss_verdict: bool = True
    # v2: refuse when the employer/template groups cannot be read or cover fewer than this
    # share of the run's postings (off: the ablation; the review package refuses its audit)
    require_employer_groups: bool = True
    min_employer_group_coverage: float = 0.90


# ------------------------------------------------------------------------ the theme list
@dataclass(frozen=True)
class Theme:
    theme_id: str
    label_id: str
    label_en: str
    terms: tuple
    list: str
    source: str
    added_on: str
    note: str = ""

    @property
    def pattern(self) -> re.Pattern:
        return compile_terms(self.terms)


def compile_terms(terms: Iterable[str]) -> re.Pattern:
    """Whole words, case-insensitive; a term ending in '*' may continue with letters; the
    words of a term stand in order, separated by spaces."""
    alts = []
    for t in terms:
        t = t.strip()
        if not t:
            continue
        open_end = t.endswith("*")
        words = t.rstrip("*").split()
        body = r"\s+".join(re.escape(w) for w in words)
        alts.append(body + (r"[^\W\d_]*" if open_end else ""))
    if not alts:
        raise ValueError("a theme needs at least one term")
    return re.compile(rf"(?i)(?<![^\W_])(?:{'|'.join(alts)})(?![^\W_])")


def theme_list_sha256(path: Path = THEME_FILE) -> str:
    """SHA-256 of the list file, line endings normalised (registered in the registry)."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def load_themes(path: Path = THEME_FILE) -> list[Theme]:
    """The themes of a list file. Fails on a missing column, a duplicate id, a row without a
    term or a source, or an unknown list kind."""
    lines = [ln for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    head = tuple(lines[0].split("\t"))
    if head != COLUMNS:
        raise ValueError(f"{path}: columns must be {COLUMNS}, found {head}")
    out, seen = [], set()
    for i, line in enumerate(lines[1:], 2):
        cells = (line.split("\t") + [""] * len(COLUMNS))[:len(COLUMNS)]
        row = dict(zip(COLUMNS, (c.strip() for c in cells)))
        terms = tuple(t for t in (row["terms_en"] + "|" + row["terms_id"]).split("|") if t.strip())
        if row["theme_id"] in seen:
            raise ValueError(f"{path}:{i}: duplicate theme_id {row['theme_id']!r}")
        if not terms or not row["source"] or row["list"] not in LISTS:
            raise ValueError(f"{path}:{i}: a theme needs a term, a source and a list kind "
                             f"({', '.join(LISTS)})")
        seen.add(row["theme_id"])
        out.append(Theme(row["theme_id"], row["label_id"], row["label_en"], terms, row["list"],
                         row["source"], row["added_on"], row["note"]))
    return out


# ------------------------------------------------------------------------------ the audit
def _bar(cfg: ThemeAuditConfig, n_all: int) -> int:
    return max(cfg.min_postings, math.ceil(cfg.min_share_of_postings * n_all))


def _statement_texts(c: dict, formulated: Mapping[str, dict], cfg: ThemeAuditConfig) -> list[str]:
    out = [c["statement"]["text"]]
    fm = formulated.get(c["competency_id"]) or {}
    if cfg.read_written_statements and fm.get("accepted"):
        out += [fm.get("pernyataan") or "", fm.get("statement_en") or ""]
    return [t for t in out if t]


def audit(themes: Sequence[Theme], evidence: Iterable[Mapping], comps: Sequence[dict],
          groups: Sequence[dict], *, run_postings: Iterable[str],
          sentences: Iterable[tuple[str, str]] | None = None,
          formulated: Mapping[str, dict] | None = None,
          posting_group: Mapping[str, str] | None = None,
          posting_stratum: Mapping[str, str] | None = None,
          cfg: ThemeAuditConfig | None = None) -> dict:
    """The audit, a pure function. `evidence`: rows with evidence_id, posting_id, tag, text
    (and sentence_text, used when `sentences` is None). `sentences`: (posting_id, text) of
    every sentence of the run's postings. `run_postings`: the run's denominator."""
    cfg = cfg or ThemeAuditConfig()
    formulated = formulated or {}
    posting_group = posting_group or {}
    posting_stratum = posting_stratum or {}
    run_postings = set(map(str, run_postings))
    n_all = len(run_postings)
    strata = sorted({posting_stratum.get(p) for p in run_postings if posting_stratum.get(p)})
    den_s = {s: sum(1 for p in run_postings if posting_stratum.get(p) == s) for s in strata}
    pats = {t.theme_id: t.pattern for t in themes}

    # which theme each extracted unit names (cached by text: phrases repeat)
    unit_hits: dict[str, list[tuple[str, str, str]]] = {t.theme_id: [] for t in themes}
    by_text: dict[str, tuple[str, ...]] = {}
    sentence_rows: list[tuple[str, str]] = []
    for r in evidence:
        text, pid = str(r["text"]), str(r["posting_id"])
        if pid not in run_postings:
            continue
        if text not in by_text:
            by_text[text] = tuple(k for k, p in pats.items() if p.search(text))
        for k in by_text[text]:
            unit_hits[k].append((str(r["evidence_id"]), pid, str(r["tag"])))
        if sentences is None and r.get("sentence_text"):
            sentence_rows.append((pid, str(r["sentence_text"])))
    basis = "pool"
    if sentences is None:
        sentences, basis = sentence_rows, "evidence"
    mentioned: dict[str, set] = {t.theme_id: set() for t in themes}
    seen_text: dict[str, tuple[str, ...]] = {}
    for pid, text in sentences:
        pid = str(pid)
        if pid not in run_postings or not text:
            continue
        if text not in seen_text:
            seen_text[text] = tuple(k for k, p in pats.items() if p.search(text))
        for k in seen_text[text]:
            mentioned[k].add(pid)

    grouped: set[str] = {e for g in groups for e in (g.get("evidence_ids") or [])}
    working, other = set(), set()
    # a unit -> EVERY working competency that holds it (v2; v1 kept the first competency of
    # the file, of any status)
    carriers_of_unit: dict[str, list[str]] = {}
    for c in comps:
        ids = (c.get("evidence") or {}).get("evidence_ids") or []
        on_list = c["contract"]["status"] in cfg.statuses
        (working if on_list else other).update(ids)
        if on_list:
            for e in ids:
                carriers_of_unit.setdefault(e, []).append(c["competency_id"])
    comps_by = {c["competency_id"]: c for c in comps}
    bar = _bar(cfg, n_all)

    out_themes = []
    for t in themes:
        hits = unit_hits[t.theme_id]
        by_tag: dict[str, set] = {}
        for _e, pid, tag in hits:
            by_tag.setdefault(tag, set()).add(pid)
        sh = by_tag.get(HARD, set())
        tool = set().union(*(by_tag.get(x, set()) for x in TOOL_TAGS))
        oth = set().union(*(by_tag.get(x, set()) for x in OTHER_TAGS))
        ment = mentioned[t.theme_id] | sh | tool | oth
        parts = {"in_hard_skill_phrase": sh, "in_tool_or_knowledge_only": tool - sh,
                 "in_other_tags_only": oth - sh - tool, "in_text_only": ment - sh - tool - oth}
        groups_of = lambda ps: {posting_group[p] for p in ps if p in posting_group}  # noqa: E731
        sh_units = [(e, pid) for e, pid, tag in hits if tag == HARD]
        unit_part = {"in_working_competency": 0, "in_other_competency": 0,
                     "in_family_without_competency": 0, "ungrouped": 0}
        carried: dict[str, int] = {}
        grouped_postings = set()
        for e, pid in sh_units:
            if e in working:
                unit_part["in_working_competency"] += 1
                for cid in carriers_of_unit.get(e, ()):
                    carried[cid] = carried.get(cid, 0) + 1
            elif e in other:
                unit_part["in_other_competency"] += 1
            elif e in grouped:
                unit_part["in_family_without_competency"] += 1
            else:
                unit_part["ungrouped"] += 1
            if e in grouped:
                grouped_postings.add(pid)
        carrying = []
        for cid, n in sorted(carried.items(), key=lambda kv: (-kv[1], kv[0])):
            c = comps_by[cid]
            names = any(t.pattern.search(s) for s in _statement_texts(c, formulated, cfg))
            carrying.append({"competency_id": cid, "family_id": (c.get("family") or {}).get("id"),
                             "status": c["contract"]["status"], "n_units": n,
                             "statement_names_it": names})
        listing = sorted(
            c["competency_id"] for c in comps if c["contract"]["status"] in cfg.statuses
            and any(t.pattern.search(str(x.get("text") or "")) for key in (
                "technologies", "knowledge", "knowledge_context")
                for x in (c.get("evidence") or {}).get(key) or []))
        naming = [x for x in carrying if x["statement_names_it"]]
        # a stage passes with at least one posting, whatever the bars are set to
        sh_ok = bool(sh) and len(sh) >= bar and len(groups_of(sh)) >= cfg.min_employer_groups
        tool_ok = bool(tool) and len(tool) >= bar and \
            len(groups_of(tool)) >= cfg.min_employer_groups
        sh_count = (f"frasa keterampilan teknis: {len(sh)} lowongan (ambang {bar}) dan "
                    f"{len(groups_of(sh))} kelompok pemberi kerja (ambang "
                    f"{cfg.min_employer_groups})")
        tool_count = (f"frasa alat/pengetahuan: {len(tool)} lowongan dan "
                      f"{len(groups_of(tool))} kelompok pemberi kerja")
        lost = (f"{unit_part['ungrouped']} unit di luar setiap rumpun, "
                f"{unit_part['in_family_without_competency']} di rumpun tanpa kompetensi, "
                f"{unit_part['in_other_competency']} di kompetensi di luar daftar kerja")
        # how the theme reaches the working list: as work (a statement names it) or as a tool
        # or knowledge listed beside a working competency
        sh_fate = (f"tidak dibawa kompetensi daftar kerja mana pun ({lost})" if not carrying
                   else f"dibawa {len(carrying)} kompetensi daftar kerja, tetapi tidak satu "
                        f"pun pernyataannya menamainya")
        if sh_ok and naming:
            verdict = WORK
            reason = (f"{sh_count}; {len(naming)} kompetensi daftar kerja yang membawa bukti "
                      f"itu menamainya dalam pernyataannya")
        elif tool_ok and (listing or not cfg.chain_loss_verdict):
            verdict = TOOL
            reason = (f"{tool_count}, di atas ambang; dicantumkan di samping {len(listing)} "
                      f"kompetensi daftar kerja (pernyataan tidak menyebut alat); "
                      + (f"{sh_count}, di atas ambang, {sh_fate}" if sh_ok else
                         f"frasa keterampilan teknisnya di bawah ambang ({sh_count})"))
        elif cfg.chain_loss_verdict and (sh_ok or tool_ok):
            # the corpus supports it, and nothing on the working list carries it in any form
            verdict = CHAIN
            reason = ((f"{sh_count}, di atas ambang, {sh_fate}" if sh_ok else
                       f"frasa keterampilan teknisnya di bawah ambang ({sh_count})")
                      + (f"; {tool_count}, di atas ambang, tetapi tidak dicantumkan di samping "
                         f"kompetensi daftar kerja mana pun" if tool_ok else ""))
        elif ment:
            verdict = WEAK
            reason = (f"disebut pada {len(ment)} lowongan; {sh_count}; {tool_count}"
                      + ("" if not sh_ok else
                         "; frasa teknis di atas ambang, tetapi tidak dibawa atau tidak "
                         "dinamai kompetensi daftar kerja (aturan v1)"))
        else:
            verdict, reason = NONE, "tidak disebut pada lowongan mana pun dalam run ini"
        stages = {k: demand(len(v), n_all) for k, v in parts.items()}
        out_themes.append({
            "theme_id": t.theme_id, "label": t.label_id or t.label_en, "label_en": t.label_en,
            "list": t.list, "list_label": LISTS[t.list], "source": t.source,
            "terms": list(t.terms),
            "postings": {"denominator": n_all, "mentioned": demand(len(ment), n_all),
                         "not_mentioned": n_all - len(ment), **stages,
                         "in_tool_or_knowledge_any": demand(len(tool), n_all)},
            "parts_add_up": (sum(len(v) for v in parts.values()) == len(ment)
                             and len(ment) + (n_all - len(ment)) == n_all),
            "employer_groups": {"mentioned": len(groups_of(ment)),
                                "in_hard_skill_phrase": len(groups_of(sh)),
                                "in_tool_or_knowledge_any": len(groups_of(tool))},
            "by_stratum": {s: {"denominator": den_s[s],
                               "mentioned": demand(len({p for p in ment
                                                        if posting_stratum.get(p) == s}), den_s[s]),
                               "in_hard_skill_phrase": demand(len({
                                   p for p in sh if posting_stratum.get(p) == s}), den_s[s])}
                           for s in strata},
            "hard_skill_units": {"total": len(sh_units), **unit_part,
                                 "share_ungrouped": round(unit_part["ungrouped"] / len(sh_units), 4)
                                 if sh_units else None},
            "hard_skill_postings_with_no_grouped_unit": len(sh - grouped_postings),
            "carried_by": carrying,
            "families": sorted({x["family_id"] for x in carrying if x["family_id"]}),
            "n_working_competencies_naming_it": len(naming),
            "listed_beside_working_competencies": listing,
            "bar": {"postings": bar, "employer_groups": cfg.min_employer_groups,
                    "hard_skill_passes": sh_ok, "tool_or_knowledge_passes": tool_ok},
            "verdict": verdict, "verdict_label": VERDICT_LABEL[verdict],
            "recommended_from_this_corpus": verdict not in NOT_RECOMMENDED,
            "recommended_label": RECOMMENDED_LABEL[verdict],
            "reason": reason})
    kinds = sorted({t.list for t in themes})
    return {"version": cfg.version, "config": {**asdict(cfg), "statuses": list(cfg.statuses)},
            "list_kinds": kinds, "list_label": "; ".join(LISTS[k] for k in kinds),
            "mention_basis": MENTION_BASIS[basis][0], "mention_basis_label": MENTION_BASIS[basis][1],
            "denominators": {"all": n_all, **den_s},
            "rule": "didukung sebagai pekerjaan: frasa keterampilan teknis di atas ambang DAN "
                    "kompetensi daftar kerja yang membawa bukti itu menamainya; hanya alat atau "
                    "pengetahuan: frasa alat/pengetahuan di atas ambang dan dicantumkan di "
                    "samping kompetensi daftar kerja (tidak pernah menjadi pernyataan); "
                    "didukung korpus, hilang di rantai: frasa di atas ambang, tetapi daftar "
                    "kerja tidak membawanya dalam bentuk apa pun; lemah atau tersebar; tidak "
                    "terdeteksi. Hanya dua yang terakhir: " + NOT_RECOMMENDED_LABEL,
            "themes": out_themes,
            "not_recommended": [{"theme_id": x["theme_id"], "label": x["label"],
                                 "verdict": x["verdict"]} for x in out_themes
                                if not x["recommended_from_this_corpus"]],
            "lost_in_chain": [{"theme_id": x["theme_id"], "label": x["label"]}
                              for x in out_themes if x["verdict"] == CHAIN],
            "verdicts": {v: sum(1 for x in out_themes if x["verdict"] == v) for v in VERDICTS}}


# ------------------------------------------------------------------- reading a real run
def _run_postings(run_dir: Path, pool_postings: set[str], evidence_postings: set[str]) -> set[str]:
    """As competency.strata.write: the pool's postings when the run covers the pool, else the
    postings with evidence."""
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    n_run = (report.get("denominators") or {}).get("n_postings")
    return pool_postings if pool_postings and n_run == len(pool_postings) else evidence_postings


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def input_hashes(run_dir: Path, gs_dir: Path = GS_DIR) -> dict:
    """SHA-256 of every file the audit reads ("gs/<name>" for DATA/gold_standard/ files); a
    missing file is None."""
    out = {n: _sha256(Path(run_dir) / n) if (Path(run_dir) / n).is_file() else None
           for n in RUN_INPUTS}
    out.update({f"gs/{n}": _sha256(Path(gs_dir) / n) if (Path(gs_dir) / n).is_file() else None
                for n in GS_INPUTS})
    return out


def stale_inputs(audit: Mapping, run_dir: Path, gs_dir: Path = GS_DIR) -> list[str]:
    """The inputs whose checksum differs from the one the audit recorded (every input when
    the audit recorded none: an audit of v1)."""
    recorded = audit.get("inputs") or {}
    now = input_hashes(run_dir, gs_dir)
    return [n for n in now if n not in recorded or recorded[n] != now[n]]


def read_employer_groups(posting_ids: set[str], gs_dir: Path, cfg: ThemeAuditConfig
                         ) -> tuple[dict, dict]:
    """posting id -> employer/template group, and its coverage of the run's postings. Raises
    EmployerGroupsUnavailable when the file cannot be read or covers too few postings, unless
    `cfg.require_employer_groups` is off (the ablation)."""
    import pandas as pd
    path = Path(gs_dir) / "leakage_groups.parquet"
    posting_group, problem = {}, None
    try:
        lg = pd.read_parquet(path, columns=["posting_id", "group_id"])
        posting_group = dict(zip(lg["posting_id"].astype(str), lg["group_id"].astype(str)))
    except Exception as exc:                                                # noqa: BLE001
        problem = f"{path.name} cannot be read ({type(exc).__name__})"
    n_cov = sum(1 for p in posting_ids if p in posting_group)
    cov = {"n_postings": len(posting_ids), "n_with_group": n_cov,
           "share": round(n_cov / len(posting_ids), 4) if posting_ids else None,
           "min_share": cfg.min_employer_group_coverage}
    if problem is None and posting_ids and cov["share"] < cfg.min_employer_group_coverage:
        problem = (f"{path.name} covers {n_cov} of the run's {len(posting_ids)} postings "
                   f"(bar {cfg.min_employer_group_coverage:.0%})")
    if problem and cfg.require_employer_groups:
        raise EmployerGroupsUnavailable(
            f"{problem}: without the employer/template groups no theme can pass the group bar "
            f"and every theme would be called unsupported by the corpus. Nothing was written.")
    cov["problem"] = problem
    return posting_group, cov


def write(run_dir: Path, cfg: ThemeAuditConfig | None = None, theme_file: Path = THEME_FILE,
          gs_dir: Path = GS_DIR) -> dict:
    """Audit a finished run and write `<run>/theme_audit.json`."""
    import pandas as pd
    cfg = cfg or ThemeAuditConfig()
    run_dir = Path(run_dir)
    load = lambda n: json.loads((run_dir / n).read_text(encoding="utf-8"))   # noqa: E731
    themes = load_themes(theme_file)
    inputs = input_hashes(run_dir, gs_dir)
    cols = ["evidence_id", "posting_id", "tag", "text"]
    if cfg.mention_source == "evidence":
        cols.append("sentence_text")
    ev = pd.read_parquet(run_dir / "evidence.parquet", columns=cols)
    ev["posting_id"] = ev["posting_id"].astype(str)
    # this audit reads the sentences themselves, so it goes through the hold-back guard
    # (holdback-v1): postings of January to June 2027 are withheld until the one opening
    from governance import holdback as HB
    pool = HB.read_pool(["posting_id", "stratum", "sentence_text"], gs_dir=Path(gs_dir),
                        where="competency.themes.write")
    pool["posting_id"] = pool["posting_id"].astype(str)
    run_postings = _run_postings(run_dir, set(pool["posting_id"]), set(ev["posting_id"]))
    stratum = dict(zip(pool["posting_id"], pool["stratum"].astype(str)))
    posting_group, group_cov = read_employer_groups(run_postings, Path(gs_dir), cfg)
    sentences = None
    if cfg.mention_source == "pool":
        sentences = zip(pool["posting_id"], pool["sentence_text"].fillna("").astype(str))
    form = load("formulated.json")["statements"] if (run_dir / "formulated.json").is_file() else {}
    out = audit(themes, ev.to_dict("records"), load("competencies.json"), load("groups.json"),
                run_postings=run_postings, sentences=sentences, formulated=form,
                posting_group=posting_group, posting_stratum=stratum, cfg=cfg)
    out["run"] = run_dir.name
    out["theme_file"] = {"path": Path(theme_file).resolve().relative_to(REPO_ROOT).as_posix()
                         if Path(theme_file).resolve().is_relative_to(REPO_ROOT)
                         else str(theme_file),
                         "sha256": theme_list_sha256(theme_file)}
    out["employer_groups_read"] = group_cov["problem"] is None
    out["employer_group_coverage"] = group_cov
    out["inputs"] = inputs
    (run_dir / FILE_NAME).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    return out


def load(run_dir: Path) -> dict | None:
    f = Path(run_dir) / FILE_NAME
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def main(argv=None) -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--themes", default=str(THEME_FILE), help="the marker-theme list (TSV)")
    ap.add_argument("--mentions-from-evidence", action="store_true",
                    help="read 'mentioned' only in sentences that hold a phrase (ablation)")
    ap.add_argument("--no-chain-loss-verdict", action="store_true",
                    help="the v1 cascade: a theme the chain lost falls to 'weak' (ablation)")
    ap.add_argument("--without-employer-groups", action="store_true",
                    help="audit even when the employer groups are missing (ablation; a review "
                         "package refuses such an audit)")
    a = ap.parse_args(argv)
    cfg = ThemeAuditConfig(mention_source="evidence" if a.mentions_from_evidence else "pool",
                           chain_loss_verdict=not a.no_chain_loss_verdict,
                           require_employer_groups=not a.without_employer_groups)
    try:
        out = write(Path(a.run), cfg, Path(a.themes))
    except EmployerGroupsUnavailable as exc:
        print(f"REFUSED: {exc}")
        return 2
    print(out["list_label"])
    for t in out["themes"]:
        p = t["postings"]
        print(f"{t['theme_id']:<20} mentioned {p['mentioned']['n_postings']:>6} "
              f"({p['mentioned']['share']:.1%})  hard-skill {p['in_hard_skill_phrase']['n_postings']:>5} "
              f"({p['in_hard_skill_phrase']['share']:.1%})  tool/knowledge "
              f"{p['in_tool_or_knowledge_any']['n_postings']:>5}  ungrouped "
              f"{t['hard_skill_units']['ungrouped']}/{t['hard_skill_units']['total']}  "
              f"naming {t['n_working_competencies_naming_it']:>3}  -> {t['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
