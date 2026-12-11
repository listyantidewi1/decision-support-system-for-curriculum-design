"""Sources taken out of the study by a recorded decision (`source-exclusions-v1`).

The register is `governance/configs/source_exclusions.json`. Each entry names a
site (the `site` value the adapters write), the Kn decision of
docs/corpus/SOURCE_AUDIT.md that takes it out, and a status:

  * "draft"  : written, not decided. It excludes NOTHING. It exists so that the
               switch is ready and its effect can be measured before anyone agrees.
  * "agreed" : the decision is recorded. It must then carry the date of agreement
               (YYYY-MM-DD) and who agreed; without them the register is refused,
               so a source cannot be switched off without a record.

One switch, three effects, each in its own module:

  1. collection : `refuse_collection(sites)` (acquisition/run_batch.py) refuses a
     batch that would collect an excluded source;
  2. eligibility: `flag(sites)` (governance/ladder.py) marks its postings, and the
     ladder counts them out of N_eligible, reporting the number it took out;
  3. main sample: `drop(...)` (gold_standard/sample.py) removes its sentences from
     the main draw only. A sample people may have annotated (pilot_100,
     practice_10) is never redrawn: its sentences stay as drawn and the manifest
     says how many come from an excluded source.

Nothing here deletes or rewrites a file. The raw batches stay as collected; what
happens to them is part of the decision, done by a person, and logged.

Run:  .venv-ml\\Scripts\\python.exe -m governance.source_exclusions     (prints the register)
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

VERSION = "source-exclusions-v1"
REGISTER = Path(__file__).resolve().parent / "configs" / "source_exclusions.json"
DRAFT, AGREED = "draft", "agreed"
STATUSES = (DRAFT, AGREED)
_DECISION_RE = re.compile(r"^K\d+$")


class SourceExclusionRefusal(ValueError):
    """The register is malformed, or an action would use an excluded source."""


def load(register: Path | dict | None = None) -> dict:
    """Read and check the register. `register` may be a path or an already-read
    dict (tests pass a dict); None reads the tracked file."""
    if isinstance(register, dict):
        reg = register
    else:
        path = Path(register) if register else REGISTER
        reg = json.loads(path.read_text(encoding="utf-8"))
    if reg.get("version") != VERSION:
        raise SourceExclusionRefusal(
            f"source-exclusion register version {reg.get('version')!r}, expected {VERSION!r}")
    seen: set[str] = set()
    for i, e in enumerate(reg.get("entries", [])):
        where = f"entry {i} ({e.get('site')!r})"
        site = e.get("site")
        if not isinstance(site, str) or not site.strip() or site != site.strip().lower():
            raise SourceExclusionRefusal(f"{where}: site must be a non-empty lower-case name")
        if site in seen:
            raise SourceExclusionRefusal(f"{where}: site listed twice")
        seen.add(site)
        if not isinstance(e.get("decision"), str) or not _DECISION_RE.match(e["decision"]):
            raise SourceExclusionRefusal(
                f"{where}: decision must name a SOURCE_AUDIT decision such as 'K13'")
        if e.get("status") not in STATUSES:
            raise SourceExclusionRefusal(
                f"{where}: status {e.get('status')!r} is not one of {STATUSES}")
        if e["status"] == AGREED:
            try:
                date.fromisoformat(str(e.get("agreed_on")))
            except ValueError:
                raise SourceExclusionRefusal(
                    f"{where}: an agreed exclusion needs agreed_on as YYYY-MM-DD") from None
            if not isinstance(e.get("agreed_by"), str) or not e["agreed_by"].strip():
                raise SourceExclusionRefusal(
                    f"{where}: an agreed exclusion needs agreed_by (who agreed)")
    return reg


def active(register: Path | dict | None = None) -> dict[str, dict]:
    """site -> entry, for the AGREED exclusions only."""
    return {e["site"]: e for e in load(register).get("entries", []) if e["status"] == AGREED}


def drafts(register: Path | dict | None = None) -> dict[str, dict]:
    """site -> entry, for the drafts (they exclude nothing)."""
    return {e["site"]: e for e in load(register).get("entries", []) if e["status"] == DRAFT}


def summary(register: Path | dict | None = None) -> dict:
    """What a run report records: the version, what was applied, what was not."""
    reg = load(register)
    return {
        "version": VERSION,
        "applied": {e["site"]: {"decision": e["decision"], "agreed_on": e["agreed_on"],
                                "agreed_by": e["agreed_by"]}
                    for e in reg.get("entries", []) if e["status"] == AGREED},
        "drafts_not_applied": {e["site"]: e["decision"]
                               for e in reg.get("entries", []) if e["status"] == DRAFT},
    }


def _norm(sites):
    return sites.fillna("").astype(str).str.strip().str.lower()


def flag(sites, register: Path | dict | None = None):
    """Boolean Series: True where the row's site is excluded by an agreed decision."""
    return _norm(sites).isin(set(active(register)))


def drop(df, *, site_col: str = "site", id_col: str = "posting_id", where: str = "",
         register: Path | dict | None = None):
    """Remove the rows of excluded sources. Returns (kept, report)."""
    if site_col not in df.columns:
        raise SourceExclusionRefusal(
            f"refusing: {where or 'this read'} has no {site_col!r} column, so no row can be "
            f"shown to come from an allowed source")
    excluded = flag(df[site_col], register)
    gone = df[excluded.values]
    report = {
        "version": VERSION, "where": where,
        "sites_excluded": sorted(active(register)),
        "n_rows_read": int(len(df)), "n_rows_dropped": int(len(gone)),
        "n_rows_dropped_by_site": {str(k): int(v) for k, v in
                                   _norm(gone[site_col]).value_counts().items()},
    }
    if id_col in df.columns:
        report["n_postings_dropped"] = int(gone[id_col].nunique())
    return df[~excluded.values], report


def refuse_collection(sites, register: Path | dict | None = None) -> None:
    """Raise when a batch would collect a source an agreed decision excludes."""
    act = active(register)
    hit = sorted({str(s).strip().lower() for s in sites} & set(act))
    if hit:
        raise SourceExclusionRefusal(
            "refusing to collect from " + ", ".join(
                f"{s} (excluded by {act[s]['decision']}, agreed {act[s]['agreed_on']})"
                for s in hit)
            + ". See docs/corpus/SOURCE_AUDIT.md section 5.")


def main() -> int:
    print(json.dumps(summary(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
