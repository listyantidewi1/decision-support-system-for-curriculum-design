"""Corpus profile: one row per collected posting, without its text, for the data explorer.

    python -m governance.corpus_profile build     # writes DATA/corpus_profile/
    python -m governance.corpus_profile show      # prints the counts of the last build

The researcher asked (2026-12-09) for a part of the dashboard that lets users explore
the data: its composition by source, category and so on, the numbers, the aggregates,
the raw postings and the labelled ones. The proposal promises the same for the corpus
(3.4.1): "Distribusi data per platform, bahasa, lokasi, dan periode waktu dilaporkan
agar bias cakupan data dapat diketahui". This module computes; the dashboard page
(dashboard_v3/explorer_view.py) only reads what it writes.

What it reads (all local, all rebuildable from the raw store):
  * DATA/corpus_raw/registry.parquet: every sighting of every record (batch, time, date);
  * DATA/corpus_raw/<batch>/records.parquet: metadata of each posting's first sighting;
  * results/corpus_audits/record_flags_*.parquet and governance_ladder_*.json: the latest
    Tabel 3.9 decision per posting and the ladder's totals (governance.ladder);
  * the sentence pool, through governance.holdback.read_pool: sentence counts only.

What it writes: DATA/corpus_profile/postings.parquet and manifest.json. No description
text, no company name, no link, no e-mail address: those stay in the raw store. The
warning signs (governance.warning_signs) are stored as yes/no flags and codes, never as text.
`posting_record` reads ONE posting's text on request, through the hold-back guard
(holdback-v1), so a posting of the held-back window is never shown before the opening.

Nothing here is a finding: the profile describes the postings collected so far.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from governance.holdback import HOLDBACK_VERSION, REGISTRATION as HOLDBACK_REGISTRATION

# v2 (2026-12-10): (1) the guard decides FIRST which postings a development read may see;
# the text of any other posting is not measured (desc_chars -1) and its title is blanked
# (`text_withheld`), because the registration lets no dashboard read the text of a
# held-back posting, and a title is text; (2) warning signs (governance/warning_signs.py,
# governance.warning_signs) are counted on the readable postings: flags only (`ws_*`).
PROFILE_VERSION = "corpus-profile-v2"
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "DATA" / "corpus_raw"
AUDIT_DIR = REPO_ROOT / "results" / "corpus_audits"
PROFILE_DIR = REPO_ROOT / "DATA" / "corpus_profile"

# The dashboard page names its sources and the hold-back rule through these, so that the
# dashboard files themselves never name the raw store or the guard
# (tests/test_holdback.py: "the dashboards gain no path to the window"). They are words
# for a reader, not paths anything opens.
WINDOW_COLUMN = "holdback_status"
WINDOW_RULE = f"{HOLDBACK_VERSION} ({HOLDBACK_REGISTRATION})"
WITHHELD_FIELDS = ("title",)
SOURCES = {
    "sightings": "DATA/corpus_raw/registry.parquet (setiap penampakan setiap lowongan)",
    "batch": "DATA/corpus_raw/<batch> (batch tempat lowongan pertama kali tersimpan)",
    "dates": "kolom date_posted pada penampakan pertama, di DATA/corpus_raw",
    "collected": "DATA/corpus_raw/registry.parquet (acquisition_timestamp)",
    "text": "penampakan pertama lowongan itu di DATA/corpus_raw",
    "window_code": f"governance/holdback.py ({HOLDBACK_VERSION}) dan {HOLDBACK_REGISTRATION}",
}

# The corpus targets of the approved proposal, 3.4.1: Indonesia 10,000-20,000 unique
# postings (10,000 is the floor), at least 5,000 from ASEAN without Indonesia and at
# least 5,000 from OECD countries that pass the coverage gate. Shown beside the counts;
# they decide nothing here.
TARGETS = {"indonesia": 10000, "asean": 5000, "oecd": 5000}

# The ladder's own order (governance/ladder.py): exact duplicates are already folded
# into one row per record; then near-exact duplicates, MinHash near-duplicates, the
# domain and content rules, the language rule, and (governance 1.1.0) a source taken
# out by an agreed decision (governance/source_exclusions.py). A posting's outcome is
# the first rule it fails, in that order.
OUTCOMES = ("lolos", "duplikat_persis", "duplikat_mirip", "bukan_domain_rpl",
            "bukan_lowongan", "bahasa_di_luar_aturan", "sumber_dikecualikan",
            "metadata_atau_periode", "belum_diperiksa")

# metadata columns taken from each posting's first sighting (when the batch has them)
META_COLUMNS = ("title", "job_type", "is_remote", "query_family", "query_term",
                "location")
_DATE_RE = re.compile(r"^\s*(\d{4})-(\d{2})-(\d{2})")


def _truthy(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


def _month(v) -> str:
    m = _DATE_RE.match(str(v)) if v is not None else None
    return f"{m.group(1)}-{m.group(2)}" if m else ""


def latest_audit(raw_root: Path | None = None, audit_dir: Path | None = None) -> tuple[Path | None, Path | None]:
    """The newest record-flags file and the ladder report written with it."""
    audit_dir = audit_dir or AUDIT_DIR
    flags = sorted(Path(audit_dir).glob("record_flags_*.parquet"))
    if not flags:
        return None, None
    stamp = flags[-1].stem.replace("record_flags_", "")
    ladder = Path(audit_dir) / f"governance_ladder_{stamp}.json"
    return flags[-1], (ladder if ladder.is_file() else None)


def _batch_files(raw_root: Path) -> dict[str, Path]:
    out = {}
    for d in sorted(Path(raw_root).iterdir()):
        f = d / "records.parquet"
        if d.is_dir() and not d.name.startswith("_") and f.is_file():
            out[d.name] = f
    return out


def _first_sightings(raw_root: Path):
    import pandas as pd
    reg = pd.read_parquet(Path(raw_root) / "registry.parquet")
    reg["source_record_id"] = reg["source_record_id"].astype(str)
    reg["_ts"] = pd.to_datetime(reg["acquisition_timestamp"], utc=True, errors="coerce",
                                format="ISO8601")
    reg = reg.sort_values(["_ts", "batch_id"], kind="stable")
    g = reg.groupby("source_record_id", sort=False)
    first = g.head(1).set_index("source_record_id")
    out = pd.DataFrame({
        "posting_id": first.index,
        "first_batch": first["batch_id"].astype(str).values,
        "site": first["site"].astype(str).values,
        "stratum": first["stratum"].astype(str).values,
        "country_iso": first["country_iso"].astype(str).values,
        "date_posted": first["date_posted"].astype("string").fillna("").values,
        "first_seen": first["_ts"].dt.strftime("%Y-%m-%d").fillna("").values,
        "first_seen_utc": first["_ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").fillna("").values,
    })
    last = g["_ts"].max()
    out["last_seen"] = out["posting_id"].map(last.dt.strftime("%Y-%m-%d")).fillna("")
    out["n_sightings"] = out["posting_id"].map(g.size()).astype(int)
    out["n_batches"] = out["posting_id"].map(g["batch_id"].nunique()).astype(int)
    return out, len(reg)


def _first_sighting_metadata(base, raw_root: Path, readable: set | None = None,
                             signs_cfg=None):
    """Metadata of each posting's first sighting, batch by batch (descriptions are read
    one batch at a time, measured, scanned for warning signs, and dropped).

    `readable`: the ids the hold-back guard lets a development read see. The text of any
    other posting is neither measured nor scanned (desc_chars -1, ws_checked False)."""
    import pandas as pd
    import pyarrow.parquet as pq
    from governance import warning_signs as WS
    cfg = signs_cfg or WS.DEFAULT
    files = _batch_files(raw_root)
    country = (dict(zip(base["posting_id"].astype(str), base["country_iso"].astype(str)))
               if "country_iso" in base else {})
    parts = []
    for batch_id, ids in base.groupby("first_batch")["posting_id"]:
        f = files.get(batch_id)
        if f is None:
            continue
        have = set(pq.ParquetFile(f).schema_arrow.names)
        cols = ["source_record_id"] + [c for c in META_COLUMNS + (
            "description", "company", "emails", "min_amount", "max_amount") if c in have]
        df = pd.read_parquet(f, columns=cols)
        df["source_record_id"] = df["source_record_id"].astype(str)
        df = df[df["source_record_id"].isin(set(ids))].drop_duplicates("source_record_id")
        ok = (df["source_record_id"].isin(readable).values if readable is not None
              else pd.Series(True, index=df.index).values)
        if "description" in df:
            df.loc[~ok, "description"] = None          # withheld text: not read further
        desc = df["description"].astype("string") if "description" in df else None
        part = pd.DataFrame({"posting_id": df["source_record_id"].values})
        for c in META_COLUMNS:
            part[c] = df[c].astype("string").fillna("").values if c in df else ""
        part["desc_chars"] = (desc.fillna("").str.len().astype(int).values
                              if desc is not None else 0)
        part.loc[~ok, "desc_chars"] = -1
        part["ws_checked"] = ok
        sub = pd.DataFrame({"posting_id": df["source_record_id"].values[ok],
                            "description": (df["description"].values[ok]
                                            if "description" in df else ""),
                            "company": (df["company"].values[ok] if "company" in df else ""),
                            "emails": (df["emails"].values[ok] if "emails" in df else "")})
        sub["country_iso"] = sub["posting_id"].map(country).fillna("")
        ws = WS.scan(sub, cfg)
        part = part.merge(ws, on="posting_id", how="left")
        part["employer_known"] = (df["company"].astype("string").fillna("").str.strip() != "").values \
            if "company" in df else False
        sal = pd.Series(False, index=df.index)
        for c in ("min_amount", "max_amount"):
            if c in df:
                sal |= df[c].astype("string").fillna("").str.strip().ne("")
        part["salary_given"] = sal.values
        parts.append(part)
        del df, desc
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({"posting_id": []})


def _flags(flags_path: Path | None):
    import pandas as pd
    if flags_path is None:
        return None
    fl = pd.read_parquet(flags_path)
    out = pd.DataFrame({"posting_id": fl["source_record_id"].astype(str)})
    for c in ("domain_ok", "content_ok", "near_exact_dup", "near_dup_minhash",
              "language_allowed", "conditional_platform", "eligible"):
        out[c] = _truthy(fl[c]).values
    # written by the ladder since governance 1.1.0; an older flags file has none
    out["source_excluded"] = (_truthy(fl["source_excluded"]).values
                              if "source_excluded" in fl.columns else False)
    out["domain_status"] = fl["domain_status"].astype(str).values
    out["language"] = fl["language"].astype(str).values
    out["desc_signals"] = pd.to_numeric(fl["desc_signals"], errors="coerce").fillna(0).astype(int).values
    return out


def outcome_of(row_checked: bool, near_exact: bool, minhash: bool, domain_ok: bool,
               content_ok: bool, language_ok: bool, eligible: bool,
               seen_after_audit: bool, source_excluded: bool = False) -> str:
    """The first Tabel 3.9 rule a posting fails, in the ladder's order."""
    if not row_checked:
        return "belum_diperiksa" if seen_after_audit else "metadata_atau_periode"
    if eligible:
        return "lolos"
    if near_exact:
        return "duplikat_persis"
    if minhash:
        return "duplikat_mirip"
    if not domain_ok:
        return "bukan_domain_rpl"
    if not content_ok:
        return "bukan_lowongan"
    if not language_ok:
        return "bahasa_di_luar_aturan"
    if source_excluded:
        return "sumber_dikecualikan"
    return "lolos"


def _holdback_status(df):
    """holdback-v1 status of each posting, computed once per distinct (date, collected)."""
    from governance import holdback
    keys = list(zip(df["date_posted"].astype(str), df["first_seen"].astype(str)))
    cache = {}
    out = []
    for dp, seen in keys:
        k = (dp, seen)
        if k not in cache:
            cache[k] = holdback.classify(dp if dp else None, seen if seen else None)
        out.append(cache[k])
    return out


def _readable_ids(df):
    """Ids of the postings a development read may see, decided by the guard itself
    (not by a copy of its rule), with the first sighting as the collection date."""
    from governance import holdback
    probe = df[["posting_id", "date_posted", "first_seen"]].copy()
    for c in ("date_posted", "first_seen"):
        probe[c] = probe[c].where(probe[c].astype(str).str.strip() != "", None)
    kept, rep = holdback.guard(probe, where="governance.corpus_profile: titles",
                               collected_col="first_seen")
    return set(kept["posting_id"].astype(str)), rep


def _pool_counts():
    """Sentences per posting in the sentence pool, read through the hold-back guard."""
    from governance import holdback
    rep: dict = {}
    try:
        pool = holdback.read_pool(["posting_id", "posting_language"],
                                  where="governance.corpus_profile", report=rep)
    except FileNotFoundError:
        return None, {"available": False}
    pool["posting_id"] = pool["posting_id"].astype(str)
    g = pool.groupby("posting_id")
    counts = g.size().rename("n_sentences").to_frame()
    counts["pool_language"] = g["posting_language"].first().astype(str)
    return counts, {"available": True, "n_sentences": int(len(pool)), "holdback": rep}


def build(raw_root: Path | None = None, audit_dir: Path | None = None, out_dir: Path | None = None,
          with_pool: bool = True) -> dict:
    import pandas as pd
    raw_root, audit_dir, out_dir = raw_root or RAW_ROOT, audit_dir or AUDIT_DIR, out_dir or PROFILE_DIR
    t0 = datetime.now(timezone.utc)
    from governance import warning_signs as WS
    base, n_sightings = _first_sightings(raw_root)
    # the guard decides, before any text is read, which postings a development read may see
    readable, guard_report = _readable_ids(base)
    meta = _first_sighting_metadata(base, raw_root, readable)
    df = base.merge(meta, on="posting_id", how="left")
    for c in META_COLUMNS:
        df[c] = df[c].fillna("") if c in df else ""
    df["desc_chars"] = df["desc_chars"].fillna(0).astype(int)
    df["ws_checked"] = df["ws_checked"].fillna(False).astype(bool) if "ws_checked" in df else False
    for sgn in WS.SIGNS:
        c = f"ws_{sgn}"
        df[c] = df[c].fillna(False).astype(bool) if c in df else False
    df["ws_codes"] = df["ws_codes"].fillna("") if "ws_codes" in df else ""
    df["ws_n"] = df["ws_n"].fillna(0).astype(int) if "ws_n" in df else 0
    for c in ("employer_known", "salary_given"):
        df[c] = df[c].fillna(False).astype(bool)

    flags_path, ladder_path = latest_audit(raw_root, audit_dir)
    fl = _flags(flags_path)
    ladder = json.loads(ladder_path.read_text(encoding="utf-8")) if ladder_path else {}
    audit_day = audit_ts = ""
    if ladder.get("created_utc"):
        t = datetime.strptime(ladder["created_utc"], "%Y%m%dT%H%M%SZ")
        audit_day, audit_ts = t.strftime("%Y-%m-%d"), t.strftime("%Y-%m-%dT%H:%M:%SZ")
    if fl is not None:
        df = df.merge(fl, on="posting_id", how="left")
    checked = df["eligible"].notna() if "eligible" in df else pd.Series(False, index=df.index)
    df["checked_by_ladder"] = checked.values
    for c in ("domain_ok", "content_ok", "near_exact_dup", "near_dup_minhash",
              "language_allowed", "conditional_platform", "source_excluded", "eligible"):
        df[c] = df[c].fillna(False).astype(bool) if c in df else False
    for c in ("domain_status", "language"):
        df[c] = df[c].fillna("") if c in df else ""
    df["desc_signals"] = df["desc_signals"].fillna(0).astype(int) if "desc_signals" in df else 0
    # collected after the ladder ran (full time stamps: a batch can land on the same day)
    after = (df["first_seen_utc"] > audit_ts) if audit_ts else pd.Series(True, index=df.index)
    df["tabel39_outcome"] = [
        outcome_of(c, ne, mh, d, ct, la, el, af, sx) for c, ne, mh, d, ct, la, el, af, sx in zip(
            df["checked_by_ladder"], df["near_exact_dup"], df["near_dup_minhash"],
            df["domain_ok"], df["content_ok"], df["language_allowed"], df["eligible"], after,
            df["source_excluded"])]

    df["month_posted"] = [_month(v) for v in df["date_posted"]]
    df["month_collected"] = df["first_seen"].str.slice(0, 7)
    df[WINDOW_COLUMN] = _holdback_status(df)
    df["text_withheld"] = ~df["posting_id"].astype(str).isin(readable)
    for c in WITHHELD_FIELDS:
        df.loc[df["text_withheld"], c] = ""

    pool_info = {"available": False}
    df["n_sentences"] = 0
    df["pool_language"] = ""
    if with_pool:
        counts, pool_info = _pool_counts()
        if counts is not None:
            df["n_sentences"] = df["posting_id"].map(counts["n_sentences"]).fillna(0).astype(int)
            df["pool_language"] = df["posting_id"].map(counts["pool_language"]).fillna("")
    df["in_pool"] = df["n_sentences"] > 0

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "postings.parquet", index=False)
    reg_path = Path(raw_root) / "registry.parquet"
    manifest = {
        "version": PROFILE_VERSION,
        "created_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seconds": round((datetime.now(timezone.utc) - t0).total_seconds(), 1),
        "inputs": {
            "registry": {"file": str(reg_path.relative_to(REPO_ROOT)) if reg_path.is_relative_to(REPO_ROOT) else str(reg_path),
                         "mtime_utc": datetime.fromtimestamp(reg_path.stat().st_mtime, timezone.utc)
                         .strftime("%Y-%m-%dT%H:%M:%SZ"),
                         "n_sightings": int(n_sightings)},
            "record_flags": flags_path.name if flags_path else None,
            "ladder": ladder_path.name if ladder_path else None,
            "ladder_day": audit_day,
            "ladder_utc": audit_ts,
            "pool": pool_info,
            "title_guard": {k: guard_report.get(k) for k in (
                "version", "opened", "n_postings_read", "n_postings_kept",
                "n_postings_withheld", "withheld_by_status")},
        },
        "ladder": ladder.get("ladder", {}),
        "eligible_by_stratum": ladder.get("eligible_by_stratum", {}),
        "coverage_gate": ladder.get("coverage_gate", {}),
        "zone_note": "sentence counts are of the sentence pool, before the duty/requirement filter",
        "targets": TARGETS,
        "counts": {
            "n_postings": int(len(df)),
            "by_outcome": {k: int(v) for k, v in df["tabel39_outcome"].value_counts().items()},
            "by_stratum": {k: int(v) for k, v in df["stratum"].value_counts().items()},
            "by_site": {k: int(v) for k, v in df["site"].value_counts().items()},
            "by_holdback_status": {k: int(v) for k, v in df[WINDOW_COLUMN].value_counts().items()},
            "n_text_withheld": int(df["text_withheld"].sum()),
            "warning_signs": {
                "config": WS.config_record(),
                "eligible_checked": int((df["eligible"] & df["ws_checked"]).sum()),
                "eligible_by_sign": {sgn: int((df["eligible"] & df[f"ws_{sgn}"]).sum())
                                     for sgn in WS.SIGNS},
                "eligible_with_any": int((df["eligible"] & (df["ws_n"] > 0)).sum()),
            },
            "n_in_pool": int(df["in_pool"].sum()),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    return manifest


# ------------------------------------------------------------------ readers
def load_manifest(out_dir: Path | None = None) -> dict | None:
    p = Path(out_dir or PROFILE_DIR) / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def load_postings(out_dir: Path | None = None):
    import pandas as pd
    p = Path(out_dir or PROFILE_DIR) / "postings.parquet"
    return pd.read_parquet(p) if p.is_file() else None


def is_stale(manifest: dict, raw_root: Path | None = None, audit_dir: Path | None = None) -> list[str]:
    """What changed on disk since the profile was built (empty when nothing did)."""
    raw_root, audit_dir = raw_root or RAW_ROOT, audit_dir or AUDIT_DIR
    why = []
    reg = Path(raw_root) / "registry.parquet"
    if reg.is_file():
        now = datetime.fromtimestamp(reg.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if now != manifest.get("inputs", {}).get("registry", {}).get("mtime_utc"):
            why.append("registry")
    flags, _ = latest_audit(raw_root, audit_dir)
    if flags is not None and flags.name != manifest.get("inputs", {}).get("record_flags"):
        why.append("ladder")
    if manifest.get("version") != PROFILE_VERSION:
        why.append("version")
    return why


# Fields of a posting the explorer may show. The company name, links, e-mail addresses
# and the company's own description are left out on purpose (Tabel 3.10 keeps an
# employer hash "tanpa mengekspos identitas yang tidak diperlukan").
SHOWN_FIELDS = ("title", "location", "date_posted", "job_type", "is_remote", "site",
                "country_iso", "stratum", "query_term", "description")


def posting_record(posting_id: str, first_batch: str, raw_root: Path | None = None) -> dict:
    """One posting's text, read from its first sighting through the hold-back guard.

    Returns {"withheld": True, ...} without any text when the guard withholds it."""
    import pandas as pd
    from governance import holdback
    f = Path(raw_root or RAW_ROOT) / first_batch / "records.parquet"
    if not f.is_file():
        return {"missing": True}
    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(f).schema_arrow.names)
    cols = ["source_record_id"] + [c for c in SHOWN_FIELDS if c in have]
    df = pd.read_parquet(f, columns=cols, filters=[("source_record_id", "=", str(posting_id))])
    if df.empty:
        return {"missing": True}
    df = df.head(1).rename(columns={"source_record_id": "posting_id"})
    if "date_posted" not in df:
        df["date_posted"] = None
    kept, rep = holdback.guard(df, where="dashboard_v3 explorer: one posting")
    if kept.empty:
        return {"withheld": True, "status": rep.get("withheld_by_status", {})}
    row = kept.iloc[0]
    return {k: ("" if pd.isna(row[k]) else str(row[k])) for k in SHOWN_FIELDS if k in kept}


def posting_warning_signs(posting_id: str, first_batch: str, raw_root: Path | None = None):
    """The warning signs of ONE posting with masked snippets (warning_signs.evidence), read
    through the hold-back guard. The company name and the e-mail addresses are read here
    to decide two signs and are never returned. None when withheld or missing."""
    import pandas as pd
    import pyarrow.parquet as pq
    from governance import holdback
    from governance import warning_signs as WS
    f = Path(raw_root or RAW_ROOT) / first_batch / "records.parquet"
    if not f.is_file():
        return None
    have = set(pq.ParquetFile(f).schema_arrow.names)
    cols = ["source_record_id"] + [c for c in ("date_posted", "description", "company", "emails",
                                               "country_iso") if c in have]
    df = pd.read_parquet(f, columns=cols, filters=[("source_record_id", "=", str(posting_id))])
    if df.empty:
        return None
    df = df.head(1).rename(columns={"source_record_id": "posting_id"})
    if "date_posted" not in df:
        df["date_posted"] = None
    kept, _ = holdback.guard(df, where="governance.corpus_profile: warning signs of one posting")
    if kept.empty:
        return None
    r = kept.iloc[0]
    val = (lambda c: "" if c not in kept or pd.isna(r[c]) else str(r[c]))
    return WS.evidence(val("description"), val("company"), val("emails"),
                       country=val("country_iso"))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "show"])
    ap.add_argument("--no-pool", action="store_true", help="skip the sentence counts")
    args = ap.parse_args()
    if args.command == "build":
        m = build(with_pool=not args.no_pool)
    else:
        m = load_manifest()
        if m is None:
            print("no profile yet: run `python -m governance.corpus_profile build`")
            return
    print(json.dumps({k: m[k] for k in ("version", "created_utc", "counts")}, indent=2,
                     ensure_ascii=False))
    stale = is_stale(m)
    if stale:
        print(f"stale: {', '.join(stale)} changed since this profile was built")


if __name__ == "__main__":
    main()
