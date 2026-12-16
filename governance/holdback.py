"""The time window held back from all development (`holdback-v1`).

    .venv-ml\\Scripts\\python.exe -m governance.holdback status      # counts only, no text
    .venv-ml\\Scripts\\python.exe -m governance.holdback open --receipt <selection receipt.json>

The rule is docs/experiments/PREREG_temporal_holdback.md (registered 2026-12-03):
every posting whose posting date is 2027-01-01 to 2027-06-30 is HELD BACK. It is
collected on the normal due dates, de-duplicated and counted in the corpus audit,
but its TEXT is read by nothing else until the single logged opening in July 2027:
no extractor run, no sentence pool, no lexicon or rule development, no silver
labelling, no competency run, no draft profile, no dashboard.

What this module gives:

  * `HoldbackConfig`: the dates and the other values of §2 as parameters, with this
    study's registered values as defaults. Changing the dates of THIS study's
    registration is refused; an institution adopting the framework names its own
    registration (§6).
  * `classify()` / `is_held_back()`: one posting's status from its posting date and,
    when it has no readable date, the date it was collected.
  * `guard()` / `read_pool()`: the guard the development readers call. It drops and
    COUNTS held-back postings unless the window has been opened, is on by default,
    and returns a report that goes into the run report. A frame without a posting
    date column is refused (a posting that cannot be dated cannot be shown to be old).
  * `open_once()`: the single opening, on the model of `gold_standard/seal.py`. It
    needs the selection receipt, refuses a second opening (unless forced WITH a
    written reason, which makes it "a second look", not the validation), and refuses
    an opening before the registered month.

What it deliberately does NOT do: stop collection. `acquisition/` and the corpus
audit (`governance/ladder.py`) never call it; they read counts and metadata, which
the registration allows (§7).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import uuid
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
REGISTRATION = "docs/experiments/PREREG_temporal_holdback.md"
HOLDBACK_VERSION = "holdback-v1"
HOLDBACK_STATUS = ("registered 2026-12-03 (the researcher accepted the recommended "
                   "window); agreed with the promotors: not yet")

# ---- the registered values (§2), mirrored by tests/test_holdback.py -----------
WINDOW_START = "2027-01-01"
WINDOW_END = "2027-06-30"
DEVELOPMENT_END = "2026-12-31"
COMPARISON_START = "2026-07-01"
COMPARISON_END = "2026-12-31"
OPENING_MONTH = "2027-07"           # opened once, in July 2027 (month 10)
TOP_K = (20, 50)
MIN_POSTINGS_IN_WINDOW = 200        # below it the whole held-back result is exploratory

OPEN_LOG = REPO_ROOT / "DATA" / "holdback" / "open_log.jsonl"
GS_DIR = REPO_ROOT / "DATA" / "gold_standard"
RAW_REGISTRY = REPO_ROOT / "DATA" / "corpus_raw" / "registry.parquet"

# statuses
DEVELOPMENT = "development"
HELD_BACK = "held_back"
AFTER_WINDOW = "after_window"
GAP = "between_development_and_window"
STATUSES = (DEVELOPMENT, HELD_BACK, AFTER_WINDOW, GAP)

DATE_BASES = ("either", "written", "utc")


class HoldbackRefusal(RuntimeError):
    """A read or an opening the registration does not allow. Never a default."""


def _iso(s: str, what: str) -> date:
    try:
        return date.fromisoformat(str(s))
    except (TypeError, ValueError):
        raise HoldbackRefusal(f"{what} must be an ISO date (YYYY-MM-DD), got {s!r}") from None


@dataclass(frozen=True)
class HoldbackConfig:
    version: str = HOLDBACK_VERSION
    registration: str = REGISTRATION
    window_start: str = WINDOW_START
    window_end: str = WINDOW_END
    development_end: str = DEVELOPMENT_END
    comparison_start: str = COMPARISON_START
    comparison_end: str = COMPARISON_END
    opening_month: str = OPENING_MONTH
    top_k: tuple[int, ...] = TOP_K
    min_postings_in_window: int = MIN_POSTINGS_IN_WINDOW
    # §2: none, for both (her decision of 2026-12-03 for the Indonesian figure)
    stability_pass_mark: float | None = None
    indonesian_minimum: int | None = None
    # Which reading of a posting date counts. "either" (default): the date as written
    # in the posting and its UTC date; a posting is held back when EITHER falls in the
    # window (the stricter reading; the two differ only for a time zone across midnight).
    date_basis: str = "either"
    # A posting with no readable date counts by the day it was collected (§2: from the
    # window's first day on, held back). One with no collection date either cannot be
    # shown to be old: held back (fail closed; the developer's reading).
    undated_without_collection_date: str = HELD_BACK
    # A posting dated after the window is in no development window (§2: "Development
    # windows: every posting dated up to 2026-12-31"), so it is withheld too until
    # the opening. The developer's reading; a switch.
    drop_after_window: bool = True
    # §8: "behind a switch that is on by default"
    guard_enabled: bool = True
    open_log: str = str(OPEN_LOG)

    def __post_init__(self):
        registered = (WINDOW_START, WINDOW_END, DEVELOPMENT_END, COMPARISON_START,
                      COMPARISON_END, OPENING_MONTH)
        mine = (self.window_start, self.window_end, self.development_end,
                self.comparison_start, self.comparison_end, self.opening_month)
        if self.registration == REGISTRATION and mine != registered:
            raise HoldbackRefusal(
                f"refusing: {REGISTRATION} registers the window {WINDOW_START} to "
                f"{WINDOW_END}, development up to {DEVELOPMENT_END}, comparison "
                f"{COMPARISON_START} to {COMPARISON_END}, opening {OPENING_MONTH}; the dates "
                f"do not move. An institution with its own window names its own registration.")
        ws, we = _iso(self.window_start, "window_start"), _iso(self.window_end, "window_end")
        de = _iso(self.development_end, "development_end")
        cs = _iso(self.comparison_start, "comparison_start")
        ce = _iso(self.comparison_end, "comparison_end")
        if not (de < ws <= we):
            raise HoldbackRefusal("the development windows must end before the held-back "
                                  "window starts, and the window must not end before it starts")
        if not (cs <= ce <= de):
            raise HoldbackRefusal("the comparison window must be a development window")
        if not re.fullmatch(r"\d{4}-\d{2}", str(self.opening_month)) or \
                _iso(self.opening_month + "-01", "opening_month") <= we:
            raise HoldbackRefusal("the opening month (YYYY-MM) must come after the window")
        if not self.top_k or any(int(k) < 1 for k in self.top_k):
            raise HoldbackRefusal("top_k must be positive sizes")
        if self.min_postings_in_window < 1:
            raise HoldbackRefusal("min_postings_in_window must be positive")
        if self.date_basis not in DATE_BASES:
            raise HoldbackRefusal(f"date_basis must be one of {DATE_BASES}")
        if self.undated_without_collection_date not in (HELD_BACK, DEVELOPMENT):
            raise HoldbackRefusal("undated_without_collection_date must be held_back or "
                                  "development")

    @property
    def window(self) -> tuple[date, date]:
        return date.fromisoformat(self.window_start), date.fromisoformat(self.window_end)

    @property
    def earliest_opening(self) -> date:
        return date.fromisoformat(self.opening_month + "-01")

    def as_dict(self) -> dict:
        d = asdict(self)
        d["top_k"] = list(self.top_k)
        return d


DEFAULT = HoldbackConfig()

_DATE_RE = re.compile(r"^\s*(\d{4})-(\d{2})-(\d{2})")


def _written_date(v) -> date | None:
    """The calendar date as written in the posting (no time-zone conversion)."""
    if v is None:
        return None
    if isinstance(v, datetime):
        return None if v != v else v.date()
    if isinstance(v, date):
        return v
    try:
        import pandas as pd
        if isinstance(v, pd.Timestamp):
            return None if pd.isna(v) else v.date()
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    m = _DATE_RE.match(str(v))
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def _utc_date(v) -> date | None:
    import pandas as pd
    if v is None:
        return None
    try:
        if isinstance(v, (pd.Timestamp, datetime)):
            ts = pd.Timestamp(v)
        else:
            if pd.isna(v):
                return None
            ts = pd.to_datetime(str(v), utc=True, errors="coerce", format="ISO8601")
        if pd.isna(ts):
            return None
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.tz_convert("UTC").date()
    except (TypeError, ValueError, OverflowError):
        return None


def posting_dates(v, cfg: HoldbackConfig = DEFAULT) -> list[date]:
    """The readings of a posting date that the rule looks at (see `date_basis`)."""
    w, u = _written_date(v), _utc_date(v)
    if cfg.date_basis == "written":
        cand = [w]
    elif cfg.date_basis == "utc":
        cand = [u]
    else:
        cand = [w, u]
    return sorted({d for d in cand if d is not None})


def classify(date_posted, collected=None, cfg: HoldbackConfig = DEFAULT) -> str:
    """One posting's status: development, held_back, after_window, or (only when an
    institution's dates leave a gap) between_development_and_window."""
    ws, we = cfg.window
    de = date.fromisoformat(cfg.development_end)
    dates = posting_dates(date_posted, cfg)
    if not dates:
        col = _written_date(collected) if collected is not None else None
        if col is None:
            col = _utc_date(collected) if collected is not None else None
        if col is None:
            return cfg.undated_without_collection_date
        # §2: "A posting collected on or after 2027-01-01 with no readable posting
        # date: treated as held back"
        return HELD_BACK if col >= ws else DEVELOPMENT
    if any(ws <= d <= we for d in dates):
        return HELD_BACK
    if all(d <= de for d in dates):
        return DEVELOPMENT
    if all(d > we for d in dates):
        return AFTER_WINDOW
    return GAP if all(de < d < ws for d in dates) else HELD_BACK


def is_held_back(date_posted, collected=None, cfg: HoldbackConfig = DEFAULT) -> bool:
    return classify(date_posted, collected, cfg) == HELD_BACK


# ------------------------------------------------------------------ the open log
def read_open_log(cfg: HoldbackConfig = DEFAULT) -> list[dict]:
    p = Path(cfg.open_log)
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def opening(cfg: HoldbackConfig = DEFAULT) -> dict | None:
    """The first (the validating) opening of this window, or None."""
    for e in read_open_log(cfg):
        if e.get("event") == "open" and e.get("window") == [cfg.window_start, cfg.window_end]:
            return e
    return None


def release(cfg: HoldbackConfig = DEFAULT) -> dict | None:
    """The logged act that lets development read the window after its opening, or None."""
    for e in read_open_log(cfg):
        if e.get("event") == "release" and e.get("window") == [cfg.window_start, cfg.window_end]:
            return e
    return None


def release_to_development(reason: str, released_by: str, cfg: HoldbackConfig = DEFAULT) -> dict:
    """Let ordinary development reads see the held-back postings. Possible only after the
    one opening, with a written reason and the name of the person who decided. Until then
    an opening lets only the validation run read the window (`window="held_back"`), so that
    later tuning cannot see it without anybody noticing (amendment of 2026-12-17)."""
    if not is_opened(cfg):
        raise HoldbackRefusal("refusing: the window has not been opened, so it cannot be "
                              "released to development")
    if not str(reason or "").strip() or not str(released_by or "").strip():
        raise HoldbackRefusal("refusing: a release needs a written reason and the name of the "
                              "person who decided it")
    if release(cfg):
        raise HoldbackRefusal("refusing: the window was already released")
    entry = {"event": "release", "version": cfg.version, "registration": cfg.registration,
             "window": [cfg.window_start, cfg.window_end],
             "released_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "released_by": released_by, "reason": reason,
             "opening_id": opening(cfg)["opening_id"]}
    with Path(cfg.open_log).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def is_opened(cfg: HoldbackConfig = DEFAULT) -> bool:
    return opening(cfg) is not None


def open_once(receipt_path, cfg: HoldbackConfig = DEFAULT, *, today: date | None = None,
              force_reason: str = "", opened_by: str = "") -> dict:
    """The one logged opening (§2). Refuses: a missing or unreadable selection receipt,
    a receipt that names no configuration, an opening before the registered month, and
    a second opening. A second opening forced WITH a written reason is logged and
    marked as a second look, never as the validation."""
    today = today or date.today()
    if today < cfg.earliest_opening:
        raise HoldbackRefusal(f"refusing: the window {cfg.window_start} to {cfg.window_end} "
                              f"opens in {cfg.opening_month}, not on {today.isoformat()}")
    if not receipt_path:
        raise HoldbackRefusal("refusing: an opening needs the selection receipt of the "
                              "configuration-selection rule")
    rp = Path(receipt_path)
    if not rp.is_file():
        raise HoldbackRefusal(f"refusing: no selection receipt at {rp}")
    try:
        receipt = json.loads(rp.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        raise HoldbackRefusal(f"refusing: the selection receipt is not readable JSON ({e})") \
            from None
    if not isinstance(receipt, dict) or not receipt.get("configuration"):
        raise HoldbackRefusal("refusing: the selection receipt names no configuration "
                              "(a 'configuration' field); the window is opened only for "
                              "the configuration it names")
    prior = [e for e in read_open_log(cfg) if e.get("event") == "open"
             and e.get("window") == [cfg.window_start, cfg.window_end]]
    if prior and not str(force_reason or "").strip():
        raise HoldbackRefusal(
            f"refusing: the held-back window was already opened on {prior[0]['opened_utc']} "
            f"(opening {prior[0]['opening_id']}). It is opened once. A forced second "
            f"opening needs a written reason, and its result is a second look, not the "
            f"validation.")
    entry = {
        "event": "open", "version": cfg.version, "registration": cfg.registration,
        "window": [cfg.window_start, cfg.window_end],
        "comparison_window": [cfg.comparison_start, cfg.comparison_end],
        "opening_id": str(uuid.uuid4()),
        "opened_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "opened_on": today.isoformat(),
        "in_registered_month": today.isoformat()[:7] == cfg.opening_month,
        "opened_by": opened_by,
        "receipt_path": str(rp),
        "receipt_sha256": hashlib.sha256(rp.read_bytes()).hexdigest(),
        "configuration": receipt["configuration"],
        "second_look": bool(prior),
        "reason": str(force_reason or ""),
        "config": cfg.as_dict(),
    }
    p = Path(cfg.open_log)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    return entry


# ------------------------------------------------------------------ the guard
def _status_series(df, date_col: str, collected_col: str | None, cfg: HoldbackConfig):
    """(status per row, undated per row, dates per row), each computed once per
    distinct (date, collected) pair: the pool has 600k rows but few distinct dates."""
    import pandas as pd
    dates = df[date_col].astype(object).where(df[date_col].notna(), None)
    if collected_col and collected_col in df.columns:
        col = df[collected_col].astype(object).where(df[collected_col].notna(), None)
    else:
        col = pd.Series([None] * len(df), index=df.index, dtype=object)
    memo: dict = {}
    dmemo: dict = {}
    status, undated, readings = [], [], []
    for d_raw, c_raw in zip(dates, col):
        dk = None if d_raw is None else str(d_raw)
        k = (dk, None if c_raw is None else str(c_raw))
        if k not in memo:
            memo[k] = classify(d_raw, c_raw, cfg)
        if dk not in dmemo:
            dmemo[dk] = tuple(posting_dates(d_raw, cfg))
        status.append(memo[k])
        undated.append(not dmemo[dk])
        readings.append(dmemo[dk])
    return (pd.Series(status, index=df.index, dtype=object),
            pd.Series(undated, index=df.index, dtype=bool), readings)


def _collection_dates(posting_ids: Iterable[str], registry: Path = RAW_REGISTRY) -> dict:
    """The first collection date of each posting, from the raw-batch registry
    (metadata only). Empty when the registry is not on disk."""
    import pandas as pd
    if not Path(registry).is_file():
        return {}
    want = {str(p) for p in posting_ids}
    reg = pd.read_parquet(registry, columns=["source_record_id", "acquisition_timestamp"])
    reg = reg[reg["source_record_id"].astype(str).isin(want)]
    ts = pd.to_datetime(reg["acquisition_timestamp"], utc=True, errors="coerce",
                        format="ISO8601")
    first = ts.groupby(reg["source_record_id"].astype(str)).min()
    return {k: v for k, v in first.items() if not pd.isna(v)}


def guard(df, *, cfg: HoldbackConfig = DEFAULT, where: str = "", id_col: str = "posting_id",
          date_col: str = "date_posted", collected_col: str | None = None,
          collected_lookup: bool = True, window: str | None = None):
    """Drop and count the postings development may not read. Returns (kept, report).

    window=None: a development read. Held-back postings (and, by default, postings
    dated after the window) are dropped and counted, also after the opening, until a
    person releases the window to development (`release_to_development`); from then on
    the report carries a warning. window="held_back": only the held-back postings, and only after the
    opening. window="comparison": only the development postings of the comparison
    window (2026-07-01 to 2026-12-31)."""
    import pandas as pd
    if date_col not in df.columns:
        raise HoldbackRefusal(
            f"refusing: {where or 'this read'} has no {date_col!r} column, so no posting can "
            f"be shown to be outside the held-back window ({cfg.window_start} to "
            f"{cfg.window_end})")
    if id_col not in df.columns:
        raise HoldbackRefusal(f"refusing: {where or 'this read'} has no {id_col!r} column")
    if window not in (None, HELD_BACK, "comparison"):
        raise HoldbackRefusal(f"unknown window {window!r}")
    opened, released = opening(cfg), release(cfg)
    work = df
    ccol = collected_col
    status, undated, readings = _status_series(work, date_col, ccol, cfg)
    undated_rows = status.index[undated.values]
    # undated postings: look their collection date up (metadata only), once
    if len(undated_rows) and collected_lookup and not ccol:
        ids = work.loc[undated_rows, id_col].astype(str)
        firsts = _collection_dates(set(ids))
        if firsts:
            status.loc[undated_rows] = [classify(None, firsts.get(i), cfg) for i in ids]
    # A posting is classified by its rows together: if any row of it is held back,
    # the whole posting is (rows of one posting share one date; this is defensive)
    pids = work[id_col].astype(str)
    rank = {HELD_BACK: 0, GAP: 1, AFTER_WINDOW: 2, DEVELOPMENT: 3}
    per_posting = (pd.DataFrame({"pid": pids, "status": status,
                                 "r": status.map(rank), "undated": undated.values})
                   .sort_values("r", kind="stable").drop_duplicates("pid"))
    status = pids.map(dict(zip(per_posting["pid"], per_posting["status"])))
    counts = per_posting["status"].value_counts().to_dict()
    n_undated = int(per_posting["undated"].sum())

    if window == HELD_BACK:
        if not opened:
            raise HoldbackRefusal(f"refusing: the held-back window ({cfg.window_start} to "
                                  f"{cfg.window_end}) has not been opened")
        keep = status == HELD_BACK
    elif window == "comparison":
        cs, ce = date.fromisoformat(cfg.comparison_start), date.fromisoformat(cfg.comparison_end)
        in_cmp = [bool(r) and all(cs <= d <= ce for d in r) for r in readings]
        keep = (status == DEVELOPMENT) & pd.Series(in_cmp, index=work.index)
    elif not cfg.guard_enabled or released:
        keep = pd.Series(True, index=work.index)
    else:
        drop = {HELD_BACK, GAP} | ({AFTER_WINDOW} if cfg.drop_after_window else set())
        keep = ~status.isin(drop)
    kept = work[keep.values]
    kept_ids = set(kept[id_col].astype(str))
    withheld = per_posting[~per_posting["pid"].isin(kept_ids)]
    report = {
        "version": cfg.version, "where": where, "window": [cfg.window_start, cfg.window_end],
        "read": window or "development",
        "guard_enabled": cfg.guard_enabled, "opened": bool(opened),
        "opening_id": opened.get("opening_id") if opened else None,
        "released_to_development": bool(released),
        "n_postings_read": int(len(per_posting)),
        "n_postings_kept": int(len(kept_ids)),
        "n_postings_withheld": int(len(withheld)),
        "withheld_by_status": {k: int(v) for k, v in
                               withheld["status"].value_counts().to_dict().items()},
        "status_counts": {k: int(v) for k, v in counts.items()},
        "n_undated_postings": n_undated,
        "n_rows_read": int(len(work)), "n_rows_kept": int(len(kept)),
    }
    if not cfg.guard_enabled and window is None:
        report["warning"] = ("the hold-back guard is OFF: postings of the held-back window "
                             "may have been read")
    elif released and window is None and counts.get(HELD_BACK):
        report["warning"] = (f"{counts[HELD_BACK]} postings of the held-back window were read: it "
                             f"was released to development on {released['released_utc']} by "
                             f"{released['released_by']}; nothing tuned on them is validated by it")
    return kept, report


def read_pool(columns: list[str], *, gs_dir: Path | None = None, file: str = "sentence_pool.parquet",
              cfg: HoldbackConfig = DEFAULT, where: str = "", window: str | None = None,
              report: dict | None = None):
    """Read the sentence pool (or a sample of it) through the guard. The one shared
    place every development reader of posting text goes through. `report`, when
    given, is filled with the guard's counts (for the run report)."""
    import pandas as pd
    path = Path(gs_dir or GS_DIR) / file
    want = list(dict.fromkeys(list(columns) + ["posting_id", "date_posted"]))
    df = pd.read_parquet(path, columns=want)
    kept, rep = guard(df, cfg=cfg, where=where or str(path.name), window=window)
    if report is not None:
        report.update(rep)
    return kept[list(dict.fromkeys(columns))] if columns else kept


# ------------------------------------------------------------------ CLI
def status(cfg: HoldbackConfig = DEFAULT) -> dict:
    """Counts per status over the files on disk. Counts only: no text, no id."""
    import pandas as pd
    out = {"version": cfg.version, "window": [cfg.window_start, cfg.window_end],
           "opened": is_opened(cfg), "sources": {}}
    pool = GS_DIR / "sentence_pool.parquet"
    if pool.is_file():
        df = pd.read_parquet(pool, columns=["posting_id", "date_posted"]).drop_duplicates(
            "posting_id")
        _, rep = guard(df, cfg=cfg, where="sentence_pool.parquet")
        out["sources"]["sentence_pool"] = {k: rep[k] for k in (
            "n_postings_read", "n_postings_kept", "n_postings_withheld", "withheld_by_status",
            "status_counts", "n_undated_postings")}
    keys = GS_DIR / "posting_keys.parquet"
    if keys.is_file():
        df = pd.read_parquet(keys, columns=["posting_id", "date_posted_utc"])
        _, rep = guard(df, cfg=cfg, where="posting_keys.parquet", date_col="date_posted_utc")
        out["sources"]["posting_keys"] = {k: rep[k] for k in (
            "n_postings_read", "n_postings_kept", "n_postings_withheld", "withheld_by_status",
            "status_counts", "n_undated_postings")}
    if RAW_REGISTRY.is_file():
        df = pd.read_parquet(RAW_REGISTRY, columns=["source_record_id", "date_posted",
                                                    "acquisition_timestamp"])
        df = df.sort_values("acquisition_timestamp", kind="stable").drop_duplicates(
            "source_record_id")
        _, rep = guard(df, cfg=cfg, where="corpus_raw/registry.parquet",
                       id_col="source_record_id", collected_col="acquisition_timestamp")
        out["sources"]["raw_registry_first_sighting"] = {k: rep[k] for k in (
            "n_postings_read", "n_postings_kept", "n_postings_withheld", "withheld_by_status",
            "status_counts", "n_undated_postings")}
    return out


def main(argv=None) -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="how many postings each source would withhold (counts only)")
    o = sub.add_parser("open", help="the single opening (July 2027)")
    o.add_argument("--receipt", required=True)
    o.add_argument("--force-reason", default="")
    o.add_argument("--opened-by", default="")
    r = sub.add_parser("release", help="after the opening: let development read the window")
    r.add_argument("--reason", required=True)
    r.add_argument("--by", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "status":
            print(json.dumps(status(), indent=2, ensure_ascii=False))
        elif args.cmd == "release":
            print(json.dumps(release_to_development(args.reason, args.by), indent=2,
                             ensure_ascii=False))
        else:
            e = open_once(args.receipt, force_reason=args.force_reason,
                          opened_by=args.opened_by)
            print(json.dumps({k: e[k] for k in ("opening_id", "opened_utc", "window",
                                                "second_look")}, indent=2))
    except HoldbackRefusal as e:
        raise SystemExit(f"REFUSED: {e}") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
