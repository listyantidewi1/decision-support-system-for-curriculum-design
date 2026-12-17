"""Does the trend say more than "the next window is the same as the last one"?

    .venv-ml\\Scripts\\python.exe -m competency.trend_check freeze --temporal <temporal_TT.json> --out <file>
    .venv-ml\\Scripts\\python.exe -m competency.trend_check rehearse --temporal <temporal_TT.json>

The rule is registered in docs/experiments/PREREG_temporal_holdback.md, section "Addition of
2026-12-17" (`trend-check-v1`). A test keeps the values below identical to it.

Two guesses are written down per item from the development windows only, with a checksum,
before the held-back window is opened: the last share (the simplest guess) and the last share
plus the fitted change per window (the trend guess). At the one opening both are compared with
the share that is found. The main figure is the mean absolute error of the trend guess divided
by that of the simplest guess, with an interval from drawing the items again.

The procedure is general; the values (`TrendCheck`) are this study's. This module reads no
posting text and opens nothing: the caller gives it the counts of the held-back window.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

from governance import holdback as HB

RULE_ID = "trend-check-v1"
RULE_STATUS = "REGISTERED 2026-12-17"
REGISTRATION = "docs/experiments/PREREG_temporal_holdback.md"

ADDS, WORSE, UNDECIDED = "trend_adds_information", "trend_worse_than_simplest", "not_decided"


@dataclass(frozen=True)
class TrendCheck:
    min_windows: int = 3                 # development windows that count; fewer = no guess
    resamples: int = 10_000
    seed: int = 20270701
    confidence: float = 0.95
    mean_of_last: int = 3                # the third guess, reported only
    min_postings_in_window: int = HB.MIN_POSTINGS_IN_WINDOW
    last_window: tuple = (HB.COMPARISON_START[:7], HB.COMPARISON_END[:7])


DEFAULT = TrendCheck()


def _clamp(x: float) -> float:
    return min(1.0, max(0.0, x))


def _slope(y: Sequence[float]) -> float:
    n = len(y)
    mx, my = (n - 1) / 2, sum(y) / n
    return sum((i - mx) * (v - my) for i, v in enumerate(y)) / sum((i - mx) ** 2 for i in range(n))


def guess(shares: Sequence[float], cfg: TrendCheck = DEFAULT, direction: str = "") -> dict:
    """The guesses for the window after `shares` (oldest first)."""
    if len(shares) < cfg.min_windows:
        raise ValueError(f"{len(shares)} development windows; {cfg.min_windows} are needed")
    last = float(shares[-1])
    tail = list(shares)[-cfg.mean_of_last:]
    return {"last": last, "trend": _clamp(last + _slope(shares)), "mean": sum(tail) / len(tail),
            "direction": direction}


def _checksum(body: Mapping) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


def freeze(temporal: Mapping, out_file: Path | str, cfg: TrendCheck = DEFAULT,
           holdback: HB.HoldbackConfig = HB.DEFAULT) -> dict:
    """Write the guesses down from a finished `competency.temporal` result. Refused after the
    opening, over an existing file, and when the last window is not the registered one."""
    if HB.is_opened(holdback):
        raise HB.HoldbackRefusal("the held-back window is open: a guess written now is no guess")
    out_file = Path(out_file)
    if out_file.exists():
        raise FileExistsError(f"{out_file} exists; frozen guesses are not overwritten")
    used = [w for w in temporal["windows"] if w["included"]]
    if not used or (used[-1]["start"], used[-1]["end"]) != tuple(cfg.last_window):
        raise ValueError(f"the last development window must be {cfg.last_window}")
    body = {"rule": RULE_ID, "config": json.loads(json.dumps(asdict(cfg))),
            "evidence_source": temporal.get("evidence_source", ""),
            "temporal_config": temporal["config"],
            "windows": [[w["start"], w["end"], w["n_postings"]] for w in used],
            "items": {r["item"]: guess(r["shares"], cfg, r["direction"]) for r in temporal["items"]}}
    out = {**body, "sha256": _checksum(body)}
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def read_frozen(path: Path | str) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("sha256") != _checksum({k: v for k, v in d.items() if k != "sha256"}):
        raise ValueError(f"{path}: the guesses do not match their checksum")
    return d


def _ratio(a: Sequence[float], b: Sequence[float]) -> float | None:
    return sum(a) / sum(b) if sum(b) > 0 else None


def compare(guesses: Mapping[str, Mapping], found: Mapping[str, float], n_postings: int,
            cfg: TrendCheck = DEFAULT) -> dict:
    """`found[item]` = the item's share of the held-back window's postings. An item with a
    guess that `found` does not list was not seen there: its share is 0."""
    items = sorted(guesses)
    if not items:
        raise ValueError("no item has a guess")
    truth = [float(found.get(i, 0.0)) for i in items]
    err = {k: [abs(guesses[i][k] - t) for i, t in zip(items, truth)]
           for k in ("last", "trend", "mean")}
    ratio = _ratio(err["trend"], err["last"])
    rng, draws, n = random.Random(cfg.seed), [], len(items)
    for _ in range(cfg.resamples):
        pick = rng.choices(range(n), k=n)
        r = _ratio([err["trend"][k] for k in pick], [err["last"][k] for k in pick])
        if r is not None:
            draws.append(r)
    draws.sort()
    lo = hi = None
    if draws:
        tail = (1 - cfg.confidence) / 2
        lo = draws[math.floor(tail * (len(draws) - 1))]
        hi = draws[math.ceil((1 - tail) * (len(draws) - 1))]
    verdict = (UNDECIDED if lo is None else ADDS if hi < 1 else WORSE if lo > 1 else UNDECIDED)

    def moved(sign: int, chosen) -> dict:
        hit = sum(1 for i, t in zip(items, truth)
                  if i in chosen and (t - guesses[i]["last"]) * sign > 0)
        return {"n": len(chosen), "moved_that_way": hit,
                "share": hit / len(chosen) if chosen else None}

    every = set(items)
    return {"rule": RULE_ID, "n_items": n, "n_postings": n_postings,
            "exploratory": n_postings < cfg.min_postings_in_window,
            "mean_abs_error": {k: sum(v) / n for k, v in err.items()},
            "ratio_trend_to_simplest": ratio, "interval": [lo, hi], "verdict": verdict,
            "ratio_mean_to_simplest": _ratio(err["mean"], err["last"]),
            "direction": {
                "naik": moved(1, {i for i in items if guesses[i]["direction"] == "naik"}),
                "all_items_up": moved(1, every),
                "turun": moved(-1, {i for i in items if guesses[i]["direction"] == "turun"}),
                "all_items_down": moved(-1, every)}}


def rehearse(temporal: Mapping, cfg: TrendCheck = DEFAULT) -> dict:
    """The same comparison one window back, on development data: the last development window
    plays the held-back one. Not the registered test, and never its result. An item is taken
    when it was analysed at all, so items that became frequent only in the last window are in."""
    cut = float(temporal["config"].get("direction_cut", 0.05))
    used = [w for w in temporal["windows"] if w["included"]]
    guesses, found = {}, {}
    for r in temporal["items"]:
        past = r["shares"][:-1]
        mean = sum(past) / len(past)
        rel = _slope(past) / mean if mean > 0 else 0.0
        guesses[r["item"]] = guess(past, cfg, "naik" if rel > cut else "turun" if rel < -cut else "datar")
        found[r["item"]] = r["shares"][-1]
    return {"notice": "REHEARSAL on development windows; not the registered test",
            "window_guessed": [used[-1]["start"], used[-1]["end"]],
            **compare(guesses, found, used[-1]["n_postings"], cfg)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--temporal", required=True)
    f.add_argument("--out", required=True)
    r = sub.add_parser("rehearse")
    r.add_argument("--temporal", required=True)
    args = ap.parse_args(argv)
    temporal = json.loads(Path(args.temporal).read_text(encoding="utf-8"))
    if args.cmd == "freeze":
        d = freeze(temporal, args.out)
        print(f"{len(d['items'])} items, sha256 {d['sha256']}")
    else:
        print(json.dumps(rehearse(temporal), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
