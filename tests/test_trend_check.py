"""Tests for competency.trend_check (trend-check-v1). Standalone runner, no pytest:

    .venv-ml\\Scripts\\python.exe tests\\test_trend_check.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from competency import trend_check as T                                     # noqa: E402
from governance import holdback as HB                                       # noqa: E402

FAST = replace(T.DEFAULT, resamples=500)


def _raises(exc, fn):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"{exc.__name__} expected")


def _temporal(items, last=("2026-07", "2026-12")):
    return {"config": {"direction_cut": 0.05}, "evidence_source": "invented",
            "windows": [{"start": s, "end": e, "n_postings": 1000, "included": True} for s, e in
                        (("2025-07", "2025-12"), ("2026-01", "2026-06"), last)],
            "items": [{"item": k, "shares": v, "direction": "naik"} for k, v in items.items()]}


def _closed(d):
    return replace(HB.DEFAULT, open_log=Path(d) / "open_log.jsonl")


def test_the_guesses_are_the_last_share_and_the_last_share_plus_the_fitted_change():
    g = T.guess([0.10, 0.12, 0.14])
    assert abs(g["last"] - 0.14) < 1e-12 and abs(g["trend"] - 0.16) < 1e-12
    assert abs(g["mean"] - 0.12) < 1e-12
    assert T.guess([0.2, 0.1, 0.0])["trend"] == 0.0
    assert T.guess([0.6, 0.8, 1.0])["trend"] == 1.0
    _raises(ValueError, lambda: T.guess([0.1, 0.2]))


def test_a_trend_that_goes_on_is_found_and_one_that_turns_is_found_too():
    base = {f"t{k}": [0.01 * k, 0.01 * k + 0.02, 0.01 * k + 0.04] for k in range(1, 31)}
    g = {i: T.guess(v, direction="naik") for i, v in base.items()}
    on = T.compare(g, {i: v[-1] + 0.02 for i, v in base.items()}, 1000, FAST)
    assert on["verdict"] == T.ADDS and on["ratio_trend_to_simplest"] < 0.01
    assert on["direction"]["naik"]["share"] == 1.0
    back = T.compare(g, {i: v[-1] - 0.02 for i, v in base.items()}, 1000, FAST)
    assert back["verdict"] == T.WORSE and abs(back["ratio_trend_to_simplest"] - 2) < 1e-9


def test_mixed_items_are_not_decided_and_an_item_not_seen_counts_as_zero():
    g = {f"t{k}": T.guess([0.02, 0.04, 0.06]) for k in range(20)}
    found = {f"t{k}": 0.06 + (0.02 if k % 2 else -0.02) for k in range(20)}
    assert T.compare(g, found, 1000, FAST)["verdict"] == T.UNDECIDED
    one = T.compare({"a": T.guess([0.02, 0.04, 0.06])}, {}, 1000, FAST)
    assert abs(one["mean_abs_error"]["last"] - 0.06) < 1e-12


def test_a_perfect_simplest_guess_gives_no_ratio_and_a_small_window_is_exploratory():
    g = {"a": T.guess([0.1, 0.1, 0.1])}
    r = T.compare(g, {"a": 0.1}, 199, FAST)
    assert r["ratio_trend_to_simplest"] is None and r["verdict"] == T.UNDECIDED
    assert r["exploratory"] and not T.compare(g, {"a": 0.1}, 200, FAST)["exploratory"]


def test_the_result_is_the_same_twice():
    g = {f"t{k}": T.guess([0.01 * k, 0.02, 0.03]) for k in range(1, 15)}
    f = {f"t{k}": 0.002 * k for k in range(1, 15)}
    assert T.compare(g, f, 500, FAST) == T.compare(g, f, 500, FAST)


def test_frozen_guesses_are_checked_kept_and_refused_after_the_opening():
    with tempfile.TemporaryDirectory() as d:
        hb, out = _closed(d), Path(d) / "g.json"
        T.freeze(_temporal({"a": [0.1, 0.2, 0.3]}), out, holdback=hb)
        assert T.read_frozen(out)["items"]["a"]["last"] == 0.3
        _raises(FileExistsError, lambda: T.freeze(_temporal({"a": [0.1, 0.2, 0.3]}), out, holdback=hb))
        j = json.loads(out.read_text(encoding="utf-8"))
        j["items"]["a"]["trend"] = 0.3
        out.write_text(json.dumps(j), encoding="utf-8")
        _raises(ValueError, lambda: T.read_frozen(out))
        _raises(ValueError, lambda: T.freeze(_temporal({"a": [0.1, 0.2, 0.3]}, ("2027-01", "2027-06")),
                                             Path(d) / "h.json", holdback=hb))
        old = HB.is_opened
        try:
            HB.is_opened = lambda cfg=None: True
            _raises(HB.HoldbackRefusal, lambda: T.freeze(_temporal({"a": [0.1, 0.2, 0.3]}),
                                                         Path(d) / "i.json", holdback=hb))
        finally:
            HB.is_opened = old


def test_the_rehearsal_guesses_the_last_window_from_the_ones_before_it():
    t = _temporal({"a": [0.1, 0.2, 0.3, 0.4], "b": [0.4, 0.3, 0.2, 0.1]})
    r = T.rehearse(t, FAST)
    assert r["mean_abs_error"]["trend"] < 1e-9 and "REHEARSAL" in r["notice"]


def test_the_values_are_those_of_the_registration():
    text = (PROJECT_ROOT / T.REGISTRATION).read_text(encoding="utf-8")
    part = text[text.index("## Addition of 2026-12-17"):text.index("## Approval")]
    c = T.DEFAULT
    for s in (f"`{T.RULE_ID}`", f"{c.resamples:,} draws, seed {c.seed}", "95% interval",
              f"at least {c.min_windows} development windows",
              f"last {('one', 'two', 'three')[c.mean_of_last - 1]} development windows",
              f"Fewer than {c.min_postings_in_window} postings"):
        assert s in part, s
    assert c.confidence == 0.95 and c.last_window == ("2026-07", "2026-12")


def _run_standalone() -> int:
    fns = {n: f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)}
    failed = []
    for name, fn in fns.items():
        try:
            fn()
            print(f"  PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - len(failed)}/{len(fns)} passed"
          + (f", {len(failed)} FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
