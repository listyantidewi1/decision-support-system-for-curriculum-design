"""Tests for the registered minimum stability (`competency/stability_gate.py`,
`minimum-stability-v1`, docs/experiments/PREREG_minimum_stability.md). The measures are
invented; no run is read.

Run:  .venv-ml\\Scripts\\python.exe tests\\test_stability_gate.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from competency import stability_gate as SG                                 # noqa: E402

PREREG = PROJECT_ROOT / "docs" / "experiments" / "PREREG_minimum_stability.md"


def _draw(seed, j25=0.9, j50=0.9, j100=0.9, kind="postings", share=0.01):
    top = {"10": {"shared": 9, "jaccard": 0.82}, "25": {"shared": 0, "jaccard": j25},
           "50": {"shared": 0, "jaccard": j50}, "100": {"shared": 0, "jaccard": j100}}
    return {"base_run": "run_x", "config": {"kind": kind, "share": share, "seed": seed},
            "list": {"top_k": top, "kept": 0.95, "demand_kept": 0.97}}


def _self_check(identical=True):
    return {"base_run": "run_x", "config": {"kind": "none", "share": 0.0, "seed": 1},
            "self_check": {"n": [5, 5], "n_same": 5 if identical else 4, "identical": identical}}


def _series(**kw):
    return [_self_check()] + [_draw(s, **kw) for s in range(1, 11)]


def test_the_code_and_the_registration_say_the_same():
    doc = PREREG.read_text(encoding="utf-8")
    rule = SG.MinimumStability()
    assert f"`{SG.RULE_ID}`" in doc
    assert SG.RULE_STATUS.split()[0] == "REGISTERED" and f"**Status: {SG.RULE_STATUS}.**" in doc
    assert "| Share of postings left out | 1% |" in doc
    assert (rule.kind, rule.share) == ("postings", 0.01)
    assert "| Number of draws | 10 (seeds 1 to 10) |" in doc and rule.seeds == tuple(range(1, 11))
    assert "| K | 25, 50 and 100 |" in doc and rule.ks == (25, 50, 100)
    assert "| Minimum, mean over the draws | Jaccard >= 0.75 at each K |" in doc
    assert "| Minimum, any single draw | Jaccard >= 0.60 at each K |" in doc
    assert (rule.min_mean_jaccard, rule.min_draw_jaccard) == (0.75, 0.60)


def test_a_series_above_both_lines_is_met():
    v = SG.judge(_series())
    assert v["verdict"] == SG.MET and v["reasons"] == []
    assert [r["k"] for r in v["rows"]] == [25, 50, 100]
    assert v["reported_beside"]["top_10_jaccard_mean"] == 0.82


def test_a_low_mean_at_one_k_is_not_met():
    v = SG.judge(_series(j50=0.74))
    assert v["verdict"] == SG.NOT_MET
    assert any("top 50" in r and "mean" in r for r in v["reasons"])


def test_one_draw_under_the_floor_is_not_met_even_with_a_high_mean():
    ms = _series()
    ms[3] = _draw(3, j100=0.59)
    v = SG.judge(ms)
    assert v["verdict"] == SG.NOT_MET
    row = next(r for r in v["rows"] if r["k"] == 100)
    assert row["mean_met"] is True and row["every_draw_met"] is False


def test_the_lines_themselves_pass():
    assert SG.judge(_series(j25=0.75, j50=0.75, j100=0.75))["verdict"] == SG.MET
    ms = _series()
    ms[1] = _draw(1, j25=0.60)
    assert SG.judge(ms)["verdict"] == SG.MET


def test_nothing_is_read_without_the_self_check_or_with_a_draw_missing():
    no_check = [_draw(s) for s in range(1, 11)]
    assert SG.judge(no_check)["verdict"] == SG.NOT_READY
    failed = [_self_check(identical=False)] + [_draw(s) for s in range(1, 11)]
    v = SG.judge(failed)
    assert v["verdict"] == SG.NOT_READY and "rows" not in v
    nine = [_self_check()] + [_draw(s) for s in range(1, 10)]
    v = SG.judge(nine)
    assert v["verdict"] == SG.NOT_READY and "seeds [10]" in v["reasons"][0]


def test_draws_of_another_kind_or_share_do_not_count():
    other = [_self_check()] + [_draw(s, kind="units") for s in range(1, 11)]
    assert SG.judge(other)["verdict"] == SG.NOT_READY
    other = [_self_check()] + [_draw(s, share=0.05) for s in range(1, 11)]
    assert SG.judge(other)["verdict"] == SG.NOT_READY


def test_the_gate_never_sets_the_study_fact():
    # MET says the researcher MAY set the fact; the module must not do it for her
    source = (PROJECT_ROOT / "competency" / "stability_gate.py").read_text(encoding="utf-8")
    code = re.sub(r'""".*?"""', "", source, flags=re.S)
    code = "\n".join(line.split("#")[0] for line in code.splitlines())
    for word in ("StudyFacts", "stability_validated =", "stability_validated=", "facts="):
        assert word not in code, word
    assert "never sets" in SG.judge(_series())["note"]


def _run_standalone() -> int:
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS {name}")
        except Exception as exc:                                            # noqa: BLE001
            failed.append(name)
            print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed"
          + (f", {len(failed)} FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
