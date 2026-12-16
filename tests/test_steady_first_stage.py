"""Tests for the steady first stage of the grouping (`GroupingConfig.steady_first_stage`,
`ClusteringConfig.leftover_as_single_families`; EXP-073): what the density clustering
leaves over becomes families of one phrase, nothing is cut by a count, and the old first
stage is still there with the switch off. The phrases and postings are invented and the
embedder is replaced by fixed vectors, so no model is loaded.

Run:  .venv-ml\\Scripts\\python.exe tests\\test_steady_first_stage.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clustering import ClusteringConfig                                     # noqa: E402
from clustering import skill_clusterer as SC                                # noqa: E402
from competency import grouping as G                                        # noqa: E402
from competency import stability as ST                                      # noqa: E402
from competency.evidence import Evidence                                    # noqa: E402

THEMES = {"rest": ["build rest interfaces", "develop rest interfaces", "design rest interfaces",
                   "implement rest interfaces"],
          "tests": ["write unit checks", "create unit checks", "maintain unit checks",
                    "run unit checks"],
          "data": ["build data flows", "develop data flows", "operate data flows",
                   "monitor data flows"]}
ALONE = ["configure firewalls", "draw wiring plans", "tune radio links", "print circuit boards"]


def _vectors() -> dict[str, np.ndarray]:
    """Three tight themes on three axes, four phrases on axes of their own."""
    vec: dict[str, np.ndarray] = {}
    for t, phrases in enumerate(THEMES.values()):
        for j, text in enumerate(phrases):
            v = np.zeros(16)
            v[t] = 1.0
            v[8 + j] = 0.05                                  # a little spread inside a theme
            vec[text] = v / np.linalg.norm(v)
    for a, text in enumerate(ALONE):
        v = np.zeros(16)
        v[3 + a] = 1.0
        vec[text] = v
    return vec


def _items(leave_out: str | None = None):
    items = []
    for n, text in enumerate([p for ps in THEMES.values() for p in ps] + ALONE):
        if text == leave_out:
            continue
        for posting in range(3):
            sid = f"u-{n * 10 + posting:016x}#000"
            items.append(G._Skill(Evidence(f"{sid}:0-5:SH", sid, sid.split("#")[0], "SH", 0, 5,
                                           text, text, 1.0, "E0", text), "hard"))
    return items


def _cluster(steady: bool, leave_out: str | None = None):
    vec, real = _vectors(), SC._embed_texts
    SC._embed_texts = lambda texts, config, prefixes=None: np.array(
        [vec[t] for t in texts], dtype=np.float32)
    try:
        return G._default_clusterer(_items(leave_out), G.GroupingConfig(steady_first_stage=steady))
    finally:
        SC._embed_texts = real


def _families(clusters) -> set[frozenset]:
    return {frozenset(i.text for i in c.items) for c in clusters}


def test_the_old_first_stage_is_unchanged_with_the_switch_off():
    assert ClusteringConfig().leftover_as_single_families is False
    clusters, report = _cluster(steady=False)
    assert report["first_stage"]["steady"] is False
    assert "single_phrase" not in report["first_stage"]["n_families_by_method"]
    assert not any(c.method == "single_phrase" for c in clusters)
    assert {frozenset(p) for p in THEMES.values()} <= _families(clusters)


def test_a_leftover_phrase_becomes_a_family_of_its_own():
    clusters, report = _cluster(steady=True)
    assert report["first_stage"] == {"steady": True, "n_families_by_method": {
        "hdbscan": 3, "single_phrase": 4}}
    assert _families(clusters) == ({frozenset(p) for p in THEMES.values()}
                                   | {frozenset([a]) for a in ALONE})
    singles = [c for c in clusters if c.method == "single_phrase"]
    assert all(len(c.items) == 3 for c in singles)           # the phrase's three postings
    assert len({c.id for c in clusters}) == len(clusters)


def test_a_single_family_takes_the_typical_cohesion_of_the_found_families():
    clusters, _report = _cluster(steady=True)
    found = sorted(c.cohesion_score for c in clusters if c.method == "hdbscan")
    assert all(0.9 < x < 1.0 for x in found)
    for c in clusters:
        if c.method == "single_phrase":
            assert abs(c.cohesion_score - found[1]) < 1e-9   # the median of the three


def test_leaving_one_phrase_out_changes_no_other_family():
    whole = _families(_cluster(steady=True)[0])
    for gone in (ALONE[0], ALONE[3]):
        rest = _families(_cluster(steady=True, leave_out=gone)[0])
        assert rest == whole - {frozenset([gone])}


def test_the_stability_check_reads_the_first_stage_of_its_base_run():
    old = {"grouping": {"clusterer": {"n_items_input": 5}}}          # a run from before EXP-073
    new = {"grouping": {"clusterer": {"first_stage": {"steady": True}}}}
    assert ST.first_stage_of(old) is False and ST.first_stage_of({}) is False
    assert ST.first_stage_of(new) is True
    assert ST.grouping_of(new).steady_first_stage is True
    assert ST.grouping_of(old).steady_first_stage is False
    assert ST.grouping_of(old, steady=True).steady_first_stage is True
    cfg = ST.grouping_of(new)
    assert (cfg.core_min_postings, cfg.merge_threshold) == (ST.CORE_MIN_POSTINGS, 0.90)


def test_a_run_names_the_version_it_ran_with():
    import dataclasses
    old, new = G.GroupingConfig(), G.GroupingConfig(steady_first_stage=True)
    assert G.version_of(old) == G.GROUPING_VERSION == "grouping-v2.4"
    assert G.version_of(new) == G.GROUPING_VERSION_STEADY == "grouping-v2.5"
    off = {s: False for s in G._SWITCHES}
    assert G.version_of(dataclasses.replace(old, **off)) == G.GROUPING_V1
    assert G.version_of(dataclasses.replace(new, **off)) == "grouping-v1+steady-first-stage"


def test_the_steady_stage_is_off_in_code_and_a_run_names_it_on_its_command():
    # the researcher decided on 2026-12-13 that the next full run uses the steady stage.
    # It stays off in code all the same: a run takes it by its flag and reports it, so
    # every run up to v20 is still reproduced by the plain command
    assert G.GroupingConfig().steady_first_stage is False
    assert ClusteringConfig().leftover_as_single_families is False
    source = (PROJECT_ROOT / "competency" / "pipeline.py").read_text(encoding="utf-8")
    assert '"--steady-first-stage", action="store_true"' in source
    assert "steady_first_stage=args.steady_first_stage" in source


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
