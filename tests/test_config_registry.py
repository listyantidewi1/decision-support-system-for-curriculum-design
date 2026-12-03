"""Tests for governance.config_registry — the registry must match the code.

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_config_registry.py

If `test_committed_registry_matches_the_code` fails, a version or threshold was
changed without regenerating the registry:

    .venv-ml\\Scripts\\python.exe -m governance.config_registry
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from governance import config_registry as R                                # noqa: E402

ROWS = R.collect()


def test_committed_registry_matches_the_code():
    assert R.check(), "docs/CONFIG_REGISTRY.md is out of date: regenerate it"


def test_every_entry_has_a_status_a_value_and_an_existing_location():
    assert len(ROWS) >= 50
    for r in ROWS:
        assert r["status"] in (R.REGISTERED, R.DECIDED, R.DESIGN, R.STARTING), r
        assert r["name"] and r["value"] != "", r
        target = PROJECT_ROOT / r["where"]
        assert target.exists(), f"{r['name']}: {r['where']} does not exist"


def test_registered_entries_point_at_a_registration_document():
    registered = [r for r in ROWS if r["status"] == R.REGISTERED]
    assert len(registered) >= 8
    for r in registered:
        assert r["where"].startswith("docs/experiments/"), r
        assert "PREREG" in r["where"] or "split_spec" in r["where"], r


def test_starting_values_are_listed_and_include_the_known_open_ones():
    names = " | ".join(r["name"] for r in ROWS if r["status"] == R.STARTING)
    for known in ("router thresholds", "contract", "coverage thresholds", "verb table",
                  "time analysis settings", "adjudicator model", "KKNI step"):
        assert known in names, known
    doc = R.to_markdown(ROWS)
    assert "## Still to be fixed" in doc and doc.count("**starting value**") >= 10


def test_registry_reads_values_from_the_code_not_from_itself():
    from fivetag import conflict_routing as CR
    from gold_standard import gate
    by = {r["name"]: r["value"] for r in ROWS}
    assert by["pilot gate: go at / stop below"] == f"[{gate.GO_AT}, {gate.STOP_BELOW}]"
    assert str(CR.AUDIT_SAMPLE_N) in by["conflict routing: audit sample size / seed"]
    assert len(by["lexicon v1 (SHA-256)"]) == 64


def test_the_second_official_reference_is_registered_with_its_hashes_and_switches():
    """Spektrum Keahlian + Capaian Pembelajaran (2026-12-03): the reference version, the
    hashes of its two files, whether a person has checked it, and every switch of the audit."""
    from competency import reference as RF
    from competency import reference_coverage as RC
    by = {r["name"]: r for r in ROWS}
    assert by["coverage audit version"]["value"] == "coverage-v2"
    assert by["official reference Spektrum Keahlian + Capaian Pembelajaran: version"][
        "value"] == RF.REFERENCE_VERSION
    hashes = RF.reference_sha256()
    for name, key in (("official reference Spektrum/CP: index file (SHA-256)", RF.INDEX_FILE),
                      ("official reference Spektrum/CP: units file (SHA-256)", RF.UNITS_FILE)):
        assert by[name]["value"] == hashes[key] and len(hashes[key]) == 64
    ref, problems = RF.read()
    assert problems == []
    checked = by["official reference Spektrum/CP: entries checked by a person"]["value"]
    assert f'"verified": {"true" if ref.verified else "false"}' in checked
    # a reference nobody has checked is never registered as settled
    for name in ("official reference Spektrum/CP: index file (SHA-256)",
                 "official reference Spektrum/CP: units file (SHA-256)",
                 "official reference Spektrum/CP: editions"):
        assert by[name]["status"] == (R.DESIGN if ref.verified else R.STARTING), name
        if not ref.verified:
            assert "NOT yet checked by the researcher" in by[name]["note"]
    d = RC.ReferenceCoverageConfig()
    assert by["coverage against Spektrum/CP: version"]["value"] == d.version
    scope = by["coverage against Spektrum/CP: scope"]["value"]
    assert '"4.1.1"' in scope and '"4.1.2"' in scope and '"include_programme_basics": true' in scope
    switches = by["coverage against Spektrum/CP: text compared and unit of matching"]
    for key in ("text_source", "match_on", "use_element_title", "use_element_description",
                "segment_rule"):
        assert f'"{key}"' in switches["value"], key
    assert switches["status"] == R.STARTING
    assert by["coverage against Spektrum/CP thresholds (partial / covered)"]["value"] == (
        f"[{d.partial_at}, {d.covered_at}]")
    view = by["coverage against Spektrum/CP: reference view and delta against the national CP"]
    assert '"delta_against_reference": false' in view["value"]
    # the repairs after the review of 2026-12-03: named, switchable, not yet decided by her
    cap = by["coverage against Spektrum/CP: 'tercakup jelas' and placement only on a part "
             "that states a capability"]
    assert '"capability_rule": true' in cap["value"] and "capability-part-v1" in cap["value"]
    assert cap["status"] == R.STARTING
    upd = by["coverage against Spektrum/CP: uncovered competencies proposed as 'masukan "
             "pembaruan'"]
    assert '"update_input_from": "kandidat_tinjauan"' in upd["value"] and upd["status"] == R.STARTING
    assert '"segment_rule": "segments-v2"' in switches["value"]
    assert '"use_element_title": false' in switches["value"]
    skkni = by["coverage audit: text compared and unit of matching (defaults, as for SKKNI)"]
    assert '"capability_rule": false' in skkni["value"]
    assert '"update_input_from": "working_list"' in skkni["value"]
    # every field of the step's settings is in the registry
    registered = " ".join(r["value"] for r in ROWS if r["name"].startswith("coverage against"))
    import dataclasses
    for f in dataclasses.fields(RC.ReferenceCoverageConfig):
        if f.name in ("embedder_model", "thresholds_status", "top_matches", "version",
                      "covered_at", "partial_at"):
            continue
        assert f'"{f.name}"' in registered, f.name


def _run_standalone() -> int:
    """Plain-python runner (the repo has no pytest). Pytest-compatible too."""
    fns = {n: f for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)}
    passed, failed = 0, []
    for name, fn in fns.items():
        try:
            fn()
            passed += 1
            print(f"  PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(fns)} passed"
          + (f", {len(failed)} FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
