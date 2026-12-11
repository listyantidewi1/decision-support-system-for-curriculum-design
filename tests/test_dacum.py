"""Tests for competency/dacum.py (the DACUM chart, "dacum-chart-v2").

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_dacum.py

Everything is invented (tests/fixtures/review_run.py); no file under DATA/ is read.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import random
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from competency import WORKING_STATUSES                                       # noqa: E402
from competency import dacum as DC                                            # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "review_run", PROJECT_ROOT / "tests" / "fixtures" / "review_run.py")
FX = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FX)


def _chart(cfg=None, parts=None):
    p = parts or FX.build_parts()
    return DC.build(p["comps"], p["groups"], p["formulated"], p["by_stratum"], cfg, p["report"])


def _tasks(chart):
    if chart["okupasi"] is not None:
        return [t for o in chart["okupasi"] for d in o["duty_areas"] for t in d["tasks"]]
    return [t for d in chart["duty_areas"] for t in d["tasks"]]


def test_every_working_competency_is_one_task_exactly_once():
    p = FX.build_parts()
    chart = _chart(parts=p)
    ids = [t["competency_id"] for t in _tasks(chart)]
    working = sorted(c["competency_id"] for c in p["comps"]
                     if c["contract"]["status"] in WORKING_STATUSES)
    assert sorted(ids) == working and len(ids) == len(set(ids)) == 4
    assert chart["counts"]["n_tasks"] == 4 and chart["counts"]["n_duty_areas"] == 3
    # a family is one duty area; its tasks run by cognitive level
    web = next(d for o in chart["okupasi"] for d in o["duty_areas"]
               if d["family_id"] == "cluster_h0001")
    assert [t["level_code"] for t in web["tasks"]] == ["C3", "C6"]


def test_a_task_is_the_written_statement_verbatim_or_the_rule_statement_marked():
    p = FX.build_parts()
    by = {t["competency_id"]: t for t in _tasks(_chart(parts=p))}
    t = by["comp-cluster_h0001@C3"]
    assert t["text"] == "Mengembangkan aplikasi web" and t["text_source"] == "ditulis"
    t = by["comp-cluster_h0002@C4"]
    assert t["text"] == "Build data pipelines" and t["text_source"] == "belum_ditulis"
    assert _chart(parts=p)["counts"]["n_tasks_not_written"] == 2


def test_no_tool_word_in_a_duty_name_and_a_task_that_names_its_tool_is_marked():
    chart = _chart()
    tools = {"laravel", "php", "airflow", "net", ".net", "c#"}
    for o in chart["okupasi"]:
        for d in o["duty_areas"]:
            assert not set(d["name"].lower().split()) & tools, d["name"]
    by = {t["competency_id"]: t for t in _tasks(chart)}
    # the chain's frozen output is kept verbatim and marked, never rewritten here
    assert by["comp-cluster_h0001@C6"]["text"] == "Membangun aplikasi web dengan Laravel"
    assert by["comp-cluster_h0001@C6"]["names_a_tool"] == ["Laravel"]
    assert by["comp-cluster_h0001@C3"]["names_a_tool"] == []
    # ".NET" is found where the upstream text lost its dot, in a rule statement too
    assert by["comp-cluster_h0006@C3"]["text"] == "Maintain NET applications"
    assert by["comp-cluster_h0006@C3"]["names_a_tool"] == [".NET"]
    n = chart["counts"]
    assert n["n_tasks_whose_statement_names_a_tool"] == 2
    assert n["n_written_statements_naming_a_tool"] == 1 and n["n_rule_statements_naming_a_tool"] == 1
    dotnet = next(d for o in chart["okupasi"] for d in o["duty_areas"]
                  if d["family_id"] == "cluster_h0006")
    assert dotnet["name"] == "applications"
    # the name of a duty comes from its object, with tool words taken out
    assert DC.strip_tools("Laravel web applications with PHP", ["Laravel", "PHP"]) == \
        "web applications"
    assert DC.strip_tools("NET Core services", [".NET Core"]) == "services"
    assert DC.term_forms(".NET") == [".NET", "NET"]
    assert DC.term_forms("C#") == ["C#"] and DC.term_forms("C++") == ["C++"]   # never bare "C"
    assert DC.term_forms("Amazon Web Services (AWS)") == ["Amazon Web Services (AWS)",
                                                           "Amazon Web Services", "AWS"]
    assert DC._has_term("Develop NET applications", ".NET")
    assert not DC._has_term("Develop a C3-level network", "C#")
    assert not DC._has_term("Use the internet", ".NET")


def test_kkni_never_orders_or_places_anything():
    p = FX.build_parts()
    base = _chart(parts=p)
    shuffled = copy.deepcopy(p)
    rng = random.Random(7)
    for c in shuffled["comps"]:
        c["kkni"] = {"level": rng.choice([1, 2, 3, 6, 9]), "confident": c["kkni"]["confident"]}
    other = _chart(parts=shuffled)

    def strip(chart):
        chart = json.loads(json.dumps(chart))
        for t in _tasks(chart) + (chart["general_duties"] or []):
            t.pop("kkni")
        return chart
    assert strip(base) == strip(other)


def test_okupasi_are_labelled_official_or_community_and_a_family_sits_under_its_largest():
    chart = _chart()
    by = {o["okupasi"]: o for o in chart["okupasi"]}
    assert by["Programmer"]["label"] == "resmi"
    assert by["Data Engineer"]["label"] == "komunitas"
    # the web family's tasks point to Programmer (30 postings) and Web Developer (12)
    web = by["Programmer"]["duty_areas"][0]
    assert web["family_id"] == "cluster_h0001" and web["also_under"] == ["Web Developer"]
    assert by["Web Developer"]["duty_areas"] == [] and by["Web Developer"]["also"] == \
        ["cluster_h0001"] and by["Web Developer"]["label"] == "komunitas"
    assert chart["counts"]["n_okupasi"] == 2 and chart["counts"]["n_okupasi_named_by_tasks"] == 3


def test_country_figures_are_copied_from_by_stratum():
    p = FX.build_parts()
    for t in _tasks(_chart(parts=p)):
        assert t["by_stratum"] == p["by_stratum"]["competencies"][t["competency_id"]]


def test_general_duties_are_listed_apart_and_never_as_tasks():
    chart = _chart()
    general = [t["competency_id"] for t in chart["general_duties"]]
    assert general == ["comp-cluster_h0004@C3"]
    assert "comp-cluster_h0004@C3" not in {t["competency_id"] for t in _tasks(chart)}


def test_a_working_task_marked_too_general_is_a_task_once_and_never_a_held_back_duty():
    chart = _chart()
    tasks = [t["competency_id"] for t in _tasks(chart)]
    general = [t["competency_id"] for t in chart["general_duties"]]
    assert "comp-cluster_h0006@C3" in tasks and "comp-cluster_h0006@C3" not in general
    # no competency is listed twice anywhere on the chart
    every = tasks + general
    assert len(every) == len(set(every))
    # its mark is kept for the local key only
    assert chart["working_marked_too_general"] == ["comp-cluster_h0006@C3"]
    assert chart["counts"]["n_working_marked_too_general"] == 1
    # with every competency shown, a held-back general duty is a task and not listed again
    everyone = _chart(DC.DacumConfig(statuses=None))
    ids = [t["competency_id"] for t in _tasks(everyone)] + \
        [t["competency_id"] for t in everyone["general_duties"]]
    assert len(ids) == len(set(ids)) == 6


def test_each_switch_gives_the_plainer_layout():
    flat = _chart(DC.DacumConfig(duty_level="family"))
    assert flat["okupasi"] is None and len(flat["duty_areas"]) == 3
    assert sorted(t["competency_id"] for t in _tasks(flat)) == \
        sorted(t["competency_id"] for t in _tasks(_chart()))
    everyone = _chart(DC.DacumConfig(statuses=None))
    assert len(_tasks(everyone)) == 6
    assert _chart(DC.DacumConfig(include_general_duties=False))["general_duties"] is None
    try:
        _chart(DC.DacumConfig(duty_level="sector"))
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown duty level must be refused")


def test_the_side_file_is_written_beside_the_run_and_read_back():
    paths = FX.make_run(Path(tempfile.mkdtemp(prefix="dacum_")), write_side_files=False)
    chart = DC.write(paths["run"])
    assert (paths["run"] / DC.FILE_NAME).is_file() and chart["run"] == FX.RUN_NAME
    assert DC.load(paths["run"])["counts"] == json.loads(json.dumps(chart["counts"]))
    assert chart["notice"].startswith("DRAF")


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
