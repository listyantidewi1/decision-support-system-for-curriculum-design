"""Tests for the corpus filter tabel-3.9-v1.1 and the hold-back guard of the theme audit.

    .venv-ml\\Scripts\\python.exe tests\\test_rules_v1_1.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd                                                        # noqa: E402

from governance import rules as R                                          # noqa: E402

OLD, NEW = R.load_rules("tabel_3_9_v1.json"), R.load_rules("tabel_3_9_v1_1.json")
SOFTWARE = ("Develop software and write code in Python. Build a REST API, use Git, SQL database, "
            "JavaScript and unit testing. ") * 3
OTHER = ("Find new clients, visit customers, prepare sales reports and check the kitchen. ") * 4


def _status(title, text, rules):
    row = pd.DataFrame([{"title": title, "description": text, "source_record_id": "1",
                         "job_url": "https://example.org/1", "site": "x", "company": "c",
                         "location": "l", "country_iso": "ID", "date_posted": "2026-11-01",
                         "acquisition_timestamp": "2026-11-02T00:00:00Z", "batch_id": "b"}])
    return R.apply_rules(row, rules).iloc[0]["domain_status"]


def test_a_weak_title_without_software_work_is_left_out():
    for title in ("Business Developer", "Quality Assurance (F&B)"):
        assert _status(title, OTHER, OLD) == "include_title", title
        assert _status(title, OTHER, NEW) == "exclude_boundary", title


def test_a_weak_title_with_software_work_stays_by_its_description():
    for title in ("Business Developer", "Quality Assurance"):
        assert _status(title, SOFTWARE, NEW) == "include_boundary", title


def test_a_title_that_names_software_work_is_not_weak():
    for title in ("Web Developer", "Software Developer", "Backend Developer", "Programmer"):
        assert _status(title, OTHER, NEW) == _status(title, OTHER, OLD) == "include_title", title


def test_the_old_rules_are_unchanged_and_the_new_ones_are_the_default():
    assert R.DEFAULT_RULES == "tabel_3_9_v1_1.json"
    assert OLD["config_version"] == "tabel-3.9-v1.0" and "weak_title_patterns" not in OLD["domain"]
    assert NEW["period"] == OLD["period"] and NEW["coverage_gate"] == OLD["coverage_gate"]


def test_texts_in_another_script_are_not_one_posting():
    a, b = "พัฒนาเว็บ React", "ทดสอบระบบ React"
    assert R.normalized_text_hash(a) == R.normalized_text_hash(b)
    assert R.normalized_text_hash(a, True) != R.normalized_text_hash(b, True)
    assert R.normalized_text_hash("Build, APIs!", True) == R.normalized_text_hash("build apis", True)
    assert NEW["duplication"]["letters_of_every_script"] is True
    assert "letters_of_every_script" not in OLD["duplication"]


def test_the_theme_audit_reads_the_pool_through_the_holdback_guard():
    src = (ROOT / "competency" / "themes.py").read_text(encoding="utf-8")
    assert "HB.read_pool(" in src and "read_parquet(Path(gs_dir)" not in src


def _run_standalone() -> None:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:                                    # noqa: BLE001
            failed.append(name)
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    _run_standalone()
