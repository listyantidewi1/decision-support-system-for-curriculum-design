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
    assert R.DEFAULT_RULES == "tabel_3_9_v1_2.json"
    assert OLD["config_version"] == "tabel-3.9-v1.0" and "weak_title_patterns" not in OLD["domain"]
    assert NEW["period"] == OLD["period"] and NEW["coverage_gate"] == OLD["coverage_gate"]


def test_a_training_offer_is_not_rescued_by_a_software_word():
    v2 = R.load_rules("tabel_3_9_v1_2.json")

    def ok(title, text, rules):
        row = pd.DataFrame([{"title": title, "description": text, "source_record_id": "1",
                             "site": "x", "country_iso": "ID", "date_posted": "2026-11-01",
                             "acquisition_timestamp": "2026-11-02T00:00:00Z"}])
        return bool(R.apply_rules(row, rules).iloc[0]["content_ok"])
    for title in ("Free Software Developer Bootcamp", "Kursus Web Developer Gratis"):
        assert ok(title, OTHER, NEW) and not ok(title, OTHER, v2), title
    # a job whose description is software work, and jobs that only contain the words
    assert ok("Bootcamp Software Engineer", SOFTWARE, v2)
    for title in ("Software Engineer, Anti Scam Products", "Software Engineer, Workshop Studio"):
        assert ok(title, OTHER, v2), title
    assert {k: v for k, v in v2["domain"].items()} == NEW["domain"]


def test_an_ineligible_copy_cannot_remove_an_eligible_one():
    from governance import ladder as L
    eligible = pd.Series([False, True, True], index=[7, 8, 9])
    conditional = pd.Series([False, True, False], index=[7, 8, 9])
    seen = pd.Series(["2026-01-01", "2026-01-02", "2026-01-03"], index=[7, 8, 9])
    order = L.copy_order(eligible, conditional, seen)
    assert list(order) == [9, 8, 7]
    dup = pd.Series(["h", "h", "h"], index=[7, 8, 9]).loc[order].duplicated()
    assert not dup[9] and dup[7] and dup[8]
    cfg = dict(R.load_rules()["duplication"]["near_dup"])
    words = [f"w{i}" for i in range(200)]
    near = words[:198] + ["x", "y"]
    half = words[:100] + [f"z{i}" for i in range(100)]
    texts = pd.Series([" ".join(words), " ".join(near), " ".join(half)], index=[9, 8, 7])
    assert list(L.minhash_near_dups(texts, cfg)) == [False, True, False]
    # the exact check: four changed words give a Jaccard similarity of 0.81, under 0.85,
    # whatever the approximate search says
    changed = [("q" if i in (20, 70, 120, 170) else w) for i, w in enumerate(words)]
    pair = pd.Series([" ".join(words), " ".join(changed)], index=[1, 2])
    assert list(L.minhash_near_dups(pair, cfg)) == [False, False]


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
