"""Tests for competency/review_forms.py: the validated wording of sheets C-1 to C-4.

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_review_forms.py

The instrument (.docx) is on the researcher's computer only; where it is absent the
comparison test says that it skipped, and the other tests still run. No model, no network.
"""
from __future__ import annotations

import collections
import copy
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from competency import review_forms as RF                                    # noqa: E402

SKIPPED: list[str] = []


def test_every_item_code_is_present_once_per_sheet():
    codes = RF.all_codes()
    assert len(codes) == len(set(codes)) == 9 + 5 + 5 + 5 + 7
    assert [c for c, _ in RF.C1["k_items"]] == [f"K{i}" for i in range(1, 10)]
    assert [c for c, _ in RF.C1["e_items"]] == [f"E{i}" for i in range(1, 6)]
    assert [c for c, _ in RF.C2["m_items"]] == [f"M{i}" for i in range(1, 6)]
    assert [c for c, _ in RF.C3["g_items"]] == [f"G{i}" for i in range(1, 6)]
    assert [c for c, _ in RF.C4["risks"]] == [f"R{i}" for i in range(1, 8)]
    assert list(RF.REVIEWERS) == ["R1", "R2", "R3"]
    # every item has a text, and no text is used twice
    texts = [t for _, t in RF.C1["k_items"] + RF.C1["e_items"] + RF.C2["m_items"]
             + RF.C3["g_items"] + RF.C4["risks"]]
    assert all(t.strip() for t in texts)
    assert not [t for t, n in collections.Counter(texts).items() if n > 1]
    # the compact table carries every K column, in order
    assert RF.C1["compact_header"][2:11] == tuple(f"K{i}" for i in range(1, 10))


def test_scales_decisions_and_tick_boxes_are_complete():
    assert RF.SCORE_OPTIONS == ("1", "2", "3", "4", "5", "TD")
    assert len(RF.C1["decisions"]) == 5 and len(RF.C2["decisions"]) == 3
    assert [c for c, _ in RF.C3["status_codes"]] == ["S", "P", "G", "T"]
    assert RF.C4["relevance_options"] == ("0", "1", "2", "3")
    assert RF.C4["k_values"] == ("10", "20") and RF.C4["yes_no"] == ("Ya", "Tidak")
    assert RF.CONTRACT_BOXES == ("Eksploratif", "Kandidat tinjauan", "Siap ditelaah formal")
    assert RF.C2["coverage_boxes"] == ("Tercakup", "Tercakup sebagian", "Belum tercakup",
                                       "Tidak dapat dipetakan")
    assert len(RF.C4["golongan_boxes"]) == 4
    assert RF.C2["r2_items"] == ("M2", "M5")
    # the tick-box helper prints the form's own line, and ticks one option
    assert RF.boxes(RF.CONTRACT_BOXES) == "☐ Eksploratif  ☐ Kandidat tinjauan  ☐ Siap ditelaah formal"
    assert RF.boxes(RF.CONTRACT_BOXES, "Eksploratif").startswith("☒ Eksploratif  ☐")
    assert RF.INSTRUMENT["code"] == "INS-C-DEVELOP" and RF.INSTRUMENT["version"] == "3.0"


def test_every_text_equals_the_instrument_when_the_file_is_here():
    if not RF.INSTRUMENT_FILE.is_file():
        SKIPPED.append("instrument .docx absent: wording NOT compared")
        print(f"  (skipped: {RF.INSTRUMENT['file']} is not on this computer; the wording "
              f"was not compared)")
        return
    assert RF.check_against_instrument() == []


def test_a_changed_word_is_caught_and_changes_the_fingerprint():
    before = RF.forms_sha256()
    saved = copy.deepcopy(RF.C1["k_items"])
    try:
        items = list(RF.C1["k_items"])
        items[0] = ("K1", items[0][1].replace("diamati", "dilihat"))
        RF.C1["k_items"] = tuple(items)
        assert RF.forms_sha256() != before
        if RF.INSTRUMENT_FILE.is_file():
            problems = RF.check_against_instrument()
            assert len(problems) == 1 and "C-1 K1" in problems[0], problems
    finally:
        RF.C1["k_items"] = saved
    assert RF.forms_sha256() == before


def test_the_fingerprint_is_the_registered_one():
    rows = json.loads((PROJECT_ROOT / "docs" / "config_registry.json").read_text(encoding="utf-8"))
    hit = [r for r in rows if r["name"] == "review forms: wording of C-1 to C-4 (SHA-256)"]
    assert len(hit) == 1, "the form fingerprint is not in the registry"
    assert hit[0]["value"] == RF.forms_sha256()[:16]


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
          + (f", {len(failed)} FAILED: {failed}" if failed else "")
          + (f"; {'; '.join(SKIPPED)}" if SKIPPED else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
