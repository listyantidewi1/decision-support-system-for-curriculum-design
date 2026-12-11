"""Tests for the enlargement order (`enlargement-v2`,
docs/experiments/PREREG_gold_enlargement_order.md §10).

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_enlargement.py

Everything runs on invented counts and invented sentence ids in temporary
directories. Nothing under DATA/ is written; the split registry is read only.
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd                                                       # noqa: E402

import gold_standard as GS                                                # noqa: E402
from gold_standard import enlargement as E                                # noqa: E402
from gold_standard import iaa                                             # noqa: E402
from gold_standard import split as SP                                     # noqa: E402

DOC = (PROJECT_ROOT / "docs" / "experiments" / "PREREG_gold_enlargement_order.md"
       ).read_text(encoding="utf-8")
TAGS = list(GS.TAGS)


def _raises(exc, fn, *a, **k) -> str:
    try:
        fn(*a, **k)
    except exc as e:
        return str(e)
    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


def _pilot(counts: dict, n: int = 100, split: str = "pilot_100") -> dict:
    return {"gold_version": "1.0", "split": split, "n_sentences": n,
            "n_gold_spans_by_tag": counts, "provenance": {"input_quarantined": None}}


def _later(counts: dict, n: int = 960) -> dict:
    return {"n_sentences": n, "n_gold_spans_by_tag": counts, "parts": ["train", "dev"]}


# ----------------------------------------------------------- the later trigger
def test_later_trigger_fires_at_60_and_119_not_at_59_or_120():
    # projection = spans in train+dev x 240 / 960 = spans / 4; the other tags are
    # comfortably evaluable so only SS can decide
    base = {"SH": 2000, "KN": 1000, "TT": 1000, "WB": 600}
    for spans, fires in ((240, True), (476, True), (236, False), (480, False), (239, False)):
        d = E.later_trigger(_later({**base, "SS": spans}))
        assert d["enlarge"] is fires, (spans, d["reason"])
        assert (d["triggering_tags"] == ["SS"]) is fires
    # projected exactly 60 and 119 (spans 240 and 476)
    assert E.later_trigger(_later({**base, "SS": 240}))["per_tag"]["SS"]["class"] == E.CURABLE
    assert E.later_trigger(_later({**base, "SS": 476}))["per_tag"]["SS"]["class"] == E.CURABLE
    assert E.later_trigger(_later({**base, "SS": 236}))["per_tag"]["SS"]["class"] == \
        E.SUPPORT_LIMITED
    assert E.later_trigger(_later({**base, "SS": 480}))["per_tag"]["SS"]["class"] == E.EVALUABLE


def test_a_tag_below_60_never_triggers_and_is_declared_support_limited():
    d = E.later_trigger(_later({"SH": 2000, "SS": 1000, "KN": 1000, "TT": 1000, "WB": 100}))
    assert d["enlarge"] is False and d["support_limited_declared"] == ["WB"]
    assert "support-limited" in d["reason"]


def test_later_reading_reads_train_and_dev_only_and_refuses_other_sizes():
    c = _later({t: 1000 for t in TAGS})
    c["parts"] = ["train", "dev", "test"]
    assert "test part stays sealed" in _raises(E.EnlargementRefusal, E.later_trigger, c)
    assert "960" in _raises(E.EnlargementRefusal, E.later_trigger,
                            _later({t: 1000 for t in TAGS}, n=1200))
    assert _raises(E.EnlargementRefusal, E.later_trigger, {"parts": ["train", "dev"]})
    # unknown tag, negative and fractional counts are refused, not read as 0
    for bad in ({"XX": 3}, {"SH": -1}, {"SH": 2.5}):
        _raises(E.EnlargementRefusal, E.later_trigger, _later(bad))


def test_v1_switch_gives_the_2026_11_16_rule_back():
    v1 = E.EnlargementConfig(rule="v1")
    counts = {"SH": 2000, "SS": 1000, "KN": 1000, "TT": 1000, "WB": 100}   # WB: 25 projected
    assert E.later_trigger(_later(counts), v1)["enlarge"] is True         # any tag below 120
    assert E.later_trigger(_later(counts))["enlarge"] is False            # v2: not curable
    assert "unknown enlargement rule" in _raises(E.EnlargementRefusal, E.EnlargementConfig,
                                                 rule="v3")


# ----------------------------------------------------------- the early trigger
def test_early_trigger_fires_at_149_with_a_curable_tag_only():
    # density = spans / 100; projection = pilot spans x 240 / 100; curable = 25..49
    with_curable = {"SH": 25, "SS": 0, "KN": 60, "TT": 64, "WB": 0}       # 149 -> 1.49
    without = {"SH": 24, "SS": 0, "KN": 60, "TT": 65, "WB": 0}            # SH 57.6: limited
    at_150 = {"SH": 25, "SS": 0, "KN": 60, "TT": 65, "WB": 0}             # 150 -> 1.50
    assert sum(with_curable.values()) == sum(without.values()) == 149
    d = E.early_trigger(_pilot(with_curable))
    assert d["enlarge"] is True and d["triggering_tags"] == ["SH"] and d["density"] == 1.49
    d = E.early_trigger(_pilot(without))
    assert d["enlarge"] is False and "no tag is curable" in d["reason"]
    d = E.early_trigger(_pilot(at_150))
    assert d["enlarge"] is False and d["density"] == 1.5 and "not below" in d["reason"]
    # the reliability gate is never read by the rule
    assert d["reliability_gate_read"] is False


def test_early_reading_reads_the_whole_adjudicated_pilot_only():
    c = {"SH": 25, "KN": 60, "TT": 64}
    assert "pilot_100" in _raises(E.EnlargementRefusal, E.early_trigger,
                                  _pilot(c, split="main_1200"))
    assert "Finish the adjudication" in _raises(E.EnlargementRefusal, E.early_trigger,
                                                _pilot(c, n=90))
    assert "n_gold_spans_by_tag" in _raises(E.EnlargementRefusal, E.early_trigger,
                                            {"split": "pilot_100", "n_sentences": 100})
    assert "finalise" in _raises(E.EnlargementRefusal, E.read_gold_manifest,
                                 Path(tempfile.gettempdir()) / "no_such_dir" / "MANIFEST.json")


# ----------------------------------------------------------- never a second enlargement
def test_never_a_second_enlargement():
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "enlargement_log.jsonl"
        early = E.early_trigger(_pilot({"SH": 25, "KN": 60, "TT": 64}))
        assert early["enlarge"]
        E.record(early, log)
        hist = E.read_log(log)
        # the later reading is not applied after an early enlargement
        _raises(E.EnlargementRefusal, E.later_trigger,
                _later({"SH": 2000, "SS": 240, "KN": 1000, "TT": 1000, "WB": 600}), E.DEFAULT,
                hist)
        # and the same reading is never recorded twice, nor a second early one
        _raises(E.EnlargementRefusal, E.record, early, log)
        _raises(E.EnlargementRefusal, E.early_trigger, _pilot({"SH": 25, "KN": 60, "TT": 64}),
                E.DEFAULT, hist)
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "enlargement_log.jsonl"
        early = E.early_trigger(_pilot({"SH": 60, "SS": 60, "KN": 60, "TT": 60, "WB": 0}))
        assert not early["enlarge"]                       # density 2.4: nothing enlarged
        E.record(early, log)
        later = E.later_trigger(_later({"SH": 2000, "SS": 240, "KN": 1000, "TT": 1000,
                                        "WB": 600}), E.DEFAULT, E.read_log(log))
        assert later["enlarge"]
        E.record(later, log)
        assert "already enlarged once" in _raises(
            E.EnlargementRefusal, E.later_trigger, _later({t: 300 for t in TAGS}), E.DEFAULT,
            E.read_log(log))
        _raises(E.EnlargementRefusal, E.record, later, log)


def test_synthetic_input_never_enters_the_real_log():
    d = E.early_trigger({**_pilot({"SH": 25, "KN": 60, "TT": 64}),
                         "provenance": {"input_quarantined": "x/_synthetic"}})
    assert d["input_is_synthetic"] is True
    assert "synthetic" in _raises(E.EnlargementRefusal, E.record, d, E.LOG_PATH)


def test_support_limited_declaration_reads_the_final_test_size():
    counts = {"n_sentences": 1920, "parts": ["train", "dev"],
              "n_gold_spans_by_tag": {"SH": 4000, "SS": 900, "KN": 2000, "TT": 2000, "WB": 400}}
    d = E.support_limited(counts, 480)
    assert d["support_limited_tags"] == ["WB"]               # 400 x 480 / 1920 = 100
    _raises(E.EnlargementRefusal, E.support_limited, counts, 300)
    _raises(E.EnlargementRefusal, E.support_limited, counts, 240)   # 1920 != 1200 - 240


# ----------------------------------------------------------- train/dev counting
def test_counting_reads_train_and_dev_gold_rows_and_never_the_test_part():
    with tempfile.TemporaryDirectory() as td:
        gold, split = Path(td) / "gold", Path(td) / "split"
        gold.mkdir()
        split.mkdir()
        train = [f"s{i}" for i in range(6)]
        dev = [f"s{i}" for i in range(6, 8)]
        test = ["s8", "s9"]
        pd.DataFrame({"sentence_id": train}).to_parquet(split / "train.parquet")
        pd.DataFrame({"sentence_id": dev}).to_parquet(split / "dev.parquet")
        pd.DataFrame({"sentence_id": train + dev + test}).to_parquet(
            gold / "gold_sentences.parquet")
        pd.DataFrame({"sentence_id": ["s0", "s1", "s6", "s8", "s9", "s2"],
                      "tag": ["SH", "SH", "KN", "SH", "WB", "TT"],
                      "verdict": ["GOLD", "GOLD", "GOLD", "GOLD", "GOLD", "AMBIGUOUS"]}
                     ).to_parquet(gold / "gold_spans.parquet")
        c = E.count_train_dev(gold, split)
        assert c["n_sentences"] == 8 and c["parts"] == ["train", "dev"]
        assert c["n_gold_spans_by_tag"] == {"SH": 2, "SS": 0, "KN": 1, "TT": 0, "WB": 0}
        pd.DataFrame({"sentence_id": ["s5", "s6"]}).to_parquet(split / "dev.parquet")
        assert "both train and dev" in _raises(E.EnlargementRefusal, E.count_train_dev,
                                               gold, split)
        pd.DataFrame({"sentence_id": ["s6", "s7", "s99"]}).to_parquet(split / "dev.parquet")
        assert "not in the adjudicated gold" in _raises(E.EnlargementRefusal,
                                                        E.count_train_dev, gold, split)
        (split / "dev.parquet").unlink()
        assert "missing" in _raises(E.EnlargementRefusal, E.count_train_dev, gold, split)


# ----------------------------------------------------------- code = registration
def test_the_numbers_in_the_code_and_the_registration_are_identical():
    d = E.DEFAULT
    assert d.version == E.RULE_VERSION == "enlargement-v2"
    assert f"(`{E.RULE_VERSION}`)" in DOC.splitlines()[0]
    assert (GS.ENLARGE_MIN_CURABLE_SUPPORT, GS.ENLARGE_PILOT_DENSITY_BELOW) == (60, 1.5)
    assert f"**{d.lowest_curable_support:g} to {d.min_test_support - 1}**" in DOC   # 60 to 119
    assert f"density is below {d.pilot_density_below:g} and" in DOC                 # 1.5
    assert (f"{d.enlarged_total:,} sentences ({d.enlarged_total * 3 // 5:,} train / "
            f"{d.enlarged_test} dev / {d.enlarged_test} test)") in DOC              # 2,400
    assert f"| {d.min_test_support} test spans |" in DOC                           # 120
    assert (f"({d.min_test_support} × {d.base_test} / {d.enlarged_test})") in DOC   # 120x240/480
    assert f"pilot spans × {d.base_test} / {d.pilot_n}" in DOC
    assert f"those {d.base_total - d.base_test} sentences,\n   divided by 4" in DOC.replace(
        "\r\n", "\n")
    assert "**the adjudicated pilot**" in DOC
    assert d.base_total == GS.MAIN_N == 1200 and d.pilot_n == GS.PILOT_N == 100
    # the lowest curable support follows by arithmetic and is refused otherwise
    assert d.curable_from == 60
    assert "does not follow" in _raises(E.EnlargementRefusal, E.EnlargementConfig,
                                        lowest_curable_support=50)
    # an institution with its own values gets the same arithmetic
    other = E.EnlargementConfig(min_test_support=100, lowest_curable_support=50)
    assert other.curable_from == 50


def test_the_five_existing_registry_entries_are_unchanged():
    reg = SP.load_registry()
    pinned = {
        "CONFIG_A": "3f3b60393bdfbdb9e57babc85ec91a88957e2ed4fb8dee1a7f73c76a554b5d08",
        "CONFIG_A2": "cc3afb34cd753675c9c73ffe7939a6bfc2f1a618b776009a79e0729d7cf0ab09",
        "CONFIG_B": "3b55c61817deb32c69904e04b6f61ab549ad6622bccd3030c5a51b8a8cfded78",
        "ENLARGE_R1": "63517f6e59741a5373fb56588df19fd1788c9adc3a2d5ae1ed5bd7b48e1bbba3",
        "ENLARGE_R2": "a040de229975769f6bf604b1c274cb66f9447956899312756d4e843f205e9c7d",
    }
    for name, sha in pinned.items():
        e = reg["configs"][name]
        assert e["content_sha256"] == sha, name
        assert SP.config_sha256(e["body"]) == sha, f"{name} body changed"


def test_the_v2_entries_are_registered_frozen_and_equal_to_the_code():
    stored = E.registered_rules()
    bodies = E.registry_bodies()
    for rid in ("ENLARGE_V2_EARLY", "ENLARGE_V2_LATER", "ENLARGE_V2_ORDER"):
        assert stored[rid]["frozen"] is True
        assert stored[rid]["body"] == bodies[rid], rid
        assert stored[rid]["content_sha256"] == SP.config_sha256(bodies[rid])
    # a registered entry is never rewritten
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "reg.json"
        p.write_text(json.dumps({"configs": {"X": {}}}), encoding="utf-8")
        assert "already registered" in _raises(SP.SplitRefusal, SP.register_entry, "X",
                                               {"a": 1}, registry_path=p, git_commit="t")
        SP.register_entry("Y", {"a": 1}, registry_path=p, git_commit="t",
                          registered_utc="2026-12-03T00:00:00+00:00")
        y = json.loads(p.read_text(encoding="utf-8"))["configs"]["Y"]
        assert y["frozen"] and y["content_sha256"] == SP.config_sha256({"a": 1})


def test_the_splitter_records_the_switch():
    reg = SP.load_registry()
    v2 = SP.enlargement_block(reg)
    assert SP.ENLARGEMENT_RULE == "v2" and v2["enlargement_rule"] == "v2"
    assert v2["rule_version"] == E.RULE_VERSION
    assert tuple(SP.ENLARGEMENT_RULE_IDS["v2"]) == E.V2_RULE_IDS
    v1 = SP.enlargement_block(reg, "v1")
    assert v1["enlargement_rule"] == "v1"
    _raises(SP.SplitRefusal, SP.enlargement_block, reg, "v3")


def test_raw_density_is_the_first_line_of_the_agreement_report_and_decides_nothing():
    S = iaa.SentAnn
    sp = iaa.Span
    ann = {"AV": {"s1": S("RELEVANT", "YA", [sp(0, 3, "SH"), sp(4, 6, "TT")]),
                  "s2": S("RELEVANT", "TIDAK", [])},
           "AI": {"s1": S("RELEVANT", "YA", [sp(0, 3, "SH")]), "s2": S("RELEVANT", "TIDAK", [])}}
    d = iaa.raw_span_density(ann)
    assert d["per_annotator"] == {"AV": 1.0, "AI": 0.5} and d["mean"] == 0.75
    assert "decides nothing" in d["note"]
    rep = {"annotators": ["AV", "AI"], "raw_span_density": d}
    line = iaa._density_line(rep)
    assert line.startswith("Raw span density") and "0.75" in line
    # first line after the title in the written report
    text = {"s1": "abc de", "s2": "xyz"}
    report = iaa.compute_iaa(ann, text)
    md = iaa.to_markdown(report, iaa.build_adjudication(ann, text), "t", "T")
    assert md.splitlines()[2].startswith("Raw span density")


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
