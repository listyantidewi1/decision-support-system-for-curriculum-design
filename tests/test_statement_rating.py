"""Tests for competency.statement_rating, on an invented run. No network, no model call.

    .venv-ml\\Scripts\\python.exe tests\\test_statement_rating.py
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

from competency import statement_rating as SR                              # noqa: E402

UNIT = {"kode": "J.620100.001.01", "judul": "Menganalisis Alat"}
PID = "u-0123456789abcdef"


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return str(e) or True
    return False


def _call(rule, n, answer, problems=(), level="C3 apply"):
    ask = {"tingkat_kognitif": level, "kualifikasi": [], "kandidat_skkni": [UNIT],
           "kompetensi": {"pernyataan_aturan_en": rule, "n_lowongan": n,
                          "kata_kerja_lowongan": [{"verb": "test", "n": n}],
                          "objek_kerja": [{"teks": "apis", "n": n}], "contoh_frasa": ["test apis"]}}
    user = json.dumps(ask)
    if problems:
        user += SR.REFUSED + "\n- " + "\n- ".join(problems) + "\nPerbaiki."
    return {"model": "m", "ok": True, "raw": json.dumps(answer),
            "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": user}]}


def _entry(cid, rule, n, kept, problems=(), **kw):
    return {"competency_id": cid, "accepted": True, "code": "C3", "n_postings": n,
            "pernyataan_aturan": rule, "pernyataan_pasar": kept, "pernyataan": kept,
            "sumber_rumusan": "pasar", "kandidat_skkni": [UNIT], "aturan_penulis": "h",
            "attempts": [{"problems": list(problems)}], **kw}


def _write(d, run, entries, calls):
    (d / run).mkdir(parents=True)
    (d / run / "formulated.json").write_text(json.dumps(
        {"statements": {e["competency_id"]: e for e in entries}}), encoding="utf-8")
    (d / run / "formulated_llm_log.jsonl").write_text(
        "".join(json.dumps(c) + "\n" for c in calls), encoding="utf-8")


def test_the_first_answer_is_found_through_the_run_that_wrote_the_statement():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        bad = "statement_en adds the quality 'secure'"
        old = [_entry("a1", "Test APIs", 9, "Menguji API"),
               _entry("b1", "Secure systems", 5, "Mengamankan sistem", [bad])]
        calls = [_call("Test APIs", 9, {"pernyataan": "Menguji API."}),
                 _call("Secure systems", 5, {"pernyataan": "Mengamankan sistem aman"}),
                 _call("Secure systems", 5, {"pernyataan": "Mengamankan sistem"}, [bad])]
        _write(d, "old", old, calls)
        new = [{**old[0], "competency_id": "a2",
                "carried_from": {"run": "old", "competency_id": "a1"}},
               {**old[1], "competency_id": "b2",
                "carried_from": {"run": "old", "competency_id": "b1"}}]
        _write(d, "new", new, [])
        got = SR.first_answers("new", d)
        assert {k: v["n_found"] for k, v in got.items()} == {"a2": 1, "b2": 1}
        assert got["a2"]["run"] == "old"
        assert SR.written_line(got["b2"]["call"])["text"] == "Mengamankan sistem aman"


def test_a_second_answer_is_never_taken_for_the_first():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        _write(d, "r", [_entry("a", "Test APIs", 9, "Menguji API", ["problem one"])],
               [_call("Test APIs", 9, {"pernyataan": "X"}),
                _call("Test APIs", 9, {"pernyataan": "Menguji API"}, ["another problem"])])
        assert SR.first_answers("r", d)["a"]["n_found"] == 0


def test_of_two_rounds_the_last_matching_one_counts():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        p = ["pernyataan names the tool '.NET'"]
        _write(d, "r", [_entry("a", "Test APIs", 9, "Menguji API", p)],
               [_call("Test APIs", 9, {"pernyataan": "Satu"}),
                _call("Test APIs", 9, {"pernyataan": "x"}, p),
                _call("Test APIs", 9, {"pernyataan": "Dua"}),
                _call("Test APIs", 9, {"pernyataan": "Menguji API"}, p)])
        got = SR.first_answers("r", d)["a"]
        assert (got["n_found"], got["n_different"]) == (2, 2)
        assert SR.written_line(got["call"])["text"] == "Dua"


def test_the_writer_s_own_same_puts_standard_wording_in_w():
    call = {"ask": {"kandidat_skkni": [UNIT]}, "answer": {
        "pernyataan": "Menganalisis alat kerja", "skkni": {"kode": UNIT["kode"], "hubungan": "sama"}}}
    assert SR.written_line(call) == {"text": UNIT["judul"], "unit": UNIT}
    call["answer"]["skkni"]["kode"] = "J.000000.000.00"        # not a candidate: its own line
    assert SR.written_line(call)["unit"] is None


# ------------------------------------------------------------------- an invented population
def _pop(n=40):
    items, comps, rows, asks = {}, {}, {}, {}
    for i in range(n):
        cid = f"c{i:02d}"
        refused = i % 3 == 0
        lines = {"R": {"text": f"Test API {i}", "unit": None},
                 "W": {"text": f"Menguji API {i} aman" if refused else f"Menguji API {i}",
                       "unit": None},
                 "F": {"text": f"Menguji API {i}", "unit": None}}
        if i == 1:
            lines["W"] = lines["F"] = {"text": "Menganalisis Alat", "unit": UNIT}
        items[cid] = {
            "competency_id": cid, "out": "used in development" if i >= n - 8 else None,
            "level": "C3" if i % 2 else "C6", "high_demand": i % 4 < 2,
            "refused_kinds": ["menambah mutu"] if refused else [], "content_refused": refused,
            "accepted": True, "writer_rules": "h", "marks": {"bukan_pekerjaan": False},
            "rule_language": "en", "first_answer": {"run": "r", "n_found": 1, "n_different": 1},
            "lines": lines}
        comps[cid] = {"evidence": {"technologies": [{"text": "Postman"}], "members": []},
                      "statement": {}}
        rows[cid] = [{"evidence_id": f"{cid}-{j}", "posting_id": PID,
                      "sentence_text": f"{'=' if j == 0 else ''}You test API {i}.{j} at Sinar "
                                       f"Contoh Teknologi, mail hr@contoh.id"}
                     for j in range(4)]
        asks[cid] = json.loads(_call("x", 4, {})["messages"][1]["content"])
    return {"items": items, "comps": comps, "rows": rows, "asks": asks, "median_postings": 4}


CFG = SR.RatingConfig(n=12, n_content=6, n_training=3, raters=("P1", "P2"))
EMPLOYERS = {PID: "Sinar Contoh Teknologi"}


def _build(d, name="uji", seed=7, **kw):
    kw = {"draft": True, "pop": _pop(), "employers": EMPLOYERS, **kw}
    cfg = kw.pop("cfg", CFG)
    return SR.build(name, seed, cfg, forms_dir=d / "forms", keys_dir=d / "keys",
                    registration=d / "PREREG.md", **kw)


def test_the_draw_is_seeded_stratified_and_weighted():
    pop = _pop()
    a, b, c = SR.draw(pop, CFG, 7), SR.draw(pop, CFG, 7), SR.draw(pop, CFG, 8)
    assert a == b and a != c
    drawn = [pop["items"][i] for i in a["sample"]]
    assert len(drawn) == 12 and sum(x["content_refused"] for x in drawn) == 6
    assert not any(x["out"] for x in drawn)
    left = sum(not x["out"] for x in pop["items"].values())
    assert left - 4 <= sum(v["weight"] for v in a["sample"].values()) <= left   # empty cells
    assert all(pop["items"][i]["out"] for i in a["training"])


def test_more_than_there_is_is_refused():
    assert "available" in _raises(SR.RatingError, SR.draw, _pop(), replace(CFG, n_content=12), 1)
    assert SR.allocate({"a": 5, "b": 5, "c": 1}, 11) == {"a": 5, "b": 5, "c": 1}


def test_a_text_shared_by_two_conditions_is_shown_once():
    import random
    lines = {"R": {"text": "Test API", "unit": None}, "W": {"text": "Menguji API", "unit": None},
             "F": {"text": "menguji API.", "unit": None}}
    got = SR.shown_statements(lines, random.Random(1), True)
    assert sorted(s["conditions"] for s in got) == [["R"], ["W", "F"]]
    assert len(SR.shown_statements(lines, random.Random(1), False)) == 3


def test_a_form_carries_no_condition_no_id_no_employer_and_no_formula():
    from openpyxl import load_workbook
    with tempfile.TemporaryDirectory() as t:
        out = _build(Path(t))
        assert len(out["forms"]) == 4 and out["masked"]["employer"] and out["masked"]["email"]
        for f in out["forms"]:
            wb = load_workbook(f)
            text = " ".join(str(c.value) for ws in wb for r in ws.iter_rows() for c in r
                            if c.value is not None)
            for banned in (PID, "Sinar Contoh", "hr@contoh", "e0_pool", "c01", "refused"):
                assert banned not in text, (banned, f)
            assert SR.BANNER in text
            assert not any(c.data_type == "f" for ws in wb for r in ws.iter_rows() for c in r)
        assert Path(out["key"]).parent != Path(out["forms"][0]).parent


def test_the_raters_see_the_same_items_in_another_order():
    with tempfile.TemporaryDirectory() as t:
        key = json.loads(Path(_build(Path(t))["key"]).read_text("utf-8"))
        a, b = (list(key["orders"][r]) for r in ("P1", "P2"))
        assert set(a) == set(b) and a != b


def test_a_real_package_needs_the_registration_and_indonesian_rule_statements():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        assert "registration" in _raises(SR.RatingError, _build, d, draft=False)
        (d / "PREREG.md").write_text("**Status: REGISTERED 2027-01-01**\n\n"
                                     "`seed = 7; n = 12; n_content = 6`\n", encoding="utf-8")
        assert "registration" in _raises(SR.RatingError, _build, d, seed=8, draft=False)
        assert "Indonesian" in _raises(SR.RatingError, _build, d, draft=False)
        told = {f"c{i:02d}": f"Uji API {i}" for i in range(40)}
        out = _build(d, draft=False, translations=told)
        key = json.loads(Path(out["key"]).read_text("utf-8"))
        assert not key["draft"] and out["rule_statements_without_indonesian"] == 0
        assert all(x["lines"]["R"]["text"].startswith("Uji") for x in key["items"].values())


def test_the_draft_file_does_not_count_as_a_registration():
    draft = PROJECT_ROOT / "docs/experiments/drafts/DRAFT_PREREG_statement_rating.md"
    if draft.exists():
        assert SR.registered_values(draft) is None


def test_nothing_is_overwritten():
    with tempfile.TemporaryDirectory() as t:
        _build(Path(t))
        assert "exists" in _raises(SR.RatingError, _build, Path(t))


def _fill(path, part, skip=None, wrong=None):
    from openpyxl import load_workbook
    wb = load_workbook(path)
    ws = wb["Penilaian"]
    for r in range(1, ws.max_row + 1):
        code = str(ws.cell(r, 1).value or "")
        if part == 1 and code.endswith((".Q1", ".Q2")):
            ws.cell(r, 3).value = "ya" if code.endswith("Q1") else "satu"
        if part == 2 and code.count(".") == 1 and code[-1] in "ABC" and code != skip:
            unit = "[Unit SKKNI" in ws.cell(r, 2).value
            for j, v in enumerate(("ya", "mutu, alat", "sesuai", 3, 4,
                                   "tidak" if unit else None), 3):
                ws.cell(r, j).value = v
            if code == wrong:
                ws.cell(r, 5).value = "mungkin"
    wb.save(path)


def test_the_answers_come_back_under_their_conditions():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        out = _build(d, cfg=replace(CFG, raters=("P1",)))
        for f in out["forms"]:
            _fill(f, int(f[-6]))
        got = SR.read_forms("uji", d / "forms", d / "keys")
        assert not got["missing"] and len(got["work"]) == 12
        assert len(got["ratings"]) == 36                       # 12 items x R, W, F
        assert {r["dapat_dinilai"] for r in got["ratings"]} == {"3"}


def test_a_blank_is_listed_and_a_wrong_answer_is_refused():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        out = _build(d, cfg=replace(CFG, raters=("P1",)))
        one, two = out["forms"]
        _fill(one, 1)
        _fill(two, 2, skip="K001.A")
        missing = SR.read_forms("uji", d / "forms", d / "keys")["missing"]
        assert missing and all("K001.A" in m for m in missing)
        _fill(two, 2, wrong="K002.A")
        assert "mungkin" in _raises(SR.RatingError, SR.read_forms, "uji", d / "forms", d / "keys")


def test_the_module_sets_no_study_fact_and_calls_no_model():
    src = (PROJECT_ROOT / "competency" / "statement_rating.py").read_text(encoding="utf-8")
    for banned in ("StudyFacts", "capped_caller", "run_llm", "call_model", "openrouter", "requests."):
        assert banned not in src, banned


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
