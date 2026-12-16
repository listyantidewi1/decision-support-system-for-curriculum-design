"""Tests for competency.reference — the reference Spektrum Keahlian + Capaian Pembelajaran.

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_reference_spektrum.py

The loader is tested on an INVENTED reference (tests/fixtures/reference_invented/), the
tracked reference on its structure and its hashes, and the pre-approval stub on staying
exactly as it is. No model, no network. The check of the keyed texts against the
researcher's PDFs runs only where the extracted page texts exist (they are local).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from competency import reference as RF                                      # noqa: E402

FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "reference_invented"
# the pre-approval stub, which the earlier dashboard still reads: it stays byte-identical
STUB_SHA256 = {
    "spektrum_keahlian.json": "fff05c3db78aae53f9d6fe4f9841f506a16c95a5d1125404467ac2cf34359607",
    "spektrum_mapping.csv": "a54c2435b37511f58aa7372abece7060773646fd1fe5a008487e451a28a89ddc"}


def _copy(change=None, name: str = RF.UNITS_FILE) -> Path:
    """A temporary copy of the invented reference, with one file changed by `change`."""
    tmp = Path(tempfile.mkdtemp(prefix="ref_"))
    for f in (RF.INDEX_FILE, RF.UNITS_FILE):
        shutil.copy(FIXTURE / f, tmp / f)
    if change is not None:
        doc = json.loads((tmp / name).read_text(encoding="utf-8"))
        change(doc)
        (tmp / name).write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return tmp


def _refused(folder: Path, *needles: str, **kw) -> str:
    try:
        RF.load(folder, **kw)
    except RF.ReferenceFileError as exc:
        text = str(exc)
        for n in needles:
            assert n in text, (n, text)
        return text
    raise AssertionError(f"the loader accepted a reference it must refuse ({needles})")


def test_the_invented_reference_loads_and_says_what_it_holds():
    ref = RF.load(FIXTURE)
    assert ref.verified and ref.unverified_rows == ()
    assert ref.name_of("90.1.1") == "Konsentrasi Rekaan A" and ref.name_of("90.1") == "Program Rekaan"
    assert ref.name_of(None) == RF.NOT_PLACED and ref.programme_of("90.1.2") == "90.1"
    d = RF.describe(ref)
    assert d["n_units"] == 4 and d["units_per_subject"] == {
        "Dasar-dasar Program Rekaan": 1, "Konsentrasi Rekaan A": 2, "Konsentrasi Rekaan B": 1}
    ident = ref.identity()
    assert ident["official"] is True and ident["verified"] is True and ident["label"] == ""
    assert set(ident["files"]) == {RF.INDEX_FILE, RF.UNITS_FILE}
    assert all(len(h) == 64 for h in ident["files"].values())
    assert "90/X/2000" in ident["edition"] and "91/X/2000" in ident["edition"]
    assert "INVENTED" in (FIXTURE / "README.md").read_text(encoding="utf-8")


def test_an_unchecked_row_stops_the_loader_unless_an_engineering_run_asks_by_name():
    def unverify(doc):
        doc["units"][0]["verified"] = False
    tmp = _copy(unverify)
    _refused(tmp, "nobody has", "allow_unverified", RF.UNVERIFIED_LABEL)
    ref = RF.load(tmp, allow_unverified=True)
    assert not ref.verified and ref.unverified_rows == (f"{RF.UNITS_FILE} unit CP-E-DR-1",)
    assert ref.identity()["label"] == RF.UNVERIFIED_LABEL == "rujukan belum diperiksa peneliti"
    # a file nobody is named as having checked is unverified as a whole, whatever its rows say

    def unsign(doc):
        doc["checked"] = {"by": None, "on": None}
        for key in ("subjects", "units"):
            for r in doc[key]:
                r["verified"] = False
    assert not RF.load(_copy(unsign), allow_unverified=True).verified

    # rows marked verified in a file that names no checker: refused even for an engineering run
    def signed_by_nobody(doc):
        doc["checked"] = {"by": None, "on": None}
    _refused(_copy(signed_by_nobody), "does not say who", allow_unverified=True)


def test_the_loader_fails_closed_on_every_structural_fault():
    def unknown_code(doc):
        doc["units"][1]["spektrum_code"] = "90.9.9"
    _refused(_copy(unknown_code), "is not in the index", allow_unverified=True)

    def duplicate(doc):
        doc["units"][2]["ref_id"] = doc["units"][1]["ref_id"]
    _refused(_copy(duplicate), "the ref_id is given twice", allow_unverified=True)

    def empty(doc):
        doc["units"][0]["text"] = "   "
    _refused(_copy(empty), "empty outcome text", allow_unverified=True)

    def page(doc):
        doc["units"][0]["pages"] = [99]            # the invented document has 4 pages
    _refused(_copy(page), "no pages inside the document", allow_unverified=True)

    def no_page(doc):
        del doc["units"][3]["pages"]
    _refused(_copy(no_page), "no pages inside the document", allow_unverified=True)

    def fase(doc):                                  # a Fase E subject belongs to a programme
        doc["subjects"][0]["spektrum_code"] = "90.1.1"
    _refused(_copy(fase), "a Fase E subject belongs to a programme", allow_unverified=True)

    def no_flag(doc):
        del doc["units"][0]["verified"]
    _refused(_copy(no_flag), "'verified' must be true or false", allow_unverified=True)

    def no_hash(doc):
        doc["source"]["pdf_sha256"] = "abc"
    _refused(_copy(no_hash), "pdf_sha256 is not a SHA-256", allow_unverified=True)

    def orphan(doc):
        doc["konsentrasi"][1]["programme"] = "90.7"
    _refused(_copy(orphan, RF.INDEX_FILE), "its programme '90.7' is not in the index",
             allow_unverified=True)

    def twice(doc):       # the fault of the old stub: one konsentrasi under two codes
        doc["konsentrasi"][1]["name"] = "Konsentrasi  Rekaan, A"
    _refused(_copy(twice, RF.INDEX_FILE), "carry the same name", allow_unverified=True)

    def schema(doc):
        doc["schema"] = "something-else/9"
    _refused(_copy(schema), "schema is", allow_unverified=True)
    tmp = _copy()
    (tmp / RF.UNITS_FILE).unlink()
    _refused(tmp, "file not found", allow_unverified=True)
    assert not RF.exists(tmp) and RF.exists(FIXTURE)


def test_a_text_is_cut_at_sentences_and_semicolons_and_the_scope_limits_the_units():
    assert RF.segments("Menerapkan A; menganalisis B; serta menyusun C. Menerapkan D.") == [
        "Menerapkan A;", "menganalisis B;", "serta menyusun C.", "Menerapkan D."]
    assert RF.segments("Satu kalimat tanpa pemisah") == ["Satu kalimat tanpa pemisah"]
    assert RF.segments("Menerapkan A. B.") == ["Menerapkan A. B."]      # a one-word part stays
    ref = RF.load(FIXTURE)
    both = RF.units_for_audit(ref, ("90.1.1", "90.1.2"))
    assert [u["ref_id"] for u in both] == ["CP-E-DR-1", "CP-F-RA-1", "CP-F-RA-2", "CP-F-RB-1"]
    only_a = RF.units_for_audit(ref, ("90.1.1",))
    assert [u["ref_id"] for u in only_a] == ["CP-E-DR-1", "CP-F-RA-1", "CP-F-RA-2"]
    assert [u["ref_id"] for u in RF.units_for_audit(ref, ("90.1.1",), False)] == [
        "CP-F-RA-1", "CP-F-RA-2"]
    # by default (reference-coverage-v2) the title is not a part compared: it names a topic
    u = only_a[1]
    assert u["title"] == "Database" and u["text"].startswith("Menerapkan perancangan")
    assert u["extra"] == {"fase": "F", "spektrum_code": "90.1.1", "pages": [3]}
    assert [s["kind"] for s in u["segments"]] == [RF.OUTCOME, RF.OUTCOME]
    assert all(s["capability"] for s in u["segments"])
    with_desc = RF.units_for_audit(ref, ("90.1.1",), True, True)[1]
    assert [s["kind"] for s in with_desc["segments"]][-1] == RF.DESCRIPTION
    assert with_desc["segments"][-1]["capability"] is False        # a description lists content
    titled = RF.units_for_audit(ref, ("90.1.1",), True, False, True)[1]
    assert [s["kind"] for s in titled["segments"]] == [RF.TITLE, RF.OUTCOME, RF.OUTCOME]
    assert titled["segments"][0]["capability"] is False and titled["segments"][0]["title"]
    assert titled["text"].startswith("Database. Menerapkan perancangan")


def test_segments_v2_cuts_before_a_clause_a_verb_opens_and_never_inside_a_verb_list():
    """segments-v2 (2026-12-03, after an independent review): a CP outcome that is one long
    sentence coordinates several capabilities; each becomes a part of its own. A cut needs
    a verb of the verb table after "serta"/"dan" or after a comma, AND an object before it."""
    v2 = RF.SEGMENTS_V2
    assert RF.segments("Menerapkan A pada proyek serta menganalisis B.", v2) == [
        "Menerapkan A pada proyek", "serta menganalisis B."]
    assert RF.segments("Menerapkan prinsip K3, budaya kerja, serta menganalisis algoritma.",
                       v2) == ["Menerapkan prinsip K3, budaya kerja,", "serta menganalisis algoritma."]
    assert RF.segments("Menerapkan A pada B, menganalisis C.", v2) == [
        "Menerapkan A pada B,", "menganalisis C."]
    # no cut: "serta" before a noun, a verb after "yang" or "untuk", a list of verbs that
    # share one object, a verb with no object yet before the joiner
    for text in ("Menganalisis berbagai profesi serta peluang kewirausahaan.",
                 "Menganalisis langkah kerja dengan metode yang menerapkan prinsip.",
                 "Menyimpulkan pentingnya branding untuk membangun rencana karier.",
                 "Merancang, mengembangkan, serta menguji perangkat lunak.",
                 "Menyusun dan memecahkan masalah dasar."):
        assert RF.segments(text, v2) == [text], text
    # segments-v1 is unchanged and stays the default of the function
    assert RF.segments("Menerapkan A pada proyek serta menganalisis B.") == [
        "Menerapkan A pada proyek serta menganalisis B."]
    try:
        RF.segments("x", "segments-v9")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown segment rule was accepted")
    # on the tracked reference: the testing clause of Pemrograman gim (p. 863) is its own
    # part, which segments-v1 left inside one long sentence about game engines
    ref = RF.load(allow_unverified=True)
    pg2 = next(u for u in ref.units if u.element == "Pemrograman gim")
    parts = RF.segments(pg2.text, v2)
    assert len(RF.segments(pg2.text)) == 1 and len(parts) == 2
    assert parts[1].startswith("serta menerapkan pengujian perangkat lunak meliputi debugging")
    assert all(p in " ".join(pg2.text.split()) for p in parts)           # cut, never rewritten


def test_a_part_states_a_capability_only_with_a_verb_and_its_object():
    """capability-part-v2: a title names a topic and states no capability."""
    from competency.coverage import capability_flag, states_capability
    for text in ("menganalisis perangkat keras komputer;", "serta menyusun dan memecahkan "
                 "masalah dasar", "Design database schemas"):
        assert states_capability(text), text
    for text in ("Pemrograman gim", "Basis data", "Audio editing", "Meliputi konsep dasar",
                 "Wawasan dunia kerja bidang pengembangan perangkat lunak dan gim",
                 "Merancang, mengembangkan,", ""):
        assert not states_capability(text), text
    assert capability_flag({"text": "Menerapkan basis data", "title": True}) is False
    # the Indonesian passive of a verb of the table, its object before or after it (v2)
    for text in ("Perangkat lunak dikembangkan sesuai kebutuhan", "Disusun rencana pengujian",
                 "Basis data dirancang"):
        assert states_capability(text) and not states_capability(text, passives=False), text
    for text in ("Dikembangkan", "Dinamika kelompok", "Distribusi perangkat"):
        assert not states_capability(text), text
    assert capability_flag({"text": "Menerapkan basis data"}) is True
    assert capability_flag({"text": "anything", "capability": True}) is True
    # every outcome part of the tracked reference states one; no title does
    ref = RF.load(allow_unverified=True)
    for u in RF.units_for_audit(ref, ("4.1.1", "4.1.2"), True, False, True, RF.SEGMENTS_V2):
        assert [s["capability"] for s in u["segments"]] == [
            s["kind"] != RF.TITLE for s in u["segments"]], u["ref_id"]


def test_a_keyed_text_is_checked_against_the_page_it_names():
    src = FIXTURE / "source_texts"
    assert RF.check_against_source(FIXTURE, src) == []

    def wrong_word(doc):
        doc["units"][1]["text"] = doc["units"][1]["text"].replace("perancangan", "perencanaan")
    found = RF.check_against_source(_copy(wrong_word), src)
    assert found == ["unit CP-F-RA-1 outcome: not found on page(s) [3]"]

    def wrong_page(doc):
        doc["units"][3]["pages"] = [2]
    assert RF.check_against_source(_copy(wrong_page), src) == [
        "unit CP-F-RB-1 outcome: not found on page(s) [2]"]

    def wrong_name(doc):
        doc["konsentrasi"][0]["name"] = "Konsentrasi Rekaan Z"
    assert RF.check_against_source(_copy(wrong_name, RF.INDEX_FILE), src) == [
        "konsentrasi 90.1.1: not found on page(s) [3]"]
    # no page texts: the check cannot be made, which is not a pass
    assert RF.check_against_source(FIXTURE, Path(tempfile.mkdtemp(prefix="nosrc_"))) is None


def test_the_tracked_reference_is_sound_and_its_hashes_are_the_registered_ones():
    ref, problems = RF.read()
    assert problems == [] and ref is not None and ref.version == RF.REFERENCE_VERSION
    # bidang Teknologi Informasi as Kepmen 244/M/2024 prints it (Lampiran I, PDF pages 6-7)
    assert ref.bidang == {"4": {"code": "4", "name": "Teknologi Informasi", "page": 6}}
    assert {p.code: p.name for p in ref.programmes.values()} == {
        "4.1": "Pengembangan Perangkat Lunak dan Gim",
        "4.2": "Teknik Jaringan Komputer dan Telekomunikasi"}
    assert {k.code: (k.name, k.duration) for k in ref.konsentrasi.values()} == {
        "4.1.1": ("Rekayasa Perangkat Lunak", "3 tahun"),
        "4.1.2": ("Pengembangan Gim", "3 tahun"),
        "4.1.3": ("Sistem Informasi, Jaringan, dan Aplikasi", "4 tahun"),
        "4.2.1": ("Teknik Komputer dan Jaringan", "3 tahun"),
        "4.2.2": ("Teknik Jaringan Akses Telekomunikasi", "3 tahun"),
        "4.2.3": ("Teknik Transmisi Telekomunikasi", "3 tahun")}
    # exactly the three subjects the researcher named, one unit per CP element
    assert {s.name: (s.fase, s.spektrum_code) for s in ref.subjects.values()} == {
        "Dasar-dasar Pengembangan Perangkat Lunak dan Gim": ("E", "4.1"),
        "Rekayasa Perangkat Lunak": ("F", "4.1.1"), "Pengembangan Gim": ("F", "4.1.2")}
    assert RF.describe(ref)["units_per_subject"] == {
        "Dasar-dasar Pengembangan Perangkat Lunak dan Gim": 5, "Rekayasa Perangkat Lunak": 4,
        "Pengembangan Gim": 4}
    assert all(u.text and u.pages and u.element for u in ref.units)
    assert ref.sources["cp"]["number"] == "046/H/KR/2025" and ref.sources["cp"]["date"] == "2025-07-16"
    assert ref.sources["spektrum"]["number"] == "244/M/2024"
    assert ref.sources["spektrum"]["date"] == "2024-06-10"
    assert ref.sources["spektrum"]["pdf_sha256"].upper().startswith("DCE1291A303777F3")
    assert ref.sources["cp"]["pdf_sha256"].upper().startswith("F8E5F478DE4DC179")
    # the hashes in the configuration registry are those of the files
    from governance import config_registry as R
    by = {r["name"]: r["value"] for r in R.collect()}
    assert by["official reference Spektrum/CP: index file (SHA-256)"] == ref.files[RF.INDEX_FILE]
    assert by["official reference Spektrum/CP: units file (SHA-256)"] == ref.files[RF.UNITS_FILE]
    assert by["official reference Spektrum Keahlian + Capaian Pembelajaran: version"] == ref.version
    # verified only by a named person: until then the loader refuses it, an engineering run
    # may ask for it by name, and SOURCES.md says so
    sources = (RF.REF_DIR / RF.SOURCES_FILE).read_text(encoding="utf-8")
    for needle in (ref.sources["spektrum"]["pdf_sha256"], ref.sources["cp"]["pdf_sha256"],
                   ref.files[RF.INDEX_FILE], ref.files[RF.UNITS_FILE], "046/H/KR/2025",
                   "244/M/2024"):
        assert needle in sources, needle
    if ref.verified:
        assert all(c["by"] and c["on"] for c in ref.checked.values())
        RF.load()
    else:
        assert "NOT yet checked by the researcher" in sources
        _refused(RF.REF_DIR, "nobody has")
        assert RF.load(allow_unverified=True).identity()["label"] == RF.UNVERIFIED_LABEL


def test_the_tracked_reference_is_on_the_pages_of_the_researchers_pdfs_where_they_are_local():
    found = RF.check_against_source()
    if found is None:
        print("    (skipped: DATA/reference_sources/ is not on this computer)")
        return
    assert found == [], found


def test_the_old_stub_is_reported_and_left_exactly_as_it_was():
    for name, sha in STUB_SHA256.items():
        got = hashlib.sha256((RF.STUB_DIR / name).read_bytes()).hexdigest()
        assert got == sha, f"{name} was changed: the earlier dashboard reads it as it is"
    # the key structure dashboard/app.py reads (bidang -> program -> konsentrasi, code and name)
    data = json.loads((RF.STUB_DIR / "spektrum_keahlian.json").read_text(encoding="utf-8"))
    for b in data["bidang"]:
        for p in b["program"]:
            for k in p["konsentrasi"]:
                assert {"code", "name"} <= set(k) and {"code", "name"} <= set(p)
    faults = RF.stub_faults()
    text = "\n".join(faults)
    assert "names code 4.3.1, which is not in spektrum_keahlian.json" in text
    assert "names code 8.3.3, which is not in spektrum_keahlian.json" in text
    assert "one konsentrasi under two codes and two spellings: 4.1.3" in text and "4.2.2" in text
    assert "14 programmes and 19 konsentrasi" in text
    # against what the decree prints, for bidang Teknologi Informasi
    with_ref = "\n".join(RF.stub_faults(reference=RF.load(allow_unverified=True)))
    assert ("programme 4.1: the stub says 'Produk Kreatif dan Kewirausahaan', the decree "
            "prints 'Pengembangan Perangkat Lunak dan Gim' (p. 6)") in with_ref
    assert "'Teknik Jaringan Komputer dan Telekomunikasi' (p. 7)" in with_ref
    assert "konsentrasi 4.2.3 'Teknik Transmisi Telekomunikasi' (decree, p. 7) is absent" in with_ref
    # the README of the stub says it is superseded, and nothing live reads the stub
    readme = (RF.STUB_DIR / "README.md").read_text(encoding="utf-8")
    assert "reference_v1" in readme and "superseded" in readme.lower()
    # the audit never reads the stub: only `stub_faults` (the report above) opens it
    for mod in ("reference_coverage.py", "coverage.py"):
        src = (PROJECT_ROOT / "competency" / mod).read_text(encoding="utf-8")
        assert "spektrum_keahlian.json" not in src and "spektrum_mapping.csv" not in src


def test_the_command_refuses_an_unchecked_reference_and_reports_a_broken_one():
    import contextlib
    import io

    def run(*args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = RF.main(list(args))
        return code, buf.getvalue()

    code, out = run("--dir", str(FIXTURE), "--check-source", str(FIXTURE / "source_texts"))
    assert code == 0 and "is on the page it names" in out

    def unverify(doc):
        doc["units"][0]["verified"] = False
    tmp = _copy(unverify)
    code, out = run("--dir", str(tmp))
    assert code == 1 and "Refused without --allow-unverified" in out
    code, out = run("--dir", str(tmp), "--allow-unverified")
    assert code == 0 and RF.UNVERIFIED_LABEL in out

    def empty(doc):
        doc["units"][0]["text"] = ""
    code, out = run("--dir", str(_copy(empty)), "--allow-unverified")
    assert code == 1 and "empty outcome text" in out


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
