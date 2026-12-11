"""Tests for governance/leak_check.py: the one check for what leaves the computer.

Standalone runner (the repo has no pytest):

    .venv-ml\\Scripts\\python.exe tests\\test_leak_check.py

Every id below is assembled at run time, so this file holds none (the hygiene test reads
it). Every company name is invented. No data under DATA/ is read.
"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from governance import leak_check as LC                                      # noqa: E402

PID = "u-" + "fedcba98" * 2                      # an invented posting id
PID2 = "u-" + "13579bdf" * 2
OLD = "in-" + "0a1b2c3d" * 2                     # an invented platform id of the old pipeline


def test_ids_assembled_at_run_time_are_caught_and_masked():
    s = LC.Scrubber({})
    text = (f"see {PID}#007 and {OLD}; family cluster_h0042.practice, competency "
            f"comp-cluster_h0042@C3, evidence {PID}#004:0-52:SH")
    out = s.scrub(text)
    assert PID not in out and OLD not in out and "cluster_" not in out and "#004" not in out
    assert s.counts["posting_id"] == 3 and s.counts["internal_id"] >= 3
    assert LC.find_leaks(out) == []
    assert {k for k, _ in LC.find_leaks(text)} == {"posting_id", "internal_id"}
    # the invented ids of the repository's examples are not leaks
    assert LC.find_leaks("u-0123456789abcdef") == []


def test_urls_mails_and_phones_are_masked_and_technical_words_are_not():
    s = LC.Scrubber({})
    out = s.scrub("Apply at https://careers.example.org/job?id=7 or www.example.net, mail "
                  "hr.team@example.co.id, call +62 812 3456 7890 or 021-555-01234; see "
                  "contoh-rekaan.co.id/karir")
    assert "[tautan]" in out and "[surel]" in out and "[telepon]" in out
    assert "example" not in out and "contoh-rekaan" not in out
    assert s.counts["url"] == 3 and s.counts["email"] == 1 and s.counts["phone"] == 2
    plain = "Build ASP.NET Core and Node.js services with Vue.js; 3+ years, 2019-2023, 10 000 users"
    assert s.scrub(plain) == plain and LC.find_leaks(plain) == []


def test_short_links_bare_domains_with_a_path_and_62_numbers_are_masked_too():
    """leak-check-v2: the shapes leak-check-v1 let through (all invented)."""
    links = ["bit.ly/lamar-rekaan", "forms.gle/AbCdEf123", "lnkd.in/gXyZ",
             "careers.rekaan.io/jobs/7", "rekaan.id/karir", "jobs.rekaan.net/7",
             "rekaan.org/careers", "wa.me/6281234567890", "s.id/lokerrekaan", "careers.rekaan.io",
             "go.rekaan.com.sg/x", "linktr.ee/rekaan"]
    for link in links:
        s = LC.Scrubber({})
        assert s.scrub(f"Lamar di {link} segera") == "Lamar di [tautan] segera", link
        assert "url" in [k for k, _ in LC.find_leaks(f"Lamar di {link} segera")], link
    for phone in ("62 812 3456 7890", "6281234567890", "+62 812-3456-7890", "0812 3456 7890"):
        s = LC.Scrubber({})
        assert s.scrub(f"Hubungi {phone}.") == "Hubungi [telepon].", phone
        assert [k for k, _ in LC.find_leaks(f"Hubungi {phone}.")] == ["phone"], phone
    # technology names written like a domain, and numbers that are not phones, stay
    keep = ["ASP.NET/MVC and VB.NET/C# with Socket.IO/WebSockets",
            "Use System.IO/streams, CI/CD, TCP/IP, PL/SQL, UI/UX, React.js/Next.js, Node.js/Express",
            "Gaji Rp 62.000.000 per tahun, 6200 pengguna, 62.5% share, RT.3/RW.10",
            "SKKNI: J.620100.004.02 Membangun Rekaan; unit 620100.017.02; kode 62-0100-0040",
            "e.g. Python, i.e. Java; S1/D3; Ph.D./M.Sc.; .NET/C# developer"]
    for text in keep:
        assert LC.Scrubber({}).scrub(text) == text and LC.find_leaks(text) == [], text


def test_names_must_cover_the_postings_a_file_shows():
    shown = [PID, PID2]
    cov = LC.require_employer_coverage(shown, {PID: "Rekaan Satu", PID2: "Rekaan Dua"})
    assert cov["share"] == 1.0 and cov["n_postings_shown"] == 2
    for names in ({}, {"u-" + "2468ace0" * 2: "Rekaan Lain"}, {PID: "Rekaan Satu"}):
        try:
            LC.require_employer_coverage(shown, names)        # none, other postings, half
        except LC.EmployerListUnavailable as exc:
            assert "Nothing was written" in str(exc) and PID not in str(exc)
        else:
            raise AssertionError(f"coverage {names} must be refused")
    # the bar is registered and one posting without a name among many is not a reason to stop
    many = [f"u-{i:016x}" for i in range(20)]
    assert LC.require_employer_coverage(many, {p: "Rekaan" for p in many[1:]})["share"] == 0.95
    assert LC.MIN_EMPLOYER_COVERAGE == 0.90 and LC.LEAK_CHECK_VERSION == "leak-check-v2"


def test_an_employer_name_is_replaced_in_its_own_sentence_and_counted():
    employers = {PID: "PT Contoh Rekaan Indonesia"}
    s = LC.Scrubber(employers)
    out = s.scrub("Join PT Contoh Rekaan Indonesia to build APIs; Contoh Rekaan values you.",
                  posting_id=PID)
    assert out == ("Join [nama perusahaan] to build APIs; [nama perusahaan] values you.")
    assert s.counts["employer"] == 2
    # case and punctuation between the words do not hide it
    assert "Contoh" not in s.scrub("CONTOH  REKAAN, pt. contoh rekaan indonesia", posting_id=PID)
    # a word of the name alone is not the name
    assert s.scrub("Write an example (contoh) of a test", posting_id=PID) == \
        "Write an example (contoh) of a test"


def test_names_of_the_package_are_masked_everywhere_except_a_name_that_is_a_technology():
    employers = {PID: "Rekaan Teknologi Nusantara", PID2: "Kerangkaku"}
    s = LC.Scrubber(employers, exempt=["kerangkaku"])
    # another string of the file (no posting): the full recorded name is masked
    assert s.scrub("Phrase seen at Rekaan Teknologi Nusantara") == \
        "Phrase seen at [nama perusahaan]"
    # an employer named like a technology the postings ask for: masked in its own sentence...
    assert s.scrub("We at Kerangkaku use Kerangkaku daily", posting_id=PID2) == \
        "We at [nama perusahaan] use [nama perusahaan] daily"
    # ...and left in a tool list, where it names the technology and no posting
    assert s.scrub("Tools: Kerangkaku, Docker") == "Tools: Kerangkaku, Docker"
    assert "Kerangkaku" not in s.package_names
    # a name that is a whole-word part of a technology ("Rekaan Cloud Platform") or a
    # platform name: left in the lists, still masked in the posting's own sentence
    maker = LC.Scrubber({PID: "Rekaan", PID2: "Lowongku"},
                        exempt=["Rekaan Cloud Platform", "lowongku"])
    assert maker.scrub("Tools: Rekaan Cloud Platform; [Lowongku · ID · 2026-01]") == \
        "Tools: Rekaan Cloud Platform; [Lowongku · ID · 2026-01]"
    assert maker.scrub("Rekaan is hiring", posting_id=PID) == "[nama perusahaan] is hiring"
    # but not a word that merely begins like the name
    assert LC.Scrubber({PID: "Rekaan"}, exempt=["Rekaanify"]).package_names == ["Rekaan"]
    # the ablation: names only in their own posting's sentences
    own_only = LC.Scrubber(employers, names_in_every_string=False)
    assert own_only.scrub("Phrase seen at Rekaan Teknologi Nusantara") == \
        "Phrase seen at Rekaan Teknologi Nusantara"


def test_a_name_too_short_to_search_is_not_searched_and_is_counted():
    s = LC.Scrubber({PID: "AB", PID2: "PT AB"})
    assert s.n_names_too_short == 1
    assert s.scrub("AB testing at AB", posting_id=PID) == "AB testing at AB"
    # with its legal form the name is long enough; the bare "AB" is still not searched
    assert LC.name_variants("PT AB") == ["PT AB"]
    assert s.scrub("AB testing at PT AB", posting_id=PID2) == "AB testing at [nama perusahaan]"
    assert LC.name_variants("PT Contoh Rekaan Tbk") == ["PT Contoh Rekaan Tbk", "Contoh Rekaan"]
    assert LC.name_variants("PT Indonesia") == ["PT Indonesia"]


def test_a_missing_employer_list_raises_instead_of_passing():
    empty = Path(tempfile.mkdtemp(prefix="leak_raw_"))
    try:
        LC.employer_names([PID], raw_root=empty)
    except LC.EmployerListUnavailable as exc:
        assert "cannot be read" in str(exc)
    else:
        raise AssertionError("an empty raw folder must raise")


def test_employer_names_are_read_from_the_raw_batches_first_sighting_first():
    import pandas as pd
    root = Path(tempfile.mkdtemp(prefix="leak_raw_"))
    (root / "batch-000").mkdir()
    pd.DataFrame({"source_record_id": [PID, PID, PID2, "u-" + "2468ace0" * 2],
                  "acquisition_timestamp": ["2026-02-01", "2026-01-01", "2026-01-05",
                                            "2026-01-06"],
                  "company": ["Rekaan Kedua", "Rekaan Pertama", None, "nan"]}).to_parquet(
        root / "batch-000" / "records.parquet")
    names = LC.employer_names([PID, PID2], raw_root=root)
    assert names == {PID: "Rekaan Pertama"}                # missing companies are left out


def test_assert_clean_fails_closed_and_never_echoes_what_it_found():
    try:
        LC.assert_clean([("C-1!B4", f"text {PID}"), ("C-1!B5", "fine"),
                         ("C-3!B2", "at Rekaan Teknologi Nusantara")],
                        names=["Rekaan Teknologi Nusantara"])
    except LC.LeakError as exc:
        msg = str(exc)
        assert "C-1!B4" in msg and "C-3!B2" in msg and "posting_id" in msg and "employer" in msg
        assert PID not in msg and "Nusantara" not in msg
    else:
        raise AssertionError("a leak must raise")
    assert LC.assert_clean([("a", "[nama perusahaan] and [id]"), ("b", 3)], names=["Rekaan"]) == 2


def test_the_hygiene_suite_uses_this_pattern():
    spec = importlib.util.spec_from_file_location(
        "hygiene", PROJECT_ROOT / "tests" / "test_public_repo_hygiene.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.ID_PATTERN is LC.ID_PATTERN and mod.INVENTED is LC.INVENTED_IDS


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
