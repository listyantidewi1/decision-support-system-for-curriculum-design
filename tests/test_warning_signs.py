"""warning-signs-v1.2: four flags that a posting may not be a genuine vacancy.

The researcher agreed on 2026-12-09 to "manual checks and flags warning signs". These tests
hold the rule's behaviour on written cases (both languages), the cases the probe showed to
be traps (anti-fraud notices, agency disclaimers, WhatsApp as a product), the switches,
the masking of the evidence, and that nothing in the corpus ladder, the pool or the
competency chain reads the flags (flags only).

Run: .venv-ml\\Scripts\\python.exe tests\\test_warning_signs.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from governance import warning_signs as WS                                  # noqa: E402


def _sign(desc="Build REST APIs.", company="An Employer", emails="", cfg=WS.DEFAULT,
          country="ID"):
    return {k: v for k, v in WS.signs(desc, company, emails, cfg, country).items() if v}


def test_version_and_signs():
    assert WS.VERSION == "warning-signs-v1.2"
    assert WS.SIGNS == ("no_employer", "personal_email", "chat_application", "payment_request")
    assert set(WS.SIGN_TEXT) == set(WS.SIGNS)
    assert WS.DEFAULT.on() == WS.SIGNS


def test_no_employer_reads_the_company_field_only():
    assert _sign(company="") == {"no_employer": "empty"}
    assert _sign(company="  ") == {"no_employer": "empty"}
    assert _sign(company=None) == {"no_employer": "empty"}
    assert _sign(company="Private Advertiser") == {"no_employer": "placeholder"}
    assert _sign(company="CONFIDENTIAL") == {"no_employer": "placeholder"}
    assert _sign(company="Perusahaan Rahasia") == {"no_employer": "placeholder"}
    assert _sign(company="Viec Oi IT Client") == {"no_employer": "client_placeholder"}
    # real names that merely contain a placeholder word are not signs
    for name in ("Good Company", "Clientell Ltd", "Confidential Computing Labs Pte Ltd",
                 "Government Technology Agency"):
        assert _sign(company=name) == {}, name
    # "confidential" in the description is not a sign
    assert _sign("Handle confidential company information with care.") == {}


def test_personal_email_in_the_field_or_the_text():
    assert _sign("Send your resume to hr.recruit@gmail.com") == {"personal_email": "domain:gmail.com"}
    assert _sign(emails="['someone@proton.me']") == {"personal_email": "domain:proton.me"}
    assert _sign("Kirim ke rekrut@yahoo.co.id") == {"personal_email": "domain:yahoo.co.id"}
    assert _sign("Send your resume to careers@acme.com") == {}
    assert _sign("Write to someone@acme.com") == {}             # "me.com" only as a whole domain


def test_chat_application_and_its_traps():
    assert _sign("Kirim CV via WA ke 0812-3456-7890")["chat_application"] == "app_named"
    assert _sign("Kirimkan lamaran Anda melalui WhatsApp")["chat_application"] == "app_named"
    assert _sign("Apply via WhatsApp: +62 812 3456 7890")["chat_application"] == "app_named"
    assert _sign("Info lebih lanjut: WA 08123456789")["chat_application"] == "app_named"
    assert _sign("Join chat.whatsapp.com/AbCdEf")["chat_application"] == "link"
    assert _sign("Hubungi 0857 1234 5678")["chat_application"] in ("app_named", "mobile_number")
    assert _sign("Telepon kantor 0857-1234-5678")["chat_application"] == "mobile_number"
    # WhatsApp or Telegram as a product of the work is not a sign
    for d in ("Integrate the WhatsApp Business API and send notifications via WhatsApp.",
              "Kirim notifikasi via WhatsApp kepada pelanggan.",
              "Experience with Telegram bots and WhatsApp chatbots",
              "Our office number: 021-5551234", "Gaji Rp 8.000.000 - 12.000.000 per bulan",
              "Version 0.8.12 released"):
        assert "chat_application" not in _sign(d), d
    # v1.1: the traps the probe of v1 showed (2026-12-10, EXP-064)
    for d in ("Questions? Contact recruiting at jobs@dept.wa.gov.",
              "Send your application to hr@agency.wa.gov by Friday.",
              "Build mobile applications (Facebook, Instagram, Messenger, WhatsApp).",
              "How to apply. ### Software Engineer: build WhatsApp integrations."):
        assert "chat_application" not in _sign(d), d
    assert _sign("Kirim CV via WA.")["chat_application"] == "app_named"
    # a 0-prefixed number is an Indonesian mobile number only in a posting for Indonesia;
    # with the country code it counts anywhere
    assert "chat_application" not in _sign("Bel ons op 085 123 4567", country="NL")
    assert "chat_application" not in _sign("Telepon kantor 0857-1234-5678", country="")
    assert _sign("Bel ons op 085 123 4567", country="ID")["chat_application"] == "mobile_number"
    assert _sign("Telepon +62 812 3456 7890", country="NL")["chat_application"] == "mobile_number"


def test_payment_request_but_not_a_notice_or_a_disclaimer():
    assert _sign("Peserta wajib membayar biaya pelatihan Rp 500.000.") == {"payment_request": "fee"}
    assert _sign("Candidates must pay a refundable deposit for the laptop.") == \
        {"payment_request": "fee"}
    assert _sign("A registration fee of $50 applies.") == {"payment_request": "fee"}
    for d in ("Proses rekrutmen tidak dipungut biaya apapun. Waspada penipuan.",
              "We will never ask candidates to pay a fee.",
              "No placement fee is charged to candidates.",
              "Training fee is covered by the company.",
              "Biaya pelatihan ditanggung perusahaan.",
              "Beware of scams asking for an application fee."):
        assert _sign(d) == {}, d
    # v1.1: the traps the probe of v1 showed (2026-12-10, EXP-064)
    for d in ("Build a mobile application feel that users love.",
              "Neither the agency nor its clients charge any candidate a registration fee.",
              "Scammers may trick you into paying for fake application fees."):
        assert _sign(d) == {}, d
    # v1.2: sentences that ask the candidate for nothing (same day, EXP-064)
    for d in ("Employment agencies that have fee agreements with us must submit applicants "
              "to the designated recruiter to be eligible for placement fees.",
              "An agency seeking a placement fee must obtain advance written approval.",
              "Professional registration fees paid (for example HCPC).",
              "Offers may be circulated to induce you to pay a fee for recruitment services.",
              "Apabila Anda diminta untuk membayar sejumlah uang untuk tiket, agar diabaikan."):
        assert _sign(d) == {}, d
    for d in ("The visa application fee will be the responsibility of the successful candidate.",
              "Registration fees paid by the candidate before the start date."):
        assert _sign(d) == {"payment_request": "fee"}, d
    # the notice in one sentence does not hide a request in another
    assert _sign("Kami tidak memungut biaya. Peserta wajib membayar biaya seragam.") == \
        {"payment_request": "fee"}


def test_markup_is_read_as_text():
    assert _sign("<p>Hubungi kami di <b>WA</b>: 0857 1234 5678</p>")["chat_application"] == "app_named"
    assert WS.plain("<li>A</li><li>B &amp; C</li>").split() == ["a", "b", "&", "c"]


def test_each_sign_has_a_switch():
    d, c = "Kirim CV via WA 0812-3456-7890 atau x@gmail.com. Wajib membayar biaya seragam.", ""
    assert set(_sign(d, c)) == set(WS.SIGNS)
    for s in WS.SIGNS:
        cfg = WS.WarningSignsConfig(**{s: False})
        assert s not in _sign(d, c, cfg=cfg) and len(_sign(d, c, cfg=cfg)) == 3


def test_evidence_is_masked():
    ev = WS.evidence("Kirim CV via WA ke 0812-3456-7890 atau hr.x@gmail.com", "Private Advertiser")
    text = " ".join(e["snippet"] for e in ev)
    assert {e["sign"] for e in ev} == {"no_employer", "personal_email", "chat_application"}
    assert "0812" not in text and "hr.x" not in text and "Private" not in text
    assert "gmail.com" in text


def test_scan_gives_one_row_per_posting():
    import pandas as pd
    out = WS.scan(pd.DataFrame({"posting_id": ["u-0123456789abcdef", "u-aaaaaaaaaaaaaaaa"],
                                "description": ["Kirim CV via WA 0812-3456-7890", "Build APIs."],
                                "company": ["An Employer", ""]}))
    assert list(out.columns) == ["posting_id", *[f"ws_{s}" for s in WS.SIGNS], "ws_codes", "ws_n"]
    assert out["ws_n"].tolist() == [1, 1]
    assert out["ws_codes"].tolist() == ["chat_application:app_named", "no_employer:empty"]


def test_empty_cells_and_long_texts():
    """Empty parquet cells (pandas NA) are empty text; a long text that the old word-window
    pattern backtracked on forever (2026-12-10) is checked in well under a second."""
    import time
    import pandas as pd
    assert WS.signs(pd.NA, pd.NA, pd.NA)["no_employer"] == "empty"
    assert WS.signs(float("nan"), None, None)["personal_email"] == ""
    hostile = "apply " + "a/b.c-d " * 4000 + " via whatsapp"
    t0 = time.perf_counter()
    WS.signs(hostile, "An Employer")
    WS.evidence(hostile, "An Employer")
    assert time.perf_counter() - t0 < 1.0


def test_flags_only_nothing_downstream_reads_them():
    """No corpus-ladder rule, pool builder or competency step may read the flags."""
    readers = [p for d in ("competency", "gold_standard", "fivetag", "labeling")
               for p in sorted((ROOT / d).rglob("*.py"))]
    readers += [ROOT / "governance" / n for n in ("ladder.py", "rules.py", "zoning.py",
                                                  "holdback.py")]
    for p in readers:
        src = p.read_text(encoding="utf-8")
        assert not re.search(r"warning_signs|\bws_(no_employer|personal_email|chat_application|"
                             r"payment_request|n|codes)\b", src), p.relative_to(ROOT)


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
