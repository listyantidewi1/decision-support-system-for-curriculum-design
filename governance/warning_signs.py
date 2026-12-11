"""Warning signs that a posting may not be a genuine vacancy (warning-signs-v1.2): FLAGS ONLY.

The researcher asked (2026-12-09) how we know that a posting is real and that a portal is
credible enough, and agreed to two things: "i agree for manual checks and flags warning
signs". This module is the second of them. The first, a manual check of a sample by a
person, is registered in docs/experiments/PREREG_posting_genuineness_check.md and measures
how often a flagged posting is in fact doubtful (the precision of each flag).

A sign is a flag and nothing more. No ladder rule, no pool, no competency step reads it,
and no posting is removed because of it. Giving a flag a consequence is a later decision
of the researcher, taken on the manual check's numbers, not on this module's counts.

General procedure (any institution can follow it): name each warning sign in words, write
it as a pattern for every language of the corpus, give it its own switch, count it on the
postings that development may read, and measure its precision by a person reading a
registered sample before it decides anything. The four signs and their word lists below
are THIS study's starting values (the developer's reading of a probe of the 85,740 eligible
postings on 2026-12-09, recorded in EXP-064); another corpus may need other words.

The four signs (each on by default, each switchable):
  no_employer        the company field is empty or a placeholder ("Private Advertiser",
                     "Confidential", "our client", "<recruiter> client"). Read from the
                     company field only: in the description, "confidential" mostly means
                     "confidential information".
  personal_email     an e-mail address at a free personal mail domain (gmail.com,
                     yahoo.*, proton.*, ...) in the e-mail field or in the description:
                     an employer's own domain is missing.
  chat_application   the posting moves the application to a private line: a WhatsApp or
                     Telegram link, an Indonesian mobile number, or a chat app named next
                     to an application word ("kirim CV via WA", "apply via WhatsApp"). The
                     app named as a product ("integrate the WhatsApp Business API") is NOT
                     a sign.
  payment_request    a fee or deposit the candidate is asked to pay (registration,
                     training, uniform, placement, deposit), in a sentence that does not
                     negate it. The probe found almost every fee sentence to be the
                     opposite: an anti-fraud notice ("we never ask candidates to pay") or
                     an agency disclaimer ("no placement fee"); those are not signs.
Considered and dropped in v1: an income promise ("earn up to ..."): 27 eligible postings in
the probe, almost all ordinary pay ranges.

The text of a posting is read only when the hold-back guard (holdback-v1) lets a
development read see it; a withheld posting is "not checked", never "no sign".

    python -m governance.warning_signs show        # counts in the current corpus profile
    python -m governance.warning_signs probe N     # N masked example matches per sign
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from dataclasses import asdict, dataclass

# v1.1 (2026-12-10, before the manual check was drawn): pattern faults found by reading
# masked v1 matches, repaired without changing what a sign means. "application feel"
# matched "application fee" (no word end); "wa" inside an address ("@x.wa.gov") read as
# WhatsApp; the application word and the app could stand in different sentences; a bare
# "applications" (a developer's "applications (... whatsapp)") counted as applying; a
# notice ("neither ... nor ... charge", "fake application fees") read as a request; and
# a 0-prefixed number abroad read as an Indonesian mobile number. EXP-064.
# v1.2 (same day, still before the draw): the fee sign read sentences that ask the
# candidate for nothing: clauses on recruitment agencies' placement fees, professional
# registration fees the employer pays, and fraud notices worded as "induce you to pay"
# or "apabila anda diminta membayar ... agar diabaikan". General kinds of text, not
# postings of this corpus; a coworking-space description and a duty ("refunds,
# processing fees") stay known false hits. EXP-064.
VERSION = "warning-signs-v1.2"
SIGNS = ("no_employer", "personal_email", "chat_application", "payment_request")
SIGN_TEXT = {
    "no_employer": "Nama pemberi kerja tidak dicantumkan",
    "personal_email": "Alamat surel pribadi (bukan domain perusahaan)",
    "chat_application": "Lamaran lewat aplikasi pesan atau nomor ponsel",
    "payment_request": "Permintaan membayar biaya",
}


@dataclass(frozen=True)
class WarningSignsConfig:
    no_employer: bool = True
    personal_email: bool = True
    chat_application: bool = True
    payment_request: bool = True
    # words before a chat app within which an application word makes it a sign
    chat_window_words: int = 6

    def on(self) -> tuple[str, ...]:
        return tuple(s for s in SIGNS if getattr(self, s))


DEFAULT = WarningSignsConfig()

# ---------------------------------------------------------------- no_employer
# Whole-value placeholders, compared after lower-casing and dropping punctuation.
EMPLOYER_PLACEHOLDERS = frozenset({
    "confidential", "company confidential", "confidential company", "confidential employer",
    "perusahaan rahasia", "dirahasiakan", "rahasia", "perusahaan dirahasiakan",
    "private advertiser", "private employer", "undisclosed", "undisclosed company",
    "undisclosed employer", "anonymous", "anonim", "hidden", "na", "n a", "none", "null",
    "nan", "tidak disebutkan", "not disclosed", "our client", "our clients", "client",
    "clients", "a client", "klien", "klien kami",
})
# "<recruiter> client(s)": the employer is a client the recruiter does not name
_CLIENT_SUFFIX = re.compile(r"^[\w .&'-]{0,40}\b(client|clients|klien)$")


def _text(value) -> str:
    """A field as text; None, NaN and pandas NA (empty parquet cells) become ''."""
    if value is None:
        return ""
    try:
        if value != value:                       # NaN
            return ""
    except TypeError:                            # pandas NA refuses comparison as bool
        return ""
    s = str(value)
    return "" if s.strip().lower() in ("nan", "none", "<na>") else s


def _norm_company(value) -> str:
    s = _text(value)
    if not s.strip():
        return ""
    s = re.sub(r"[^\w\s&'-]", " ", s.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def no_employer(company) -> str:
    """'' when an employer is named; else the code of the reason."""
    s = _norm_company(company)
    if not s or not re.search(r"\w", s):
        return "empty"
    if s in EMPLOYER_PLACEHOLDERS:
        return "placeholder"
    if _CLIENT_SUFFIX.match(s):
        return "client_placeholder"
    return ""


# ---------------------------------------------------------------- personal_email
PERSONAL_MAIL = re.compile(
    r"^(gmail\.com|googlemail\.com|yahoo\.[a-z.]+|ymail\.com|rocketmail\.com|"
    r"hotmail\.[a-z.]+|outlook\.[a-z.]+|live\.[a-z.]+|msn\.com|aol\.com|icloud\.com|"
    r"me\.com|mail\.com|proton\.(me|ch)|protonmail\.(com|ch)|pm\.me|gmx\.[a-z.]+|"
    r"yandex\.[a-z.]+|zoho\.com|mail\.ru|qq\.com|163\.com)$")
_EMAIL = re.compile(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)")


def personal_email(emails, text: str) -> str:
    """'' or 'domain:<domain>' of the first personal-mail address found."""
    for src in (_text(emails), text):
        if "@" not in src:                       # cheap test first: most texts have none
            continue
        for dom in _EMAIL.findall(src.lower()):
            dom = dom.rstrip(".")
            if PERSONAL_MAIL.match(dom):
                return f"domain:{dom}"
    return ""


# ---------------------------------------------------------------- chat_application
_CHAT_LINK = re.compile(r"wa\.me/|api\.whatsapp\.com/send|chat\.whatsapp\.com/|\bt\.me/")
# Indonesian mobile numbers: +62 8.., 62 8.., 08..; 10 to 13 digits in all. A number
# written with the country code counts anywhere; a 0-prefixed one only in a posting for
# Indonesia (v1.1: Dutch, Thai and Vietnamese office numbers had the same shape).
_MOBILE_ID = re.compile(r"(?<![\w+])(?:\+62|62|0)[\s.-]?8\d{1,2}(?:[\s.-]?\d{2,5}){2,3}(?!\d)")
_MOBILE_ID_CC = re.compile(r"(?<![\w+])(?:\+62|62)[\s.-]?8\d{1,2}(?:[\s.-]?\d{2,5}){2,3}(?!\d)")
# "wa" only as a word of its own, never inside an address or a domain ("@lcb.wa.gov");
# a full stop after it that ends the sentence ("via WA.") still counts
_CHAT_APP = r"(?:whats\s*app|(?<![@\w])(?<!\w\.)wa(?![@\w])(?!\.\w)|telegram|\bline\s+id\b)"
# application words only: "send notifications via WhatsApp" in a developer job is no sign,
# and neither is a bare "applications" (v1.1): it names the software, not the applying
_APPLY_WORD = (r"(?:(?:kirim\w*|send|submit|email)\s+(?:[\w-]+\s+){0,2}(?:cv|resume|lamaran|"
               r"berkas|portofolio|portfolio|applications?|surat|data\s+diri)|apply|"
               r"lamar\w*|melamar|daftar\w*|pendaftaran|hubungi|contact\s+(?:us|hr|me|our|the|kami))")
# between the application word and the app: no sentence end, no heading (v1.1)
_SEP = r"[^\w.!?;\n#]+"


def _near_pattern(window: int):
    """An application word, at most `window` words, then a chat app, all in one clause. The
    word class and the separator class are disjoint (word characters, then non-word
    characters that end no sentence): with overlapping classes ("/", "." and "-" in both)
    the engine backtracked exponentially on long descriptions (found 2026-12-10: the
    profile build never finished)."""
    return re.compile(_APPLY_WORD + _SEP + r"(?:\w+%s){0,%d}%s" % (_SEP, window, _CHAT_APP))


_CHAT_APP_RE = re.compile(_CHAT_APP)


def _names_a_chat_app(text: str) -> bool:
    """Cheap first gate (plain substring tests); the patterns below decide."""
    if "whats" in text or "telegram" in text or "line" in text:
        return True
    i = text.find("wa")
    while i != -1:                               # "wa" as a word, not inside "software"
        if (i == 0 or not text[i - 1].isalnum()) and (
                i + 2 >= len(text) or not text[i + 2].isalnum()):
            return True
        i = text.find("wa", i + 1)
    return False


def _chat_near_apply(text: str, window: int) -> bool:
    if not _names_a_chat_app(text):              # cheap test first: no app named, no sign
        return False
    if _near_pattern(window).search(text):
        return True
    # the app followed by a number: "WA: 0812...", "WhatsApp (+62) 8..."
    return bool(re.search(_CHAT_APP + r"\s*(?:only|saja)?\s*[:(]?\s*(?:\+?62|0)\s?\)?\s?8\d", text))


def _mobile_pattern(country: str):
    """The 0-prefixed form is an Indonesian mobile number only in a posting for Indonesia."""
    return _MOBILE_ID if _text(country).strip().upper() == "ID" else _MOBILE_ID_CC


def chat_application(text: str, cfg: WarningSignsConfig = DEFAULT, country: str = "") -> str:
    if ("wa.me/" in text or "whatsapp.com/" in text or "t.me/" in text) and _CHAT_LINK.search(text):
        return "link"
    if _chat_near_apply(text, cfg.chat_window_words):
        return "app_named"
    if _mobile_pattern(country).search(text):
        return "mobile_number"
    return ""


# ---------------------------------------------------------------- payment_request
_PAY = re.compile(
    r"(?:biaya|uang)\s+(?:pendaftaran|administrasi|admin|pelatihan|training|jaminan|seragam|"
    r"deposit|registrasi|tes|test|interview|wawancara|medical|medis|penempatan|"
    r"pengurusan|proses)"
    r"|dipungut\s+biaya|(?:membayar|bayar|transfer|mentransfer)\s+(?:biaya|uang|sejumlah|dp\b)"
    r"|(?:registration|application|processing|training|placement|interview|onboarding|"
    r"equipment|uniform|visa\s+processing)\s+fees?\b"
    r"|pay\s+(?:a|the|an|your)?\s*(?:fee|deposit)\b|(?:security|refundable|upfront)\s+deposit")
# a sentence with one of these is a notice or a disclaimer, not a request (v1.1 adds
# "neither ... nor", "fake", "trick", "scammer", "identity theft"; v1.2 adds the agency
# clauses, fees the employer pays, and further notice wording)
_NOT_A_REQUEST = re.compile(
    r"\b(?:tidak|tak|tanpa|bukan|jangan|never|not|no|neither|nor|without|free|gratis|waive\w*|"
    r"penipuan|waspada|hati-hati|beware|fraud\w*|scam\w*|phishing|fake|palsu|trick\w*|"
    r"identity\s+theft|fictitious|fictional|induce\w*|abaikan|diabaikan|hiraukan|"
    r"(?:apabila|jika|bila)\s+anda\s+diminta|if\s+you\s+are\s+(?:ever\s+)?asked|"
    r"fee\s+agreements?|eligible\s+for\s+placement\s+fees?|agenc(?:y|ies)\s+seeking|"
    r"(?:staffing|employment|recruit\w*)\s+agenc(?:y|ies)|search\s+firms?|"
    r"fees?\s+(?:are\s+|will\s+be\s+)?paid(?!\s+by\s+(?:the\s+)?(?:candidate|applicant|you))|"
    r"ditanggung|dibayarkan?\s+oleh|reimburs\w*|covered|sponsor\w*|we\s+(?:will\s+)?pay|"
    r"kami\s+(?:akan\s+)?(?:membayar|menanggung)|(?:company|employer)\s+(?:will\s+)?pays?)\b")
_SENT_SPLIT = re.compile(r"[.!?;\n•·]+")


_PAY_WORDS = re.compile(r"biaya|uang|fee|deposit|bayar|transfer|dipungut")


def payment_request(text: str) -> str:
    if not _PAY_WORDS.search(text) or not _PAY.search(text):   # cheap test first
        return ""
    for sent in _SENT_SPLIT.split(text):
        m = _PAY.search(sent)
        if m and not _NOT_A_REQUEST.search(sent):
            return "fee"
    return ""


# ---------------------------------------------------------------- one posting
_TAG = re.compile(r"<[^>]+>")


def plain(description) -> str:
    """Lower-cased text without HTML tags (block tags become line breaks)."""
    s = _text(description)
    s = re.sub(r"(?i)<\s*(?:br|/p|/li|/div|/h\d)\s*/?\s*>", "\n", s)
    s = html.unescape(_TAG.sub(" ", s))
    s = s.replace("\\n", "\n").replace("**", " ")
    return s.lower()


def signs(description, company, emails=None, cfg: WarningSignsConfig = DEFAULT,
          country: str = "") -> dict:
    """{sign: code or ''} for one posting; a switched-off sign is always ''. `country` is
    the posting's ISO code (only the mobile-number reading uses it)."""
    text = plain(description)
    out = {s: "" for s in SIGNS}
    if cfg.no_employer:
        out["no_employer"] = no_employer(company)
    if cfg.personal_email:
        out["personal_email"] = personal_email(emails, text)
    if cfg.chat_application:
        out["chat_application"] = chat_application(text, cfg, country)
    if cfg.payment_request:
        out["payment_request"] = payment_request(text)
    return out


def evidence(description, company, emails=None, cfg: WarningSignsConfig = DEFAULT,
             country: str = "") -> list[dict]:
    """For the explorer's one-posting view: each sign found with a MASKED snippet (no
    e-mail address, no phone digits, no company name)."""
    text = plain(description)
    found = signs(description, company, emails, cfg, country)
    out = []
    for s in SIGNS:
        code = found[s]
        if not code:
            continue
        snippet = ""
        if s == "personal_email":
            snippet = f"alamat surel di domain {code.split(':', 1)[1]}"
        elif s == "no_employer":
            snippet = {"empty": "kolom perusahaan kosong",
                       "placeholder": "kolom perusahaan berisi nama pengganti",
                       "client_placeholder": "kolom perusahaan menyebut «klien» tanpa nama"}[code]
        else:
            m = None
            if s == "chat_application":
                for pat in (_CHAT_LINK, _near_pattern(cfg.chat_window_words),
                            re.compile(_CHAT_APP), _mobile_pattern(country)):
                    m = pat.search(text)
                    if m:
                        break
            else:
                for sent in _SENT_SPLIT.split(text):
                    if _PAY.search(sent) and not _NOT_A_REQUEST.search(sent):
                        snippet = sent.strip()
                        break
            if m is not None and not snippet:
                snippet = text[max(0, m.start() - 60): m.end() + 60]
            snippet = mask(snippet)
        out.append({"sign": s, "code": code, "text": SIGN_TEXT[s], "snippet": snippet[:260]})
    return out


def mask(s: str) -> str:
    s = _EMAIL.sub(lambda m: f"<surel@{m.group(1)}>", s)
    s = re.sub(r"(wa\.me/|t\.me/|whatsapp\.com/\S*)\S*", r"\1…", s)
    s = re.sub(r"\d[\d\s.-]{5,}\d", "<nomor>", s)
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------- many postings
def scan(frame, cfg: WarningSignsConfig = DEFAULT):
    """Signs for a frame with posting_id, description, company and (optionally) emails and
    country_iso. The caller has already applied the hold-back guard. Returns posting_id,
    one column `ws_<sign>` (bool) per sign, `ws_codes` and `ws_n`."""
    import pandas as pd
    rows = []
    has_emails = "emails" in frame.columns
    has_country = "country_iso" in frame.columns
    for r in frame.itertuples(index=False):
        f = signs(getattr(r, "description", ""), getattr(r, "company", ""),
                  getattr(r, "emails", "") if has_emails else "", cfg,
                  getattr(r, "country_iso", "") if has_country else "")
        row = {"posting_id": str(r.posting_id)}
        codes = []
        for s in SIGNS:
            row[f"ws_{s}"] = bool(f[s])
            if f[s]:
                codes.append(f"{s}:{f[s]}")
        row["ws_codes"] = ",".join(codes)
        row["ws_n"] = len(codes)
        rows.append(row)
    cols = ["posting_id"] + [f"ws_{s}" for s in SIGNS] + ["ws_codes", "ws_n"]
    return pd.DataFrame(rows, columns=cols)


def config_record(cfg: WarningSignsConfig = DEFAULT) -> dict:
    return {"version": VERSION, **asdict(cfg),
            "n_placeholders": len(EMPLOYER_PLACEHOLDERS)}


# ---------------------------------------------------------------- command line
def _show() -> None:
    from governance import corpus_profile as CP
    df = CP.load_postings()
    if df is None or "ws_n" not in df:
        print("the corpus profile has no warning signs yet: "
              "run `python -m governance.corpus_profile build`")
        return
    el = df[df["eligible"] & df["ws_checked"]]
    print(json.dumps({
        "version": VERSION, "eligible_checked": int(len(el)),
        "by_sign": {s: int(el[f"ws_{s}"].sum()) for s in SIGNS},
        "with_any_sign": int((el["ws_n"] > 0).sum()),
        "by_stratum_any": {k: int(v) for k, v in
                           el[el["ws_n"] > 0]["stratum"].value_counts().items()},
    }, indent=2))


def _probe(n: int) -> None:
    """Masked example matches per sign from the eligible postings development may read."""
    import random
    from governance import corpus_profile as CP
    df = CP.load_postings()
    if df is None or "ws_n" not in df:
        print("build the corpus profile first")
        return
    rng = random.Random(20261210)
    el = df[df["eligible"] & df["ws_checked"] & (df["ws_n"] > 0)]
    for s in SIGNS:
        ids = el[el[f"ws_{s}"]][["posting_id", "first_batch"]].values.tolist()
        rng.shuffle(ids)
        print(f"\n== {s}: {len(ids)} eligible postings")
        for pid, batch in ids[:n]:
            for e in CP.posting_warning_signs(pid, batch) or []:
                if e["sign"] == s:
                    print(f"    [{e['code']}]", e["snippet"][:220])


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["show", "probe"])
    ap.add_argument("n", nargs="?", type=int, default=8)
    a = ap.parse_args()
    _show() if a.command == "show" else _probe(a.n)


if __name__ == "__main__":
    main()
