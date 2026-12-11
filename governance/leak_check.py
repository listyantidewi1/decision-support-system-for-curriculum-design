"""One leak check for anything that leaves the computer ("leak-check-v2").

The corpus is local only (CLAUDE.md §6) and the repository is public. Two kinds of file
leave this computer: tracked files (checked by `tests/test_public_repo_hygiene.py`, which
imports the posting-id pattern from here, so there is one pattern) and the files a person
sends to someone, such as the expert review workbooks of `competency.review_package`. For
the second kind this module masks, counts and fails closed:

    posting id     the study's record id (u- + 16 hex) and the platform ids of the earlier
                   pipeline (in-, js-, gl-, kb-, kl-, kn-, li- + hex)       -> "[id]"
    internal id    the chain's cluster, competency and evidence ids, which lead back to a
                   posting through the local run files                 -> "[kode internal]"
    URL            http(s)://…, www.…; a bare domain with a .com ending or an Indonesian
                   or regional second-level ending (co.id, com.sg, ...); a domain of
                   three or more parts with a common ending (.net, .io, .org, .id, .sg,
                   .ai, ...); ANY domain with such an ending followed by a path
                   ("rekaan.id/karir", "jobs.rekaan.net/7"); and the short-link hosts
                   (bit.ly, forms.gle, lnkd.in, wa.me, s.id, ...), with or without a path.
                   A technology written like a domain ("ASP.NET/MVC", "Socket.IO/...") is
                   not a link (TECH_HOSTS)                              -> "[tautan]"
    e-mail                                                             -> "[surel]"
    phone number   a + or 0 followed by at least nine digits, or 62 (Indonesia's code
                   written without +) followed by digits, ten in all   -> "[telepon]"
    employer name  the name a posting records for its employer, read locally from the raw
                   batches (`gold_standard.posting_keys` reads the same field). In the
                   posting's OWN sentences both the recorded name and the name without its
                   legal form ("PT", "Tbk", "Ltd", "Indonesia", ...) are masked. In every
                   other string of an outgoing file the recorded names of all postings the
                   file shows are masked, except a name that is, or is a whole-word part
                   of, an exempt term: a technology the postings ask for or a platform name
                   (an employer called like its product, "Rekaan" of "Rekaan Cloud
                   Platform": masking the product in a tool list would hide content and
                   protect no posting)
                                                                   -> "[nama perusahaan]"

Matching is on whole words, case-insensitive; a name with fewer than four letters is not
searched (it is counted). The list of names must be readable AND cover the postings a file
shows: `employer_names()` raises `EmployerListUnavailable` instead of returning an empty
list, and `require_employer_coverage()` raises it when fewer than MIN_EMPLOYER_COVERAGE of
the shown postings have a recorded name (a stale or mismatched raw folder reads fine and
matches nothing), so a builder cannot pass by having nothing to compare with.

What this cannot do: find an employer named in a sentence of ANOTHER posting, a brand that
is not the recorded company name, or a person's name; nor a bare two-part domain with an
ending other than .com and the second-level endings above ("rekaan.org" without a path),
because "ASP.NET" and "Socket.IO" have that shape. A person reads every outgoing package
before it is sent; the counts tell them where to look.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

LEAK_CHECK_VERSION = "leak-check-v2"

# the id shapes of the corpus: the study's own record id, and the platform ids of the earlier
# pipeline (Indeed in-…, Jobstreet js-…, Glints gl-…, Kalibrr kb-…, Kitalulus kl-…,
# Kemnaker kn-…, LinkedIn li-…)
ID_PATTERN = re.compile(r"\b(?:u-[0-9a-f]{16}|(?:in|js|gl|kb|kl|kn|li)-[0-9a-f]{12,})\b")
INVENTED_IDS = frozenset({"u-aaaaaaaaaaaaaaaa", "u-0123456789abcdef"})
# cluster / family ids ("cluster_h0215", "cluster_h0215.practice"), competency ids
# ("comp-cluster_h0215@C3") and the tail of an evidence id ("#004:0-52:SH")
INTERNAL_ID_PATTERN = re.compile(
    r"(?:\bcomp-)?\bcluster_[A-Za-z0-9]+(?:\.[A-Za-z0-9-]+)*(?:@(?:C[1-6]|none))?"
    r"|#\d{3}(?::\d+-\d+:[A-Z]{2})?(?!\d)")
# endings a bare domain is masked with (v1), the common endings that make a link of a domain
# with a path or of three or more parts (v2), and the short-link hosts (v2)
BARE_ENDINGS = ("co.id", "ac.id", "go.id", "or.id", "web.id", "my.id", "com.sg", "com.my",
                "com.au", "com.ph", "com.vn", "co.th", "co.uk", "com")
LINK_ENDINGS = ("net", "org", "io", "id", "sg", "my", "ai", "ly", "gle", "in", "me", "co", "app",
                "dev", "jobs", "careers", "info", "biz", "ph", "vn", "th", "au", "uk", "us", "ca",
                "de", "nl", "jp", "hk", "tw", "cn", "kr", "gl", "ee", "at", "gd", "gy", "to",
                "link", "site", "online", "xyz", "page", "edu", "gov")
SHORT_LINK_HOSTS = ("bit.ly", "forms.gle", "lnkd.in", "wa.me", "s.id", "t.me", "goo.gl",
                    "linktr.ee", "shorturl.at", "tinyurl.com", "cutt.ly", "rb.gy", "t.co", "ow.ly",
                    "buff.ly", "rebrand.ly", "bit.do", "is.gd", "v.gd")
# technologies written like a domain: never a link, with or without a path
TECH_HOSTS = frozenset({"asp.net", "vb.net", "ado.net", "dot.net", "socket.io", "system.io",
                        "deno.land"})
_ALT = lambda xs: "|".join(re.escape(x) for x in sorted(xs, key=len, reverse=True))  # noqa: E731
_PATH = r"/[^\s<>\"')\]]+"
_LABEL = r"[a-z0-9][a-z0-9-]*"
URL_PATTERN = re.compile(
    rf"(?i)\b(?:https?://|www\.)[^\s<>\"')\]]+"
    rf"|(?<![\w@.-])(?:{_ALT(SHORT_LINK_HOSTS)})\b(?:{_PATH})?"
    rf"|(?<![\w@.-]){_LABEL}(?:\.[a-z0-9-]+)*\.(?:{_ALT(BARE_ENDINGS)})\b(?:/[^\s<>\"')\]]*)?"
    rf"|(?<![\w@.-]){_LABEL}(?:\.[a-z0-9-]+)*\.(?:{_ALT(LINK_ENDINGS)}){_PATH}"
    rf"|(?<![\w@.-]){_LABEL}\.{_LABEL}(?:\.[a-z0-9-]+)*\.(?:{_ALT(LINK_ENDINGS)})\b(?![.-]?\w)")
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
# "62" (Indonesia's code without "+") only where a number can begin: not inside a dotted code
# such as an SKKNI unit "J.620100.004.02", and with a non-zero digit next (an Indonesian
# number never has 0 after the country code; "620100" is a code)
PHONE_PATTERN = re.compile(
    r"(?<![\w+])(?:\+\d|0|(?<![./-])62(?=[\s().-]?[1-9]))[\d\s().-]{7,}\d(?![\w])")
MIN_PHONE_DIGITS = 9
MIN_PHONE_DIGITS_62 = 10        # "62 812 3456 7890"; fewer digits after 62 is a number
MIN_NAME_LETTERS = 4
# share of the postings a file shows that must have a recorded employer name
MIN_EMPLOYER_COVERAGE = 0.90


def is_tech_link(text: str) -> bool:
    """A match of URL_PATTERN that names a technology ("ASP.NET/MVC"), not a link."""
    host = re.split(r"[/:]", str(text), maxsplit=1)[0].lower()
    return host in TECH_HOSTS


def is_phone(text: str) -> bool:
    """A match of PHONE_PATTERN with enough digits to be a phone number."""
    s = str(text).strip()
    digits = sum(ch.isdigit() for ch in s)
    return digits >= (MIN_PHONE_DIGITS_62 if s.startswith("62") else MIN_PHONE_DIGITS)

MASKS = {"posting_id": "[id]", "internal_id": "[kode internal]", "url": "[tautan]",
         "email": "[surel]", "phone": "[telepon]", "employer": "[nama perusahaan]"}
_MASK_RE = re.compile("|".join(re.escape(m) for m in MASKS.values()))


class LeakError(RuntimeError):
    """Something of a forbidden shape is in a string that is about to leave the computer."""


class EmployerListUnavailable(RuntimeError):
    """The employer names could not be read: nothing may be written."""


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip()


def _letters(text: str) -> int:
    return sum(ch.isalpha() for ch in text)


def name_variants(company: str) -> list[str]:
    """The recorded name and the name without legal-form tokens, each with at least
    MIN_NAME_LETTERS letters (a shorter one cannot be searched without masking words)."""
    from gold_standard import LEGAL_FORM_TOKENS
    full = _norm(company)
    tokens = re.findall(r"[^\W_]+(?:[&'.-][^\W_]+)*", full)
    loose = " ".join(t for t in tokens if t.casefold() not in LEGAL_FORM_TOKENS)
    out = []
    for v in (full, loose):
        if v and _letters(v) >= MIN_NAME_LETTERS and v.casefold() not in {o.casefold() for o in out}:
            out.append(v)
    return out


_TOKEN = re.compile(r"[^\W_]+")


def _words(text: str) -> tuple[str, ...]:
    return tuple(t.casefold() for t in _TOKEN.findall(_norm(text)))


def _word_runs(terms: Iterable[str]) -> set[tuple[str, ...]]:
    """Every run of consecutive words of every term ("google cloud platform" gives
    ("google",), ("google", "cloud"), ...): a name equal to one is part of the term."""
    out = set()
    for term in terms:
        w = _words(term)
        out.update(w[i:j] for i in range(len(w)) for j in range(i + 1, len(w) + 1))
    return out


class NameMatcher:
    """Finds names as whole-word token sequences, case-insensitively, in time linear in the
    text (a regular-expression alternation of thousands of names is not). Punctuation and
    spacing between the words of a name are ignored: "PT. Contoh Maju" is found as
    "PT Contoh Maju"."""

    def __init__(self, names: Iterable[str]):
        self.by_first: dict[str, list[tuple[str, ...]]] = {}
        self.n = 0
        for n in {_norm(x) for x in names if x}:
            toks = tuple(t.casefold() for t in _TOKEN.findall(n))
            if toks and sum(map(len, toks)) >= MIN_NAME_LETTERS:
                self.by_first.setdefault(toks[0], []).append(toks)
                self.n += 1
        for v in self.by_first.values():
            v.sort(key=len, reverse=True)

    def __bool__(self):
        return self.n > 0

    def spans(self, text: str) -> list[tuple[int, int]]:
        toks = [(m.group(0).casefold(), m.start(), m.end()) for m in _TOKEN.finditer(text)]
        out, i = [], 0
        while i < len(toks):
            hit = 0
            for cand in self.by_first.get(toks[i][0], ()):
                if tuple(t[0] for t in toks[i:i + len(cand)]) == cand:
                    hit = len(cand)
                    break
            if hit:
                out.append((toks[i][1], toks[i + hit - 1][2]))
                i += hit
            else:
                i += 1
        return out

    def sub(self, text: str, mask: str) -> tuple[str, int]:
        spans = self.spans(text)
        for a, b in reversed(spans):
            text = text[:a] + mask + text[b:]
        return text, len(spans)


def employer_names(posting_ids: Iterable[str] | None = None, raw_root: Path | None = None
                   ) -> dict[str, str]:
    """posting id -> the company name it records (first sighting, as
    `gold_standard.posting_keys` reads it). Postings with no company are left out.
    Raises EmployerListUnavailable when no raw batch can be read."""
    try:
        import pandas as pd
        from gold_standard import posting_keys as PK
        root = Path(raw_root) if raw_root else PK.RAW_ROOT
        paths = PK._raw_batch_paths(root)                               # noqa: SLF001
        if not paths:
            raise FileNotFoundError(f"no batch-*/records.parquet under {root}")
        frames = [pd.read_parquet(p, columns=["source_record_id", "acquisition_timestamp",
                                              "company"]) for p in paths]
    except EmployerListUnavailable:
        raise
    except Exception as exc:                                                # noqa: BLE001
        raise EmployerListUnavailable(f"employer names cannot be read: {type(exc).__name__}: "
                                      f"{exc}") from exc
    raw = (pd.concat(frames, ignore_index=True)
           .sort_values(["acquisition_timestamp", "source_record_id"], kind="stable")
           .drop_duplicates("source_record_id"))
    if posting_ids is not None:
        raw = raw[raw["source_record_id"].isin(set(map(str, posting_ids)))]
    out = {}
    for pid, company in zip(raw["source_record_id"].astype(str), raw["company"]):
        if not PK.is_missing_hash(company) and _norm(company):
            out[pid] = _norm(company)
    return out


def employer_coverage(posting_ids: Iterable[str], employer_of: Mapping[str, str]) -> dict:
    """How many of the postings a file shows have a recorded employer name."""
    shown = {str(p) for p in posting_ids}
    n_with = sum(1 for p in shown if employer_of.get(p))
    return {"n_postings_shown": len(shown), "n_with_recorded_employer": n_with,
            "share": round(n_with / len(shown), 4) if shown else None,
            "min_share": MIN_EMPLOYER_COVERAGE}


def require_employer_coverage(posting_ids: Iterable[str], employer_of: Mapping[str, str],
                              min_share: float = MIN_EMPLOYER_COVERAGE) -> dict:
    """Fail closed when the names read do not cover the postings a file shows: none at all,
    or a share below `min_share` (a raw folder that reads fine but holds other postings).
    Returns the coverage."""
    cov = employer_coverage(posting_ids, employer_of)
    if cov["n_postings_shown"] and (cov["n_with_recorded_employer"] == 0
                                    or cov["share"] < min_share):
        raise EmployerListUnavailable(
            f"employer names cover {cov['n_with_recorded_employer']} of the "
            f"{cov['n_postings_shown']} postings shown (bar {min_share:.0%}): the raw batches "
            f"read do not hold these postings. Nothing was written.")
    return cov


@dataclass
class Scrubber:
    """Masks every forbidden shape in a string and counts what it masked.

    `employer_of`: posting id -> recorded company name, for the postings whose sentences the
    file shows (from `employer_names`). `exempt`: technologies the postings ask for and
    platform names; a company name equal to one, or a whole-word part of one, is masked only
    in its own posting's sentences. `names_in_every_string`: False keeps employer masking to
    the posting's own sentences (an ablation; the default is on)."""
    employer_of: Mapping[str, str]
    exempt: Iterable[str] = ()
    names_in_every_string: bool = True
    counts: dict = field(default_factory=lambda: {k: 0 for k in MASKS})
    n_names_too_short: int = 0

    def __post_init__(self):
        exempt = _word_runs(self.exempt)
        self._own: dict[str, NameMatcher] = {}
        package = set()
        for pid, name in self.employer_of.items():
            variants = name_variants(name)
            if not variants:
                self.n_names_too_short += 1
            if _words(name) not in exempt and _letters(name) >= MIN_NAME_LETTERS:
                package.add(_norm(name))
        self.package_names = sorted(package)
        self._package = NameMatcher(package) if self.names_in_every_string else None

    def _own_regex(self, posting_id: str | None):
        if not posting_id or posting_id not in self.employer_of:
            return None
        if posting_id not in self._own:
            self._own[posting_id] = NameMatcher(name_variants(self.employer_of[posting_id]))
        return self._own[posting_id]

    def _sub(self, pattern, kind, text, keep=None):
        def repl(m):
            if keep and keep(m.group(0)):
                return m.group(0)
            self.counts[kind] += 1
            return MASKS[kind]
        return pattern.sub(repl, text)

    def scrub(self, text, posting_id: str | None = None):
        """The string with every forbidden shape masked; non-strings pass unchanged."""
        if not isinstance(text, str) or not text:
            return text
        text = self._sub(EMAIL_PATTERN, "email", text)
        text = self._sub(URL_PATTERN, "url", text, keep=is_tech_link)
        text = self._sub(ID_PATTERN, "posting_id", text)
        text = self._sub(INTERNAL_ID_PATTERN, "internal_id", text)
        text = self._sub(PHONE_PATTERN, "phone", text, keep=lambda s: not is_phone(s))
        for matcher in (self._own_regex(posting_id), self._package):
            if matcher:
                text, n = matcher.sub(text, MASKS["employer"])
                self.counts["employer"] += n
        return text

    def leaks(self, text) -> list[tuple[str, str]]:
        """(kind, matched text) of everything forbidden that is still in `text`."""
        return find_leaks(text, self._package or ())


def find_leaks(text, names: "Iterable[str] | NameMatcher" = ()) -> list[tuple[str, str]]:
    """Everything of a forbidden shape in `text` (mask tokens themselves excluded). `names`:
    employer names, or a NameMatcher built from them once for many strings."""
    if not isinstance(text, str) or not text:
        return []
    text = _MASK_RE.sub(" ", text)
    found = [("posting_id", m) for m in ID_PATTERN.findall(text) if m not in INVENTED_IDS]
    found += [("internal_id", m.group(0)) for m in INTERNAL_ID_PATTERN.finditer(text)]
    found += [("url", m.group(0)) for m in URL_PATTERN.finditer(text)
              if not is_tech_link(m.group(0))]
    found += [("email", m.group(0)) for m in EMAIL_PATTERN.finditer(text)]
    found += [("phone", m.group(0)) for m in PHONE_PATTERN.finditer(text) if is_phone(m.group(0))]
    matcher = names if isinstance(names, NameMatcher) else NameMatcher(names)
    found += [("employer", text[a:b]) for a, b in matcher.spans(text)]
    return found


def assert_clean(strings: Iterable[tuple[str, object]],
                 names: "Iterable[str] | NameMatcher" = ()) -> int:
    """Fail closed: raise LeakError when any (where, value) holds a forbidden shape. The
    message names the place and the kind, never the text found. Returns the strings read."""
    matcher = names if isinstance(names, NameMatcher) else NameMatcher(names)
    n, bad = 0, []
    for where, value in strings:
        n += 1
        for kind, _text in find_leaks(value, matcher):
            bad.append((where, kind))
    if bad:
        kinds: dict[str, int] = {}
        for _w, k in bad:
            kinds[k] = kinds.get(k, 0) + 1
        raise LeakError(f"{len(bad)} forbidden strings ({kinds}); first at "
                        f"{', '.join(w for w, _ in bad[:5])}. Nothing was written.")
    return n


def workbook_strings(wb) -> Iterable[tuple[str, object]]:
    """(sheet!cell, value) of every non-empty cell of an openpyxl workbook, and the sheet
    titles, for `assert_clean` before the workbook is saved."""
    for ws in wb.worksheets:
        yield f"{ws.title}!title", ws.title
        for row in ws.iter_rows():
            for c in row:
                if c.value is not None:
                    yield f"{ws.title}!{c.coordinate}", c.value
