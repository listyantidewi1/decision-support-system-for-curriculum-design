"""Inter-annotator agreement (IAA) + adjudication for the gold standard (Paket B,
step B-5), faithful to guideline AG-RPL-LIMA-v3.0.

Three expert annotators (AV / AI / AD) judge each sampled sentence independently
(Bagian 10.1). This module reads their work — in any of the three delivery formats
the package emits — and reports agreement at three levels, then stages disagreements
for adjudication.

  1. Sentence level (nominal categories, 3 raters):
       * relevance  {RELEVANT, NON_RELEVANT, UNCERTAIN}
       * has_5tag   {YA, TIDAK}
     -> Fleiss' kappa (complete cases) + Krippendorff's alpha (handles the sentences
        an annotator left unjudged) + observed agreement + pairwise Cohen's kappa.

  2. Span level (SH/SS/KN/TT/WB with char offsets):
       * span-F1, pairwise and micro-averaged, under three match rules —
         exact (identical offsets+label), overlap (IoU>=0.5 + same label), and
         boundary-only (IoU>=0.5, label ignored). The exact->overlap gap is boundary
         disagreement; the overlap->boundary gap is label confusion.
       * per-tag span-F1 (which of the five tags are reliable).

  3. Token level (chance-corrected span agreement): each sentence is tokenized and
     every token gets the label of its covering span (or 'O'); tokens then become
     units with one label per annotator -> Fleiss / Krippendorff over {O,SH,SS,KN,TT,WB}.
     This is the chance-corrected counterpart to span-F1 (which has no chance baseline).

Adjudication: a provisional gold by majority (sentence) / unanimity (span), plus an
adjudication queue of every item that was not unanimous, laid out for the lead to
resolve. Nothing here finalizes gold — it prepares the adjudicator's worksheet.

Run:  .venv-ml\\Scripts\\python.exe -m gold_standard.iaa [--split pilot_100]
          [--format json|csv|xlsx] [--ann-dir DIR] [--out-dir DIR]
          [--allow-foreign-ids]
Reads   DATA/gold_standard/annotations/<split>_<AV|AI|AD>.json   (default; app format)
        or worksheets/<split>_<code>.xlsx  or a dir of Form A-1 CSVs.
Writes  DATA/gold_standard/iaa/iaa_<split>_<stamp>.{json,md}
        DATA/gold_standard/iaa/adjudication_<split>_<stamp>.csv
        DATA/gold_standard/iaa/provisional_gold_<split>_<stamp>.json   (all gitignored)

Two provenance gates stand between a test run and the evidence directory, both
added 2026-11-17 after four reports from a four-sentence fixture were found
sitting in DATA/gold_standard/iaa/ labelled `split: pilot_100` with a
"substantial" Fleiss kappa (see DATA/gold_standard/_synthetic/):

  1. Every annotated sentence id must be in the split's sample, or the run is
     refused. `--allow-foreign-ids` lifts that, but then `--out-dir` must point
     outside the evidence directory — so a test run cannot be mistaken for
     reliability evidence rather than merely being discouraged from it.
  2. Input under a `_synthetic/` directory, or under one holding a
     SYNTHETIC_DO_NOT_CITE.md, cannot write to the evidence directory at all.

Each report records which directory it read and whether its ids were verified,
under `provenance`. `--ann-dir` used to redirect input only, which is how
synthetic numbers reached the real directory in the first place.
tests/test_iaa_provenance.py enforces all of this, with a negative control.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from . import ANNOTATORS, HAS_5TAG, RELEVANCE, TAGS

REPO_ROOT = Path(__file__).resolve().parents[1]
GS_DIR = REPO_ROOT / "DATA" / "gold_standard"
ANN_DIR = GS_DIR / "annotations"
WS_DIR = GS_DIR / "worksheets"
OUT_DIR = GS_DIR / "iaa"

TAG_SET = list(TAGS)                       # ["SH","SS","KN","TT","WB"]
TOKEN_LABELS = ["O"] + TAG_SET
_TOKEN_RE = re.compile(r"\S+")             # same tokenizer the annotator UI uses
# Deterministic last-resort tie-break for token labelling: alphabetically first
# tag wins (negated so the max() comparison in _token_labels picks it), so the
# result never depends on the order an annotator entered two identical spans.
_NEG_TAG_ORDER = {t: -i for i, t in enumerate(sorted(TAG_SET))}

# Per-file load problems (unresolvable / incomplete / duplicated rows), keyed by
# file name. Surfaced in the JSON + markdown report so a span that could not be
# read is visible to the researcher instead of looking like an annotator who
# simply marked nothing.
LOAD_PROBLEMS: dict[str, list[dict]] = {}

# Landis & Koch (1977) bands, INCLUSIVE upper bounds: <=.20 slight, <=.40 fair,
# <=.60 moderate, <=.80 substantial, else almost perfect. (A strict `<` test put
# every exact boundary value — .20/.40/.60/.80 — one band too high.)
_LK_BANDS = [(0.20, "slight"), (0.40, "fair"), (0.60, "moderate"),
             (0.80, "substantial")]


def interpret(k: float) -> str:
    if k != k:                             # NaN
        return "undefined"
    if k < 0:
        return "worse than chance"
    for hi, label in _LK_BANDS:
        if k <= hi:
            return label
    return "almost perfect"


# --------------------------------------------------------------------------- data
@dataclass
class Span:
    start: int
    end: int
    label: str

    def iou(self, other: "Span") -> float:
        lo, hi = max(self.start, other.start), min(self.end, other.end)
        inter = max(0, hi - lo)
        union = (self.end - self.start) + (other.end - other.start) - inter
        return inter / union if union > 0 else 0.0


@dataclass
class SentAnn:
    relevance: str = ""
    has_5tag: str = ""
    spans: list[Span] = field(default_factory=list)


# annotator_code -> { sentence_id -> SentAnn }
AnnSet = dict[str, dict[str, SentAnn]]


def _spans_from_records(recs) -> list[Span]:
    out = []
    for s in recs:
        try:
            st, en = int(s["start_char"]), int(s["end_char"])
        except (TypeError, ValueError, KeyError):
            continue
        lab = (s.get("label") or "").strip()
        if lab in TAGS and en > st:
            out.append(Span(st, en, lab))
    return out


def load_json(path: Path) -> dict[str, SentAnn]:
    """App autosave format: {sentence_id: {relevance, has_5tag, spans:[...]}}."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, SentAnn] = {}
    for sid, rec in raw.items():
        if sid == "_meta" or not isinstance(rec, dict):
            continue
        out[sid] = SentAnn(
            relevance=(rec.get("relevance") or "").strip(),
            has_5tag=(rec.get("has_5tag") or "").strip(),
            spans=_spans_from_records(rec.get("spans", [])),
        )
    return out


def load_form_a1_csv(path: Path) -> dict[str, SentAnn]:
    """Form A-1 CSV (one row per span; a span-less sentence is one empty-span row).

    Emits ONLY judged sentences (relevance set or at least one span), so the sid
    set matches the app's JSON loader and span-F1 is identical across formats —
    the CSV/xlsx export writes a filler row for every sampled sentence, including
    ones an annotator never judged, and those must not be counted as agreement."""
    df = pd.read_csv(path, dtype=str).fillna("")
    out: dict[str, SentAnn] = {}
    for sid, g in df.groupby("sentence_id"):
        first = g.iloc[0]
        recs = [r for _, r in g.iterrows()
                if str(r.get("label", "")).strip() in TAGS
                and str(r.get("start_char", "")).strip() != ""]
        spans = _spans_from_records(recs)
        relevance = str(first.get("relevance", "")).strip()
        has_5tag = str(first.get("has_5tag", "")).strip()
        # "Judged" includes a has_5tag-only answer: ignoring it dropped sentences
        # the JSON loader keeps, which is the very parity F6 set out to achieve.
        if not relevance and not spans and not has_5tag:
            continue                                 # unjudged filler row — skip
        out[str(sid)] = SentAnn(
            relevance=relevance,
            has_5tag=has_5tag,
            spans=spans,
        )
    return out


# The same rule as the annotation page (gold_standard/app.py): one definition in
# gold_standard/spans.py, so the same human judgement scores the same via the app and
# via the workbook (span-trim-v2 since 2026-12-03).
from gold_standard.spans import trim_span as _trim_offsets    # noqa: E402


def _norm_ws(s: str) -> str:
    return " ".join((s or "").split()).casefold()


def _find_candidates(text: str, needle: str) -> list[tuple[int, int]]:
    """Every match of `needle` in `text`, in position order.

    ONE permissive match set — whitespace-run- and case-insensitive — rather than
    a cascade of per-tier searches. The cascade counted `occurrence_no` against a
    different set at each tier, so occurrence 1 could silently bind to a later
    location than the one the annotator counted.

    Word-boundary lookarounds (applied only where the needle itself starts/ends
    with a word character, so '.NET' still matches) stop a short needle binding
    inside a longer word — matching 'API' inside 'APIs' produced wrong offsets
    that were still reported as successfully resolved."""
    toks = (needle or "").split()
    if not toks:
        return []
    core = r"\s+".join(re.escape(t) for t in toks)
    lead = r"(?<!\w)" if re.match(r"\w", needle) else ""
    trail = r"(?!\w)" if re.search(r"\w\Z", needle) else ""
    return [(m.start(), m.end())
            for m in re.finditer(lead + core + trail, text, re.IGNORECASE)]


def _resolve_span(text: str, txt: str, occ: int, start_char, end_char, lab: str,
                  occ_given: bool = True):
    """Locate a typed span. Returns (Span|None, ok, reason).

    `occ_given=False` means the annotator left occurrence_no blank. If the text
    occurs more than once the span still resolves to the first occurrence, but
    `reason` is prefixed AMBIGUOUS so the caller records it: silently picking one
    of several candidate locations is how a span ends up on the wrong characters.

    Offsets are trimmed with the UI's punctuation rule so a workbook span and the
    same span captured in the app agree exactly. The researcher-supplied
    start/end cells are a last resort and are ACCEPTED ONLY IF the text they
    point at actually equals the typed span_text — a bounds check alone let a
    stale or mistyped offset pair fabricate a span over unrelated characters."""
    cands = _find_candidates(text, txt)
    if cands:
        if occ < 1:
            occ = 1
        if occ <= len(cands):
            s, e = cands[occ - 1]
            s, e = _trim_offsets(text, s, e)
            if e > s:
                if not occ_given and len(cands) > 1:
                    return Span(s, e, lab), True, (
                        f"AMBIGUOUS: «{txt}» occurs {len(cands)} times and "
                        "occurrence_no was left blank — resolved to the first; "
                        "confirm this is the span the annotator meant")
                return Span(s, e, lab), True, "matched"
        else:
            return None, False, (f"occurrence_no={occ} but only {len(cands)} "
                                 f"occurrence(s) of this text exist")
    try:
        s, e = int(float(start_char)), int(float(end_char))
    except (TypeError, ValueError):
        pass
    else:
        if 0 <= s < e <= len(text) and _norm_ws(text[s:e]) == _norm_ws(txt):
            s, e = _trim_offsets(text, s, e)
            if e > s:
                return Span(s, e, lab), True, "researcher_offsets"
        return None, False, "start/end cells do not contain the typed span_text"
    return None, False, "text not found in sentence"


def _anns_from_anotasi_df(df: pd.DataFrame) -> tuple[dict[str, SentAnn], list[dict]]:
    """Parse a Form A-1 'Anotasi' sheet in ROW ORDER into judged-sentence anns.

    Rows are grouped into blocks by their SENTENCE marker so annotator-inserted
    overflow SPAN rows (blank row_type/sentence_id, as Excel 'Insert Row' leaves
    them) still attach to the current sentence.

    A row only opens a new sentence block if it is explicitly marked SENTENCE, or
    carries BOTH a sentence_id and sentence_text. Treating "any row with text in
    the sentence_text column" as a new sentence meant one stray autofilled or
    pasted cell opened a bogus block with an empty id, which then stole every
    following SPAN row from the real sentence.

    Returns (anns, problems); each problem is a dict with sentence_id, span_text
    and reason, so a dropped span is reported rather than silently lost."""
    df = df.fillna("")
    out: dict[str, SentAnn] = {}
    problems: list[dict] = []
    blocks: list[dict] = []
    cur = None

    def start_block(sid, stext, rel, tag, row_no):
        nonlocal cur
        cur = {"sid": sid, "text": stext, "spans": [], "relevance": rel,
               "has_5tag": tag, "row": row_no}
        blocks.append(cur)

    for row_no, (_, r) in enumerate(df.iterrows(), start=2):
        rtype = str(r.get("row_type", "")).strip().upper()
        sid = str(r.get("sentence_id", "")).strip()
        stext = str(r.get("sentence_text", ""))
        lab = str(r.get("label", "")).strip()
        txt = str(r.get("span_text", "")).strip()

        if rtype == "SENTENCE" or (rtype == "" and sid and stext.strip()):
            start_block(sid, stext, str(r.get("relevance", "")).strip(),
                        str(r.get("has_5tag", "")).strip(), row_no)
            continue
        if rtype != "SPAN" and not (txt or lab):
            continue                                  # blank spacer row
        if cur is None:
            problems.append({"sentence_id": "", "span_text": txt,
                             "reason": f"row {row_no}: span row before any SENTENCE row"})
            continue
        # A half-filled span row is a real annotator mistake, not a blank: report it.
        if not txt or lab not in TAGS:
            if txt or lab:
                problems.append({
                    "sentence_id": cur["sid"], "span_text": txt,
                    "reason": f"row {row_no}: incomplete span row "
                              f"(span_text={txt!r}, label={lab!r})"})
            continue
        occ_raw = str(r.get("occurrence_no", "")).strip()
        occ_given = occ_raw != ""
        try:
            occ = int(float(occ_raw)) if occ_given else 1
        except (TypeError, ValueError):
            occ, occ_given = 1, False
        span, ok, reason = _resolve_span(cur["text"], txt, occ, r.get("start_char"),
                                         r.get("end_char"), lab, occ_given=occ_given)
        if ok:
            cur["spans"].append(span)
            if reason.startswith("AMBIGUOUS"):
                problems.append({"sentence_id": cur["sid"], "span_text": txt,
                                 "reason": f"row {row_no}: {reason}"})
        else:
            problems.append({"sentence_id": cur["sid"], "span_text": txt,
                             "reason": f"row {row_no}: {reason}"})

    # Merge blocks that share a sentence_id instead of letting the later one
    # overwrite the earlier (which silently discarded the earlier block's spans).
    for b in blocks:
        if not b["sid"]:
            if b["spans"] or b["relevance"]:
                problems.append({"sentence_id": "", "span_text": "",
                                 "reason": f"row {b['row']}: sentence block with no "
                                           "sentence_id — dropped"})
            continue
        if not b["relevance"] and not b["spans"] and not b["has_5tag"]:
            continue                                  # unjudged — skip (JSON parity)
        prev = out.get(b["sid"])
        if prev is None:
            out[b["sid"]] = SentAnn(b["relevance"], b["has_5tag"], list(b["spans"]))
        else:
            merged = list(prev.spans)
            for s in b["spans"]:
                if s not in merged:
                    merged.append(s)
            out[b["sid"]] = SentAnn(prev.relevance or b["relevance"],
                                    prev.has_5tag or b["has_5tag"], merged)
            problems.append({"sentence_id": b["sid"], "span_text": "",
                             "reason": f"row {b['row']}: duplicate SENTENCE block for "
                                       "this sentence_id — blocks merged"})
    return out, problems


def load_xlsx(path: Path, expected_text: dict[str, str] | None = None) -> dict[str, SentAnn]:
    """Form A-1 workbook: derive span offsets from span_text (+ occurrence_no),
    taking sentence_text from the SENTENCE row. Captures annotator-inserted
    overflow SPAN rows, and reports every span it could not resolve.

    If `expected_text` is given (the sample parquet's sentence_text), every
    workbook cell is compared against it. The cell is editable and offsets are
    resolved against it, while token-level scoring uses the parquet text — so an
    edited cell silently decouples the offsets from the text being scored."""
    df = pd.read_excel(path, sheet_name="Anotasi", dtype=str)
    anns, problems = _anns_from_anotasi_df(df)
    if expected_text:
        seen = df.fillna("")
        for _, r in seen.iterrows():
            if str(r.get("row_type", "")).strip().upper() != "SENTENCE":
                continue
            sid = str(r.get("sentence_id", "")).strip()
            got = str(r.get("sentence_text", ""))
            want = expected_text.get(sid)
            if want is not None and _norm_ws(got) != _norm_ws(want):
                problems.append({
                    "sentence_id": sid, "span_text": "",
                    "reason": "sentence_text in the workbook differs from the "
                              "sample — span offsets were resolved against the "
                              "EDITED text and will not line up with scoring"})
    LOAD_PROBLEMS[Path(path).name] = problems
    if problems:
        shown = "; ".join(f"{p['sentence_id']}:«{p['span_text']}» {p['reason']}"
                          for p in problems[:8])
        print(f"WARNING: load_xlsx {Path(path).name}: {len(problems)} span row(s) "
              f"not usable — {shown}" + (" …" if len(problems) > 8 else ""), flush=True)
    return anns


def load_annotator_set(split: str, fmt: str = "json",
                       ann_dir: Path | None = None,
                       expected_text: dict[str, str] | None = None) -> AnnSet:
    """Discover and load the AV/AI/AD files for `split` in the requested format.
    `expected_text` (the sample's sentence_text) lets the workbook loader verify
    that nobody edited the sentence the offsets are resolved against."""
    loaders = {"json": (ann_dir or ANN_DIR, "{split}_{code}.json", load_json),
               "csv": (ann_dir or ANN_DIR, "{split}_{code}_form_a1.csv", load_form_a1_csv),
               "xlsx": (ann_dir or WS_DIR, "{split}_{code}.xlsx", load_xlsx)}
    base, pattern, loader = loaders[fmt]
    annset: AnnSet = {}
    for code in ANNOTATORS:
        p = base / pattern.format(split=split, code=code)
        if p.exists():
            annset[code] = (loader(p, expected_text) if fmt == "xlsx" else loader(p))
    return annset


# ------------------------------------------------------------------ metric kernels
def fleiss_kappa(table: np.ndarray) -> float:
    """Fleiss' kappa. `table` is N_items x K_categories of rater counts; every row
    must sum to the same n (raters per item). Returns NaN if undefined."""
    table = np.asarray(table, dtype=float)
    if table.size == 0:
        return float("nan")
    n_i = table.sum(axis=1)
    n = n_i[0]
    if n < 2 or not np.allclose(n_i, n):
        return float("nan")
    N = table.shape[0]
    P_i = (np.square(table).sum(axis=1) - n) / (n * (n - 1))
    P_bar = P_i.mean()
    p_j = table.sum(axis=0) / (N * n)
    P_e = np.square(p_j).sum()
    if np.isclose(P_e, 1.0):
        # Zero marginal variance (every rating in one category): kappa is 0/0,
        # i.e. UNDEFINED, not 1.0. Returning 1.0 here would publish a perfect
        # chance-corrected agreement for data that carries no information about
        # whether the raters can discriminate. Report observed agreement instead.
        return float("nan")
    return float((P_bar - P_e) / (1 - P_e))


def krippendorff_alpha(units: list[list[str]]) -> float:
    """Krippendorff's alpha for nominal data. `units` is a list of per-unit lists of
    observed category values (missing values simply omitted). Units with < 2 values
    are ignored. Returns NaN if undefined."""
    cats = sorted({v for u in units for v in u})
    if not cats:
        return float("nan")
    idx = {c: i for i, c in enumerate(cats)}
    K = len(cats)
    coincidence = np.zeros((K, K), dtype=float)
    for u in units:
        m = len(u)
        if m < 2:
            continue
        cnt = Counter(u)
        for c in cnt:
            for c2 in cnt:
                if c == c2:
                    pairs = cnt[c] * (cnt[c] - 1)
                else:
                    pairs = cnt[c] * cnt[c2]
                coincidence[idx[c], idx[c2]] += pairs / (m - 1)
    n_c = coincidence.sum(axis=1)
    n = n_c.sum()
    if n < 2:
        return float("nan")
    off = coincidence.sum() - np.trace(coincidence)          # sum_{c!=c'} o_cc'
    exp = float(np.sum(np.outer(n_c, n_c)) - np.sum(n_c * n_c))  # sum_{c!=c'} n_c n_c'
    if exp == 0:
        # Single observed category -> expected disagreement 0 -> alpha undefined.
        return float("nan")
    return float(1 - (n - 1) * off / exp)


BOOTSTRAP_ITERS = 2000
BOOTSTRAP_SEED = 42
# Every interval in the report is a two-sided percentile interval at this level,
# resampling SENTENCES. The Gate 2 rule (gold_standard.gate, main-gate-v1) reads
# the lower bounds and refuses a report computed with other settings.
CI_CONFIDENCE = 0.95
# A chance-corrected coefficient whose 95% CI is wider than this spans more than
# one Landis & Koch band, so it cannot support a point reliability claim — it is
# calibration-grade evidence only. At n=100 with 3 raters the expected width is
# ~0.28 at this study's prevalence, versus ~0.07 at n=1200.
CI_WIDTH_CLAIMABLE = 0.20


def _percentile_ci(samples, confidence: float = CI_CONFIDENCE) -> tuple[float, float, int]:
    vals = np.asarray([s for s in samples if s == s], dtype=float)
    if vals.size < 20:                      # too few non-degenerate resamples
        return float("nan"), float("nan"), int(vals.size)
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    tail = (1.0 - confidence) / 2.0 * 100.0
    return (float(np.percentile(vals, tail)), float(np.percentile(vals, 100.0 - tail)),
            int(vals.size))


def bootstrap_settings() -> dict:
    """What every interval of a report was computed with (read by the Gate 2 rule)."""
    return {"iters": BOOTSTRAP_ITERS, "seed": BOOTSTRAP_SEED, "confidence": CI_CONFIDENCE,
            "unit": "sentence", "method": "percentile"}


def bootstrap_fleiss_ci(table, iters: int = BOOTSTRAP_ITERS,
                        seed: int = BOOTSTRAP_SEED) -> tuple[float, float, int]:
    """Non-parametric 95% CI for Fleiss' kappa, resampling ITEMS with replacement."""
    table = np.asarray(table, dtype=float)
    if table.shape[0] < 2:
        return float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    n = table.shape[0]
    return _percentile_ci(fleiss_kappa(table[rng.integers(0, n, n)]) for _ in range(iters))


def bootstrap_alpha_ci(units: list[list[str]], iters: int = BOOTSTRAP_ITERS,
                       seed: int = BOOTSTRAP_SEED) -> tuple[float, float, int]:
    """Non-parametric 95% CI for Krippendorff's alpha, resampling UNITS."""
    if len(units) < 2:
        return float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    m = len(units)
    return _percentile_ci(
        krippendorff_alpha([units[i] for i in rng.integers(0, m, m)])
        for _ in range(iters))


def pabak(p_observed: float, k_categories: int) -> float:
    """Prevalence-adjusted bias-adjusted kappa: (k*Po - 1)/(k - 1).

    Reported ALONGSIDE kappa because kappa is prevalence-sensitive: at fixed rater
    accuracy, simulation of this study's design shows kappa falling 0.91 -> 0.60 as
    the dominant category goes 50% -> 95%, while observed agreement stays ~0.94.
    This sample is deliberately skewed (BORDERLINE_SHARE = 0.15), so a depressed
    kappa must be interpretable as skew rather than as rater disagreement."""
    if k_categories < 2 or p_observed != p_observed:
        return float("nan")
    return float((k_categories * p_observed - 1) / (k_categories - 1))


def _item_agreement(table: np.ndarray) -> np.ndarray:
    """Per-item observed agreement P_i = sum_j x_ij (x_ij - 1) / (n (n - 1)): the
    share of agreeing rater pairs on one item. Its mean is the observed agreement
    PABAK is computed from."""
    table = np.asarray(table, dtype=float)
    if table.size == 0:
        return np.zeros(0)
    n = table.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (table * (table - 1)).sum(axis=1) / (n * (n - 1))


def bootstrap_pabak_ci(table, k_categories: int, iters: int = BOOTSTRAP_ITERS,
                       seed: int = BOOTSTRAP_SEED, confidence: float = CI_CONFIDENCE
                       ) -> tuple[float, float, int]:
    """Percentile interval for PABAK, resampling ITEMS (sentences) with replacement.

    PABAK is a linear function of the observed agreement, so each resample is the
    mean per-item agreement of the drawn items, transformed. Vectorised: one draw
    matrix, no per-resample Python loop."""
    p_i = _item_agreement(table)
    if p_i.size < 2 or not np.all(np.isfinite(p_i)):
        return float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, p_i.size, (iters, p_i.size))
    po = p_i[idx].mean(axis=1)
    return _percentile_ci(((k_categories * po - 1) / (k_categories - 1)).tolist(), confidence)


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Pairwise Cohen's kappa over paired labels. NaN where kappa is undefined.

    Deliberately does NOT short-circuit constant vectors to 1.0: with zero
    marginal variance kappa is undefined, and scikit-learn's own NaN is the
    correct answer. Overriding it to 1.0 reports perfect chance-corrected
    agreement for data that cannot demonstrate any."""
    import warnings

    from sklearn.metrics import cohen_kappa_score
    if not a or not b or len(a) != len(b):
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return float(cohen_kappa_score(a, b))
        except Exception:
            return float("nan")


# ----------------------------------------------------------------- sentence level
def _categorical_iaa(annset: AnnSet, field_name: str, categories: list[str]) -> dict:
    coders = list(annset)
    all_sids = sorted({s for d in annset.values() for s in d})

    def val(code, sid):
        a = annset[code].get(sid)
        v = getattr(a, field_name) if a else ""
        return v if v in categories else ""

    # Krippendorff over every sentence with >= 2 judgements.
    units = []
    for sid in all_sids:
        vals = [val(c, sid) for c in coders]
        vals = [v for v in vals if v]
        if len(vals) >= 2:
            units.append(vals)
    alpha = krippendorff_alpha(units)

    # Fleiss over complete cases (all coders judged the sentence).
    complete = [sid for sid in all_sids if all(val(c, sid) for c in coders)]
    table = np.zeros((len(complete), len(categories)), dtype=float)
    for r, sid in enumerate(complete):
        for c in coders:
            table[r, categories.index(val(c, sid))] += 1
    kappa = fleiss_kappa(table) if complete else float("nan")

    observed = float(np.mean([
        (table[r] * (table[r] - 1)).sum() / (len(coders) * (len(coders) - 1))
        for r in range(len(complete))
    ])) if complete else float("nan")

    pairwise = {}
    for a, b in combinations(coders, 2):
        paired = [(val(a, s), val(b, s)) for s in all_sids if val(a, s) and val(b, s)]
        if paired:
            xa, xb = zip(*paired)
            pairwise[f"{a}-{b}"] = {
                "n": len(paired),
                "percent_agreement": float(np.mean([x == y for x, y in paired])),
                "cohen_kappa": cohen_kappa(list(xa), list(xb)),
            }

    dist = {c: Counter() for c in coders}
    for c in coders:
        for sid in all_sids:
            v = val(c, sid)
            if v:
                dist[c][v] += 1

    k_lo, k_hi, k_n = bootstrap_fleiss_ci(table) if complete else (float("nan"),) * 2 + (0,)
    a_lo, a_hi, a_n = bootstrap_alpha_ci(units) if units else (float("nan"),) * 2 + (0,)
    p_lo, p_hi, p_n = (bootstrap_pabak_ci(table, len(categories)) if complete
                       else (float("nan"),) * 2 + (0,))
    width = (k_hi - k_lo) if (k_hi == k_hi and k_lo == k_lo) else float("nan")
    # Marginal distribution pooled over coders: makes a zero/low-variance field
    # visible next to the coefficient instead of only inside per-coder counts.
    pooled = Counter()
    for c in coders:
        pooled.update(dist[c])
    total_marks = sum(pooled.values())
    return {
        "field": field_name,
        "n_sentences_any": len(units),
        "n_complete_cases": len(complete),
        "fleiss_kappa": kappa,
        "fleiss_interpretation": interpret(kappa),
        "fleiss_ci95": [k_lo, k_hi],
        "fleiss_ci95_width": width,
        "krippendorff_alpha": alpha,
        "krippendorff_alpha_ci95": [a_lo, a_hi],
        "observed_agreement": observed,
        "pabak": pabak(observed, len(categories)),
        "pabak_ci95": [p_lo, p_hi],
        "pabak_ci95_defined_resamples": p_n,
        "n_categories": len(categories),
        "claimable": bool(width == width and width <= CI_WIDTH_CLAIMABLE),
        "marginal_share": {k: round(v / total_marks, 4) for k, v in pooled.items()}
                          if total_marks else {},
        "pairwise": pairwise,
        "distribution": {c: dict(dist[c]) for c in coders},
    }


# --------------------------------------------------------------------- span level
def _eligible(sa: Span, sb: Span, label_sensitive: bool, exact: bool):
    """IoU score (1.0 for exact) if a->b is a legal match, else None."""
    if label_sensitive and sa.label != sb.label:
        return None
    if exact:
        return 1.0 if (sa.start == sb.start and sa.end == sb.end) else None
    iou = sa.iou(sb)
    return iou if iou >= 0.5 else None


def _greedy_match(a: list[Span], b: list[Span], label_sensitive: bool,
                  exact: bool) -> int:
    """Maximum-cardinality one-to-one match count between two span lists.

    TP is the size of a maximum bipartite matching over the eligible edges
    (exact offsets, or IoU>=0.5, and same label when label_sensitive) — NOT a
    highest-score-first greedy, which under-counts when an annotator has
    overlapping/nested spans. Solved with linear_sum_assignment on a cost matrix
    where each eligible edge costs -(1 + EPS*IoU) and ineligible pairs cost 0.

    The IoU term MUST be infinitesimal relative to the unit cardinality term. An
    earlier version used -(1+IoU), where IoU in [0.5,1] is the same order of
    magnitude as the count: four tight pairs (-2 each = -8) then beat five loose
    pairs (-1.5 each = -7.5), so the optimiser traded away a true positive and
    span agreement was under-reported. With EPS*IoU <= EPS*4096 << 1, cardinality
    strictly dominates and IoU only orders ties."""
    if not a or not b:
        return 0
    EPS = 1e-6
    cost = np.zeros((len(a), len(b)))
    eligible = np.zeros((len(a), len(b)), dtype=bool)
    for i, sa in enumerate(a):
        for j, sb in enumerate(b):
            e = _eligible(sa, sb, label_sensitive, exact)
            if e is not None:
                cost[i, j] = -(1.0 + EPS * e)
                eligible[i, j] = True
    ri, cj = linear_sum_assignment(cost)
    return int(sum(1 for i, j in zip(ri, cj) if eligible[i, j]))


def _prf(tp: int, n_a: int, n_b: int) -> dict:
    """P/R/F1 (F1 symmetric, so reference/hypothesis order is irrelevant). When
    neither side produced a span there is nothing to agree on, so P/R/F1 are
    undefined (NaN -> rendered 'n/a') rather than a misleading 1.0."""
    if n_a == 0 and n_b == 0:
        nan = float("nan")
        return {"tp": 0, "n_a": 0, "n_b": 0, "precision": nan, "recall": nan, "f1": nan}
    prec = tp / n_b if n_b else 0.0
    rec = tp / n_a if n_a else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {"tp": tp, "n_a": n_a, "n_b": n_b, "precision": prec, "recall": rec, "f1": f1}


# ---- cross-module API (do not change the SEMANTICS of these four names) ------
# `gold_standard.seal.score_on_test` computes the published model score with the
# SAME matcher, the same P/R/F1 convention and the same percentile CI that the
# IAA ceiling is measured with — two incompatible span-F1s in one repo would
# make the ceiling and the score non-comparable, and the ceiling is what the
# score is read against. These public aliases say so out loud; in particular
# `_prf`'s NaN-on-both-empty convention and `_greedy_match`'s EPS cardinality
# dominance are now load-bearing for every published test number.
prf = _prf
greedy_match = _greedy_match
percentile_ci = _percentile_ci


def _span_pair_per_sentence(a_by_sid, b_by_sid, label_sensitive, exact) -> dict:
    """Per-sentence (tp, n_a, n_b) for every sentence both annotators judged.
    Kept separate from the aggregate so a CI can be bootstrapped over sentences —
    the unit of resampling must be the sentence, not the span."""
    out = {}
    for sid in sorted(set(a_by_sid) & set(b_by_sid)):   # fixed order: the seeded CI needs it
        a, b = a_by_sid[sid], b_by_sid[sid]
        out[sid] = (_greedy_match(a, b, label_sensitive, exact), len(a), len(b))
    return out


def _span_pair(a_by_sid, b_by_sid, label_sensitive, exact) -> dict:
    """Micro-averaged P/R/F1 over all sentences both annotators share."""
    per = _span_pair_per_sentence(a_by_sid, b_by_sid, label_sensitive, exact)
    tp = sum(v[0] for v in per.values())
    na = sum(v[1] for v in per.values())
    nb = sum(v[2] for v in per.values())
    return _prf(tp, na, nb)


def _bootstrap_span_f1_ci(contribs: dict, iters: int = BOOTSTRAP_ITERS,
                          seed: int = BOOTSTRAP_SEED) -> tuple[float, float, int]:
    """95% CI for micro span-F1, resampling SENTENCES with replacement.
    `contribs` maps sentence -> summed (tp, n_a, n_b) across annotator pairs."""
    sids = sorted(contribs)             # never the order of a set: it differs per process
    if len(sids) < 2:
        return float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    n = len(sids)
    vals = []
    for _ in range(iters):
        tp = na = nb = 0
        for i in rng.integers(0, n, n):
            t, a, b = contribs[sids[i]]
            tp += t; na += a; nb += b
        vals.append(_prf(tp, na, nb)["f1"])
    return _percentile_ci(vals)


def _spans_by_sid(annset: AnnSet, code: str, only_label: str | None = None):
    out = {}
    for sid, a in annset[code].items():
        spans = a.spans if only_label is None else [s for s in a.spans if s.label == only_label]
        out[sid] = spans
    return out


def span_level_iaa(annset: AnnSet) -> dict:
    coders = list(annset)
    # exact_boundary_any_label is the SKILLSPAN-COMPARABLE measure: Zhang et al.
    # (NAACL 2022) define their SPAN level as "the agreement between annotators on
    # the exact span match over the surface string, REGARDLESS of the type", and
    # report Fleiss kappa 0.70-0.75 on it with three annotators over two labels.
    # Without this mode our figures were not comparable to any published number.
    modes = {"exact": dict(label_sensitive=True, exact=True),
             "exact_boundary_any_label": dict(label_sensitive=False, exact=True),
             "overlap_iou50": dict(label_sensitive=True, exact=False),
             "boundary_only_iou50": dict(label_sensitive=False, exact=False)}
    result = {"n_spans_per_annotator":
              {c: sum(len(a.spans) for a in annset[c].values()) for c in coders},
              "modes": {}}
    for mode, opts in modes.items():
        pairwise = {}
        agg_tp = agg_na = agg_nb = 0
        contribs: dict[str, tuple[int, int, int]] = {}
        for a, b in combinations(coders, 2):
            per = _span_pair_per_sentence(_spans_by_sid(annset, a),
                                          _spans_by_sid(annset, b), **opts)
            for sid, (t, na_, nb_) in per.items():
                p = contribs.get(sid, (0, 0, 0))
                contribs[sid] = (p[0] + t, p[1] + na_, p[2] + nb_)
            pr = _prf(sum(v[0] for v in per.values()),
                      sum(v[1] for v in per.values()),
                      sum(v[2] for v in per.values()))
            pairwise[f"{a}-{b}"] = pr
            agg_tp += pr["tp"]; agg_na += pr["n_a"]; agg_nb += pr["n_b"]
        micro = _prf(agg_tp, agg_na, agg_nb)
        f1_lo, f1_hi, _ = _bootstrap_span_f1_ci(contribs)
        # nanmean, not mean: a pair where BOTH annotators produced no span has an
        # undefined F1, and np.mean would propagate that NaN and erase the valid
        # F1s of the other pairs. n_pairs_defined makes the omission visible
        # instead of silently averaging over fewer pairs than the reader assumes.
        f1s = np.array([pw["f1"] for pw in pairwise.values()], dtype=float)
        defined = f1s[~np.isnan(f1s)]
        macro_f1 = float(defined.mean()) if defined.size else float("nan")
        result["modes"][mode] = {
            "pairwise": pairwise, "micro": micro, "macro_f1": macro_f1,
            "micro_f1_ci95": [f1_lo, f1_hi],
            "micro_f1_ci95_width": (f1_hi - f1_lo) if f1_hi == f1_hi else float("nan"),
            "n_sentences": len(contribs),
            "n_pairs_defined": int(defined.size), "n_pairs_total": int(f1s.size),
        }

    # per-tag overlap-F1 and exact-F1 (micro across pairs). The exact one was added
    # for Gate 2 (PREREG_gate2_reliability.md §2: "exact and overlap ... pairwise
    # span F1, overall and per tag" are always reported beside the verdict).
    for key, exact in (("per_tag_overlap_f1", False), ("per_tag_exact_f1", True)):
        per_tag = {}
        for tag in TAG_SET:
            agg_tp = agg_na = agg_nb = 0
            for a, b in combinations(coders, 2):
                pr = _span_pair(_spans_by_sid(annset, a, tag), _spans_by_sid(annset, b, tag),
                                label_sensitive=True, exact=exact)
                agg_tp += pr["tp"]; agg_na += pr["n_a"]; agg_nb += pr["n_b"]
            per_tag[tag] = _prf(agg_tp, agg_na, agg_nb)
        result[key] = per_tag
    return result


# --------------------------------------------------------------------- token level
def _token_labels(text: str, spans: list[Span]) -> list[str]:
    """Label per token by maximum character overlap with a span (matching the
    annotator UI's any-overlap token coverage), else 'O'. This keeps a token that
    a span covers only partially — e.g. the 'C' in the token 'C,' when the stored
    span is [0,1) — which a midpoint rule would silently drop.

    Assignment rule, stated precisely: the span with the greatest character
    overlap on that token wins; ties go to the NARROWER span, then the earlier
    start, then the alphabetically first tag. Note this is NOT a general
    "smallest span wins" rule — for nested OP spans the narrower span only wins
    where the overlap is equal, which is the nested case that matters (the inner
    span lies wholly inside the token); where a wider span covers strictly more
    of the token, it wins. The final tag tie-break keeps the result independent
    of the order the annotator happened to enter two spans at identical
    offsets."""
    toks = [(m.start(), m.end()) for m in _TOKEN_RE.finditer(text or "")]
    labels = []
    for a, b in toks:
        best_key, best_label = None, "O"
        for s in spans:
            overlap = min(b, s.end) - max(a, s.start)
            if overlap <= 0:
                continue
            # maximise overlap, then narrower span, then earlier start, then tag
            key = (overlap, -(s.end - s.start), -s.start,
                   _NEG_TAG_ORDER.get(s.label, 0))
            if best_key is None or key > best_key:
                best_key, best_label = key, s.label
        labels.append(best_label)
    return labels


def bootstrap_token_fleiss_ci(table: np.ndarray, sentence_of_row: np.ndarray,
                              iters: int = BOOTSTRAP_ITERS, seed: int = BOOTSTRAP_SEED,
                              confidence: float = CI_CONFIDENCE) -> tuple[float, float, int]:
    """Percentile interval for the token-level Fleiss kappa, resampling SENTENCES.

    Tokens of one sentence are not independent, so the unit drawn is the sentence
    and all its tokens come with it. Fleiss' kappa is a function of three sums
    (sum of per-token agreement P_i, number of tokens, per-category totals), each
    additive over sentences, so a resample is a weighted sum of per-sentence
    totals: exact, and fast enough for 2,000 resamples of 2,400 sentences.
    `tests/test_main_gate.py` checks that the all-ones weighting reproduces
    `fleiss_kappa(table)`."""
    table = np.asarray(table, dtype=float)
    if table.shape[0] == 0:
        return float("nan"), float("nan"), 0
    n_raters = table[0].sum()
    if n_raters < 2 or not np.allclose(table.sum(axis=1), n_raters):
        return float("nan"), float("nan"), 0
    sents = np.asarray(sentence_of_row)
    uniq, inv = np.unique(sents, return_inverse=True)
    s = uniq.size
    if s < 2:
        return float("nan"), float("nan"), 0
    p_i = (np.square(table).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    n_tok = np.bincount(inv, minlength=s).astype(float)
    sum_p = np.bincount(inv, weights=p_i, minlength=s)
    cols = np.stack([np.bincount(inv, weights=table[:, j], minlength=s)
                     for j in range(table.shape[1])], axis=1)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(iters):
        w = np.bincount(rng.integers(0, s, s), minlength=s).astype(float)
        big_n = w @ n_tok
        if big_n <= 0:
            vals.append(float("nan"))
            continue
        p_bar = (w @ sum_p) / big_n
        p_j = (w @ cols) / (big_n * n_raters)
        p_e = float(np.square(p_j).sum())
        vals.append(float("nan") if np.isclose(p_e, 1.0) else (p_bar - p_e) / (1 - p_e))
    return _percentile_ci(vals, confidence)


def token_kappa_from_parts(table: np.ndarray, sentence_of_row: np.ndarray,
                           weights: np.ndarray | None = None) -> float:
    """The token-level Fleiss kappa recomputed from per-sentence totals (weights = how
    often each sentence is drawn; None = once each). Exists so a test can show the
    bootstrap's decomposition equals `fleiss_kappa` on the full table."""
    table = np.asarray(table, dtype=float)
    n_raters = table[0].sum()
    uniq, inv = np.unique(np.asarray(sentence_of_row), return_inverse=True)
    s = uniq.size
    w = np.ones(s) if weights is None else np.asarray(weights, dtype=float)
    p_i = (np.square(table).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    n_tok = np.bincount(inv, minlength=s).astype(float)
    sum_p = np.bincount(inv, weights=p_i, minlength=s)
    cols = np.stack([np.bincount(inv, weights=table[:, j], minlength=s)
                     for j in range(table.shape[1])], axis=1)
    big_n = w @ n_tok
    p_j = (w @ cols) / (big_n * n_raters)
    p_e = float(np.square(p_j).sum())
    return float("nan") if np.isclose(p_e, 1.0) else float(((w @ sum_p) / big_n - p_e)
                                                            / (1 - p_e))


def per_tag_token_kappa(table: np.ndarray) -> dict[str, float]:
    """Fleiss' category-specific kappa for each tag: the token table collapsed to
    'this tag' against 'anything else'. NaN for a tag nobody used."""
    table = np.asarray(table, dtype=float)
    out = {}
    if table.shape[0] == 0:
        return {t: float("nan") for t in TAG_SET}
    n = table[0].sum()
    for t in TAG_SET:
        j = TOKEN_LABELS.index(t)
        out[t] = fleiss_kappa(np.stack([table[:, j], n - table[:, j]], axis=1))
    return out


def token_level_iaa(annset: AnnSet, text_by_sid: dict[str, str],
                    bootstrap: bool = True) -> dict:
    """Chance-corrected span agreement at token granularity.

    Inclusion requires an IN-SCHEMA relevance from every coder (not merely a
    non-empty cell), so the token level and the sentence level describe the same
    set of sentences; `_categorical_iaa` discards out-of-schema values the same
    way. A sentence carrying spans but no relevance is reported under
    `n_sentences_excluded_no_relevance` rather than silently vanishing while its
    spans still count toward span-level F1."""
    coders = list(annset)
    have_text = [s for s in text_by_sid]
    sids, excluded_no_rel = [], 0
    for s in have_text:
        recs = [annset[c].get(s) for c in coders]
        if all(r is not None and r.relevance in RELEVANCE for r in recs):
            sids.append(s)
        elif any(r is not None and r.spans for r in recs):
            excluded_no_rel += 1

    units, table_rows, row_sentence = [], [], []
    n_tokens, n_sentences_used = 0, 0
    for sid in sids:
        per_coder = {c: _token_labels(text_by_sid[sid], annset[c][sid].spans) for c in coders}
        length = len(next(iter(per_coder.values())))
        if length == 0 or any(len(v) != length for v in per_coder.values()):
            continue
        n_sentences_used += 1
        for t in range(length):
            vals = [per_coder[c][t] for c in coders]
            units.append(vals)
            row = [0] * len(TOKEN_LABELS)
            for v in vals:
                row[TOKEN_LABELS.index(v)] += 1
            table_rows.append(row)
            row_sentence.append(sid)
            n_tokens += 1

    table = np.asarray(table_rows, dtype=float) if table_rows else np.zeros((0, len(TOKEN_LABELS)))
    # A corpus where NO annotator recorded any span makes every token 'O': the
    # marginal has zero variance, so kappa/alpha are undefined. fleiss_kappa and
    # krippendorff_alpha now return NaN there, but guard explicitly so the
    # degenerate case is reported as such rather than inferred from a NaN.
    # Distinguish "nobody tagged anything" from "no sentence text was available":
    # both yield zero usable tokens, but only the first is a statement about the
    # annotators.
    any_tag = (n_tokens > 0) and any(v != "O" for u in units for v in u)
    no_tokens_at_all = n_tokens == 0
    # Type-agnostic "is this token inside ANY span" agreement. This is the kappa
    # counterpart to SkillSpan's type-blind SPAN level, so it can be cited beside
    # their 0.70-0.75; the type-aware figure above is their TOKEN level, which
    # they compute "on each token (including non-entities)".
    bin_units = [["I" if v != "O" else "O" for v in u] for u in units]
    bin_table = np.zeros((len(bin_units), 2), dtype=float)
    for i, u in enumerate(bin_units):
        for v in u:
            bin_table[i, 0 if v == "O" else 1] += 1
    kappa_bin = fleiss_kappa(bin_table) if bin_units else float("nan")
    alpha_bin = krippendorff_alpha(bin_units) if bin_units else float("nan")
    kappa = fleiss_kappa(table) if n_tokens else float("nan")
    alpha = krippendorff_alpha(units) if units else float("nan")
    if bootstrap and n_tokens:
        k_lo, k_hi, k_n = bootstrap_token_fleiss_ci(table, np.asarray(row_sentence))
    else:
        k_lo, k_hi, k_n = float("nan"), float("nan"), 0
    out = {
        "n_sentences_used": n_sentences_used,
        "n_sentences_excluded_no_relevance": excluded_no_rel,
        "n_tokens": n_tokens,
        "no_spans_anywhere": (not any_tag) and not no_tokens_at_all,
        "no_tokens_available": no_tokens_at_all,
        "fleiss_kappa": kappa,
        "fleiss_interpretation": interpret(kappa),
        # resampling unit: the SENTENCE (all its tokens together), never the token
        "fleiss_kappa_ci95": [k_lo, k_hi],
        "fleiss_kappa_ci95_defined_resamples": k_n,
        "fleiss_kappa_per_tag": per_tag_token_kappa(table) if n_tokens
                                else {t: float("nan") for t in TAG_SET},
        "krippendorff_alpha": alpha,
        "fleiss_kappa_any_span": kappa_bin,
        "krippendorff_alpha_any_span": alpha_bin,
        "skillspan_reference": "Zhang et al. NAACL 2022 report Fleiss kappa 0.70-0.75 "
                               "(3 annotators, 2 labels, English) at both their TOKEN and "
                               "type-blind SPAN levels, up from 0.59/0.62 before calibration "
                               "rounds. Expect LOWER here: this scheme has 5 tags.",
        "note": "Tokens are labelled by the covering span ('O' = untagged). Because "
                "untagged tokens dominate, these coefficients are chance-corrected "
                "against a marginal in which 'O' is the overwhelming category; read "
                "them together with the per-tag span-F1, not instead of it.",
    }
    if no_tokens_at_all:
        out["note"] += (" No sentence text was available for the annotated sentence "
                        "ids, so no tokens could be scored — this says nothing about "
                        "the annotators.")
    elif not any_tag:
        out["note"] += (" NO annotator recorded any span, so the token marginal has "
                        "zero variance and both coefficients are undefined.")
    return out


# --------------------------------------------------------------------- adjudication
def _cluster_leftovers(leftovers: dict[str, list[Span]]):
    """Group disputed spans for readable reconciliation.

    Clustering is PRESENTATION ONLY — gold spans are decided by exact
    (start,end,label) unanimity in build_adjudication, never by cluster shape, so
    a transitively-linked or nested cluster can no longer destroy or fabricate a
    gold span. Single-link at IoU>=0.5 just keeps related offsets on one row of
    the adjudication worksheet."""
    items = [(c, s) for c, spans in leftovers.items() for s in spans]
    clusters: list[list[tuple[str, Span]]] = []
    for c, s in sorted(items, key=lambda cs: (cs[1].start, cs[1].end, cs[0])):
        placed = False
        for cl in clusters:
            if any(s.iou(t) >= 0.5 for _cc, t in cl):
                cl.append((c, s)); placed = True; break
        if not placed:
            clusters.append([(c, s)])
    return clusters


def build_adjudication(annset: AnnSet, text_by_sid: dict[str, str]) -> dict:
    """Provisional gold + adjudication queue, faithful to AG-RPL-LIMA-v3.0.

    FULL_AGREEMENT ('unanimous', auto-accepted and kept out of the queue) requires
    ALL of: every coder gave an in-schema relevance and they match; every coder
    ANSWERED has_5tag and they match; every span is endorsed by every coder at
    identical (start, end, label); and no guideline conflict was detected.

    Gold spans are the exact (start,end,label) groups all coders endorsed. Spans
    outside such a group are queued as typed disputes — LABEL (coders disagree on
    the tag), BOUND (same tag, different boundaries), PRESENCE (not everyone
    marked it) — and no gold span is ever synthesised from boundaries nobody wrote.

    Provisional relevance/has_5tag follow a 2-of-3 majority. Guideline Bagian 3.2
    (NON_RELEVANT => has_5tag=TIDAK and no spans) is enforced, but any override it
    performs is RECORDED in `guideline_conflicts` and forces the item into the
    queue, so an illegal combination the annotators agreed on is surfaced to them
    rather than silently corrected."""
    coders = list(annset)
    all_sids = sorted({s for d in annset.values() for s in d} | set(text_by_sid))
    queue, gold = [], {}
    for sid in all_sids:
        anns = {c: annset[c].get(sid) for c in coders}
        # A record counts as present if it carries an in-schema relevance OR any
        # span. Keying solely on relevance dropped sentences where every coder
        # marked spans but left the relevance cell blank — they vanished from both
        # gold and the queue while their spans still drove span-level F1.
        present = {c: a for c, a in anns.items()
                   if a and (a.relevance or a.has_5tag or a.spans)}
        if not present:
            continue
        # Validate against the schema, exactly as _categorical_iaa does, so an
        # out-of-schema string cannot masquerade as a judgement or win a majority.
        rel_votes = {c: a.relevance for c, a in present.items() if a.relevance in RELEVANCE}
        tag_votes = {c: a.has_5tag for c, a in present.items() if a.has_5tag in HAS_5TAG}
        off_schema = sorted(
            [f"{c}:relevance={a.relevance!r}" for c, a in present.items()
             if a.relevance and a.relevance not in RELEVANCE]
            + [f"{c}:has_5tag={a.has_5tag!r}" for c, a in present.items()
               if a.has_5tag and a.has_5tag not in HAS_5TAG])

        rel_counts = Counter(rel_votes.values())
        rel_top, rel_n = rel_counts.most_common(1)[0] if rel_counts else ("", 0)
        rel_unanimous = len(rel_counts) == 1 and len(rel_votes) == len(coders)
        rel_majority = rel_n >= 2

        tag_counts = Counter(tag_votes.values())
        tag_top, tag_n = tag_counts.most_common(1)[0] if tag_counts else ("", 0)
        # Unanimity requires every coder to have ANSWERED has_5tag. Counting
        # `present` here instead of the has_5tag respondents let a blank answer
        # pass as agreement, so an item only 2-of-3 answered was auto-accepted.
        tag_unanimous = len(tag_counts) == 1 and len(tag_votes) == len(coders)
        tag_majority = tag_n >= 2

        # --- spans ---------------------------------------------------------
        # Gold spans come from EXACT (start,end,label) groups endorsed by every
        # coder, computed independently of clustering. Deriving them from whole
        # overlap-clusters destroyed genuinely unanimous spans whenever one coder
        # added a nested/overlapping extra span (the guideline's own nested SH/TT
        # + OP pattern), because the cluster then held more than one offset.
        exact_groups: dict[tuple[int, int, str], set[str]] = {}
        for c, a in present.items():
            for s in a.spans:
                exact_groups.setdefault((s.start, s.end, s.label), set()).add(c)
        unanimous_keys = {k for k, cs in exact_groups.items() if len(cs) == len(coders)}
        gold_spans = [{"start": st, "end": en, "label": lab}
                      for (st, en, lab) in sorted(unanimous_keys)]

        # Everything not in a unanimous exact group is reconciled as a dispute,
        # grouped by overlap purely for readability.
        leftovers = {c: [s for s in a.spans
                         if (s.start, s.end, s.label) not in unanimous_keys]
                     for c, a in present.items()}
        span_disputes = []
        for cl in _cluster_leftovers(leftovers):
            labels = Counter(s.label for _c, s in cl)
            offsets = {(s.start, s.end) for _c, s in cl}
            coders_in = {c for c, _s in cl}
            dtype = ("LABEL" if len(labels) > 1
                     else "PRESENCE" if len(coders_in) < len(coders)
                     else "BOUND" if len(offsets) > 1 else "PRESENCE")
            span_disputes.append({
                "type": dtype,
                "coders": sorted(coders_in),
                "labels": dict(labels),
                "spans": [{"coder": c, "start": s.start, "end": s.end,
                           "label": s.label} for c, s in cl],
            })

        # --- provisional gold ----------------------------------------------
        gold_rel = rel_top if rel_majority else ""
        gold_tag = tag_top if tag_majority else ""
        # Guideline Bagian 3.2: NON_RELEVANT implies has_5tag=TIDAK and no spans.
        # Record the override rather than applying it silently — if the coders
        # actually agreed on NON_RELEVANT+YA, or left spans on a NON_RELEVANT
        # sentence, that is a guideline breach they must be told about.
        guideline_conflicts = []
        if gold_rel == "NON_RELEVANT":
            if gold_tag and gold_tag != "TIDAK":
                guideline_conflicts.append(
                    f"relevance=NON_RELEVANT but has_5tag vote was {gold_tag} "
                    "(Bagian 3.2 forces TIDAK)")
            gold_tag = "TIDAK"
            if gold_spans or span_disputes:
                guideline_conflicts.append(
                    "relevance=NON_RELEVANT but spans were marked "
                    "(Bagian 3.2: a non-relevant sentence carries no tag)")
                gold_spans = []
        # One annotator contradicting themselves on a relevant sentence: "no tag" with spans
        # marked, or "has a tag" with none. Read per annotator, so a plain disagreement
        # BETWEEN annotators is not reported as a breach of the guideline.
        if gold_rel != "NON_RELEVANT":
            no_tag = sorted(c for c, a in present.items() if a.has_5tag == "TIDAK" and a.spans)
            no_span = sorted(c for c, a in present.items()
                             if a.has_5tag == "YA" and not a.spans)
            if no_tag:
                guideline_conflicts.append("has_5tag=TIDAK but spans were marked by "
                                           + ", ".join(no_tag) + " (Bagian 3.2)")
            if no_span:
                guideline_conflicts.append("has_5tag=YA but no span was marked by "
                                           + ", ".join(no_span) + " (Bagian 3.2)")
        if off_schema:
            guideline_conflicts.append("out-of-schema value(s): " + "; ".join(off_schema))

        fully_unanimous = (rel_unanimous and tag_unanimous and not span_disputes
                           and not guideline_conflicts)
        resolution = ("unanimous" if fully_unanimous
                      else "majority" if (rel_majority and tag_majority
                                          and not span_disputes
                                          and not guideline_conflicts) else "DISPUTE")
        gold[sid] = {"relevance": gold_rel, "has_5tag": gold_tag,
                     "spans": gold_spans, "resolution": resolution,
                     "guideline_conflicts": guideline_conflicts}

        if fully_unanimous:
            continue
        queue.append({
            "sentence_id": sid,
            "sentence_text": text_by_sid.get(sid, ""),
            "relevance_by_coder": {c: (a.relevance if a else "") for c, a in anns.items()},
            "relevance_agreement": "unanimous" if rel_unanimous
                                   else ("majority" if rel_majority else "none"),
            "has_5tag_by_coder": {c: (a.has_5tag if a else "") for c, a in anns.items()},
            "has_5tag_agreement": "unanimous" if tag_unanimous
                                  else ("majority" if tag_majority else "none"),
            "n_span_disputes": len(span_disputes),
            "span_disputes": span_disputes,
            "guideline_conflicts": guideline_conflicts,
        })
    return {"queue": queue, "provisional_gold": gold,
            "n_sentences": len(gold), "n_disputed": len(queue)}


# --------------------------------------------------------------------------- orchestrate
QUARANTINE_MARKER = "SYNTHETIC_DO_NOT_CITE.md"
QUARANTINE_DIRNAME = "_synthetic"


def _quarantine_marker(path: Path) -> str | None:
    """Why `path` counts as quarantined synthetic data, or None.

    Checks the directory and every ancestor up to the repo root, so marking one
    directory covers everything beneath it. A directory named `_synthetic` is
    equivalent to a marker file, so the quarantine survives someone deleting the
    README.
    """
    for d in [path, *path.parents]:
        if d.name == QUARANTINE_DIRNAME:
            return f"{d} is a {QUARANTINE_DIRNAME}/ directory"
        if (d / QUARANTINE_MARKER).is_file():
            return str(d / QUARANTINE_MARKER)
        if d == REPO_ROOT:
            break
    return None


def _text_by_sid(split: str) -> dict[str, str]:
    p = GS_DIR / f"{split}.parquet"
    if not p.exists():
        return {}
    df = pd.read_parquet(p, columns=["sentence_id", "sentence_text"])
    return dict(zip(df["sentence_id"].astype(str), df["sentence_text"].astype(str)))


def batches_for_split(split: str, batch_size: int, gs_dir: Path | None = None
                      ) -> dict[str, list[str]]:
    """Annotation batches (guideline §10.3, "gelombang"): consecutive runs of
    `batch_size` sentences in the sample's `sample_order` (the order the page shows
    them), labelled b01, b02, ... Empty when the sample is not on disk."""
    p = Path(gs_dir or GS_DIR) / f"{split}.parquet"
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not p.exists():
        return {}
    import pyarrow.parquet as _pq
    cols = [c for c in ("sample_order", "sentence_id") if c in _pq.read_schema(p).names]
    df = pd.read_parquet(p, columns=cols)
    order = (df["sample_order"].astype(int).tolist() if "sample_order" in df.columns
             else list(range(1, len(df) + 1)))
    out: dict[str, list[str]] = {}
    for o, sid in sorted(zip(order, df["sentence_id"].astype(str))):
        out.setdefault(f"b{(o - 1) // batch_size + 1:02d}", []).append(sid)
    return out


def raw_span_density(annset: AnnSet) -> dict:
    """Each annotator's own spans per sentence they judged, and the mean of those.
    For INFORMATION ONLY: the enlargement rule reads the density of the ADJUDICATED
    pilot (PREREG_gold_enlargement_order.md §4); this figure decides nothing."""
    per = {}
    for c, by_sid in annset.items():
        judged = [a for a in by_sid.values() if a.relevance or a.has_5tag or a.spans]
        per[c] = (sum(len(a.spans) for a in judged) / len(judged)) if judged else float("nan")
    vals = [v for v in per.values() if v == v]
    return {"per_annotator": per,
            "mean": float(np.mean(vals)) if vals else float("nan"),
            "note": "information only; decides nothing. The enlargement rule reads the "
                    "density of the ADJUDICATED pilot (PREREG_gold_enlargement_order.md §4)"}


def _observed_pabak(annset: AnnSet, field_name: str, categories: list[str],
                    sids: list[str]) -> tuple[float, int]:
    coders = list(annset)
    rows = []
    for sid in sids:
        vals = [getattr(annset[c].get(sid), field_name, "") if annset[c].get(sid) else ""
                for c in coders]
        if all(v in categories for v in vals):
            row = [0] * len(categories)
            for v in vals:
                row[categories.index(v)] += 1
            rows.append(row)
    if not rows:
        return float("nan"), 0
    po = float(_item_agreement(np.asarray(rows, dtype=float)).mean())
    return pabak(po, len(categories)), len(rows)


def per_batch_figures(annset: AnnSet, text_by_sid: dict[str, str],
                      batches: dict[str, list[str]]) -> dict:
    """The three deciding measures, OBSERVED, for each annotation batch. Monitoring
    only (PREREG_gate2_reliability.md §3): a batch figure warns and never decides;
    the middle band uses them to find the weakest batch."""
    out = {}
    for b, sids in batches.items():
        keep = set(sids)
        sub = {c: {s: a for s, a in d.items() if s in keep} for c, d in annset.items()}
        rel, n_rel = _observed_pabak(annset, "relevance", RELEVANCE, sids)
        tag, n_tag = _observed_pabak(annset, "has_5tag", HAS_5TAG, sids)
        text = {s: text_by_sid[s] for s in sids if s in text_by_sid}
        tl = token_level_iaa(sub, text, bootstrap=False) if text else {}
        out[b] = {"n_sentences": len(sids),
                  "n_complete_relevance": n_rel, "n_complete_has_5tag": n_tag,
                  "relevance_pabak": rel, "has_5tag_pabak": tag,
                  "token_fleiss_kappa": tl.get("fleiss_kappa", float("nan")),
                  "n_token_sentences": tl.get("n_sentences_used", 0)}
    return out


def compute_iaa(annset: AnnSet, text_by_sid: dict[str, str],
                batches: dict[str, list[str]] | None = None,
                batch_size: int | None = None) -> dict:
    out = {
        "annotators": list(annset),
        # the first line of the report, for information only (enlargement-v2 §4)
        "raw_span_density": raw_span_density(annset),
        "bootstrap": bootstrap_settings(),
        "sentence_level": {
            "relevance": _categorical_iaa(annset, "relevance", RELEVANCE),
            "has_5tag": _categorical_iaa(annset, "has_5tag", HAS_5TAG),
        },
        "span_level": span_level_iaa(annset),
        "token_level": (token_level_iaa(annset, text_by_sid) if text_by_sid
                        else {"skipped": "no sentence text (sample parquet) available"}),
    }
    if batches:
        out["per_batch"] = {"batch_size": batch_size or max(len(v) for v in batches.values()),
                            "note": "monitoring only: a batch figure warns and never decides",
                            "batches": per_batch_figures(annset, text_by_sid, batches),
                            # which sentences each batch holds, so the weakest one can
                            # be re-annotated as its own split (gold_standard.main_gate)
                            "sentence_ids": {b: list(v) for b, v in batches.items()}}
    return out


def _fmt(x) -> str:
    return "n/a" if (x is None or (isinstance(x, float) and x != x)) else f"{x:.3f}"


def _density_line(report: dict) -> str:
    d = report.get("raw_span_density") or {}
    per = d.get("per_annotator") or {}
    return ("Raw span density (each annotator's own spans per judged sentence; information "
            f"only, decides nothing): mean {_fmt(d.get('mean'))} ("
            + ", ".join(f"{c} {_fmt(v)}" for c, v in per.items()) + ")")


def to_markdown(report: dict, adj: dict, split: str, stamp: str) -> str:
    L = [f"# IAA — {split} ({', '.join(report['annotators'])}) — {stamp}", "",
         _density_line(report), "",
         "Guideline AG-RPL-LIMA-v3.0 · Fleiss κ (complete cases) + Krippendorff α "
         "(all ≥2-rater items). Bands: Landis & Koch 1977.", "",
         "## 1. Sentence level", "",
         "| Field | complete | Fleiss κ | 95% CI | (band) | α | observed | PABAK | PABAK 95% CI |",
         "|---|--:|--:|--:|---|--:|--:|--:|--:|"]
    for f in ("relevance", "has_5tag"):
        s = report["sentence_level"][f]
        lo, hi = s.get("fleiss_ci95", [float("nan")] * 2)
        plo, phi = s.get("pabak_ci95", [float("nan")] * 2)
        L.append(f"| {f} | {s['n_complete_cases']} | {_fmt(s['fleiss_kappa'])} | "
                 f"[{_fmt(lo)}, {_fmt(hi)}] | {s['fleiss_interpretation']} | "
                 f"{_fmt(s['krippendorff_alpha'])} | {_fmt(s['observed_agreement'])} | "
                 f"{_fmt(s.get('pabak'))} | [{_fmt(plo)}, {_fmt(phi)}] |")
    L += ["", "**Claimability.** A 95% CI wider than "
          f"{CI_WIDTH_CLAIMABLE:.2f} spans more than one Landis & Koch band, so the "
          "point estimate cannot support a reliability claim — it is calibration "
          "evidence only. PABAK is shown because κ is prevalence-sensitive and this "
          "sample is deliberately skewed; read κ, PABAK and the marginal share "
          "together, never κ alone.", ""]
    for f in ("relevance", "has_5tag"):
        s = report["sentence_level"][f]
        w = s.get("fleiss_ci95_width")
        verdict = ("CLAIMABLE" if s.get("claimable")
                   else "CALIBRATION ONLY — do not quote as a reliability figure")
        L.append(f"- {f}: CI width {_fmt(w)} -> **{verdict}** "
                 f"(marginal share {s.get('marginal_share')})")
    L += ["", "Pairwise (Cohen κ / % agree):"]
    for f in ("relevance", "has_5tag"):
        for pair, pw in report["sentence_level"][f]["pairwise"].items():
            L.append(f"- {f} {pair}: κ={_fmt(pw['cohen_kappa'])}, "
                     f"{pw['percent_agreement']*100:.0f}% (n={pw['n']})")

    sp = report["span_level"]
    L += ["", "## 2. Span level (F1)", "",
          f"Spans recorded per annotator (all saved sentences): "
          f"{sp['n_spans_per_annotator']}", "",
          "Only F1 is reported: this is a symmetric agreement comparison, so "
          "precision and recall merely depend on which annotator is arbitrarily "
          "called the reference and are not interpretable here. Matched-pair counts "
          "below are summed over the three annotator pairs and restricted to "
          "sentences each pair both judged, so they do not equal the per-annotator "
          "totals above.", "",
          "| Match rule | micro F1 | 95% CI | macro F1 | pairs | matched / spans A / B |",
          "|---|--:|--:|--:|--:|--:|"]
    for mode, m in sp["modes"].items():
        mi = m["micro"]
        pairs = f"{m.get('n_pairs_defined', '?')}/{m.get('n_pairs_total', '?')}"
        clo, chi = m.get("micro_f1_ci95", [float("nan")] * 2)
        L.append(f"| {mode} | {_fmt(mi['f1'])} | [{_fmt(clo)}, {_fmt(chi)}] | "
                 f"{_fmt(m['macro_f1'])} | {pairs} | "
                 f"{mi['tp']} / {mi['n_a']} / {mi['n_b']} |")
    L += ["", "exact→overlap gap = boundary disagreement; overlap→boundary_only gap = "
          "label confusion.", "", "Per-tag overlap-F1:", ""]
    for tag, pr in sp["per_tag_overlap_f1"].items():
        L.append(f"- {tag} ({TAGS[tag]}): F1={_fmt(pr['f1'])} "
                 f"(matched={pr['tp']}, spans={pr['n_a']}/{pr['n_b']})")

    tl = report["token_level"]
    L += ["", "## 3. Token level (chance-corrected span agreement)", ""]
    if "skipped" in tl:
        L.append(f"_skipped: {tl['skipped']}_")
    else:
        klo, khi = tl.get("fleiss_kappa_ci95", [float("nan")] * 2)
        L += [f"- tokens: {tl['n_tokens']} over {tl['n_sentences_used']} sentences",
              f"- Fleiss κ: {_fmt(tl['fleiss_kappa'])} ({tl['fleiss_interpretation']}), "
              f"95% CI [{_fmt(klo)}, {_fmt(khi)}] (sentences resampled)",
              "- Fleiss κ per tag (this tag against anything else): "
              + ", ".join(f"{t} {_fmt(v)}" for t, v in
                          (tl.get("fleiss_kappa_per_tag") or {}).items()),
              f"- Krippendorff α: {_fmt(tl['krippendorff_alpha'])}",
              f"- Fleiss κ, type-blind (any-span): {_fmt(tl.get('fleiss_kappa_any_span'))} "
              f"· α {_fmt(tl.get('krippendorff_alpha_any_span'))}"]
        if tl.get("skillspan_reference"):
            L.append(f"- _Benchmark: {tl['skillspan_reference']}_")
        if tl.get("n_sentences_excluded_no_relevance"):
            L.append(f"- EXCLUDED: {tl['n_sentences_excluded_no_relevance']} sentence(s) "
                     "carry spans but no in-schema relevance from every coder "
                     "(their spans still count at span level — reconcile before reporting)")
        if tl.get("no_tokens_available"):
            L.append("- **NOT SCORED**: no sentence text was available for the "
                     "annotated sentence ids (is the sample parquet present and do "
                     "the ids match?) — this is not a statement about the annotators.")
        elif tl.get("no_spans_anywhere"):
            L.append("- **UNDEFINED**: no annotator recorded any span, so the token "
                     "marginal has zero variance and both coefficients are undefined.")
        L.append(f"- _{tl['note']}_")
    pb = (report.get("per_batch") or {}).get("batches") or {}
    if len(pb) > 1:
        L += ["", "## 3b. Per annotation batch (monitoring only, never a verdict)", "",
              "| batch | sentences | relevance PABAK | has_5tag PABAK | token κ |",
              "|---|--:|--:|--:|--:|"]
        for b, v in pb.items():
            L.append(f"| {b} | {v['n_sentences']} | {_fmt(v['relevance_pabak'])} | "
                     f"{_fmt(v['has_5tag_pabak'])} | {_fmt(v['token_fleiss_kappa'])} |")
    L += ["", "## 4. Adjudication", "",
          f"- sentences resolved: {adj['n_sentences']}",
          f"- queued for adjudication (not unanimous): {adj['n_disputed']}"]
    n_conf = sum(1 for g in adj["provisional_gold"].values() if g.get("guideline_conflicts"))
    if n_conf:
        L.append(f"- **{n_conf} sentence(s) carry a guideline conflict** "
                 "(e.g. NON_RELEVANT combined with has_5tag=YA or with spans) — see "
                 "the `guideline_conflicts` column")
    L += ["", "See the adjudication CSV + provisional-gold JSON beside this report."]

    total_problems = sum(len(v) for v in LOAD_PROBLEMS.values())
    if total_problems:
        L += ["", "## 5. Load problems (spans that could NOT be read)", "",
              f"**{total_problems} span row(s) were unusable and are absent from every "
              "statistic above.** Resolve these before reporting any figure — a span "
              "lost here is indistinguishable from an annotator who marked nothing.", ""]
        for fname, probs in LOAD_PROBLEMS.items():
            for p in probs[:20]:
                L.append(f"- `{fname}` {p['sentence_id']}: «{p['span_text']}» — {p['reason']}")
            if len(probs) > 20:
                L.append(f"- `{fname}`: … and {len(probs) - 20} more")
    return "\n".join(L)


def main() -> None:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="pilot_100")
    ap.add_argument("--format", choices=["json", "csv", "xlsx"], default="json")
    ap.add_argument("--ann-dir", default=None)
    ap.add_argument("--out-dir", default=None,
                    help="where to write the report (default: DATA/gold_standard/iaa). "
                         "Required when the input is quarantined or carries ids that "
                         "are not in the split's sample.")
    ap.add_argument("--allow-foreign-ids", action="store_true",
                    help="permit annotated sentence ids that are absent from the "
                         "split's sample. Requires --out-dir outside the real "
                         "evidence directory, so a test run cannot be mistaken "
                         "for reliability evidence.")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="annotation batch for the per-batch monitoring figures "
                         "(default: the Gate 2 rule's registered batch, "
                         "gold_standard.gate.MAIN_DEFAULT.batch_size = 300)")
    args = ap.parse_args()

    ann_dir = Path(args.ann_dir) if args.ann_dir else None
    # Resolve BOTH sides: comparing a resolved path against an unresolved one
    # would make writes_to_evidence_dir False on the default path, which is
    # exactly the case the gates below exist to catch.
    out_dir = Path(args.out_dir).resolve() if args.out_dir else OUT_DIR.resolve()
    writes_to_evidence_dir = out_dir == OUT_DIR.resolve()

    # --- provenance gate 1: quarantined input must not write into the evidence
    # directory. `--ann-dir` used to redirect INPUT only, so every dry run wrote
    # synthetic numbers into DATA/gold_standard/iaa/ by design; four such reports
    # labelled split=pilot_100 with a "substantial" kappa from a 4-sentence
    # fixture were found there on 2026-11-17 (see
    # DATA/gold_standard/_synthetic/SYNTHETIC_DO_NOT_CITE.md).
    resolved_in = (ann_dir or ANN_DIR).resolve()
    quarantined = _quarantine_marker(resolved_in)
    if quarantined and writes_to_evidence_dir:
        raise SystemExit(
            f"refusing: the input {resolved_in} is quarantined as synthetic "
            f"({quarantined}), so its numbers must not be written to the real "
            f"evidence directory {OUT_DIR}.\n"
            f"Re-run with --out-dir pointing somewhere else.")

    # load the sample text first so the workbook loader can verify that the
    # sentence_text the annotator saw (and offsets resolve against) is unedited
    text_by_sid = _text_by_sid(args.split)
    annset = load_annotator_set(args.split, args.format, ann_dir, text_by_sid)
    if len(annset) < 2:
        raise SystemExit(
            f"Need >=2 annotator files for {args.split} ({args.format}); found "
            f"{sorted(annset)}. Annotators AV/AI/AD must produce their files first "
            f"(app: DATA/gold_standard/annotations/{args.split}_<code>.json).")
    if len(annset) < len(ANNOTATORS):
        print(f"WARNING: only {sorted(annset)} present; IAA computed on this subset.",
              flush=True)

    # --- provenance gate 2: every annotated sentence id must belong to the
    # split's sample. Without this, a fixture whose ids exist nowhere in
    # pilot_100.parquet still produced a full per-tag F1 table and a confident
    # interpretation string; the only honest signal was one buried line saying
    # the token level had been skipped. Fail closed, in the style of the
    # splitter's own invariants.
    annotated = {sid for per_sid in annset.values() for sid in per_sid}
    if not text_by_sid:
        foreign = sorted(annotated)
        why = (f"the sample {GS_DIR / (args.split + '.parquet')} is missing, so no "
               f"sentence id can be verified and the token level is unscoreable")
    else:
        foreign = sorted(annotated - set(text_by_sid))
        why = (f"{len(foreign)} of {len(annotated)} annotated sentence ids are not "
               f"in the {args.split} sample, e.g. {foreign[:5]}")
    ids_verified = not foreign
    if foreign:
        if not args.allow_foreign_ids:
            raise SystemExit(
                f"refusing: {why}.\n"
                f"These numbers would not describe {args.split}. If this is a test "
                f"run, re-run with --allow-foreign-ids AND --out-dir pointing "
                f"outside {OUT_DIR}.")
        if writes_to_evidence_dir:
            raise SystemExit(
                f"refusing: --allow-foreign-ids requires --out-dir outside "
                f"{OUT_DIR}, so a run on unverifiable ids cannot be mistaken for "
                f"reliability evidence. ({why})")
        print(f"WARNING: {why}; --allow-foreign-ids given, writing to {out_dir}.",
              flush=True)

    from .gate import MAIN_DEFAULT
    batch_size = args.batch_size or MAIN_DEFAULT.batch_size
    report = compute_iaa(annset, text_by_sid, batches_for_split(args.split, batch_size),
                         batch_size)
    adj = build_adjudication(annset, text_by_sid)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Provenance, recorded IN the report. Until 2026-11-17 a report named
    # neither the directory it had read nor whether its ids were verifiable, so
    # a run on a fixture was indistinguishable from a run on the real pilot.
    provenance = {
        "ann_dir": str(resolved_in),
        "out_dir": str(out_dir),
        "input_quarantined": quarantined,
        "ids_verified_against_sample": ids_verified,
        "n_annotated_sentences": len(annotated),
        "n_ids_not_in_sample": len(foreign),
        "ids_not_in_sample": foreign[:20],
        "sample": str(GS_DIR / f"{args.split}.parquet"),
    }
    report_full = {"created_utc": stamp, "split": args.split, "format": args.format,
                   "guideline": "AG-RPL-LIMA-v3.0", "provenance": provenance, **report,
                   "adjudication_summary": {"n_sentences": adj["n_sentences"],
                                            "n_disputed": adj["n_disputed"]},
                   # the full queue, not just counts: a has_5tag-only or
                   # guideline-conflict dispute is otherwise recorded nowhere
                   "adjudication_queue": adj["queue"],
                   "load_problems": LOAD_PROBLEMS}
    (out_dir / f"iaa_{args.split}_{stamp}.json").write_text(
        json.dumps(report_full, indent=2, ensure_ascii=False), encoding="utf-8")
    md = to_markdown(report, adj, args.split, stamp)
    (out_dir / f"iaa_{args.split}_{stamp}.md").write_text(md, encoding="utf-8")

    # adjudication worksheet (flat CSV) + provisional gold
    qrows = []
    for q in adj["queue"]:
        qrows.append({
            "sentence_id": q["sentence_id"],
            "relevance_agreement": q["relevance_agreement"],
            **{f"rel_{c}": q["relevance_by_coder"].get(c, "") for c in ANNOTATORS},
            # has_5tag columns: without them a sentence queued ONLY for a has_5tag
            # dispute reached the adjudicator with no visible reason for being there
            "has_5tag_agreement": q.get("has_5tag_agreement", ""),
            **{f"tag_{c}": q.get("has_5tag_by_coder", {}).get(c, "") for c in ANNOTATORS},
            "guideline_conflicts": "; ".join(q.get("guideline_conflicts", [])),
            "n_span_disputes": q["n_span_disputes"],
            "span_dispute_types": ",".join(
                sorted({d["type"] for d in q["span_disputes"]})),
            "sentence_text": q["sentence_text"],
            "span_disputes": json.dumps(q["span_disputes"], ensure_ascii=False),
        })
    pd.DataFrame(qrows).to_csv(
        out_dir / f"adjudication_{args.split}_{stamp}.csv", index=False)
    (out_dir / f"provisional_gold_{args.split}_{stamp}.json").write_text(
        json.dumps(adj["provisional_gold"], indent=2, ensure_ascii=False), encoding="utf-8")

    print(md, flush=True)
    print(f"\n-> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
