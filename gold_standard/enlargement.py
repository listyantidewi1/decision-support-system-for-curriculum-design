"""When the gold standard is enlarged, and in what order (`enlargement-v2`).

    # early reading, on the ADJUDICATED pilot (the manifest `adjudicate finalise` wrote)
    .venv-ml\\Scripts\\python.exe -m gold_standard.enlargement early ^
        --manifest DATA/gold_standard/gold/pilot_100/v1.0/MANIFEST.json [--record]

    # later reading, on the adjudicated TRAIN and DEV parts of the main sample (test sealed)
    .venv-ml\\Scripts\\python.exe -m gold_standard.enlargement later ^
        --gold-dir DATA/gold_standard/gold/main_1200/v1.0 --split-id grouped_random_v1 [--record]

    # the support-limited declaration before the benchmark
    .venv-ml\\Scripts\\python.exe -m gold_standard.enlargement declare ^
        --gold-dir ... --split-id ... --test-n 240 | 480

The rule lives in docs/experiments/PREREG_gold_enlargement_order.md (registered
2026-12-03, the researcher's decision, EXP-049 item 7). It narrows the density rule
of PREREG_gold_standard_size.md §4 and the split registry entry ENLARGE_R1:

  * enlarge at most ONCE, to 2,400 (1,440 / 480 / 480), nested;
  * a tag is CURABLE when its projected test support is 60 to 119: the one
    doubling of the test part lifts it to 120 or more; only a curable tag triggers;
  * EARLY reading (adjudicated pilot): enlarge at once only if the span density is
    below 1.5 AND at least one tag is curable on the projection pilot spans x 240/100;
  * LATER reading (adjudicated main sample, before anything is frozen): project each
    tag from the TRAIN and DEV parts only (spans in 960 sentences / 4); the test part
    stays sealed; enlarge if at least one tag is curable;
  * a tag below 60 never triggers and is declared support-limited before the
    benchmark; after an enlargement, so is any tag still below 120 test spans;
  * if the early reading enlarged, the later reading is not applied again;
  * the reliability gate (Gate 2) never triggers an enlargement: nothing here reads it.

As a step of the framework (§8 of the registration) the procedure is general and
the numbers are this study's: every one of them is a field of `EnlargementConfig`,
with the registered value as its default, so an institution adopting the framework
runs this code with its own registered values. `tests/test_enlargement.py` holds the
defaults identical to the registration text and to the split-registry entries.

`rule="v1"` reproduces the two rules as registered on 2026-11-16 (density alone;
any tag below 120), so the switch the splitter names is a real one.

Every decision can be RECORDED once in an append-only log next to the split version
log. The log refuses a second enlargement, a second reading of the same kind, and
the later reading after the early one enlarged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

from . import (ENLARGE_MAX_GOLD_N, ENLARGE_MIN_CURABLE_SUPPORT, ENLARGE_PILOT_DENSITY_BELOW,
               MAIN_N, MIN_TEST_SUPPORT_SPANS_PER_TAG, PILOT_N, SPLIT_TARGETS, TAGS)

RULE_VERSION = "enlargement-v2"
RULE_STATUS = "registered 2026-12-03, the researcher's decision (EXP-049 item 7)"
RULES = ("v1", "v2")
REGISTRATION = "docs/experiments/PREREG_gold_enlargement_order.md"

EVALUABLE, CURABLE, SUPPORT_LIMITED = "evaluable", "curable", "support_limited"
EARLY, LATER = "early", "later"

REPO_ROOT = Path(__file__).resolve().parents[1]
GS_DIR = REPO_ROOT / "DATA" / "gold_standard"
LOG_PATH = GS_DIR / "splits" / "enlargement_log.jsonl"

# The split-registry entries this rule is recorded under (written once through the
# registry's own hashing, `gold_standard.split.register_entry`). ENLARGE_R2 (the
# 60/20/20 allocation of the added sentences, cap 2,400, nested) is unchanged.
V1_RULE_IDS = ("ENLARGE_R1", "ENLARGE_R2")
V2_RULE_IDS = ("ENLARGE_V2_EARLY", "ENLARGE_V2_LATER", "ENLARGE_V2_ORDER", "ENLARGE_R2")


class EnlargementRefusal(RuntimeError):
    """Raised instead of giving a verdict the registered rule does not allow."""


@dataclass(frozen=True)
class EnlargementConfig:
    """The values of the registration's section 8. Defaults = this study's values."""
    version: str = RULE_VERSION
    rule: str = "v2"                                   # "v1" = the rules of 2026-11-16
    # the minimum test support per tag below which a tag cannot be evaluated
    min_test_support: int = MIN_TEST_SUPPORT_SPANS_PER_TAG          # 120
    # the lowest projected support the one enlargement can still lift to the minimum
    lowest_curable_support: float = ENLARGE_MIN_CURABLE_SUPPORT     # 60 = 120 x 240 / 480
    pilot_density_below: float = ENLARGE_PILOT_DENSITY_BELOW        # 1.5 spans per sentence
    base_total: int = MAIN_N                                        # 1,200
    enlarged_total: int = ENLARGE_MAX_GOLD_N                        # 2,400, once
    base_test: int = SPLIT_TARGETS["test"]                          # 240
    enlarged_test: int = SPLIT_TARGETS["test"] * ENLARGE_MAX_GOLD_N // MAIN_N   # 480
    pilot_n: int = PILOT_N                                          # 100
    pilot_split: str = "pilot_100"
    tags: tuple = tuple(TAGS)

    def __post_init__(self):
        if self.rule not in RULES:
            raise EnlargementRefusal(f"unknown enlargement rule {self.rule!r}; one of {RULES}")
        for name in ("min_test_support", "base_total", "enlarged_total", "base_test",
                     "enlarged_test", "pilot_n"):
            if int(getattr(self, name)) <= 0:
                raise EnlargementRefusal(f"{name} must be positive")
        if self.enlarged_total <= self.base_total or self.enlarged_test <= self.base_test:
            raise EnlargementRefusal("the one allowed enlargement must make the sample and "
                                     "its test part larger")
        if not (0 < float(self.pilot_density_below)):
            raise EnlargementRefusal("pilot_density_below must be positive")
        if not self.tags:
            raise EnlargementRefusal("no tags")
        # 'follows from her decision by arithmetic': refuse a value that does not
        want = Fraction(self.min_test_support * self.base_test, self.enlarged_test)
        got = Fraction(self.lowest_curable_support).limit_denominator(10_000)
        if got != want:
            raise EnlargementRefusal(
                f"lowest_curable_support {self.lowest_curable_support} does not follow from the "
                f"other values: min_test_support x base_test / enlarged_test = "
                f"{self.min_test_support} x {self.base_test} / {self.enlarged_test} = "
                f"{float(want):g}")

    @property
    def curable_from(self) -> Fraction:
        return Fraction(self.min_test_support * self.base_test, self.enlarged_test)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["tags"] = list(self.tags)
        return d


DEFAULT = EnlargementConfig()


# ------------------------------------------------------------------ arithmetic
def project(n_spans: int, n_sentences: int, test_n: int) -> Fraction:
    """A tag's projected test support: its spans scaled to `test_n` test sentences.
    Exact (a Fraction), so 60 and 120 are never missed by a rounding error."""
    if n_sentences <= 0:
        raise EnlargementRefusal("cannot project from zero sentences")
    if n_spans < 0:
        raise EnlargementRefusal("a span count cannot be negative")
    return Fraction(int(n_spans) * int(test_n), int(n_sentences))


def classify(projected: Fraction, cfg: EnlargementConfig = DEFAULT) -> str:
    """evaluable (>= the minimum) / curable (the one enlargement lifts it to the
    minimum, i.e. 60 to 119 here) / support_limited (below 60 here: never triggers)."""
    if projected >= cfg.min_test_support:
        return EVALUABLE
    if projected * cfg.enlarged_test / cfg.base_test >= cfg.min_test_support:
        return CURABLE
    return SUPPORT_LIMITED


def _per_tag(spans_by_tag: dict, n_sentences: int, test_n: int,
             cfg: EnlargementConfig) -> dict:
    out = {}
    for tag in cfg.tags:
        k = int(spans_by_tag.get(tag, 0) or 0)
        p = project(k, n_sentences, test_n)
        out[tag] = {"spans": k, "projected_test_support": round(float(p), 4),
                    "projected_test_support_exact": f"{p.numerator}/{p.denominator}",
                    "class": classify(p, cfg)}
    return out


def _clean_counts(raw: dict, cfg: EnlargementConfig, where: str) -> dict[str, int]:
    if not isinstance(raw, dict):
        raise EnlargementRefusal(f"{where}: n_gold_spans_by_tag is missing or not a mapping")
    unknown = sorted(set(raw) - set(cfg.tags))
    if unknown:
        raise EnlargementRefusal(f"{where}: unknown tag(s) {unknown}; the rule counts "
                                 f"{list(cfg.tags)}")
    out = {}
    for t in cfg.tags:
        v = raw.get(t, 0)
        try:
            iv = int(v)
        except (TypeError, ValueError):
            raise EnlargementRefusal(f"{where}: span count for {t} is {v!r}") from None
        if iv < 0 or iv != v:
            raise EnlargementRefusal(f"{where}: span count for {t} is {v!r}")
        out[t] = iv
    return out


def _refuse_after_enlargement(history: list[dict] | None, reading: str) -> None:
    done = [h for h in (history or []) if h.get("enlarge")]
    if done:
        h = done[0]
        raise EnlargementRefusal(
            f"the gold standard was already enlarged once ({h.get('reading')} reading, "
            f"recorded {h.get('recorded_utc', '?')}). No second enlargement exists under any "
            f"reading, and after an early enlargement the later reading is not applied "
            f"again (registration §3 steps 1 and 7). Use `declare` for the support-limited "
            f"declaration on the enlarged sample.")
    if reading == LATER and any(h.get("reading") == EARLY and h.get("enlarge") for h in
                                (history or [])):
        raise EnlargementRefusal("the early reading enlarged: the later one is not applied")


# ------------------------------------------------------------------ inputs
def read_gold_manifest(source) -> dict:
    """The MANIFEST.json `python -m gold_standard.adjudicate finalise` writes, as a
    dict. Refuses one without `n_sentences` / `n_gold_spans_by_tag`."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise EnlargementRefusal(f"{path} does not exist: finalise the adjudication first")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest.setdefault("_path", str(path))
    elif isinstance(source, dict):
        manifest = dict(source)
    else:
        raise EnlargementRefusal("give the path of an adjudicated gold MANIFEST.json")
    for key in ("n_sentences", "n_gold_spans_by_tag"):
        if key not in manifest:
            raise EnlargementRefusal(f"the gold manifest has no {key!r}; it was not written by "
                                     f"`gold_standard.adjudicate finalise`")
    return manifest


def _is_synthetic(manifest: dict) -> bool:
    prov = manifest.get("provenance") or {}
    p = str(manifest.get("_path", "")) + str(manifest.get("gold_dir", ""))
    return bool(prov.get("input_quarantined")) or "_synthetic" in p.replace("\\", "/").split("/")


def count_train_dev(gold_dir: Path, split_dir: Path, cfg: EnlargementConfig = DEFAULT) -> dict:
    """GOLD spans per tag in the adjudicated TRAIN and DEV parts only.

    The manifest of a finalised main sample counts the test part too, so it is NOT
    read for the later reading: the test part stays sealed (registration §3 step 4).
    Only the sentence ids of train.parquet and dev.parquet are used to select gold
    rows; no test label and no test count is ever computed here."""
    import pandas as pd
    gold_dir, split_dir = Path(gold_dir), Path(split_dir)
    for p in (gold_dir / "gold_spans.parquet", gold_dir / "gold_sentences.parquet",
              split_dir / "train.parquet", split_dir / "dev.parquet"):
        if not p.is_file():
            raise EnlargementRefusal(f"{p} is missing")
    train = set(pd.read_parquet(split_dir / "train.parquet",
                                columns=["sentence_id"])["sentence_id"].astype(str))
    dev = set(pd.read_parquet(split_dir / "dev.parquet",
                              columns=["sentence_id"])["sentence_id"].astype(str))
    if not train or not dev:
        raise EnlargementRefusal(f"{split_dir}: the train or dev part is empty")
    both = train & dev
    if both:
        raise EnlargementRefusal(f"{len(both)} sentences are in both train and dev")
    readable = train | dev
    adjudicated = set(pd.read_parquet(gold_dir / "gold_sentences.parquet",
                                      columns=["sentence_id"])["sentence_id"].astype(str))
    missing = sorted(readable - adjudicated)
    if missing:
        raise EnlargementRefusal(
            f"{len(missing)} train/dev sentences are not in the adjudicated gold (e.g. "
            f"{missing[:3]}): the later reading needs the whole train and dev parts adjudicated")
    spans = pd.read_parquet(gold_dir / "gold_spans.parquet",
                            columns=["sentence_id", "tag", "verdict"])
    spans = spans[spans["sentence_id"].astype(str).isin(readable)
                  & (spans["verdict"].astype(str).str.upper() == "GOLD")]
    counts = {str(k): int(v) for k, v in spans["tag"].astype(str).value_counts().items()}
    counts = _clean_counts(counts, cfg, str(gold_dir))
    manifest = {}
    if (gold_dir / "MANIFEST.json").is_file():
        manifest = json.loads((gold_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    return {"n_sentences": len(readable), "n_gold_spans_by_tag": counts,
            "parts": ["train", "dev"], "n_train": len(train), "n_dev": len(dev),
            "gold_dir": str(gold_dir), "split_dir": str(split_dir),
            "gold_version": manifest.get("gold_version"), "split": manifest.get("split"),
            "provenance": manifest.get("provenance") or {}}


# ------------------------------------------------------------------ readings
def _decision(reading, cfg, source, n_sentences, per_tag, enlarge, triggering, reason,
              extra=None) -> dict:
    curable = [t for t, v in per_tag.items() if v["class"] == CURABLE]
    limited = [t for t, v in per_tag.items() if v["class"] == SUPPORT_LIMITED]
    out = {"rule_version": cfg.version, "rule": cfg.rule, "rule_status": RULE_STATUS,
           "registration": REGISTRATION, "reading": reading,
           "rule_ids": list(V2_RULE_IDS if cfg.rule == "v2" else V1_RULE_IDS),
           "source": source, "n_sentences": n_sentences,
           "n_spans": sum(v["spans"] for v in per_tag.values()),
           "per_tag": per_tag, "curable_tags": curable,
           "below_curable_tags": limited, "triggering_tags": triggering,
           "enlarge": bool(enlarge), "reason": reason,
           "values": cfg.as_dict(),
           "reliability_gate_read": False,
           "input_is_synthetic": _is_synthetic(source if isinstance(source, dict) else {}),
           "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    out.update(extra or {})
    return out


def early_trigger(manifest, cfg: EnlargementConfig = DEFAULT,
                  history: list[dict] | None = None) -> dict:
    """Registration §3 step 3: on the ADJUDICATED pilot (§4), density = all GOLD
    five-tag spans / its sentences; each tag projected as pilot spans x 240 / 100.
    v2 enlarges only if the density is below 1.5 AND some tag is curable."""
    _refuse_after_enlargement(history, EARLY)
    m = read_gold_manifest(manifest)
    split = m.get("split")
    if split is not None and split != cfg.pilot_split:
        raise EnlargementRefusal(f"the early reading reads the adjudicated pilot "
                                 f"({cfg.pilot_split}); this manifest is for {split!r}")
    n = m["n_sentences"]
    if not isinstance(n, int) or n != cfg.pilot_n:
        raise EnlargementRefusal(
            f"the adjudicated pilot holds {n!r} sentences; the rule reads the whole pilot of "
            f"{cfg.pilot_n}. Finish the adjudication first.")
    counts = _clean_counts(m["n_gold_spans_by_tag"], cfg, "pilot manifest")
    per_tag = _per_tag(counts, n, cfg.base_test, cfg)
    total = sum(counts.values())
    density = Fraction(total, n)
    low = density < Fraction(cfg.pilot_density_below).limit_denominator(10_000)
    curable = [t for t, v in per_tag.items() if v["class"] == CURABLE]
    if cfg.rule == "v1":
        enlarge, triggering = low, []
        reason = (f"v1 (PREREG_gold_standard_size.md §4 as registered): density "
                  f"{float(density):.2f} {'<' if low else '>='} {cfg.pilot_density_below}")
    else:
        enlarge = low and bool(curable)
        triggering = curable if enlarge else []
        if enlarge:
            reason = (f"density {float(density):.2f} is below {cfg.pilot_density_below} and "
                      f"{', '.join(curable)} {'is' if len(curable) == 1 else 'are'} curable: "
                      f"draw the {cfg.enlarged_total:,} at once, before the main annotation")
        elif low:
            reason = (f"density {float(density):.2f} is below {cfg.pilot_density_below} but no "
                      f"tag is curable: nothing is enlarged now; the later reading still applies")
        else:
            reason = (f"density {float(density):.2f} is not below {cfg.pilot_density_below}: "
                      f"nothing is enlarged now; the later reading still applies")
    source = {"kind": "adjudicated pilot manifest", "split": split,
              "gold_version": m.get("gold_version"), "path": m.get("_path"),
              "provenance": m.get("provenance") or {}}
    return _decision(EARLY, cfg, source, n, per_tag, enlarge, triggering, reason,
                     {"density": round(float(density), 4),
                      "density_exact": f"{density.numerator}/{density.denominator}",
                      "density_below": cfg.pilot_density_below,
                      "projection": f"pilot spans x {cfg.base_test} / {n}"})


def later_trigger(counts: dict, cfg: EnlargementConfig = DEFAULT,
                  history: list[dict] | None = None) -> dict:
    """Registration §3 step 4: on the adjudicated TRAIN and DEV parts of the main
    sample (`count_train_dev`), before anything is frozen; each tag projected as its
    spans x 240 / 960. v2 enlarges if at least one tag is curable (60 to 119); a tag
    below 60 never triggers and is declared support-limited."""
    _refuse_after_enlargement(history, LATER)
    if not isinstance(counts, dict) or "n_sentences" not in counts:
        raise EnlargementRefusal("give the train/dev counts from count_train_dev()")
    if sorted(counts.get("parts") or []) != ["dev", "train"]:
        raise EnlargementRefusal("the later reading reads the train and dev parts only; "
                                 f"got parts {counts.get('parts')!r}. The test part stays sealed.")
    n = int(counts["n_sentences"])
    expected = cfg.base_total - cfg.base_test
    if n != expected:
        raise EnlargementRefusal(
            f"the train and dev parts hold {n} sentences; the registered design reads "
            f"{expected} ({cfg.base_total:,} minus a test part of {cfg.base_test})")
    spans = _clean_counts(counts["n_gold_spans_by_tag"], cfg, "train/dev counts")
    per_tag = _per_tag(spans, n, cfg.base_test, cfg)
    if cfg.rule == "v1":
        triggering = [t for t, v in per_tag.items() if v["class"] != EVALUABLE]
        reason = (f"v1 (ENLARGE_R1 as registered): {', '.join(triggering) or 'no tag'} "
                  f"below {cfg.min_test_support}")
    else:
        triggering = [t for t, v in per_tag.items() if v["class"] == CURABLE]
        limited = [t for t, v in per_tag.items() if v["class"] == SUPPORT_LIMITED]
        reason = ((f"{', '.join(triggering)} curable (projected {cfg.lowest_curable_support:g}"
                   f" to below {cfg.min_test_support}): draw "
                   f"{cfg.enlarged_total - cfg.base_total:,} "
                   f"more, annotate them, read Gate 2 on them, then freeze a new version")
                  if triggering else "no tag is curable: freeze the 1,200 as the first version")
        if limited:
            reason += (f"; {', '.join(limited)} cannot be cured and "
                       f"{'is' if len(limited) == 1 else 'are'} declared support-limited")
    source = {"kind": "adjudicated train+dev parts", "gold_dir": counts.get("gold_dir"),
              "split_dir": counts.get("split_dir"), "gold_version": counts.get("gold_version"),
              "provenance": counts.get("provenance") or {}}
    out = _decision(LATER, cfg, source, n, per_tag, bool(triggering), triggering, reason,
                    {"projection": f"spans in train+dev x {cfg.base_test} / {n}",
                     "test_part_read": False})
    out["support_limited_declared"] = [t for t, v in per_tag.items()
                                       if v["class"] == SUPPORT_LIMITED] if cfg.rule == "v2" else []
    return out


def support_limited(counts: dict, test_n: int, cfg: EnlargementConfig = DEFAULT) -> dict:
    """Registration §3 step 5: the declaration before the benchmark. Each tag is
    projected from the adjudicated train and dev parts to the FINAL test part
    (`test_n`: 240, or 480 after the enlargement); a tag below the minimum is
    support-limited, in the split manifest and in every table showing its score."""
    if test_n not in (cfg.base_test, cfg.enlarged_test):
        raise EnlargementRefusal(f"the test part has {cfg.base_test} or, after the one "
                                 f"enlargement, {cfg.enlarged_test} sentences; got {test_n}")
    if sorted(counts.get("parts") or []) != ["dev", "train"]:
        raise EnlargementRefusal("the declaration reads the train and dev parts only")
    n = int(counts["n_sentences"])
    total = cfg.base_total if test_n == cfg.base_test else cfg.enlarged_total
    if n != total - test_n:
        raise EnlargementRefusal(f"train+dev holds {n} sentences; with a test part of "
                                 f"{test_n} the design reads {total - test_n}")
    spans = _clean_counts(counts["n_gold_spans_by_tag"], cfg, "train/dev counts")
    per_tag = _per_tag(spans, n, test_n, cfg)
    limited = [t for t, v in per_tag.items()
               if Fraction(v["projected_test_support_exact"]) < cfg.min_test_support]
    return {"rule_version": cfg.version, "reading": "declaration", "test_n": test_n,
            "n_sentences": n, "per_tag": per_tag, "support_limited_tags": limited,
            "min_test_support": cfg.min_test_support,
            "note": "declared before the benchmark starts, in the split manifest and in every "
                    "table that shows the score of such a tag; reported as it is"}


# ------------------------------------------------------------------ the log
def read_log(path: Path = LOG_PATH) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def record(decision: dict, path: Path = LOG_PATH) -> dict:
    """Append a reading to the decision log, once. Refuses a second reading of the
    same kind, any reading that would be a second enlargement, the later reading
    after the early one enlarged, and a rehearsal on synthetic input into the real log."""
    path = Path(path)
    if decision.get("reading") not in (EARLY, LATER):
        raise EnlargementRefusal("only an early or a later reading is recorded")
    if decision.get("input_is_synthetic") and path.resolve() == LOG_PATH.resolve():
        raise EnlargementRefusal("a reading on synthetic input is never recorded in the real "
                                 "enlargement log; give another log path")
    prior = read_log(path)
    _refuse_after_enlargement(prior, decision["reading"])
    if any(p.get("reading") == decision["reading"] for p in prior):
        raise EnlargementRefusal(f"the {decision['reading']} reading is already recorded in "
                                 f"{path}; each reading is made once")
    line = dict(decision)
    line["recorded_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    line["decision_sha256"] = hashlib.sha256(json.dumps(
        decision, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
    return line


# ------------------------------------------------------------------ registry bodies
def registry_bodies(cfg: EnlargementConfig = DEFAULT) -> dict[str, dict]:
    """The bodies written once into gold_standard/split_registry.json on 2026-12-03.
    A test recomputes them from the defaults and compares with the stored ones, so
    the registry, the code and the registration cannot drift apart."""
    common = {"primary": False, "runnable": False, "rule_version": cfg.version,
              "registration": REGISTRATION,
              "origin": "the researcher's decision of 2026-12-03 (EXP-049 item 7); the "
                        "lowest curable support follows by arithmetic"}
    return {
        "ENLARGE_V2_EARLY": {
            **common, "rule_type": "trigger",
            "narrows": "PREREG_gold_standard_size.md section 4 (the density trigger)",
            "reads": "the ADJUDICATED pilot: MANIFEST.json of gold_standard.adjudicate "
                     "finalise (n_sentences, n_gold_spans_by_tag)",
            "trigger": "span density (all GOLD five-tag spans / pilot sentences) below "
                       "pilot_density_below AND at least one tag curable on the projection "
                       "pilot spans x base_test / pilot_n",
            "pilot_density_below": cfg.pilot_density_below, "pilot_n": cfg.pilot_n,
            "base_test": cfg.base_test,
            "curable_band": [cfg.lowest_curable_support, cfg.min_test_support - 1],
            "if_not_fired": "nothing is enlarged; the later trigger still applies"},
        "ENLARGE_V2_LATER": {
            **common, "rule_type": "trigger",
            "narrows": "ENLARGE_R1 (any tag below 120)",
            "reads": "the adjudicated TRAIN and DEV parts of the main sample only; the test "
                     "part stays sealed; before anything is frozen",
            "trigger": "at least one tag curable: projected test support (its train+dev "
                       "spans x base_test / train+dev sentences) from lowest_curable_support "
                       "to min_test_support - 1",
            "min_test_support_spans_per_tag": cfg.min_test_support,
            "lowest_curable_support": cfg.lowest_curable_support,
            "base_test": cfg.base_test, "enlarged_test": cfg.enlarged_test,
            "base_total": cfg.base_total,
            "below_curable": "never triggers; declared support-limited before the benchmark"},
        "ENLARGE_V2_ORDER": {
            **common, "rule_type": "order",
            "max_enlargements": 1, "max_total_gold_n": cfg.enlarged_total,
            "order": ["early reading on the adjudicated pilot, before the main annotation",
                      "later reading on the adjudicated main train+dev, before anything is "
                      "frozen and before the test part is sealed",
                      "if the early reading enlarged, the later reading is not applied",
                      "an enlargement is a new gold-standard version, logged with the tag "
                      "that triggered and its projection",
                      "the added sentences are read by Gate 2 on their own before merging",
                      "after an enlargement, any tag still below min_test_support is "
                      "declared support-limited"],
            "reliability_gate_triggers_enlargement": False,
            "sentence_pool": "not rebuilt between the pilot and the main sample"},
    }


def registered_rules(registry: dict | None = None) -> dict[str, dict]:
    """The v2 entries of the split registry, each verified against its own content
    hash (a tampered or missing entry is refused)."""
    from .split import config_sha256, load_registry
    registry = registry or load_registry()
    out = {}
    for rid in V2_RULE_IDS:
        entry = (registry.get("configs") or {}).get(rid)
        if entry is None:
            raise EnlargementRefusal(f"{rid} is not in the split registry")
        if config_sha256(entry["body"]) != entry.get("content_sha256"):
            raise EnlargementRefusal(f"{rid} was edited after registration")
        if not entry.get("frozen"):
            raise EnlargementRefusal(f"{rid} is not frozen")
        out[rid] = entry
    return out


# ------------------------------------------------------------------ CLI
def to_text(d: dict) -> str:
    lines = [f"ENLARGEMENT RULE {d['rule_version']} ({d['rule']}) — {d['reading']} reading"]
    if d.get("input_is_synthetic"):
        lines.append("*** SYNTHETIC INPUT - a rehearsal, not a decision ***")
    if "density" in d:
        lines.append(f"  span density of the adjudicated pilot: {d['density']:.2f} "
                     f"(early trigger only below {d['density_below']})")
    lines.append(f"  read on {d['n_sentences']} sentences; {d.get('projection', '')}")
    for t, v in d["per_tag"].items():
        lines.append(f"  {t}: {v['spans']:>5} spans -> projected test support "
                     f"{v['projected_test_support']:>7.1f}  {v['class']}")
    lines += ["", f"ENLARGE: {'YES' if d['enlarge'] else 'no'}", d["reason"]]
    return "\n".join(lines)


def main() -> None:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("early")
    e.add_argument("--manifest", required=True)
    la = sub.add_parser("later")
    de = sub.add_parser("declare")
    for p in (la, de):
        p.add_argument("--gold-dir", required=True)
        p.add_argument("--split-id", required=True)
        p.add_argument("--splits-dir", default=str(GS_DIR / "splits"))
    de.add_argument("--test-n", type=int, required=True)
    for p in (e, la):
        p.add_argument("--record", action="store_true",
                       help="append the reading to the enlargement log (once)")
        p.add_argument("--log", default=str(LOG_PATH))
        p.add_argument("--rule", choices=RULES, default="v2")
    args = ap.parse_args()
    try:
        if args.cmd == "declare":
            counts = count_train_dev(Path(args.gold_dir), Path(args.splits_dir) / args.split_id)
            print(json.dumps(support_limited(counts, args.test_n), indent=2))
            return
        cfg = EnlargementConfig(rule=args.rule)
        history = read_log(Path(args.log))
        if args.cmd == "early":
            d = early_trigger(args.manifest, cfg, history)
        else:
            counts = count_train_dev(Path(args.gold_dir), Path(args.splits_dir) / args.split_id,
                                     cfg)
            d = later_trigger(counts, cfg, history)
        print(to_text(d))
        if args.record:
            record(d, Path(args.log))
            print(f"\nrecorded -> {args.log}")
    except EnlargementRefusal as exc:
        raise SystemExit(f"REFUSED: {exc}")


if __name__ == "__main__":
    main()
