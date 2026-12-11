"""Draw the stratified gold-standard sentence sample (pilot 100 -> main 1,200).

Sampling design (purposive, documented in the sample manifest):
  * per-stratum quotas with an Indonesian + bilingual boost (STRATUM_QUOTA);
  * within a stratum, a minimum share of Indonesian / mixed-language sentences
    (MIN_LOCAL_LANG_SHARE) so rules 7.13 / 7.14 are exercised;
  * a deliberate minority of low-relevance sentences (BORDERLINE_SHARE) so the
    NON_RELEVANT / UNCERTAIN categories are real options during calibration;
  * at most MAX_PER_POSTING sentences from any one posting, so the sample spans
    many postings rather than clustering in a few long ones;
  * exact-duplicate sentence text removed, so boilerplate lines are not repeated.
All randomness is seeded (SEED) for reproducibility. The main sample is drawn
disjoint from the pilot.

Sources taken out by an AGREED decision (governance/source_exclusions.py) give no
sentence to the MAIN draw. The pilot and practice draws never apply them: those
samples may already be in the annotators' hands and are never redrawn, so their
manifests only report how many of their sentences come from such a source.

Run:  .venv-ml\\Scripts\\python.exe -m gold_standard.sample [--main]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from governance import source_exclusions as SX
from governance.ladder import REPO_ROOT
from . import (ANNOTATOR_LANGUAGES, BORDERLINE_SHARE, GOLD_STANDARD_VERSION,
               GUIDELINE_CODE, MAIN_N, MAX_SENT_PER_GROUP,
               MIN_LOCAL_LANG_SHARE, PILOT_N, PRACTICE_N, SEED,
               STRATUM_QUOTA)

GS_DIR = REPO_ROOT / "DATA" / "gold_standard"
POOL_PATH = GS_DIR / "sentence_pool.parquet"

# score >= floor counts as content-bearing; below it is the deliberate low-relevance
# minority. Must sit ABOVE the scorer's practical minimum (~1.0 for a short, non-
# header sentence) or the borderline bucket is empty and no NON_RELEVANT/UNCERTAIN
# calibration examples reach annotators.
RELEVANCE_FLOOR = 2.0
MAX_PER_POSTING = 2
# Keep sampled sentences to an annotatable length: drop degenerate fragments and
# run-on blobs that survived re-splitting (matches build_pool.MAX_SENT_CHARS).
SAMPLE_MIN_CHARS = 20
SAMPLE_MAX_CHARS = 300

# Columns carried into the delivered sample (provenance + context + annotation aids).
SAMPLE_COLUMNS = [
    "sentence_id", "posting_id", "batch_id", "stratum", "country_iso", "site",
    "posting_language", "is_indonesian_sentence", "title", "date_posted", "quarter",
    "sent_index", "n_sents_in_posting", "previous_sentence", "sentence_text",
    "next_sentence", "char_len", "length_band", "relevance_score",
]


def _cap_per_posting(df: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    """Keep at most `cap` sentences per posting (seeded, order-independent)."""
    return (df.sample(frac=1.0, random_state=seed)   # shuffle so the kept rows vary
              .groupby("posting_id", sort=False)
              .head(cap))


def _cap_per_group(df: pd.DataFrame, cap: int | None, seed: int) -> pd.DataFrame:
    """Keep at most `cap` sentences per LEAKAGE GROUP (employer u template).

    One level above `_cap_per_posting`, and it does two jobs at once: it bounds
    how much of the sample any one employer/template family can occupy, and it
    makes every group weigh 1 or 2 sentences, which is the precondition of the
    parity proof that lets `gold_standard.split` hit 720/240/240 exactly while
    keeping groups atomic. It also lowers within-split clustering, hence the
    design effect, hence the test CI.
    """
    if not cap or "group_id" not in df.columns:
        return df
    return (df.sample(frac=1.0, random_state=seed)
              .groupby("group_id", sort=False)
              .head(cap))


def _load_group_map() -> dict[str, str]:
    path = GS_DIR / "leakage_groups.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: a group-capped draw needs the leakage group map. "
            f"Run gold_standard.posting_keys then gold_standard.groups first.")
    frame = pd.read_parquet(path, columns=["posting_id", "group_id"])
    return dict(zip(frame["posting_id"].astype(str), frame["group_id"].astype(str)))


def _spread_sample(df: pd.DataFrame, k: int, seed: int,
                   strata=("site", "length_band")) -> pd.DataFrame:
    """Sample k rows spread proportionally across the given strata, then trimmed."""
    if k <= 0 or df.empty:
        return df.iloc[0:0]
    if len(df) <= k:
        return df
    usable = [c for c in strata if c in df.columns]
    if not usable:
        return df.sample(n=k, random_state=seed)
    total, parts = len(df), []
    for _, grp in df.groupby(usable, dropna=False):
        alloc = max(1, round(k * len(grp) / total))
        parts.append(grp.sample(n=min(alloc, len(grp)), random_state=seed))
    out = pd.concat(parts)
    if len(out) > k:
        out = out.sample(n=k, random_state=seed)
    return out


def _take_stratum(df: pd.DataFrame, k: int, local_frac: float, seed: int,
                  group_cap: int | None = None) -> pd.DataFrame:
    """Select k sentences from one stratum's candidate pool honoring the local-
    language minimum and the borderline minority, capped per posting (and, for
    the main draw, per leakage group)."""
    df = _cap_per_posting(df, MAX_PER_POSTING, seed)
    # Applied BEFORE the content/borderline split so every downstream pick AND
    # the top-up path draw from an already-capped frame: the cap then holds by
    # construction rather than being re-checked afterwards.
    df = _cap_per_group(df, group_cap, seed)
    content = df[df["relevance_score"] >= RELEVANCE_FLOOR]
    borderline = df[df["relevance_score"] < RELEVANCE_FLOOR]

    n_border = min(len(borderline), round(k * BORDERLINE_SHARE))
    n_content = k - n_border
    loc = content[content["is_indonesian_sentence"]]
    oth = content[~content["is_indonesian_sentence"]]
    n_loc = min(len(loc), round(n_content * local_frac))
    n_oth = n_content - n_loc

    picks = [
        _spread_sample(loc, n_loc, seed),
        _spread_sample(oth, n_oth, seed),
        _spread_sample(borderline, n_border, seed),
    ]
    out = pd.concat([p for p in picks if not p.empty]) if any(
        not p.empty for p in picks) else df.iloc[0:0]

    # Top up from whatever remains in the stratum if quotas under-filled it.
    if len(out) < k:
        remaining = df.drop(index=out.index, errors="ignore")
        out = pd.concat([out, _spread_sample(remaining, k - len(out), seed)])
    return out.head(k)


def draw_sample(n: int, exclude_ids: set[str] | None = None,
                seed: int = SEED, group_cap: int | None = None,
                exclude_groups: set[str] | None = None,
                exclude_sites: set[str] | None = None,
                report: dict | None = None) -> pd.DataFrame:
    """Draw n sentences. `group_cap` / `exclude_groups` / `exclude_sites` are used by
    the MAIN draw only; with all three left None the pilot and practice draws are
    byte-identical to what the annotators already hold (regression-pinned by
    tests/test_split.py and tests/test_source_exclusions.py). `report`, when given,
    receives the count of sentences the site exclusion removed."""
    pool = pd.read_parquet(POOL_PATH)
    pool = pool.sort_values("sentence_id").drop_duplicates("sentence_text", keep="first")
    if group_cap or exclude_groups:
        gmap = _load_group_map()
        pool = pool.assign(group_id=pool["posting_id"].astype(str).map(gmap))
        ungrouped = int(pool["group_id"].isna().sum())
        if ungrouped:
            raise RuntimeError(
                f"{ungrouped} pool sentences have no leakage group — the group map "
                f"is stale relative to {POOL_PATH.name}. Rerun "
                f"gold_standard.posting_keys and gold_standard.groups.")
        if exclude_groups:
            pool = pool[~pool["group_id"].isin(set(exclude_groups))]
        # Cap GLOBALLY as well as per stratum: leakage groups cross strata (781
        # employers appear in more than one), and the rounding top-up below draws
        # straight from `pool`, which would otherwise be an uncapped back door.
        pool = _cap_per_group(pool, group_cap, seed)
    # Restrict to languages the human annotators can read (English + Indonesian).
    pool = pool[pool["posting_language"].isin(ANNOTATOR_LANGUAGES)]
    # Keep sentences within an annotatable length band.
    pool = pool[(pool["char_len"] >= SAMPLE_MIN_CHARS)
                & (pool["char_len"] <= SAMPLE_MAX_CHARS)]
    if exclude_ids:
        pool = pool[~pool["posting_id"].isin(exclude_ids)]
    if exclude_sites:
        site = pool["site"].fillna("").astype(str).str.strip().str.lower()
        out = site.isin({s.strip().lower() for s in exclude_sites})
        if report is not None:
            report["n_candidate_sentences_removed"] = int(out.sum())
            report["n_candidate_postings_removed"] = int(pool.loc[out, "posting_id"].nunique())
        pool = pool[~out.values]

    parts = []
    for stratum, frac in STRATUM_QUOTA.items():
        k = round(n * frac)
        cand = pool[pool["stratum"] == stratum]
        parts.append(_take_stratum(cand, k, MIN_LOCAL_LANG_SHARE.get(stratum, 0.0),
                                   seed, group_cap=group_cap))
    sample = pd.concat(parts, ignore_index=True)

    # Correct rounding drift to land exactly on n. _spread_sample can itself
    # under-fill (its per-group allocation is capped by each group's size), so a
    # single top-up call could still leave the sample short of n while claiming
    # to "land exactly on n". Top up repeatedly until n is reached or the pool is
    # exhausted, and say so if it is.
    if len(sample) > n:
        sample = sample.sample(n=n, random_state=seed).reset_index(drop=True)
    else:
        for attempt in range(20):
            if len(sample) >= n:
                break
            remaining = pool[~pool["sentence_id"].isin(sample["sentence_id"])]
            if remaining.empty:
                break
            extra = _spread_sample(remaining, n - len(sample), seed + attempt,
                                   ("stratum", "length_band"))
            if extra.empty:
                break
            sample = pd.concat([sample, extra], ignore_index=True)
        if len(sample) < n:
            print(f"  WARNING: drew {len(sample)} of the requested {n} sentences — "
                  "the filtered pool is exhausted. Report the achieved n.", flush=True)

    sample = sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if group_cap:
        worst = int(sample["group_id"].value_counts().max()) if len(sample) else 0
        if worst > group_cap:
            raise RuntimeError(
                f"group cap violated: {worst} sentences from one leakage group "
                f"(cap {group_cap}). The parity proof in gold_standard.split "
                f"depends on this, so the draw is refused rather than written.")
    sample.insert(0, "sample_order", range(1, len(sample) + 1))
    return sample[["sample_order", *SAMPLE_COLUMNS]]


# Splits that `main()` may replace even though a different draw is already on
# disk. Empty unless the operator names them with --redraw.
_REDRAW: set[str] = set()


def existing_draw_blocks(pq: Path, sample: pd.DataFrame, split: str,
                         redraw: set[str]) -> str:
    """Decide what to do when a sample file for `split` already exists.

    Returns "write" (nothing there, or the operator asked for a redraw) or "keep"
    (the same sentences are already on disk). Raises SystemExit when a DIFFERENT
    draw is on disk and no redraw was asked for.

    Why this exists: every run of this module re-draws pilot_100 and practice_10
    before it draws anything else. That is harmless while the sentence pool is
    unchanged, because the draw is seeded. But the pool is rebuilt after corpus
    rounds, and then the same command would silently REPLACE the pilot sentences
    while the experts' annotations still refer to the old ones. A sample that
    people have annotated must never change under them.
    """
    if not pq.exists() or split in redraw:
        return "write"
    old = pd.read_parquet(pq, columns=["sentence_id"])["sentence_id"].astype(str).tolist()
    new = sample["sentence_id"].astype(str).tolist()
    if old == new:
        return "keep"
    raise SystemExit(
        f"refusing to overwrite {pq.name}: a DIFFERENT draw of {split} is already on "
        f"disk ({len(set(old) - set(new))} of its {len(old)} sentences would be "
        f"replaced). The sentence pool has probably been rebuilt since it was drawn.\n"
        f"If annotators have worked on {split}, do NOT redraw it.\n"
        f"Only if you really mean to replace it, add:  --redraw {split}")


def _write(sample: pd.DataFrame, split: str, extra: dict | None = None) -> None:
    GS_DIR.mkdir(parents=True, exist_ok=True)
    pq = GS_DIR / f"{split}.parquet"
    csv = GS_DIR / f"{split}.csv"
    if existing_draw_blocks(pq, sample, split, _REDRAW) == "keep":
        print(f"{split}: the same {len(sample)} sentences are already on disk; kept as is.",
              flush=True)
        return
    sample.to_parquet(pq, index=False)
    sample.to_csv(csv, index=False, encoding="utf-8")

    pool_hash = hashlib.sha1(POOL_PATH.read_bytes()).hexdigest()[:16]
    manifest = {
        "split": split,
        "n": int(len(sample)),
        "seed": SEED,
        "guideline": GUIDELINE_CODE,
        "gold_standard_version": GOLD_STANDARD_VERSION,
        "annotator_languages": list(ANNOTATOR_LANGUAGES),
        "pool_file": POOL_PATH.name,
        "pool_sha1_16": pool_hash,
        "relevance_floor": RELEVANCE_FLOOR,
        "char_len_range": [SAMPLE_MIN_CHARS, SAMPLE_MAX_CHARS],
        "max_char_len_in_sample": int(sample["char_len"].max()),
        "max_per_posting": MAX_PER_POSTING,
        "stratum_quota": STRATUM_QUOTA,
        # Record the CONFIGURED target and the ACHIEVED share separately. Writing
        # only the target implied it had been met; both strata that declare a
        # minimum can silently fall short when the pool lacks enough
        # Indonesian/mixed sentences, and the manifest is what gets cited.
        "min_local_lang_share_target": MIN_LOCAL_LANG_SHARE,
        "local_lang_share_achieved": {
            str(st): round(float(grp["is_indonesian_sentence"].mean()), 4)
            for st, grp in sample.groupby("stratum")},
        "borderline_share": BORDERLINE_SHARE,
        "by_stratum": sample["stratum"].value_counts().to_dict(),
        "by_posting_language": sample["posting_language"].value_counts().to_dict(),
        "indonesian_sentence_count": int(sample["is_indonesian_sentence"].sum()),
        "by_site": sample["site"].value_counts().to_dict(),
        "by_length_band": sample["length_band"].value_counts().to_dict(),
        "borderline_count": int((sample["relevance_score"] < RELEVANCE_FLOOR).sum()),
        "distinct_postings": int(sample["posting_id"].nunique()),
    }
    if extra:
        manifest.update(extra)
    (GS_DIR / f"{split}_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    target_border = round(len(sample) * BORDERLINE_SHARE)
    if manifest["borderline_count"] < max(1, target_border // 2):
        print(f"  WARNING: borderline_count={manifest['borderline_count']} far below "
              f"target ~{target_border}; low-relevance calibration examples are thin "
              f"(check RELEVANCE_FLOOR vs the relevance scorer).", flush=True)
    # The local-language minimum had no warning at all, so an unmet quota was
    # invisible while the manifest still carried the target.
    for st, target in MIN_LOCAL_LANG_SHARE.items():
        if target <= 0:
            continue
        got = manifest["local_lang_share_achieved"].get(str(st))
        if got is not None and got + 1e-9 < target:
            print(f"  WARNING: stratum '{st}' local-language share {got:.2f} is BELOW "
                  f"the configured minimum {target:.2f} — the pool does not hold "
                  f"enough Indonesian/mixed sentences for it. Cite the achieved "
                  f"share, not the target.", flush=True)
    print(f"{split}: {len(sample)} sentences, {manifest['distinct_postings']} postings", flush=True)
    print(json.dumps({k: manifest[k] for k in (
        "by_stratum", "by_posting_language", "indonesian_sentence_count",
        "by_length_band", "borderline_count")}, indent=2, ensure_ascii=False), flush=True)
    print(f"-> {pq}\n-> {csv}\n-> {GS_DIR / (split + '_manifest.json')}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", action="store_true",
                    help="also draw the main 1,200 sample, disjoint from the pilot")
    ap.add_argument("--practice", type=int, default=PRACTICE_N, metavar="N",
                    help="size of the throwaway practice split (0 to skip)")
    ap.add_argument("--redraw", nargs="*", default=[], metavar="SPLIT",
                    help="splits that may be REPLACED by a different draw, e.g. "
                         "--redraw main_1200. Without this, a sample already on disk "
                         "is never changed.")
    args = ap.parse_args()
    _REDRAW.update(args.redraw)

    pilot = draw_sample(PILOT_N)
    _write(pilot, "pilot_100")
    used = set(pilot["posting_id"])

    # A WARM-UP split, drawn disjoint from the pilot so practice clicks can never
    # contaminate the gold standard. This is the data side of the practice token:
    # without it a practice link would silently load pilot sentences. Driven by a
    # real incident — an interface trial left 8 judged sentences in AV's pilot file.
    if args.practice:
        practice = draw_sample(args.practice, exclude_ids=used)
        _write(practice, f"practice_{args.practice}")
        used |= set(practice["posting_id"])

    # Sources taken out by an agreed decision: the pilot and practice keep the
    # sentences they hold (never redrawn); the main draw takes none of them.
    excluded = SX.active()
    drawn = [("pilot_100", pilot)]
    if args.practice:
        drawn.append((f"practice_{args.practice}", practice))
    for split, frame in drawn:
        held = frame[frame["site"].astype(str).str.lower().isin(set(excluded))]
        if len(held):
            print(f"  {split} holds {len(held)} sentence(s) from a source excluded since it was "
                  f"drawn ({held['site'].value_counts().to_dict()}): kept as drawn, never "
                  f"redrawn; their text and labels are not released.", flush=True)

    if args.main:
        # The MAIN draw is group-aware: at most MAX_SENT_PER_GROUP sentences per
        # leakage group, and every group that touches a pilot or practice posting
        # is excluded outright. Group-level, not posting-level: the pilot is
        # pre-registered calibration-only and never trains anything (PROP:1430),
        # so anything the employer/template map ties to it stays out.
        gmap = _load_group_map()
        quarantined = {gmap[p] for p in used if p in gmap}
        site_report: dict = {}
        main_sample = draw_sample(MAIN_N, exclude_ids=used,
                                  group_cap=MAX_SENT_PER_GROUP,
                                  exclude_groups=quarantined,
                                  exclude_sites=set(excluded) or None,
                                  report=site_report)
        groups = main_sample["posting_id"].astype(str).map(gmap)
        sizes = groups.value_counts()
        pool_meta = pd.read_parquet(POOL_PATH, columns=["posting_id", "stratum"])
        pool_meta["group_id"] = pool_meta["posting_id"].astype(str).map(gmap)
        cost = {str(st): int(g.loc[g["group_id"].isin(quarantined), "posting_id"].nunique())
                for st, g in pool_meta.groupby("stratum", sort=True)}
        _write(main_sample, "main_1200", extra={
            "group_cap": MAX_SENT_PER_GROUP,
            "max_sent_per_group": int(sizes.max()) if len(sizes) else 0,
            "n_groups": int(len(sizes)),
            "n_weight1_groups": int((sizes == 1).sum()),
            "n_weight2_groups": int((sizes == 2).sum()),
            "n_quarantined_groups": len(quarantined),
            "quarantine_cost_postings_by_stratum": cost,
            "quarantine_note": "groups touching pilot_100 / practice_10 are excluded "
                               "from the main draw (PROP:1430: pilot data are never "
                               "the held-out test set)",
            "source_exclusions": {**SX.summary(), **site_report},
        })


if __name__ == "__main__":
    main()
