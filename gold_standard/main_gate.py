"""Gate 2's middle band and the enlargement readings (`main-gate-v1`).

    # after a MIDDLE first reading: name the weakest batch and its own split
    .venv-ml\\Scripts\\python.exe -m gold_standard.main_gate plan ^
        --report DATA/gold_standard/iaa/iaa_main_1200_<stamp>.json [--record]

    # after the batch was annotated again: the second reading, on the whole sample
    .venv-ml\\Scripts\\python.exe -m gold_standard.main_gate second-reading ^
        --report DATA/gold_standard/iaa/iaa_main_1200_<stamp>.json ^
        [--ann-dir DIR] [--reannot-dir DIR] [--out-dir DIR] [--record]

    # an added 1,200 (later enlargement trigger): read on its own sentences
    .venv-ml\\Scripts\\python.exe -m gold_standard.main_gate added-reading ^
        --report <iaa of the added split> --base-split main_1200 [--whole-report <iaa on all>]

    # the verdict a merged 2,400 version carries
    .venv-ml\\Scripts\\python.exe -m gold_standard.main_gate merge ^
        --first-gate <gate json of the first 1,200> --added-gate <gate json of the added>

The rule is docs/experiments/PREREG_gate2_reliability.md (§3 and §4); the verdicts
themselves are computed by `gold_standard.gate.evaluate_main`. What this module adds
is the procedure around them, each step refused when it would break the registration:

  * the re-annotation has ITS OWN split name (`<split>__reannot_<batch>`): the
    collector keeps one row per annotator, split and sentence and overwrites it on a
    new save, so re-using the split name would overwrite the first annotations;
  * at most one re-annotation per split, planned only after a MIDDLE first reading;
  * the second reading is made once, on the whole sample with the re-annotated batch
    in place of the first, and it carries the first reading beside it, never instead;
  * the re-annotation must be complete (every batch sentence judged by all three) and
    may hold no sentence outside the batch;
  * an added 1,200 is read on its own sentences, and the figure on all 2,400 is
    printed beside it without deciding; a merged version carries the LOWER verdict.

Rehearsals on synthetic annotators write to --out-dir and their own --log, never to
DATA/gold_standard/iaa/ or the real log.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from . import RELEVANCE, HAS_5TAG
from . import gate as G
from . import iaa

REPO_ROOT = Path(__file__).resolve().parents[1]
GS_DIR = REPO_ROOT / "DATA" / "gold_standard"
LOG_PATH = GS_DIR / "gate2" / "gate2_log.jsonl"

PLAN, SECOND_READING, ADDED_READING = "plan", "second_reading", "added_reading"
ADDED_CAVEAT = ("The added sentences were annotated after the adjudication sessions of "
                "the first 1,200, which the annotators attended together; their "
                "annotations are independent of one another but not of what was "
                "discussed there (PREREG_gate2_reliability.md §4).")


class Gate2Refusal(G.GateRefusal):
    """A step of the middle band or of the enlargement reading that the registration
    does not allow."""


# ------------------------------------------------------------------ names and log
def reannotation_split_name(split: str, batch: str, cfg: G.MainGateConfig = G.MAIN_DEFAULT
                            ) -> str:
    """The re-annotation's own split name. Refuses a split that is not a main split
    (or is itself a re-annotation) and a batch label that is not bNN."""
    kind = G.rule_for_split(split, cfg, strict=False)
    if kind != "main":
        raise Gate2Refusal(f"refusing: only a main split is re-annotated; {split!r} is "
                           f"{kind or 'not a registered split'}")
    if not (isinstance(batch, str) and len(batch) >= 2 and batch[0] == "b"
            and batch[1:].isdigit()):
        raise Gate2Refusal(f"refusing: {batch!r} is not a batch label (b01, b02, ...)")
    return f"{split}{cfg.reannotation_marker}{batch}"


def read_log(path: Path = LOG_PATH) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _append(entry: dict, path: Path) -> dict:
    line = dict(entry)
    line["recorded_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    line["entry_sha256"] = hashlib.sha256(json.dumps(
        entry, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
    return line


def _refuse_synthetic_into_real_log(entry: dict, path: Path) -> None:
    if entry.get("input_is_synthetic") and Path(path).resolve() == LOG_PATH.resolve():
        raise Gate2Refusal("a reading on synthetic input is never recorded in the real "
                           "Gate 2 log; give --log another path")


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ the plan
def plan_reannotation(first_result: dict, report: dict,
                      cfg: G.MainGateConfig = G.MAIN_DEFAULT,
                      history: list[dict] | None = None,
                      existing_splits: set[str] | None = None) -> dict:
    """After a MIDDLE first reading: the weakest batch, its sentence ids and its own
    split name. Refuses anything but a MIDDLE first reading of a main split, a second
    re-annotation of the same split (§3 point 5), and a re-annotation split name that
    is already in use (`existing_splits`: names with annotation files or a sample)."""
    split = str(first_result.get("split") or "")
    if first_result.get("rule_version") != cfg.version:
        raise Gate2Refusal(f"refusing: the result was not read by {cfg.version}")
    if first_result.get("reading") != G.FIRST:
        raise Gate2Refusal("refusing: a re-annotation follows a FIRST reading only; there "
                           "is no second re-annotation")
    if first_result.get("verdict") != G.MIDDLE:
        raise Gate2Refusal(f"refusing: the first reading is {first_result.get('verdict')!r}; "
                           f"only {G.MIDDLE!r} leads to the re-annotation")
    if report.get("split") != split:
        raise Gate2Refusal("refusing: the report and the gate result name different splits")
    prior = [h for h in (history or []) if h.get("split") == split
             and h.get("event") == PLAN]
    if len(prior) >= cfg.max_reannotations:
        raise Gate2Refusal(f"refusing: {split!r} has already been re-annotated (or planned) "
                           f"{len(prior)} time(s); the rule allows {cfg.max_reannotations}")
    wb = first_result.get("weakest_batch") or G.weakest_batch(
        report, first_result.get("checks", []), cfg)
    batches = (report.get("per_batch") or {}).get("batches") or {}
    name = reannotation_split_name(split, wb["batch"], cfg)
    if existing_splits and name in existing_splits:
        raise Gate2Refusal(f"refusing: the split name {name!r} is already in use; the "
                           f"collector would overwrite what is saved under it")
    sids = batch_sentence_ids(report, wb["batch"])
    return {"event": PLAN, "rule_version": cfg.version, "split": split,
            "batch": wb["batch"], "weakest": wb, "reannotation_split": name,
            "n_sentences": len(sids), "sentence_ids": sids,
            "n_batches": len(batches),
            "first_reading": _summary(first_result),
            "steps": [
                "hold and record a calibration session; the guideline stays frozen "
                "(it recalls the guideline and does not revise it)",
                f"draw the re-annotation sample as its own split, {name}, holding exactly "
                f"these {len(sids)} sentence ids",
                "all three annotators annotate it again, each on their own, without "
                "seeing their own or anyone else's earlier annotations of it",
                "then: python -m gold_standard.main_gate second-reading"],
            "input_is_synthetic": bool(first_result.get("input_is_synthetic"))}


def batch_sentence_ids(report: dict, batch: str) -> list[str]:
    ids = ((report.get("per_batch") or {}).get("sentence_ids") or {}).get(batch)
    if not ids:
        raise Gate2Refusal(f"refusing: the report does not list the sentence ids of batch "
                           f"{batch!r}; re-run python -m gold_standard.iaa")
    return list(ids)


def record_plan(plan: dict, path: Path = LOG_PATH) -> dict:
    _refuse_synthetic_into_real_log(plan, path)
    prior = read_log(path)
    if any(h.get("event") == PLAN and h.get("split") == plan["split"] for h in prior):
        raise Gate2Refusal(f"refusing: a re-annotation of {plan['split']!r} is already "
                           f"recorded in {path}; there is no second re-annotation")
    if any(h.get("reannotation_split") == plan["reannotation_split"] for h in prior):
        raise Gate2Refusal(f"refusing: the split name {plan['reannotation_split']!r} is "
                           f"already used")
    return _append(plan, path)


# ------------------------------------------------------------------ the second reading
def substitute_batch(first: iaa.AnnSet, second: iaa.AnnSet, batch_ids: list[str]
                     ) -> iaa.AnnSet:
    """The whole sample with the batch's second annotations in place of the first.
    Never mutates `first` (the first annotations are kept). Refuses a re-annotation
    by other annotators, one holding a sentence outside the batch, and one in which
    a batch sentence lacks a judgement from any annotator."""
    keep = set(batch_ids)
    if set(second) != set(first):
        raise Gate2Refusal(f"refusing: the re-annotation is by {sorted(second)}, the first "
                           f"annotation by {sorted(first)}; all three annotate the batch again")
    for c, by_sid in second.items():
        foreign = sorted(set(by_sid) - keep)
        if foreign:
            raise Gate2Refusal(f"refusing: {c}'s re-annotation holds {len(foreign)} sentence(s) "
                               f"outside the batch, e.g. {foreign[:3]}")
        missing = sorted(s for s in keep if s not in by_sid
                         or by_sid[s].relevance not in RELEVANCE
                         or by_sid[s].has_5tag not in HAS_5TAG)
        if missing:
            raise Gate2Refusal(f"refusing: {c} has not judged {len(missing)} of the "
                               f"{len(keep)} batch sentences again (e.g. {missing[:3]}); "
                               f"the second reading needs every one")
    out: iaa.AnnSet = {}
    for c, by_sid in first.items():
        merged = {s: a for s, a in by_sid.items() if s not in keep}
        merged.update(second[c])
        out[c] = merged
    return out


def second_reading(first_result: dict, plan: dict, first: iaa.AnnSet, second: iaa.AnnSet,
                   text_by_sid: dict[str, str], n_expected: int,
                   cfg: G.MainGateConfig = G.MAIN_DEFAULT,
                   history: list[dict] | None = None,
                   batches: dict[str, list[str]] | None = None) -> dict:
    """§3 point 4: read the rule a second time, on the whole sample, with the second
    annotations of the batch in place of the first. The first reading is carried
    beside the result, never replaced. Refuses without a matching plan, and a second
    second reading of the same split."""
    split = plan.get("split")
    if first_result.get("split") != split or first_result.get("verdict") != G.MIDDLE \
            or first_result.get("reading") != G.FIRST:
        raise Gate2Refusal("refusing: the second reading follows the MIDDLE first reading "
                           "of the same split, through its recorded plan")
    if any(h.get("event") == SECOND_READING and h.get("split") == split
           for h in (history or [])):
        raise Gate2Refusal(f"refusing: the second reading of {split!r} is already recorded; "
                           f"there is no third reading")
    merged = substitute_batch(first, second, plan["sentence_ids"])
    report = iaa.compute_iaa(merged, text_by_sid, batches, cfg.batch_size)
    report["split"] = split
    report["provenance"] = {"ids_verified_against_sample": True,
                            "input_quarantined": first_result.get("input_is_synthetic")
                            and "first reading was synthetic" or None}
    result = G.evaluate_main(report, n_expected, cfg, G.SECOND)
    result["reannotated_batch"] = plan["batch"]
    result["reannotation_split"] = plan["reannotation_split"]
    result["first_reading"] = _summary(first_result)       # beside, never replaced
    result["first_reading_kept"] = True
    result["adjudicate_batch_on"] = "its SECOND annotations (the verdict was read on them)"
    result["first_annotations"] = "kept, never overwritten or deleted"
    result["event"] = SECOND_READING
    return result


def record_second_reading(result: dict, path: Path = LOG_PATH) -> dict:
    _refuse_synthetic_into_real_log(result, path)
    prior = read_log(path)
    if not any(h.get("event") == PLAN and h.get("split") == result["split"] for h in prior):
        raise Gate2Refusal(f"refusing: no re-annotation of {result['split']!r} is recorded "
                           f"in {path}")
    if any(h.get("event") == SECOND_READING and h.get("split") == result["split"]
           for h in prior):
        raise Gate2Refusal(f"refusing: the second reading of {result['split']!r} is "
                           f"already recorded")
    return _append({"event": SECOND_READING, "split": result["split"],
                    "verdict": result["verdict"], "gerbang_2": result["gerbang_2"],
                    "checks": result["checks"], "first_reading": result["first_reading"],
                    "reliability_limited_tags": result["reliability_limited_tags"],
                    "rule_version": result["rule_version"],
                    "input_is_synthetic": result.get("input_is_synthetic")}, path)


def _summary(r: dict) -> dict:
    return {"verdict": r.get("verdict"), "gerbang_2": r.get("gerbang_2"),
            "reading": r.get("reading"), "split": r.get("split"),
            "checks": [{k: c.get(k) for k in ("measure", "observed", "ci95", "lower_bound",
                                               "band", "n_sentences")}
                       for c in r.get("checks", [])],
            "evaluated_utc": r.get("evaluated_utc")}


# ------------------------------------------------------------------ an added 1,200
def read_added(added_report: dict, n_expected: int, base_split: str,
               cfg: G.MainGateConfig = G.MAIN_DEFAULT,
               whole_report: dict | None = None,
               base_ids: set[str] | None = None, added_ids: set[str] | None = None) -> dict:
    """§4: the added 1,200 are read ON THEIR OWN, on their own independent
    annotations, before their adjudication. The figure on all 2,400 is printed
    beside it and decides nothing. Refuses an added report of the base split itself,
    and added sentences that overlap the base sample."""
    split = str(added_report.get("split") or "")
    if split == base_split:
        raise Gate2Refusal("refusing: the added sentences are read on their own split, not "
                           "on the base split")
    if G.rule_for_split(split, cfg, strict=False) != "main":
        raise Gate2Refusal(f"refusing: {split!r} is not a main-sample split")
    if base_ids is not None and added_ids is not None:
        both = base_ids & added_ids
        if both:
            raise Gate2Refusal(f"refusing: {len(both)} added sentence(s) are also in "
                               f"{base_split!r}; the added 1,200 are read on their own")
    result = G.evaluate_main(added_report, n_expected, cfg, G.FIRST)
    result["event"] = ADDED_READING
    result["base_split"] = base_split
    result["caveat_added"] = ADDED_CAVEAT
    if whole_report is not None:
        result["whole_sample_not_deciding"] = _figures_only(whole_report)
    return result


def _figures_only(report: dict) -> dict:
    sl, tok = report.get("sentence_level", {}), report.get("token_level", {})
    out = {"note": "printed beside the verdict; does not decide (§4)",
           "split": report.get("split")}
    for f in ("relevance", "has_5tag"):
        e = sl.get(f, {}) or {}
        out[f] = {"pabak": e.get("pabak"), "pabak_ci95": e.get("pabak_ci95"),
                  "n_sentences": e.get("n_complete_cases")}
    out["token"] = {"fleiss_kappa": tok.get("fleiss_kappa"),
                    "ci95": tok.get("fleiss_kappa_ci95"),
                    "n_sentences": tok.get("n_sentences_used")}
    return out


FINAL_VERDICTS = (G.MET, G.MET_AFTER_REANNOTATION, G.MET_WITH_LIMITS)


def merged_version(first_verdict: str, added_verdict: str,
                   triggering_tags: list[str] | None = None) -> dict:
    """§4: MET or MET WITH LIMITS on the added 1,200 → merged, and the 2,400 are a new
    gold-standard version carrying the LOWER verdict. NOT MET → not merged; the first
    1,200 are frozen as they are and the tags that triggered the enlargement are
    declared support-limited. Refuses a first verdict under which nothing was frozen
    and an added verdict that is not final (MIDDLE: the re-annotation comes first)."""
    if first_verdict not in FINAL_VERDICTS:
        raise Gate2Refusal(f"refusing: the first 1,200 ended {first_verdict!r}; they were "
                           f"not frozen, so no later enlargement can follow them")
    if added_verdict in FINAL_VERDICTS:
        return {"merged": True, "verdict": G.lower_verdict(first_verdict, added_verdict),
                "first_verdict": first_verdict, "added_verdict": added_verdict,
                "version": "a new gold-standard version (PREREG_gold_enlargement_order.md §5)",
                "support_limited_tags": []}
    if added_verdict == G.NOT_MET:
        return {"merged": False, "verdict": first_verdict,
                "first_verdict": first_verdict, "added_verdict": added_verdict,
                "version": "the first 1,200, frozen as they are",
                "support_limited_tags": sorted(triggering_tags or [])}
    raise Gate2Refusal(f"refusing: the added 1,200 ended {added_verdict!r}, which is not "
                       f"final; a MIDDLE reading is followed by its one re-annotation first")


# ------------------------------------------------------------------ CLI
def _load_json(p) -> dict:
    p = Path(p)
    if not p.is_file():
        raise Gate2Refusal(f"refusing: no file at {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _guard_out(out_dir: Path | None, synthetic: bool, default: Path) -> Path:
    out = Path(out_dir).resolve() if out_dir else default.resolve()
    if synthetic and out == iaa.OUT_DIR.resolve():
        raise Gate2Refusal(f"refusing: synthetic input is never written to {iaa.OUT_DIR}; "
                           f"give --out-dir")
    return out


def _n_expected(split: str) -> int:
    n = len(iaa._text_by_sid(split))
    if not n:
        raise Gate2Refusal(f"refusing: the sample of {split!r} is not on disk, so the "
                           f"number of its sentences is unknown")
    return n


def main() -> None:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("plan")
    p1.add_argument("--report", required=True)
    p1.add_argument("--record", action="store_true")
    p1.add_argument("--log", default=str(LOG_PATH))
    p1.add_argument("--ann-dir", default=None)
    p2 = sub.add_parser("second-reading")
    p2.add_argument("--report", required=True, help="the FIRST reading's iaa report")
    p2.add_argument("--ann-dir", default=None, help="the first annotations")
    p2.add_argument("--reannot-dir", default=None, help="the re-annotation's files")
    p2.add_argument("--format", choices=["json", "csv", "xlsx"], default="json")
    p2.add_argument("--out-dir", default=None)
    p2.add_argument("--record", action="store_true")
    p2.add_argument("--log", default=str(LOG_PATH))
    p3 = sub.add_parser("added-reading")
    p3.add_argument("--report", required=True)
    p3.add_argument("--base-split", required=True)
    p3.add_argument("--whole-report", default=None)
    p4 = sub.add_parser("merge")
    p4.add_argument("--first-gate", required=True)
    p4.add_argument("--added-gate", required=True)
    p4.add_argument("--enlargement-log", default=None,
                    help="where the later trigger's triggering tags are read")
    args = ap.parse_args()
    cfg = G.MAIN_DEFAULT
    try:
        if args.cmd == "plan":
            report = _load_json(args.report)
            first = G.evaluate_main(report, _n_expected(report.get("split", "")), cfg)
            ann_dir = Path(args.ann_dir) if args.ann_dir else iaa.ANN_DIR
            existing = {p.name.rsplit("_", 1)[0] for p in ann_dir.glob("*.json")} \
                if ann_dir.is_dir() else set()
            existing |= {p.stem for p in GS_DIR.glob("*.parquet")}
            plan = plan_reannotation(first, report, cfg, read_log(args.log), existing)
            print(json.dumps({k: v for k, v in plan.items() if k != "sentence_ids"},
                             indent=2, ensure_ascii=False))
            if args.record:
                print(f"recorded in {args.log}: {record_plan(plan, Path(args.log))['entry_sha256']}")
        elif args.cmd == "second-reading":
            report_path = Path(args.report)
            report = _load_json(report_path)
            split = report.get("split", "")
            n = _n_expected(split)
            first = G.evaluate_main(report, n, cfg)
            plans = [h for h in read_log(args.log) if h.get("event") == PLAN
                     and h.get("split") == split]
            if not plans:
                raise Gate2Refusal(f"refusing: no re-annotation of {split!r} is recorded in "
                                   f"{args.log}; run plan --record first")
            plan = plans[0]
            text = iaa._text_by_sid(split)
            first_set = iaa.load_annotator_set(split, args.format,
                                               Path(args.ann_dir) if args.ann_dir else None, text)
            second_set = iaa.load_annotator_set(plan["reannotation_split"], args.format,
                                                Path(args.reannot_dir) if args.reannot_dir
                                                else None, text)
            synthetic = bool(first.get("input_is_synthetic")) or any(
                iaa._quarantine_marker(Path(d).resolve()) for d in
                (args.ann_dir, args.reannot_dir) if d)
            out_dir = _guard_out(Path(args.out_dir) if args.out_dir else None, synthetic,
                                 report_path.parent)
            res = second_reading(first, plan, first_set, second_set, text, n, cfg,
                                 read_log(args.log),
                                 iaa.batches_for_split(split, cfg.batch_size))
            res["input_is_synthetic"] = res["input_is_synthetic"] or synthetic
            out = out_dir / report_path.name.replace("iaa_", "gate2_second_", 1)
            if out.resolve() == report_path.resolve():      # never overwrite the report read
                out = out_dir / f"gate2_second_{report_path.name}"
            out_dir.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            print(G.to_text(res))
            print(f"\nfirst reading (kept beside): {res['first_reading']['verdict']}")
            print(f"-> {out}")
            if args.record:
                print(f"recorded: {record_second_reading(res, Path(args.log))['entry_sha256']}")
        elif args.cmd == "added-reading":
            report = _load_json(args.report)
            split = report.get("split", "")
            whole = _load_json(args.whole_report) if args.whole_report else None
            res = read_added(report, _n_expected(split), args.base_split, cfg, whole,
                             set(iaa._text_by_sid(args.base_split)),
                             set(iaa._text_by_sid(split)))
            print(G.to_text(res))
            print(res["caveat_added"])
        elif args.cmd == "merge":
            a, b = _load_json(args.first_gate), _load_json(args.added_gate)
            tags = []
            if args.enlargement_log:
                from . import enlargement as E
                later = [d for d in E.read_log(Path(args.enlargement_log))
                         if d.get("reading") == E.LATER and d.get("enlarge")]
                tags = later[-1].get("triggering_tags", []) if later else []
            print(json.dumps(merged_version(a.get("verdict"), b.get("verdict"), tags),
                             indent=2, ensure_ascii=False))
    except G.GateNotReady as e:
        raise SystemExit(f"NOT READY: {e}") from None
    except G.GateRefusal as e:
        raise SystemExit(f"REFUSED: {e}") from None


if __name__ == "__main__":
    main()
