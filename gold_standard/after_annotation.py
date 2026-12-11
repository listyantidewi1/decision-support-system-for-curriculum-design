"""One command for the day the annotators finish.

    .venv-ml\\Scripts\\python.exe -m gold_standard.after_annotation --split pilot_100

It runs, in order, everything that turns three annotators' saved work into the
material the researcher needs next:

  1. the agreement report            (gold_standard.iaa)
  2. the go/no-go check              (gold_standard.gate)
  3. the calibration report          (gold_standard.calibration) - a web page
  4. the adjudication worksheet      (gold_standard.adjudicate)  - a spreadsheet

and then says, in plain words, what to do with them.

By default it reads the annotation files from DATA/gold_standard/annotations/
(where the collector's export is unzipped) and writes beside the other evidence
in DATA/gold_standard/iaa/. For a rehearsal on synthetic annotators, give
--ann-dir and --out-dir; step 1 refuses to mix synthetic input into the evidence
directory, and the later steps write next to whatever step 1 produced.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import adjudicate, calibration, gate

REPO_ROOT = Path(__file__).resolve().parents[1]


def run(split: str, ann_dir: Path | None = None, out_dir: Path | None = None,
        log=print, rule: str = "auto") -> dict:
    from .iaa import OUT_DIR
    # Choose the rule by split BEFORE anything runs. Until main-gate-v1 this applied
    # the pilot rule to any split, so a run on the main sample would have printed a
    # pilot GO / STOP (PREREG_gate2_reliability.md §9). A re-annotation split, the
    # practice split and unknown names are refused here.
    try:
        rule = gate.rule_for_split(split) if rule == "auto" else rule
    except gate.GateRefusal as e:
        raise SystemExit(f"REFUSED: {e}") from None
    if rule not in ("pilot", "main"):
        raise SystemExit(f"REFUSED: unknown rule {rule!r}")
    if rule == "pilot" and gate.rule_for_split(split, strict=False) == "main":
        raise SystemExit(f"REFUSED: {split!r} is a main-sample split; it never receives "
                         f"the pilot verdict")
    target = Path(out_dir) if out_dir else OUT_DIR
    before = set(target.glob(f"iaa_{split}_*.json")) if target.is_dir() else set()

    cmd = [sys.executable, "-m", "gold_standard.iaa", "--split", split]
    if ann_dir:
        cmd += ["--ann-dir", str(ann_dir)]
    if out_dir:
        cmd += ["--out-dir", str(out_dir)]
    log("STEP 1 of 4 - agreement report")
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise SystemExit("the agreement step stopped:\n" + (proc.stderr or proc.stdout).strip())
    new = sorted(set(target.glob(f"iaa_{split}_*.json")) - before)
    if not new:
        raise SystemExit(f"the agreement step wrote no report into {target}")
    report_path = new[-1]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    log(f"   -> {report_path}")

    log("STEP 2 of 4 - go/no-go check" if rule == "pilot"
        else f"STEP 2 of 4 - Gate 2 reliability check ({gate.MAIN_RULE_VERSION})")
    from .iaa import _text_by_sid
    n_expected = len(_text_by_sid(split)) or None
    gate_path = report_path.with_name(report_path.name.replace("iaa_", "gate_", 1))
    try:
        result = gate.evaluate(report, n_expected, rule=rule)
    except gate.GateNotReady as e:
        # NOT READY: write the record, read no figure, stop before the calibration
        # page and the worksheet (both show agreement figures)
        gate_path.write_text(json.dumps(e.result, indent=2, ensure_ascii=False),
                             encoding="utf-8")
        log(gate.to_text(e.result))
        raise SystemExit(f"stopped at step 2: {e}\n   -> {gate_path}") from None
    except gate.GateRefusal as e:
        raise SystemExit(f"REFUSED at step 2: {e}") from None
    gate_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    log(gate.to_text(result))

    log("\nSTEP 3 of 4 - calibration report")
    cal_path = calibration.write(report_path, result)
    log(f"   -> {cal_path}")

    log("STEP 4 of 4 - adjudication worksheet")
    stamp = report.get("created_utc", "")
    sheet = report_path.with_name(f"adjudication_{split}_{stamp}_WORKSHEET.xlsx")
    annset, text, resolved, quarantined = adjudicate._load(split, ann_dir)
    adjudicate._refuse_evidence_tree(quarantined, sheet)
    info = adjudicate.make_worksheet(annset, text, sheet, split)
    log(f"   -> {sheet}  ({info['n_sentence_rows']} sentence rows, "
        f"{info['n_span_rows']} span rows)")

    log("\nWHAT TO DO NEXT")
    if result["input_is_synthetic"]:
        log("  This was a rehearsal on synthetic data. Nothing here is a result.")
    log(f"  1. Read the verdict above: {result['verdict']}.")
    if rule == "main" and result["verdict"] in (gate.MIDDLE, gate.NOT_MET):
        log("     Gerbang 2 is not met on this reading: do NOT adjudicate or freeze yet. "
            + ("Plan the one re-annotation of the weakest batch: python -m "
               f"gold_standard.main_gate plan --report {report_path}"
               if result["verdict"] == gate.MIDDLE else
               "The guideline or the training is reworked with the promotors."))
    log("  2. Open the calibration report (the .html file) in a browser and use it as "
        "the agenda for the session with the three annotators.")
    log("  3. During adjudication, fill in the worksheet (the .xlsx file).")
    log("  4. Then run:  python -m gold_standard.adjudicate finalise --split "
        f"{split} --worksheet <the worksheet> --version 1.0")
    return {"report": str(report_path), "gate": str(gate_path), "calibration": str(cal_path),
            "worksheet": str(sheet), "verdict": result["verdict"]}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", required=True)
    ap.add_argument("--ann-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--rule", choices=["auto", "pilot", "main"], default="auto",
                    help="auto (default): chosen by split. Name it only for a rehearsal "
                         "on a split name no rule is registered for.")
    args = ap.parse_args()
    run(args.split, Path(args.ann_dir) if args.ann_dir else None,
        Path(args.out_dir) if args.out_dir else None, rule=args.rule)


if __name__ == "__main__":
    main()
