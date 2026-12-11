"""Build lexicon v4 = lexicon v1 + technology names from O*NET 31.0.

v4 is the successor of v2: the same base (v1), the same filter and the same
rewriting rules, read from a newer O*NET release that the researcher keeps on
this computer. Nothing here changes v2; v2 stays as it was built.

Source: O*NET 31.0 Database (August 2026 release), file "Software Skills",
U.S. Department of Labor, Employment and Training Administration (USDOL/ETA),
used under the CC BY 4.0 licence. This script and the list it writes are a
derived work: the O*NET names were filtered and rewritten by the rules of
`fivetag/build_lexicon_v2.py`, so the result is NOT the O*NET list and must not
be presented as one.

    python -m fivetag.build_lexicon_v4
    python -m fivetag.build_lexicon_v4 --onet-file <path to software_skills.csv>

What changed in the source between 30.2 and 31.0 (and what did not change here):

  * The file is called "Software Skills" (30.2: "Technology Skills"), is comma
    separated, and names its columns differently: "Workplace Example" (30.2:
    "Example") and "Element Name" with an "Element ID" (30.2: "Commodity
    Title" with a UNSPSC commodity code). `read_onet_31` maps them.
  * What is taken is the same: rows whose SOC code starts with 15-12 and that
    O*NET marks "Hot Technology" or "In Demand", minus the names that describe
    a kind of software (rule 0 of v2).
  * The rules are the SAME OBJECTS as v2's (`derive`, `is_generic_kind`,
    `SOC_PREFIX` are imported, not copied); a test holds this.

`ONET_DERIVATION.tsv` keeps the column names of v2 so that code which reads the
v2 table can read this one. Its column `onet_commodity_title` holds the O*NET
31.0 *Element Name*: 31.0 no longer publishes the UNSPSC commodity title, and
the element name is its successor (same wording for almost every category).

The build is deterministic: the same input file gives the same bytes. The
SHA-256 of the input file is written into SOURCES.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from pathlib import Path

from .build_lexicon_v2 import SOC_PREFIX, derive, is_generic_kind
from .lexicon import FILES, LEXICON_ROOT, parse

REPO_ROOT = Path(__file__).resolve().parents[1]
ONET_VERSION = "31.0"
ONET_RELEASE = "August 2026"
ONET_FILE = "Software Skills"
DEFAULT_ONET = (REPO_ROOT / "docs" / "skill-taxonomy" / "db_31_0_csv" / "db_31_0_csv"
                / "software_skills.csv")
COLUMNS = ("O*NET-SOC Code", "Workplace Example", "Element ID", "Element Name",
           "Hot Technology", "In Demand")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_onet_31(path: Path) -> list[dict]:
    """The rows v2's filter keeps, from the 31.0 "Software Skills" file, one per
    example name, sorted by name. Each row has the keys `Example` and
    `Commodity Title` (v2's names), so the rest of the build reads like v2."""
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: not an O*NET {ONET_VERSION} '{ONET_FILE}' file, "
                             f"columns missing: {missing}")
        rows = list(reader)
    keep: dict[str, dict] = {}
    for r in rows:
        if not r["O*NET-SOC Code"].startswith(SOC_PREFIX):
            continue
        if r["Hot Technology"] != "Y" and r["In Demand"] != "Y":
            continue
        example = r["Workplace Example"]
        if is_generic_kind(example):
            continue
        keep.setdefault(example, {"Example": example, "Commodity Title": r["Element Name"],
                                  "Element ID": r["Element ID"]})
    return [keep[k] for k in sorted(keep)]


def build(onet_path: Path = DEFAULT_ONET, out_version: str = "v4", base_version: str = "v1",
          root: Path = LEXICON_ROOT) -> dict:
    base, out = root / base_version, root / out_version
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if name != "technologies":
            shutil.copyfile(base / f"{name}.txt", out / f"{name}.txt")
    base_text = (base / "technologies.txt").read_text(encoding="utf-8")
    have = {e.text.lower() for e in parse(base_text)[""]}
    added, trace, n_source = [], [], 0
    for row in read_onet_31(onet_path):
        n_source += 1
        for entry, rule in derive(row["Example"]):
            bare = entry[:-4] if entry.endswith(" !cs") else entry
            status = "added"
            if bare.lower() in have:
                status = f"already in {base_version}"
            else:
                have.add(bare.lower())
                added.append(entry)
            trace.append((row["Example"], row["Commodity Title"], entry, rule, status))
    header = (f"# --- added in {out_version}: derived from O*NET {ONET_VERSION} \"{ONET_FILE}\"\n"
              f"# (USDOL/ETA, CC BY 4.0), SOC {SOC_PREFIX}xx, Hot Technology or In Demand.\n"
              f"# Rewritten by the rules of fivetag/build_lexicon_v2.py (builder: "
              f"build_lexicon_v4.py); see ONET_DERIVATION.tsv.\n")
    text = base_text.rstrip("\n") + "\n" + header + "\n".join(added) + "\n"
    (out / "technologies.txt").write_text(text, encoding="utf-8", newline="\n")
    with (out / "ONET_DERIVATION.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("onet_example\tonet_commodity_title\tentry\trule\tstatus\n")
        for t in trace:
            fh.write("\t".join(t) + "\n")
    (out / "SOURCES.md").write_text(
        f"# Lexicon {out_version}\n\n"
        f"`{out_version}` is `{base_version}` plus technology names derived from the O*NET "
        f"{ONET_VERSION} Database ({ONET_RELEASE} release), file *{ONET_FILE}*, by the U.S. "
        f"Department of Labor, Employment and Training Administration (USDOL/ETA), used under "
        f"the CC BY 4.0 licence. The names were filtered (SOC {SOC_PREFIX}xx, Hot Technology "
        f"or In Demand) and rewritten by the rules of `fivetag/build_lexicon_v2.py`, run by "
        f"`fivetag/build_lexicon_v4.py`; this list has been modified from the original and is "
        f"not an O*NET product. `ONET_DERIVATION.tsv` traces every added entry to the O*NET "
        f"name it came from; its column `onet_commodity_title` holds the O*NET {ONET_VERSION} "
        f"*Element Name* (the successor of the commodity title of 30.2).\n\n"
        f"`{out_version}` is the successor of `v2` (same base, same rules, O*NET 30.2). `v2` "
        f"is unchanged.\n\n"
        f"- input file: `software_skills.csv`, SHA-256 `{file_sha256(onet_path)}`\n"
        f"- O*NET names used: {n_source}\n- entries added to `technologies.txt`: {len(added)}\n"
        f"- all other files: identical to `{base_version}`\n", encoding="utf-8", newline="\n")
    return {"out": str(out), "n_onet_names": n_source, "n_added": len(added),
            "n_already_in_base": sum(1 for t in trace if t[4] != "added")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onet-file", default=str(DEFAULT_ONET))
    ap.add_argument("--out-version", default="v4")
    args = ap.parse_args()
    print(build(Path(args.onet_file), args.out_version))


if __name__ == "__main__":
    main()
