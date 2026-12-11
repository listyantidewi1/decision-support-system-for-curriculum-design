"""Build lexicon v5 = lexicon v4 + the ICT branch of ESCO v1.2.1.

v5 is the successor of v3: the same sorting rules, read from a named ESCO
release that the researcher keeps on this computer instead of from the web
service. Nothing here changes v3; v3 stays as it was built.

Why a new version. v3 read ESCO through its public API on one day, and the
version the API served that day was not written down. v5 reads the published
download "ESCO dataset - v1.2.1 - classification - en - csv", so the version
is known, the input files can be hashed, and the build can be repeated.

Source: ESCO, the European classification of Skills, Competences,
Qualifications and Occupations, version 1.2.1, published by the European
Commission (Directorate-General for Employment, Social Affairs and Inclusion).
ESCO may be reused with attribution; this list is a derived work, changed by
the rules below, and is not an ESCO product.

    python -m fivetag.build_lexicon_v5
    python -m fivetag.build_lexicon_v5 --esco-dir <folder with skills_en.csv>

What is taken is what v3 took: every skill concept directly under one of the
groups of ISCED-F 061, "information and communication technologies (ICTs)".
Three files are read:

  broaderRelationsSkillPillar_en.csv   which concept sits under which group
  skillGroups_en.csv                   the groups' names
  skills_en.csv                        each concept's name, type and
                                       alternative labels (one per line)

The sorting of each concept into a technology name or a knowledge term is done
by the SAME OBJECTS as v3's (`derive`, `is_name`, `split_title` are imported
from `build_lexicon_v3`, not copied); a test holds this. As in v3, the sorting
is mechanical and has NOT been reviewed by an expert.

Three rules are added on top of v3's, because the v1.2.1 download is not written
like the answers of the web service were. Each is a field of `Rules`; with all
three off the build is v3's rules and nothing else. The number of entries each
rule changed is returned by `build` and written into SOURCES.md.

  alt_label_must_be_a_name       v1.2.1 carries alternative labels that describe
                                 a use of the product ("COBOL applications",
                                 "coding in Angular"). As a dictionary entry
                                 such a label takes the place of the product's
                                 own name where both match. An alternative
                                 label is taken only when it starts with its
                                 name and does not end in a common word. (The
                                 web service's labels had one such case in 163.)
  vendor_led_title_is_product    a title sorted as a common-noun phrase that
                                 starts with a vendor name of v2's VENDORS list
                                 is a product ("adobe creative suite", which
                                 v1.2.1 writes in lower case) and goes to the
                                 technology list.
  stoplist_bars_knowledge_terms  v2's STOPLIST kept everyday words out of the
                                 technology list; it now also keeps them out of
                                 the knowledge list. It names one term here,
                                 "web services": as a knowledge term it matched
                                 inside "Amazon Web Services".

`ESCO_DERIVATION.tsv` and `ESCO_ICT.tsv` have the columns of v3, so code that
reads the v3 tables (the parent groups for the time analysis, the categories
for the future weight) can read these.

The build is deterministic: the same input files give the same bytes. The
SHA-256 of each input file is written into SOURCES.md.
"""
from __future__ import annotations

import argparse
import csv
import shutil
from dataclasses import dataclass, fields
from pathlib import Path

from .build_lexicon_v2 import STOPLIST, VENDORS
from .build_lexicon_v3 import derive, is_name, split_title
from .build_lexicon_v4 import file_sha256
from .lexicon import CS_MARK, FILES, LEXICON_ROOT, parse

REPO_ROOT = Path(__file__).resolve().parents[1]
ESCO_VERSION = "1.2.1"
ESCO_DATASET = "ESCO dataset - v1.2.1 - classification - en - csv"
DEFAULT_ESCO = REPO_ROOT / "docs" / "skill-taxonomy" / ESCO_DATASET
ROOT_URI = "http://data.europa.eu/esco/isced-f/061"
INPUT_FILES = ("skills_en.csv", "broaderRelationsSkillPillar_en.csv", "skillGroups_en.csv")
# how the relations file marks a skill concept (the groups are "SkillGroup")
CONCEPT_TYPE = "KnowledgeSkillCompetence"


@dataclass(frozen=True)
class Rules:
    """The three rules v5 adds to v3's. All off: v3's rules and nothing else."""
    alt_label_must_be_a_name: bool = True
    vendor_led_title_is_product: bool = True
    stoplist_bars_knowledge_terms: bool = True

    @classmethod
    def off(cls) -> "Rules":
        return cls(**{f.name: False for f in fields(cls)})


def is_description(label: str) -> bool:
    """An alternative label that describes a use of a product instead of naming
    it: it starts with a common word ("coding in Angular") or ends in one
    ("COBOL applications"). A one-letter tail is part of a name ("DB2 for i")."""
    words = label.split()
    if not words:
        return False
    starts = words[0].isalpha() and words[0].islower()
    ends = (len(words) > 1 and len(words[-1]) > 1
            and words[-1].isalpha() and words[-1].islower())
    return starts or ends


def vendor_led(name: str) -> bool:
    low = name.lower()
    return any(low.startswith(v.lower() + " ") for v in VENDORS)


def derive_v5(row: dict, rules: Rules = Rules()) -> list[tuple[str, str, str]]:
    """(list, entry, rule) triples for one ESCO concept: v3's `derive`, then the
    rules of `Rules` that are switched on."""
    out: list[tuple[str, str, str]] = []
    for which, entry, rule in derive(row):
        bare = entry[:-len(CS_MARK)] if entry.endswith(CS_MARK) else entry
        if (rules.alt_label_must_be_a_name and rule == "alternative label"
                and is_description(bare)):
            continue
        if which == "knowledge":
            if rules.stoplist_bars_knowledge_terms and bare.lower() in STOPLIST:
                continue
            name = split_title(row["title"])[0]
            if rules.vendor_led_title_is_product and vendor_led(name):
                out.append(("technology", name, "title, vendor-led product name"))
                continue
        out.append((which, entry, rule))
    return out


def kind_of(row: dict, rules: Rules = Rules()) -> str:
    """'technology' or 'knowledge' for ESCO_ICT.tsv, as v3 decided it, with the
    vendor rule when it is on."""
    name = split_title(row["title"])[0]
    if is_name(name) or (rules.vendor_led_title_is_product and vendor_led(name)):
        return "technology"
    return "knowledge"


def _read(path: Path, need: tuple[str, ...]) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in need if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: columns missing: {missing}")
        return list(reader)


def read_esco(esco_dir: Path = DEFAULT_ESCO) -> list[dict]:
    """Every skill concept directly under a group of ISCED-F 061, as the rows
    `build_lexicon_v3.derive` reads: uri, title, alt_en, skill_type,
    parent_code, parent_title. One row per concept, sorted by URI."""
    esco_dir = Path(esco_dir)
    groups = {r["conceptUri"]: r["preferredLabel"]
              for r in _read(esco_dir / "skillGroups_en.csv", ("conceptUri", "preferredLabel"))}
    relations = _read(esco_dir / "broaderRelationsSkillPillar_en.csv",
                      ("conceptType", "conceptUri", "broaderUri"))
    ict_groups = {ROOT_URI} | {r["conceptUri"] for r in relations
                               if r["conceptType"] == "SkillGroup"
                               and r["broaderUri"] == ROOT_URI}
    parent: dict[str, str] = {}
    for r in relations:
        if r["conceptType"] != CONCEPT_TYPE or r["broaderUri"] not in ict_groups:
            continue
        if parent.setdefault(r["conceptUri"], r["broaderUri"]) != r["broaderUri"]:
            raise ValueError(f"{r['conceptUri']} sits under two ICT groups; v3's rows "
                             f"have one parent each, decide which before building")
    rows: dict[str, dict] = {}
    for r in _read(esco_dir / "skills_en.csv",
                   ("conceptUri", "skillType", "preferredLabel", "altLabels")):
        uri = r["conceptUri"]
        if uri not in parent or uri in rows:
            continue
        group_uri = parent[uri]
        rows[uri] = {"uri": uri, "title": r["preferredLabel"],
                     "alt_en": [a.strip() for a in r["altLabels"].splitlines() if a.strip()],
                     "skill_type": r["skillType"],
                     "parent_code": group_uri.rsplit("/", 1)[1],
                     "parent_title": groups.get(group_uri, "")}
    lost = sorted(set(parent) - set(rows))
    if lost:
        raise ValueError(f"{len(lost)} ICT concepts have no row in skills_en.csv, "
                         f"first: {lost[0]}")
    return [rows[u] for u in sorted(rows)]


def build(esco_dir: Path = DEFAULT_ESCO, out_version: str = "v5", base_version: str = "v4",
          root: Path = LEXICON_ROOT, rows: list[dict] | None = None,
          rules: Rules = Rules()) -> dict:
    esco_dir = Path(esco_dir)
    rows = rows if rows is not None else read_esco(esco_dir)
    base, out = root / base_version, root / out_version
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if name not in ("technologies", "knowledge"):
            shutil.copyfile(base / f"{name}.txt", out / f"{name}.txt")
    if (base / "ONET_DERIVATION.tsv").is_file():
        shutil.copyfile(base / "ONET_DERIVATION.tsv", out / "ONET_DERIVATION.tsv")
    tech_text = (base / "technologies.txt").read_text(encoding="utf-8")
    kn_text = (base / "knowledge.txt").read_text(encoding="utf-8")
    have_tt = {e.text.lower() for e in parse(tech_text)[""]}
    kn = parse(kn_text)
    have_kn = {e.text.lower() for sec in ("terms", "groups") for e in kn.get(sec, [])}
    add_tt, add_kn, trace = [], [], []
    ordered = sorted(rows, key=lambda r: (r["title"].lower(), r["uri"]))
    effects = {f.name: 0 for f in fields(Rules)}
    for row in ordered:
        derived = derive_v5(row, rules)
        plain = derive(row)
        if derived != plain:
            # which rule changed this concept: switch each one off in turn
            for f in fields(Rules):
                if getattr(rules, f.name):
                    without = Rules(**{g.name: getattr(rules, g.name) and g.name != f.name
                                       for g in fields(Rules)})
                    a, b = set(derive_v5(row, without)), set(derived)
                    effects[f.name] += max(len(a - b), len(b - a))
        if not derived:
            trace.append((row["uri"], row["title"], row["parent_code"], "", "", "left out"))
        for which, entry, rule in derived:
            bare = (entry[:-4] if entry.endswith(" !cs") else entry).lower()
            have = have_tt if which == "technology" else have_kn
            status = "already present" if bare in have or bare in (have_tt | have_kn) else "added"
            if status == "added":
                have.add(bare)
                (add_tt if which == "technology" else add_kn).append(entry)
            trace.append((row["uri"], row["title"], row["parent_code"], which, entry,
                          f"{rule}; {status}"))
    note = (f"derived from ESCO v{ESCO_VERSION} (European Commission), ISCED-F 061 ICT\n"
            f"# branch, from the published CSV download. Sorted by the rules of\n"
            f"# fivetag/build_lexicon_v3.py (builder: build_lexicon_v5.py); see "
            f"ESCO_DERIVATION.tsv.\n")
    (out / "technologies.txt").write_text(
        tech_text.rstrip("\n") + f"\n# --- added in {out_version}: " + note + "\n".join(add_tt) + "\n",
        encoding="utf-8", newline="\n")
    kn_text = kn_text.replace("\r\n", "\n")
    marker = "\n[groups]\n"                    # the section header line, not its mention in a comment
    if kn_text.count(marker) != 1:
        raise ValueError("knowledge.txt must have exactly one [groups] section line")
    head, tail = kn_text.split(marker)
    (out / "knowledge.txt").write_text(
        head.rstrip("\n") + f"\n# --- added in {out_version} to [terms]: " + note
        + "\n".join(add_kn) + "\n[groups]\n" + tail, encoding="utf-8", newline="\n")
    with (out / "ESCO_DERIVATION.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("esco_uri\tesco_title\tparent_code\tlist\tentry\trule_and_status\n")
        for t in trace:
            fh.write("\t".join(t) + "\n")
    with (out / "ESCO_ICT.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("esco_uri\tesco_title\tname\tkind\tparent_code\tparent_title\n")
        for r in ordered:
            name = split_title(r["title"])[0]
            fh.write("\t".join([r["uri"], r["title"], name, kind_of(r, rules),
                                r["parent_code"], r["parent_title"]]) + "\n")
    rule_lines = "".join(
        f"- `{f.name}`: {'on' if getattr(rules, f.name) else 'off'}, {effects[f.name]} "
        f"entries\n" for f in fields(Rules))
    hashes = "".join(f"- input file: `{f}`, SHA-256 `{file_sha256(esco_dir / f)}`\n"
                     for f in INPUT_FILES if (esco_dir / f).is_file())
    base_sources = ((base / "SOURCES.md").read_text(encoding="utf-8")
                    if (base / "SOURCES.md").is_file() else "")
    (out / "SOURCES.md").write_text(
        f"# Lexicon {out_version}\n\n"
        f"`{out_version}` is `{base_version}` plus entries derived from **ESCO**, the European "
        f"classification of Skills, Competences, Qualifications and Occupations, version "
        f"{ESCO_VERSION}, published by the European Commission. The ICT branch (ISCED-F 061, "
        f"{len(rows)} concepts) was read from the published download *{ESCO_DATASET}*. The "
        f"concepts were sorted into technology names and knowledge terms by the rules of "
        f"`fivetag/build_lexicon_v3.py`, run by `fivetag/build_lexicon_v5.py`; this list has "
        f"been modified from the original and is not an ESCO product. `ESCO_DERIVATION.tsv` "
        f"traces every entry to its ESCO concept; `ESCO_ICT.tsv` keeps each concept's URI and "
        f"parent group.\n\n"
        f"`{out_version}` is the successor of `v3` (same rules; v3 read an unrecorded ESCO "
        f"version through the web service and sat on `v2`). `v3` is unchanged.\n\n"
        f"Three rules were added to v3's because the download's labels are written "
        f"differently from the web service's (see the head of `build_lexicon_v5.py`); "
        f"entries each one changed in this build:\n\n{rule_lines}\n"
        f"{hashes}"
        f"- technology entries added: {len(add_tt)}\n- knowledge terms added: {len(add_kn)}\n\n"
        f"---\n\nInherited from `{base_version}`:\n\n" + base_sources,
        encoding="utf-8", newline="\n")
    return {"out": str(out), "n_esco_concepts": len(rows), "n_technology_added": len(add_tt),
            "n_knowledge_added": len(add_kn), "rule_effects": effects}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--esco-dir", default=str(DEFAULT_ESCO))
    ap.add_argument("--out-version", default="v5")
    ap.add_argument("--base-version", default="v4")
    args = ap.parse_args()
    print(build(Path(args.esco_dir), args.out_version, args.base_version))


if __name__ == "__main__":
    main()
