r"""Mint annotator tokens into a gitignored file, and print the links to send.

Usage (from the repo root):
  .venv-ml\Scripts\python.exe -m annotation_server.make_tokens \
      --base-url https://your-host.example --split pilot_100 \
      --practice-split practice_10 --out api_keys/annotation_tokens.json

Writes the token table to --out (which MUST stay gitignored) and prints one
private link per annotator plus the admin link. Nothing is printed to any log.
With --links-out the links go to that file instead of the screen (keep it under
api_keys/, which is gitignored), so they never appear in a terminal transcript.

The admin link opens the same page as the annotators' links: the page asks the
collector who the token belongs to and shows the researcher's overview for an
admin token (until 2026-12-03 it printed `/admin?token=`, a path the page never
had, and the page refused the admin token).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from gold_standard import ANNOTATORS

from .auth import mint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--split", default="pilot_100")
    ap.add_argument("--practice-split", default="practice_10")
    ap.add_argument("--out", default="api_keys/annotation_tokens.json")
    ap.add_argument("--links-out", default=None,
                    help="write the links to this file instead of printing them")
    args = ap.parse_args()
    if args.links_out and Path(args.links_out).exists():
        raise SystemExit(f"{args.links_out} already exists — refusing to overwrite it.")

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists — refusing to overwrite live tokens. "
                         "Move it aside first if you really mean to re-mint.")
    table: dict[str, dict] = {}
    links: list[str] = []
    for code in ANNOTATORS:
        tok, entry = mint(code, args.split)
        table[tok] = entry
        links.append(f"  {code} (REAL {args.split}):     {args.base_url}/?token={tok}")
        ptok, pentry = mint(code, args.practice_split)
        table[ptok] = pentry
        links.append(f"  {code} (practice, discardable): {args.base_url}/?token={ptok}")
    atok, aentry = mint("ADMIN", args.split, admin=True)
    table[atok] = aentry

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=2), encoding="utf-8")
    text = ("Send each annotator ONLY their own two links:\n\n" + "\n".join(links)
            + f"\n\n  ADMIN (yours, do not share):  {args.base_url}/?token={atok}\n")
    print(f"token table -> {out}  (KEEP PRIVATE; must stay gitignored)\n")
    if args.links_out:
        lo = Path(args.links_out)
        lo.parent.mkdir(parents=True, exist_ok=True)
        lo.write_text(text, encoding="utf-8")
        print(f"links -> {lo}  (KEEP PRIVATE; open it yourself, do not paste it anywhere)")
    else:
        print(text)
    print("\nSet GS_TOKENS_FILE to that path on the host (or paste the file's "
          "contents into a GS_TOKENS secret).")


if __name__ == "__main__":
    main()
