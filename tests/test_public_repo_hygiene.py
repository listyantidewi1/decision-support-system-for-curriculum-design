"""The repository is public: no posting identifier may appear in a tracked file.

On 2026-11-22 the documenting of the method (EXP-039) found 53 real posting ids
(`u-` + 16 hex, a hash of the posting's link) in three committed review notes, a
README and a test, and one employer's name in two docstrings. They were removed;
this test keeps them out: any id of a posting's shape in a tracked or new
(untracked, not ignored) text file fails it, except the invented ids below.

It needs no data: it reads only the files git knows. An employer name cannot be
checked generically; the leak scan before each commit covers corpus text.

Run:  .venv-ml\\Scripts\\python.exe tests\\test_public_repo_hygiene.py
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# the id shapes of the corpus: the study's own record id, and the platform ids of the
# earlier pipeline (Indeed in-…, Jobstreet js-…, Glints gl-…, Kalibrr kb-…, Kitalulus kl-…,
# Kemnaker kn-…, LinkedIn li-…)
ID_PATTERN = re.compile(r"\b(?:u-[0-9a-f]{16}|(?:in|js|gl|kb|kl|kn|li)-[0-9a-f]{12,})\b")
INVENTED = {"u-aaaaaaaaaaaaaaaa", "u-0123456789abcdef"}
BINARY = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".docx", ".xlsx", ".pptx", ".parquet",
          ".pt", ".bin", ".zip", ".sqlite", ".pkl", ".npy", ".safetensors"}


def _files() -> list[Path]:
    out = []
    for args in (["git", "ls-files"], ["git", "ls-files", "--others", "--exclude-standard"]):
        res = subprocess.run(args, cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
        out += [PROJECT_ROOT / f for f in res.stdout.splitlines() if f.strip()]
    return [f for f in out if f.is_file() and f.suffix.lower() not in BINARY]


def test_no_posting_id_in_any_tracked_or_new_file():
    found = {}
    for f in _files():
        text = f.read_text(encoding="utf-8", errors="ignore")
        bad = {m for m in ID_PATTERN.findall(text) if m not in INVENTED}
        if bad:
            found[str(f.relative_to(PROJECT_ROOT))] = sorted(bad)[:3]
    assert not found, f"posting ids in files git would publish: {found}"


def test_the_pattern_catches_the_shapes_it_must_and_spares_the_invented_ones():
    # invented ids, assembled at run time so this file itself holds none
    a, b = "u-" + "fedcba98" * 2, "in-" + "0a1b2c3d" * 2
    assert ID_PATTERN.findall(f"see {a}#007 and {b}") == [a, b]
    assert {m for m in ID_PATTERN.findall("u-0123456789abcdef#001") if m not in INVENTED} == set()
    assert ID_PATTERN.findall("u-[id] and u-12345 and plugin-development") == []


def _run_standalone() -> int:
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS {name}")
        except Exception as exc:                                            # noqa: BLE001
            failed.append(name)
            print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed"
          + (f", {len(failed)} FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    raise SystemExit(_run_standalone())
