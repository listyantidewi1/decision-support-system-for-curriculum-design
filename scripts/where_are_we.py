"""Where does the work stand? A read-only look for the next person or assistant.

    .venv-ml\\Scripts\\python.exe scripts\\where_are_we.py

An assistant that reaches its usage limit stops without writing a goodbye, so
docs/NOW.md can be behind. This prints what the computer itself knows: the age
of that note, files changed lately, unpushed commits, the last log entries,
running jobs, and the researcher's last messages in Claude Code, Codex and
Antigravity. It writes nothing, uses no network and needs no packages.

Anything that looks like a key, a token, a link code or an e-mail address is
replaced by [hidden].
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path.home()
TAIL_BYTES = 60_000_000  # transcripts reach hundreds of MB; the end is enough
SKIP_DIRS = {".git", ".venv", ".venv-ml", "__pycache__", "node_modules", "legacy"}

_SECRET = re.compile(
    r"(?i)(?:token|key|code|password|secret)=[^\s&\"']+"
    r"|\bsk-[\w-]{8,}"
    r"|[\w.+-]+@[\w-]+\.[\w.]+"
    r"|\b(?=[A-Za-z]*\d)[A-Za-z0-9]{20,}\b"
    r"|\b(?-i:(?=[\w-]*\d)(?=[\w-]*[A-Z])(?=[\w-]*[a-z]))[\w-]{20,}\b")


def hide(text: str) -> str:
    return _SECRET.sub("[hidden]", text)


def short(text: str, n: int) -> str:
    text = hide(" ".join(text.split()))
    return text if len(text) <= n else text[:n] + " […]"


def when(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")


def stamp(value) -> float:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def tail_rows(path: Path):
    with path.open("rb") as fh:
        size = fh.seek(0, 2)
        fh.seek(max(0, size - TAIL_BYTES))
        if size > TAIL_BYTES:
            fh.readline()
        for raw in fh:
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            if isinstance(row, dict):
                yield row


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(x.get("text") or "" for x in content if isinstance(x, dict))
    return ""


# Each reader yields (time, "researcher" | "assistant", text).

def read_claude(path: Path):
    for d in tail_rows(path):
        if d.get("isSidechain") or d.get("type") not in ("user", "assistant"):
            continue
        message = d.get("message")
        text = _text(message.get("content")) if isinstance(message, dict) else ""
        if not text.strip():
            continue
        if d["type"] == "assistant":
            yield stamp(d.get("timestamp")), "assistant", text
        elif isinstance(d.get("origin"), dict) and d["origin"].get("kind") == "human":
            yield stamp(d.get("timestamp")), "researcher", text


def read_codex(path: Path):
    for d in tail_rows(path):
        p = d.get("payload")
        if d.get("type") != "response_item" or not isinstance(p, dict) or p.get("type") != "message":
            continue
        text = _text(p.get("content")).strip()
        if p.get("role") == "assistant" and text:
            yield stamp(d.get("timestamp")), "assistant", text
        # Codex stores its own set-up (AGENTS.md, <environment_context>) as user messages too.
        elif p.get("role") == "user" and text and not text.startswith(("<", "# AGENTS.md")):
            yield stamp(d.get("timestamp")), "researcher", text


def read_antigravity(path: Path):
    for d in tail_rows(path):
        text = str(d.get("content") or "")
        if d.get("type") == "USER_INPUT":
            m = re.search(r"<USER_REQUEST>(.*?)</USER_REQUEST>", text, re.S)
            yield stamp(d.get("created_at")), "researcher", m.group(1) if m else text
        elif d.get("type") == "PLANNER_RESPONSE" and text.strip():
            yield stamp(d.get("created_at")), "assistant", text


def _about_project(path: Path) -> bool:
    """Most conversations about this folder name its path all the time; a passing remark is not one."""
    pat = re.compile((re.escape(ROOT.parent.name) + r"[\\/]+" + re.escape(ROOT.name)).encode(), re.I)
    with path.open("rb") as fh:
        size = fh.seek(0, 2)
        fh.seek(max(0, size - TAIL_BYTES))
        data = fh.read()
    return len(pat.findall(data)) * 10 >= max(1, data.count(b"\n"))


def transcripts(home: Path = HOME) -> list[tuple[str, Path, object]]:
    """The newest conversation of each assistant about this project."""
    slug = re.sub(r"[^A-Za-z0-9]", "-", str(ROOT))
    base = home / ".claude" / "projects"
    claude = [p for d in (base.iterdir() if base.is_dir() else [])
              if d.name.lower() == slug.lower() for p in d.glob("*.jsonl")]
    codex = [p for p in (home / ".codex" / "sessions").glob("**/*.jsonl")]
    agy = [p for app in ("antigravity-cli", "antigravity", "antigravity-ide")
           for p in (home / ".gemini" / app / "brain").glob("*/.system_generated/logs/transcript.jsonl")]
    found = []
    for name, paths, reader, check in (("Claude Code", claude, read_claude, False),
                                       ("Codex", codex, read_codex, True),
                                       ("Antigravity", agy, read_antigravity, True)):
        for p in sorted(paths, key=lambda q: q.stat().st_mtime, reverse=True)[:30]:
            if not check or _about_project(p):
                found.append((name, p, reader))
                break
    return found


def git(*args: str) -> str:
    out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                         text=True, encoding="utf-8", errors="replace")
    return out.stdout.rstrip() if out.returncode == 0 else "(git: " + out.stderr.strip() + ")"


def changed_since(hours: float) -> list[tuple[float, str]]:
    limit, rows = time.time() - hours * 3600, []
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            p = Path(folder, f)
            try:
                m = p.stat().st_mtime
            except OSError:
                continue
            if m >= limit:
                rows.append((m, p.relative_to(ROOT).as_posix()))
    return sorted(rows, reverse=True)


def jobs() -> list[str]:
    if os.name != "nt":
        return []
    cmd = ("Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
           "ForEach-Object { \"$($_.ProcessId) $($_.CommandLine)\" }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True,
                             text=True, errors="replace", timeout=40).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ["(could not look)"]
    return [short(x, 170) for x in out.splitlines()
            if x.strip() and "where_are_we" not in x]


def title(text: str) -> None:
    print("\n== " + text)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Read-only: where does the work stand?")
    ap.add_argument("--hours", type=float, default=24, help="how far back to list changed files")
    ap.add_argument("--messages", type=int, default=4, help="messages of the researcher per assistant")
    a = ap.parse_args()

    print("Now: " + when(time.time()))
    note = ROOT / "docs" / "NOW.md"
    title("The hand-over note, docs/NOW.md")
    if note.exists():
        print(f"last written {when(note.stat().st_mtime)}")
    else:
        print("MISSING. Ask the researcher, and rebuild it from what follows.")

    here = git("rev-parse", "--absolute-git-dir").replace("\\", "/")
    if "/worktrees/" in here:
        title("STOP: this is a COPY of the project, not the project")
        print("Main folder: " + here.split("/.git/")[0] + "\nThis copy lacks the notes, the data and"
              " the unpublished work. Work in the main folder (AGENTS.md section 1).")

    title("The researcher's last messages, and the last thing each assistant wrote")
    for name, path, reader in transcripts():
        rows = list(reader(path))
        print(f"\n[{name}] last activity {when(path.stat().st_mtime)}")
        for t, _, text in [r for r in rows if r[1] == "researcher"][-a.messages:]:
            print(f"  {when(t)}  RESEARCHER: {short(text, 600)}")
        last = [r for r in rows if r[1] == "assistant"][-1:]
        for t, _, text in last:
            print(f"  {when(t)}  {name} wrote last: {short(text, 900)}")

    title(f"Files changed in the last {a.hours:g} hours (newest first, at most 40)")
    rows = changed_since(a.hours)
    for t, name in rows[:40]:
        print(f"  {when(t)}  {name}")
    if len(rows) > 40:
        print(f"  … and {len(rows) - 40} more")

    title("Git")
    print("last commits:\n" + git("log", "--oneline", "-4"))
    print("not pushed yet:\n" + (git("log", "--oneline", "origin/main..main") or "  nothing"))
    print("modified or untracked (many are SUPPOSED to be, AGENTS.md section 6):\n"
          + git("status", "--short"))
    copies = git("worktree", "list").splitlines()[1:]
    if copies:
        print("copies of the project (never work in them; leave them alone):\n  " + "\n  ".join(copies))

    title("Last entries of the experiment log")
    log = ROOT / "docs" / "experiments" / "EXPERIMENT_LOG.md"
    if log.exists():
        heads = [x for x in log.read_text(encoding="utf-8").splitlines() if x.startswith("## EXP-")]
        print("\n".join("  " + h[3:] for h in heads[-4:]))

    title("Python programs running now (stop only what you started)")
    print("\n".join("  " + j for j in jobs()) or "  none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
