"""The hand-over between AI assistants: AGENTS.md stays readable by every tool.

Codex stops reading project instructions at 32 KiB, Antigravity cuts a rule file
at 24,000 bytes; both without telling anyone. A rule that falls behind the cut is
a rule the next assistant never saw.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import where_are_we as w  # noqa: E402

TEXT = (ROOT / "AGENTS.md").read_text(encoding="utf-8")


def test_agents_file_is_never_cut():
    assert len((ROOT / "AGENTS.md").read_bytes()) < 20_000


def test_the_rules_that_cannot_be_undone_are_there():
    for word in ("docs/NOW.md", "where_are_we.py", "CLAUDE.md", "Commit or push", "paid model",
                 "api_keys/", "build_pool", "pilot_100", "git stash", "PREREG_", "GS_API_TOKEN",
                 "monthly_roster.json", "2027-01-01", "without a warning", "worktree"):
        assert word in TEXT, word


def test_every_file_it_sends_the_reader_to_exists():
    local = {"docs/NOW.md", "TODO.md"}  # not in git: absent in a clean copy
    for path in set(re.findall(r"`((?:[\w.-]+[\\/])*[\w.-]+\.(?:md|py|json))`", TEXT)):
        path = path.replace("\\", "/")
        if path in local or "*" in path or path in ("NOW.md", "HANDOFF.md", "EXPERIMENT_LOG.md"):
            continue
        if path.startswith("api_keys/"):
            continue
        assert (ROOT / path).exists(), path


def test_the_running_note_stays_out_of_git():
    for path in ("docs/NOW.md", "TODO.md"):
        r = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", path])
        assert r.returncode == 0, path


def test_the_public_file_holds_nothing_private():
    assert not re.search(r"@gmail|sk-or-|token=\w", TEXT)


def test_the_look_hides_secrets_and_keeps_names():
    # in pieces, so that the push guard does not take these invented ones for real keys
    out = w.hide("https://x.app/?tok" + "en=abc123 sk-" + "or-v1-abcdefgh a@b.co aB3dE5fG7hJ9kL1mN3pQ5r")
    assert "abc" not in out and "a@b" not in out and "aB3" not in out
    assert w.hide("run e0_pool_all_v20_steady of 2026-12-13") == "run e0_pool_all_v20_steady of 2026-12-13"


def _lines(rows):
    f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
    with f:
        f.write("\n".join(json.dumps(r) for r in rows))
    return Path(f.name)


def test_only_the_researchers_own_words_count_as_theirs():
    t = "2026-12-31T00:00:00Z"
    claude = _lines([
        {"type": "user", "timestamp": t, "origin": {"kind": "human"}, "message": {"content": "yes push"}},
        {"type": "user", "timestamp": t, "message": {"content": "an automatic reminder"}},
        {"type": "user", "timestamp": t, "message": {"content": [{"type": "tool_result", "content": "x"}]}},
        {"type": "assistant", "timestamp": t, "message": {"content": [{"type": "text", "text": "done"}]}}])
    assert [r[1:] for r in w.read_claude(claude)] == [("researcher", "yes push"), ("assistant", "done")]

    def msg(role, text):
        return {"type": "response_item", "timestamp": t, "payload": {
            "type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}}
    codex = _lines([msg("user", "<environment_context>x"), msg("user", "# AGENTS.md instructions"),
                    msg("user", "go on"), msg("assistant", "ok")])
    assert [r[1:] for r in w.read_codex(codex)] == [("researcher", "go on"), ("assistant", "ok")]


def test_the_look_only_reads():
    src = (ROOT / "scripts" / "where_are_we.py").read_text(encoding="utf-8")
    assert not re.search(r"write_text|write_bytes|unlink|\.open\(\"[wa]|urllib|requests|push\"|commit\"", src)


def _run_standalone():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"{passed}/{len(tests)} passed")
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
