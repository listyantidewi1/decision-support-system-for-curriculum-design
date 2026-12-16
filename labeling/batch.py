"""Paid model calls through OpenRouter's batch service, at about half the price.

A batch is for work where nobody waits for the answer: thousands of requests go
out in one call, are answered in the background (mostly within minutes, at most
24 hours on most providers), and cost about 50% of the normal price per token
(https://openrouter.ai/docs/guides/features/batch-api, read 2026-12-16).

    run(..., batch=True)                 labeling.run, --batch
    run_llm(..., batch=True)             fivetag.llm (E4, E5)

What this module guarantees, in the order in which it can go wrong:

  * **Nothing is paid twice.** `batches.jsonl` in the run directory records a
    batch BEFORE it is sent and again when its id is known. A run that is
    stopped while a batch is open picks the same batch up the next time. If a
    submission ended without a clear answer (the connection broke), the run
    refuses to send it again until a person has looked at the list of batches.
  * **The cap is checked before anything is sent**, by the caller, at the FULL
    price: the discount is never assumed.
  * **The answers are kept verbatim** (`batch_results_<id>.jsonl`) before they
    are read, and only then is the copy at OpenRouter deleted. Without that a
    batch is kept there for 30 days.
  * **A model without a batch price is asked one call at a time**, as before,
    and the log says so. The list of models is read from OpenRouter, not kept
    here: on 2026-12-16 it had `openai/gpt-5.4-mini` and
    `anthropic/claude-haiku-5.5`, and not `qwen/qwen3.8-flash`.

A failed request is a record with `ok: False`, exactly like a failed single
call, and the next run asks it again. There are no retries inside a batch.

Not for the statement writer (`competency.formulate`): each of its calls
depends on the answer before it (the check, the second attempt, the statements
already taken).
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

BATCH_VERSION = "batch-v1"
ENDPOINT = "/v1/chat/completions"
REGISTER = "batches.jsonl"
MAX_REQUESTS = 5000              # the service states no fixed number; it refuses with 413
ENDED = ("completed", "failed", "expired", "cancelled")


class BatchError(RuntimeError):
    """The service refused the batch, or its state needs a person to look at it."""


class BatchPending(RuntimeError):
    """The batch is still being answered. Run the same command again later."""


# ------------------------------------------------------------------- transport
def http_for(client) -> Callable:
    """`http(method, path, body=None) -> (status, dict)` with the key and the
    address of an existing client. The key is never logged or stored."""
    base, key = str(client.base_url).rstrip("/"), client.api_key

    def http(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        req = urllib.request.Request(
            base + path, method=method,
            data=None if body is None else json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                status, text = resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            status, text = exc.code, exc.read()
        try:
            return status, json.loads(text or b"{}")
        except ValueError:
            return status, {"error": {"message": text[:300].decode("utf-8", "replace")}}
    return http


def _message(answer: Mapping) -> str:
    err = answer.get("error")
    return str(err.get("message") if isinstance(err, Mapping) else err or "no message")[:400]


def has_batch_price(http: Callable, model: str) -> bool:
    status, answer = http("GET", "/models?variant=batch")
    if status != 200:
        raise BatchError(f"the list of batch models could not be read ({status})")
    return f"{model}:batch" in {m.get("id") for m in answer.get("data") or ()}


# ------------------------------------------------------------ the local register
def _append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def _register(out_dir: Path) -> dict[str, dict]:
    """The last state of every batch of this run directory, by local number."""
    path, state = out_dir / REGISTER, {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                state.setdefault(row["n"], {}).update(row)
    return state


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------- one request
def request_body(messages: Sequence[dict], cfg, with_temperature: bool = True) -> dict:
    """The same parameters as `labeling.run.call_model` sends."""
    body = {"messages": list(messages), "max_tokens": cfg.max_tokens,
            "response_format": {"type": "json_object"}}
    if cfg.reasoning is not None:
        body["reasoning"] = dict(cfg.reasoning)
    if with_temperature and cfg.temperature is not None:
        body["temperature"] = cfg.temperature
    return body


def _record(row: Mapping | None, temperature, batch_id: str, why_missing: str) -> dict:
    """A result row in the shape of `call_model`'s record."""
    response = (row or {}).get("response") or {}
    body = response.get("body") or {}
    choices, usage = body.get("choices") or [], body.get("usage") or {}
    ok = bool(row) and not row.get("error") and bool(choices) \
        and response.get("status_code", 200) == 200
    choice = choices[0] if choices else {}
    error = None
    if not ok:
        error = (_message(row) if row and row.get("error")
                 else _message(body) if body.get("error") else why_missing)
    return {"ok": ok, "raw": (choice.get("message") or {}).get("content") if ok else None,
            "finish_reason": choice.get("finish_reason"), "served_model": body.get("model"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": ((usage.get("completion_tokens_details") or {})
                                 .get("reasoning_tokens")),
            "reported_cost_usd": usage.get("cost"), "temperature_sent": temperature,
            "attempts": 1, "latency_s": None, "error": error,
            "via": BATCH_VERSION, "batch_id": batch_id}


def _share_cost(records: Mapping[str, dict], total, price: Mapping) -> None:
    """`charged_usd` per record. The batch's own total is what was paid; it is
    divided by what each answer would cost at list price. Without a total the
    list price stands, so a missing report can never loosen the cap."""
    at_list = {k: ((r["prompt_tokens"] or 0) * price["usd_per_m_in"]
                   + (r["completion_tokens"] or 0) * price["usd_per_m_out"]) / 1e6
               for k, r in records.items()}
    whole = sum(at_list.values())
    for k, r in records.items():
        if total is None:
            r["charged_usd"] = max(at_list[k], float(r["reported_cost_usd"] or 0.0))
        else:
            share = at_list[k] / whole if whole else 1 / len(records)
            r["charged_usd"] = float(total) * share


# ------------------------------------------------------------------ the batch
def _submit(http, out_dir: Path, n: str, model: str, items: Sequence[tuple[str, list]], cfg,
            with_temperature: bool) -> None:
    path = out_dir / REGISTER
    ids = {f"r{i:06d}": key for i, (key, _) in enumerate(items)}
    _append(path, {"n": n, "state": "sending", "model": model, "keys": ids,
                   "temperature": cfg.temperature if with_temperature else None,
                   "at": _now(), "version": BATCH_VERSION})
    try:
        status, answer = http("POST", "/batches", {
            "endpoint": ENDPOINT, "model": model,
            "requests": [{"custom_id": cid, "body": request_body(m, cfg, with_temperature)}
                         for cid, (_, m) in zip(ids, items)]})
    except OSError as exc:
        raise BatchError(f"the connection broke while batch {n} was sent "
                         f"({type(exc).__name__}): it may or may not exist. See the batches "
                         f"page of OpenRouter before running this again.") from exc
    if status in (200, 201, 202) and answer.get("id"):
        _append(path, {"n": n, "state": "open", "batch_id": answer["id"], "at": _now()})
    elif 400 <= status < 500:
        _append(path, {"n": n, "state": "refused", "why": _message(answer), "at": _now()})
        raise BatchError(f"the batch was refused ({status}): {_message(answer)}. "
                         f"Nothing was sent to the model.")
    else:
        raise BatchError(f"batch {n}: unclear answer {status} ({_message(answer)}). See the "
                         f"batches page of OpenRouter before running this again.")


def _results(http, batch_id: str, deadline: float, every_s: float, sleep, clock) -> list[dict]:
    rows, cursor = [], None
    trouble = 0
    while True:
        path = f"/batches/{batch_id}/results?limit=500" + (f"&cursor={cursor}" if cursor else "")
        try:
            status, page = http("GET", path)
        except OSError as exc:
            status, page = 599, {"error": {"message": type(exc).__name__}}
        if status == 200:
            trouble = 0
            rows += page.get("data") or []
            cursor = page.get("next_cursor")
            if not page.get("has_more") or not cursor:
                return rows
            continue
        if status not in (409, 429) and status < 500:
            raise BatchError(f"the results of {batch_id} could not be read ({status}): "
                             f"{_message(page)}")
        if status not in (409, 503):
            trouble += 1
            if trouble > 20:
                raise BatchError(f"the results of {batch_id} could not be read ({status}) "
                                 f"twenty times; run the same command again later")
        if clock() >= deadline:
            raise BatchPending(f"batch {batch_id} is still being answered. Run the same "
                               f"command again to collect it; nothing is paid twice.")
        sleep(every_s)


def _collect(http, out_dir: Path, entry: dict, price: Mapping, deadline, every_s, sleep,
             clock) -> tuple[dict[str, dict], dict]:
    bid = entry["batch_id"]
    rows = _results(http, bid, deadline, every_s, sleep, clock)
    status, meta = http("GET", f"/batches/{bid}")
    if status != 200 or meta.get("status") not in ENDED:
        raise BatchPending(f"batch {bid}: the state could not be read ({status}); run the "
                           f"same command again")
    with (out_dir / f"batch_results_{bid}.jsonl").open("w", encoding="utf-8",
                                                       newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    by_id = {r.get("custom_id"): r for r in rows}
    ended = meta["status"]
    why = f"batch ended as {ended}" + (f": {_message(meta)}" if meta.get("error") else
                                       ": no answer for this request")
    records = {key: _record(by_id.get(cid), entry.get("temperature"), bid, why)
               for cid, key in entry["keys"].items()}
    total = (meta.get("usage") or {}).get("cost")
    _share_cost(records, total, price)
    return records, {"status": ended, "cost_usd": total, "provider": meta.get("provider"),
                     "n": len(records), "n_failed": sum(not r["ok"] for r in records.values())}


def ask(http: Callable, model: str, items: Sequence[tuple[str, list]], cfg, out_dir: Path,
        save: Callable[[str, dict], None], *, wait_s: float = 3600, every_s: float = 30,
        delete_after: bool = True, max_requests: int = MAX_REQUESTS,
        sleep: Callable = time.sleep, clock: Callable = time.time,
        log: Callable[[str], None] = print) -> dict:
    """Answer `items` (unique key, messages) with `model`; `save(key, record)`
    is called once for each. The caller has checked the cap at full price.

    Raises BatchPending when `wait_s` passes first: the next call with the same
    `out_dir` collects the open batch instead of sending a new one.
    """
    out_dir = Path(out_dir)
    wanted = dict(items)
    if len(wanted) != len(items):
        raise ValueError("duplicate keys in a batch")
    deadline = clock() + wait_s
    price = cfg.prices[model]
    report = {"version": BATCH_VERSION, "batches": [], "cost_usd": 0.0}

    unclear = [e for e in _register(out_dir).values() if e["state"] == "sending"]
    if unclear:
        raise BatchError(
            f"{len(unclear)} batch(es) in {out_dir / REGISTER} were sent without a clear "
            f"answer. Look at the batches page of OpenRouter: when the batch is there, add "
            f'a line {{"n": "…", "state": "open", "batch_id": "…"}}; when it is not, a line '
            f'{{"n": "…", "state": "refused"}}.')

    def finish(n: str) -> None:
        entry = _register(out_dir)[n]
        records, info = _collect(http, out_dir, entry, price, deadline, every_s, sleep, clock)
        again = []
        for key, rec in records.items():
            if key not in wanted:
                continue
            # Some reasoning models refuse a temperature. Ask those once more
            # without it, visibly, as a single call does.
            if (not rec["ok"] and rec["temperature_sent"] is not None
                    and "temperature" in (rec["error"] or "").lower()):
                again.append((key, wanted[key]))
                continue
            save(key, rec)
            wanted.pop(key)
        _append(out_dir / REGISTER, {"n": n, "state": "collected", "at": _now(), **{
            k: info[k] for k in ("status", "cost_usd", "provider", "n_failed")}})
        report["batches"].append({"batch_id": entry["batch_id"], **info})
        report["cost_usd"] += info["cost_usd"] or 0.0
        log(f"  batch {entry['batch_id']}: {info['status']}, {info['n']} requests, "
            f"{info['n_failed']} failed, cost {info['cost_usd']}")
        if delete_after:
            status, _ = http("DELETE", f"/batches/{entry['batch_id']}")
            if status != 200:
                log(f"  the copy at OpenRouter was not deleted ({status}); it expires in "
                    f"30 days")
        if again:
            log(f"  {len(again)} requests again without a temperature")
            send(again, with_temperature=False)

    def send(some: Sequence[tuple[str, list]], with_temperature: bool = True) -> None:
        for i in range(0, len(some), max_requests):
            part = some[i:i + max_requests]
            n = f"b{len(_register(out_dir)) + 1:03d}"
            _submit(http, out_dir, n, model, part, cfg, with_temperature)
            log(f"  {len(part)} requests sent to {model} as one batch; waiting")
            finish(n)

    for n, entry in list(_register(out_dir).items()):
        if entry["state"] == "open" and entry["model"] == model \
                and set(entry["keys"].values()) & set(wanted):
            log(f"  batch {entry['batch_id']} was still open: collecting it")
            finish(n)
    send(list(wanted.items()))
    return report
