"""Tests for labeling.batch, with a FAKE batch service. No network, no spend.

    .venv-ml\\Scripts\\python.exe tests\\test_batch.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fivetag import llm as L                                              # noqa: E402
from labeling import batch as B, run as runner                             # noqa: E402
from labeling.run import BudgetError, RunConfig                            # noqa: E402

MODELS = ("fam-a/model", "fam-b/model", "fam-c/model")
PRICES = {m: {"usd_per_m_in": 1.0, "usd_per_m_out": 2.0} for m in MODELS}
SENTS = [{"sentence_id": f"s{i}", "sentence_text": t} for i, t in enumerate(
    ["Build web applications using React.", "Bachelor degree required.", "Test the APIs."])]


class Service:
    """Stands in for OpenRouter's /batches. Answers in REVERSE order."""

    def __init__(self, batch_models=MODELS, pending=0, fail=(), refuse_temperature=False,
                 submit=None, per_call=0.00005, ends="completed"):
        self.batch_models, self.pending, self.fail = batch_models, pending, set(fail)
        self.refuse_t, self.submit, self.per_call = refuse_temperature, submit, per_call
        self.ends, self.batches, self.deleted, self.posts = ends, {}, [], 0

    def __call__(self, method, path, body=None):
        if path.startswith("/models"):
            return 200, {"data": [{"id": f"{m}:batch"} for m in self.batch_models]}
        if method == "POST":
            self.posts += 1
            if self.submit:
                raise_or = self.submit
                if isinstance(raise_or, Exception):
                    raise raise_or
                return raise_or
            bid = f"batch-{len(self.batches) + 1}"
            self.batches[bid] = body
            return 202, {"id": bid, "status": "validating"}
        bid = path.split("/")[2].split("?")[0]
        if method == "DELETE":
            self.deleted.append(bid)
            return 200, {"id": bid}
        rows = self._rows(bid)
        if "/results" in path:
            if self.pending > 0:
                self.pending -= 1
                return 409, {"error": {"message": "still running"}}
            if "cursor=" not in path:
                return 200, {"data": rows[:2], "has_more": len(rows) > 2,
                             "next_cursor": "c" if len(rows) > 2 else None}
            return 200, {"data": rows[2:], "has_more": False, "next_cursor": None}
        good = sum(1 for r in rows if r["response"])
        return 200, {"id": bid, "status": self.ends, "provider": "Fake",
                     "usage": {"cost": self.per_call * good},
                     "error": None if self.ends == "completed" else {"message": "no luck"}}

    def _rows(self, bid):
        if self.ends != "completed":
            return []
        out = []
        for r in reversed(self.batches[bid]["requests"]):
            target = json.loads(r["body"]["messages"][1]["content"])["target_sentence"]
            why = ("temperature is not supported" if self.refuse_t
                   and "temperature" in r["body"] else
                   "overloaded" if target in self.fail else None)
            out.append({"custom_id": r["custom_id"], "response": None,
                        "error": {"message": why}} if why else {
                "custom_id": r["custom_id"], "error": None,
                "response": {"status_code": 200, "body": {
                    "model": "served", "choices": [{"finish_reason": "stop", "message": {
                        "content": json.dumps({"spans": [], "echo": target})}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20}}}})
        return out


class NoSingleCalls:
    def __getattr__(self, name):
        raise AssertionError("a single call was made")


def _cfg(**kw):
    return RunConfig(**{**dict(models=MODELS[:1], prices=PRICES, max_usd=5.0, max_tokens=200,
                               retries=0), **kw})


def _run(d, svc, max_usd=5.0, **opts):
    """One model through `run_llm`: the simplest path that reads and writes a cache."""
    return L.run_llm({s["sentence_id"]: s["sentence_text"] for s in SENTS}, condition="E4",
                     model=MODELS[0], prices=PRICES[MODELS[0]], max_usd=max_usd,
                     out_dir=Path(d), client_factory=lambda m: NoSingleCalls(), retries=0,
                     log=lambda *_: None, batch=True,
                     batch_options={"http_for": lambda client: svc, "sleep": lambda s: None,
                                    **opts})["info"]


def _raw(d):
    return [json.loads(x) for x in (Path(d) / "raw.jsonl").read_text("utf-8").splitlines()]


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return str(e) or True
    return False


def test_every_answer_reaches_its_own_sentence_although_the_order_differs():
    with tempfile.TemporaryDirectory() as d:
        svc = Service(pending=2)
        s = _run(d, svc)
        text = {x["sentence_id"]: x["sentence_text"] for x in SENTS}
        rows = _raw(d)
        assert len(rows) == 3 and svc.posts == 1
        assert all(json.loads(r["raw"])["echo"] == text[r["sentence_id"]] for r in rows)
        assert s["n_calls_made"] == 3 and all(r["batch_id"] == "batch-1" for r in rows)
        assert (Path(d) / "batch_results_batch-1.jsonl").exists()
        assert svc.deleted == ["batch-1"]


def test_the_price_paid_is_the_batch_total_not_the_list_price():
    with tempfile.TemporaryDirectory() as d:
        s = _run(d, Service(per_call=0.00007))        # list price would be 0.00014 a call
        assert abs(s["charged_usd"] - 3 * 0.00007) < 1e-9


def test_without_a_reported_total_the_list_price_is_charged():
    recs = {"a": {"prompt_tokens": 100, "completion_tokens": 20, "reported_cost_usd": None}}
    B._share_cost(recs, None, PRICES[MODELS[0]])
    assert abs(recs["a"]["charged_usd"] - 0.00014) < 1e-12


def test_a_stopped_run_collects_the_open_batch_and_sends_nothing_again():
    with tempfile.TemporaryDirectory() as d:
        svc = Service(pending=10 ** 6)
        t = iter(range(0, 10 ** 9, 1000))
        assert _raises(B.BatchPending, _run, d, svc, wait_s=3000, clock=lambda: next(t))
        svc.pending = 0
        _run(d, svc)
        assert svc.posts == 1 and len(_raw(d)) == 3
        _run(d, svc)                                  # everything is there: nothing is sent
        assert svc.posts == 1


def test_a_submission_without_a_clear_answer_is_never_repeated_by_itself():
    with tempfile.TemporaryDirectory() as d:
        svc = Service(submit=ConnectionResetError("cut"))
        assert _raises(B.BatchError, _run, d, svc)
        svc.submit = None
        assert "without a clear" in _raises(B.BatchError, _run, d, svc)
        assert svc.posts == 1


def test_a_refused_batch_can_be_sent_again():
    with tempfile.TemporaryDirectory() as d:
        svc = Service(submit=(402, {"error": {"message": "not enough balance"}}))
        assert "not enough balance" in _raises(B.BatchError, _run, d, svc)
        svc.submit = None
        _run(d, svc)
        assert len(_raw(d)) == 3


def test_the_cap_is_checked_at_full_price_before_anything_is_sent():
    with tempfile.TemporaryDirectory() as d:
        svc = Service()
        assert _raises(BudgetError, _run, d, svc, max_usd=0.0001)
        assert svc.posts == 0


def test_a_failed_request_is_recorded_and_only_it_is_asked_again():
    with tempfile.TemporaryDirectory() as d:
        svc = Service(fail=["Test the APIs."])
        s = _run(d, svc)
        assert s["n_failed"] == 1
        svc.fail = set()
        _run(d, svc)
        assert [len(b["requests"]) for b in svc.batches.values()] == [3, 1]


def test_a_batch_that_fails_as_a_whole_gives_failed_records():
    with tempfile.TemporaryDirectory() as d:
        s = _run(d, Service(ends="failed"))
        assert s["n_failed"] == 3
        assert all("no luck" in r["error"] for r in _raw(d))


def test_a_model_that_refuses_a_temperature_is_asked_once_more_without_it():
    with tempfile.TemporaryDirectory() as d:
        svc = Service(refuse_temperature=True)
        _run(d, svc)
        assert svc.posts == 2
        assert all(r["ok"] and r["temperature_sent"] is None for r in _raw(d))


def test_a_model_without_a_batch_price_is_asked_one_call_at_a_time():
    calls = []

    class One:
        def __init__(self):
            self.chat = self.completions = self

        def create(self, **kw):
            calls.append(kw)
            return {"model": "x", "choices": [{"message": {"content": '{"spans": []}'}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    with tempfile.TemporaryDirectory() as d:
        svc = Service(batch_models=MODELS[:2])
        s = runner.run(SENTS, _cfg(models=MODELS), Path(d), client_factory=lambda m: One(),
                   log=lambda *_: None, batch=True,
                   batch_options={"http_for": lambda c: svc, "sleep": lambda s: None})
        assert len(calls) == 3 and {c["model"] for c in calls} == {MODELS[2]}
        assert svc.posts == 2 and set(s["batches"]) == set(MODELS[:2])
        assert [s["cost"]["per_model"][m]["n_via_batch"] for m in MODELS] == [3, 3, 0]


def test_a_long_list_is_sent_in_parts():
    with tempfile.TemporaryDirectory() as d:
        svc = Service()
        _run(d, svc, max_requests=2)
        assert [len(b["requests"]) for b in svc.batches.values()] == [2, 1]


def test_the_requests_carry_what_a_single_call_carries():
    cfg = _cfg(reasoning={"effort": "low"})
    body = B.request_body([{"role": "user", "content": "x"}], cfg)
    sent = {}

    class Spy:
        def __init__(self):
            self.chat = self.completions = self

        def create(self, **kw):
            sent.update(kw)
            raise ValueError("stop")
    runner.call_model(Spy(), MODELS[0], [{"role": "user", "content": "x"}], cfg)
    extra = sent.pop("extra_body")
    sent.pop("model")
    assert body == {**sent, "reasoning": extra["reasoning"]}


def test_the_key_is_never_written_or_logged():
    src = (PROJECT_ROOT / "labeling" / "batch.py").read_text(encoding="utf-8")
    assert src.count("client.api_key") == 1 and "print(key" not in src and "log(key" not in src


def _run_standalone() -> int:
    fns = {n: f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)}
    failed = []
    for name, fn in fns.items():
        try:
            fn()
            print(f"  PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - len(failed)}/{len(fns)} passed"
          + (f", {len(failed)} FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
