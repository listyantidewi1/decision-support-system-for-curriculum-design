"""E4 and E5 — the two LLM extraction conditions.

  E4  prompted LLM + JSON schema, no retrieval. Its output is taken AS RETURNED:
      a span is used if its text can be found in the sentence, and nothing else
      is checked. This is the condition that measures "kemampuan dasar dan
      risiko unsupported output", so what the model got wrong is counted, not
      cleaned away.

  E5  LLM + evidence retrieval + JSON schema + deterministic verifier. Before
      the sentence, the model is shown the k most similar sentences from the
      TRAINING split with their gold spans; its answer then goes through
      `labeling.verify`, and only verified spans are kept.

Both reuse the prompt pack and the OpenRouter caller of `labeling/`, so E4 is the
same request the silver-label ensemble makes — which means E4 can be scored
from an ensemble run already paid for (`from_stored_run`), at no cost.

Spending: `run_llm` has the same hard cap as `labeling.run`. It refuses to start
when the worst case exceeds `max_usd`. Nothing in this module makes a paid call
on import or as a side effect of scoring.

Leakage: the retrieval pool must be the training split. `Retriever` (v2, 2026-12-17)
accepts only rows marked `"split": "train"`; any other pool must be named in `stand_in`,
which the manifest then reports. It never returns the query sentence, a near copy of it,
or a row of the query's own posting group, and returns fewer than k examples rather than
an unrelated one.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Callable, Mapping, Sequence

from labeling.prompts import DEFAULT_PROMPT_VERSION, build_messages
from labeling.schema import normalise_label
from labeling.verify import VerifyPolicy, verify_output

from .base import Pred, dedupe, make_pred

REPO_ROOT = Path(__file__).resolve().parents[1]
RETRIEVER_VERSION = "retriever-v2"
RUNS_DIR = REPO_ROOT / "DATA" / "fivetag" / "runs"
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


# -------------------------------------------------------------- E4: as returned
def parse_unverified(raw: str | None, sentence: str, source: str = "E4") -> tuple[list[Pred], dict]:
    """(spans usable as returned, what was wrong with the output).

    The stats are the "Struktur LLM" and "Grounding" rows of Tabel 3.7: JSON
    validity, schema conformance, missing fields, unsupported spans.
    """
    st = {"json_valid": False, "schema_ok": False, "n_returned": 0, "n_located": 0,
          "n_unsupported": 0, "n_bad_label": 0, "n_missing_field": 0,
          "fenced": False, "n_offsets_ignored": 0}
    if not raw or not raw.strip():
        return [], st
    # E4 and E5 read a fenced answer the same way; how often it happens is reported
    # (`strict_json_validity`), so neither condition gains from the other's strictness
    bare = _FENCE.sub("", raw.strip())
    st["fenced"] = bare != raw.strip()
    try:
        obj = json.loads(bare)
    except (ValueError, TypeError):
        return [], st
    st["json_valid"] = True
    spans = obj.get("spans") if isinstance(obj, dict) else None
    if not isinstance(spans, list):
        return [], st
    preds = []
    st["n_returned"] = len(spans)
    for sp in spans:
        if not isinstance(sp, dict) or not isinstance(sp.get("text"), str) or not sp["text"] \
                or "label" not in sp:
            st["n_missing_field"] += 1
            continue
        label = normalise_label(sp["label"])
        if label is None:
            st["n_bad_label"] += 1
            continue
        text, a, b = sp["text"], sp.get("start"), sp.get("end")
        if isinstance(a, int) and isinstance(b, int) and sentence[a:b] == text:
            start = a
        else:
            st["n_offsets_ignored"] += isinstance(a, int) or isinstance(b, int)
            n = sentence.count(text)
            if n == 0:
                st["n_unsupported"] += 1
                continue
            occ = sp.get("occurrence")
            start = -1
            for _ in range(occ if isinstance(occ, int) and 1 <= occ <= n else 1):
                start = sentence.index(text, start + 1)
        st["n_located"] += 1
        preds.append(make_pred(sentence, start, start + len(text), label, source=source,
                               rule="as-returned"))
    st["schema_ok"] = st["n_missing_field"] == 0 and st["n_bad_label"] == 0
    return dedupe(preds), st


# one code fence around the answer is taken off, as in E4 (`parse_unverified`)
E5_POLICY = VerifyPolicy(strip_code_fence=True)


def parse_verified(raw: str | None, sentence: str, sentence_id: str = "", model: str = "",
                   source: str = "E5") -> tuple[list[Pred], dict]:
    """Spans that passed the deterministic verifier, and its verdict."""
    vo = verify_output(model, sentence_id, sentence, raw or "", E5_POLICY)
    preds = [make_pred(sentence, s.start, s.end, s.label, source=source, rule="verified")
             for s in vo.spans]
    cats: dict[str, int] = {}
    for r in vo.rejections:
        cats[r.category] = cats.get(r.category, 0) + 1
    return dedupe(preds), {"status": vo.status, "n_verified": len(vo.spans), "rejections": cats,
                           "fenced": "stripped_code_fence" in vo.repairs}


def summarise_structure(stats: Sequence[dict]) -> dict:
    """Rates over a set of `parse_unverified` stats."""
    n = len(stats)
    ret = sum(s["n_returned"] for s in stats)
    rate = lambda k, d: (k / d) if d else float("nan")     # noqa: E731
    return {"n_outputs": n,
            "json_validity": rate(sum(s["json_valid"] for s in stats), n),
            "strict_json_validity": rate(sum(s["json_valid"] and not s.get("fenced")
                                             for s in stats), n),
            "offsets_ignored": sum(s.get("n_offsets_ignored", 0) for s in stats),
            "schema_conformance": rate(sum(s["schema_ok"] for s in stats), n),
            "n_spans_returned": ret,
            "unsupported_span_rate": rate(sum(s["n_unsupported"] for s in stats), ret),
            "missing_field_rate": rate(sum(s["n_missing_field"] for s in stats), ret),
            "bad_label_rate": rate(sum(s["n_bad_label"] for s in stats), ret)}


def from_stored_run(run_dir: Path, model: str, sentences: Mapping[str, str],
                    verified: bool = False) -> tuple[dict[str, list[Pred]], dict]:
    """Predictions of one model from a finished `labeling.run` — free.

    `verified=False` is E4 (as returned). `verified=True` is the same answers
    after the verifier: E4 plus the verifier, without retrieval — the ablation
    between E4 and E5. Sentences the run has no answer for are returned empty
    and counted under `n_missing`.
    """
    run_dir = Path(run_dir)
    sha = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["request_sha256"]
    raw: dict[str, dict] = {}
    for line in (run_dir / "raw.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("model") == model and r.get("request_sha256") == sha:
                raw[r["sentence_id"]] = r
    preds, stats, missing = {}, [], 0
    for sid, text in sentences.items():
        rec = raw.get(sid)
        if not rec or not rec.get("ok"):
            preds[sid], missing = [], missing + 1
            continue
        if verified:
            preds[sid], _ = parse_verified(rec.get("raw"), text, sid, model, source="E4+verifier")
        else:
            preds[sid], st = parse_unverified(rec.get("raw"), text)
            stats.append(st)
    info = {"run_dir": str(run_dir), "model": model, "request_sha256": sha,
            "verified": verified, "n_missing": missing}
    if not verified:
        info["structure"] = summarise_structure(stats)
    return preds, info


# ---------------------------------------------------------------- E5: retrieval
class Retriever:
    """Nearest annotated sentences by character n-gram TF-IDF. Deterministic:
    no model download, no randomness, ties broken by pool order.

    `min_similarity` and `near_copy` are STARTING VALUES, to be fixed on the development
    split before the test is opened. A row below the first is not an example of anything
    like the query; a row above the second is a copy of it with a word changed."""

    def __init__(self, pool: Sequence[dict], ngram: tuple[int, int] = (2, 4), *,
                 stand_in: str | None = None, min_similarity: float = 0.15,
                 near_copy: float = 0.90):
        from sklearn.feature_extraction.text import TfidfVectorizer
        bad = [r.get("sentence_id") for r in pool if r.get("split") == "test"]
        if bad:
            raise ValueError(f"retrieval pool contains sealed test rows: {bad[:3]}")
        other = [r.get("sentence_id") for r in pool if r.get("split") != "train"]
        if other and not stand_in:
            raise ValueError(f"{len(other)} rows of the retrieval pool are not marked as the "
                             f"training split (e.g. {other[:3]}); a pool that is not the gold "
                             "training split must be named in `stand_in`")
        if not 0.0 <= min_similarity < near_copy <= 1.0:
            raise ValueError("need 0 <= min_similarity < near_copy <= 1")
        self.stand_in, self.min_similarity, self.near_copy = stand_in, min_similarity, near_copy
        if not pool:
            raise ValueError("empty retrieval pool")
        self.pool = list(pool)
        self.ngram = ngram
        self._vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, lowercase=True)
        self._matrix = self._vec.fit_transform([r["text"] for r in self.pool])

    def top_k(self, sentence: str, k: int = 4, exclude_id: str | None = None,
              exclude_group: str | None = None) -> list[dict]:
        """At most k examples; fewer, or none, when the pool holds nothing similar."""
        import numpy as np
        sims = (self._matrix @ self._vec.transform([sentence]).T).toarray().ravel()
        order = np.argsort(-sims, kind="stable")
        out = []
        for i in order:
            r, sim = self.pool[int(i)], float(sims[int(i)])
            if sim <= 0.0 or sim < self.min_similarity:
                break                                     # sorted: nothing closer follows
            if (r.get("sentence_id") == exclude_id or r["text"] == sentence
                    or sim >= self.near_copy
                    or (exclude_group is not None and r.get("group_id") == exclude_group)):
                continue
            out.append(r)
            if len(out) >= k:
                break
        return out

    def manifest(self) -> dict:
        h = hashlib.sha256()
        for r in self.pool:
            h.update(json.dumps([r.get("sentence_id"), r["text"], r.get("spans")],
                                sort_keys=True, ensure_ascii=False).encode("utf-8"))
        return {"retriever": "tfidf-char_wb", "retriever_version": RETRIEVER_VERSION,
                "ngram": list(self.ngram), "min_similarity": self.min_similarity,
                "near_copy": self.near_copy, "pool": self.stand_in or "gold training split",
                "pool_size": len(self.pool), "pool_sha256": h.hexdigest()}


def _demo_answer(row: dict) -> str:
    text, spans, seen = row["text"], [], {}
    for s in sorted(row.get("spans", ()), key=lambda s: (s["start"], s["end"])):
        t = text[s["start"]:s["end"]]
        entry = {"text": t, "label": s["label"]}
        if text.count(t) > 1:
            entry["occurrence"] = text.count(t, 0, s["start"]) + 1
        seen[t] = True
        spans.append(entry)
    return json.dumps({"spans": spans}, ensure_ascii=False)


def build_e5_messages(sentence: str, demos: Sequence[dict],
                      prompt_version: str = DEFAULT_PROMPT_VERSION) -> list[dict]:
    """System prompt, then each retrieved example as a question/answer pair,
    then the sentence. The examples are evidence of how the experts tagged
    similar text; the instructions are unchanged from E4."""
    base = build_messages(sentence, "", "", prompt_version)
    msgs = [base[0]]
    for d in demos:
        msgs.append(build_messages(d["text"], "", "", prompt_version)[1])
        msgs.append({"role": "assistant", "content": _demo_answer(d)})
    msgs.append(base[1])
    return msgs


# ------------------------------------------------------------------- live runs
def run_llm(sentences: Mapping[str, str], *, condition: str, model: str, prices: dict,
            max_usd: float, out_dir: Path, prompt_version: str = DEFAULT_PROMPT_VERSION,
            retriever: Retriever | None = None, k: int = 4,
            groups: Mapping[str, str] | None = None, max_tokens: int = 600,
            reasoning: dict | None = None, retries: int = 1,
            client_factory: Callable | None = None, log=print, batch: bool = False,
            batch_options: dict | None = None) -> dict:
    """Ask one model about every sentence, under a hard spending cap.

    Returns {"preds", "info"}. Answers are cached in `out_dir/raw.jsonl` by the
    exact request, so a second call costs nothing. `batch=True` uses OpenRouter's
    batch service (`labeling.batch`, about half the price) when the model has a
    batch price.
    """
    from labeling.run import (BudgetError, RunConfig, _call_cost, _default_client_factory,
                              _tokens_upper_bound, call_model)
    if condition not in ("E4", "E5"):
        raise ValueError("condition must be E4 or E5")
    if condition == "E5" and retriever is None:
        raise ValueError("E5 needs a retriever built on the training split")
    out_dir = Path(out_dir).resolve()
    if (REPO_ROOT / "DATA" / "gold_standard").resolve() in out_dir.parents:
        raise ValueError("model output must not be written under DATA/gold_standard/: "
                         "annotators stay blind to it")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = RunConfig(models=(model,), prices={model: prices}, max_usd=max_usd,
                    max_tokens=max_tokens, retries=retries, reasoning=reasoning,
                    prompt_version=prompt_version)
    raw_path = out_dir / "raw.jsonl"
    cache: dict[tuple[str, str], dict] = {}
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cache[(r["sentence_id"], r["request_sha256"])] = r

    plan, n_demos = [], []
    for sid, text in sentences.items():
        if condition == "E5":
            demos = retriever.top_k(text, k, exclude_id=sid, exclude_group=(groups or {}).get(sid))
            n_demos.append(len(demos))
            messages = build_e5_messages(text, demos, prompt_version)
        else:
            messages = build_messages(text, "", "", prompt_version)
        sha = hashlib.sha256(json.dumps(
            [cfg.request_sha256(), condition, model, messages],
            sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        plan.append((sid, text, messages, sha))

    p = cfg.prices[model]

    def worst(messages) -> float:
        return ((_tokens_upper_bound(messages) * p["usd_per_m_in"]
                 + max_tokens * p["usd_per_m_out"]) / 1e6) * (1 + retries)

    todo = [x for x in plan if (x[0], x[3]) not in cache or not cache[(x[0], x[3])].get("ok")]
    need = sum(worst(m) for _, _, m, _ in todo)
    if need > max_usd:
        raise BudgetError(f"worst case ${need:.4f} for {len(todo)} calls exceeds the cap "
                          f"${max_usd:.2f}")
    log(f"{condition} {model}: {len(todo)} calls to make, {len(plan) - len(todo)} cached, "
        f"worst case ${need:.4f}")
    spent, in_batch = 0.0, None
    n_todo = len(todo)
    if todo:
        client = (client_factory or _default_client_factory)(model)
        with raw_path.open("a", encoding="utf-8", newline="\n") as fh:
            if batch:
                from labeling import batch as B
                opts = dict(batch_options or {})
                http = opts.pop("http_for", B.http_for)(client)

                def keep(key: str, rec: dict) -> None:
                    nonlocal spent
                    sid, sha = key.rsplit("|", 1)
                    rec.update(model=model, sentence_id=sid, request_sha256=sha,
                               condition=condition)
                    spent += rec["charged_usd"]
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    cache[(sid, sha)] = rec

                if B.has_batch_price(http, model):
                    in_batch = B.ask(http, model, [(f"{sid}|{sha}", m) for sid, _, m, sha in todo],
                                     cfg, out_dir, keep, log=log, **opts)
                    todo = []
                else:
                    log(f"{model}: no batch price; asked one call at a time")
            for sid, _text, messages, sha in todo:
                if spent + worst(messages) > max_usd:
                    raise BudgetError(f"stopped at ${spent:.4f}: the next call could pass "
                                      f"the cap ${max_usd:.2f}")
                rec = call_model(client, model, messages, cfg)
                rec.update(model=model, sentence_id=sid, request_sha256=sha, condition=condition)
                spent += _call_cost(rec, model, cfg)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                cache[(sid, sha)] = rec

    preds, stats, failed = {}, [], 0
    for sid, text, _messages, sha in plan:
        rec = cache.get((sid, sha))
        if not rec or not rec.get("ok"):
            preds[sid], failed = [], failed + 1
            continue
        if condition == "E4":
            preds[sid], st = parse_unverified(rec.get("raw"), text)
            stats.append(st)
        else:
            preds[sid], st = parse_verified(rec.get("raw"), text, sid, model)
            stats.append(st)
    info = {"condition": condition, "model": model, "prompt_version": prompt_version,
            "n_sentences": len(plan), "n_calls_made": n_todo, "n_failed": failed,
            "charged_usd": spent, "max_usd": max_usd, "batch": in_batch,
            "retrieval": (retriever.manifest() | {
                "k": k, "n_examples_shown": sum(n_demos),
                "n_sentences_without_example": sum(d == 0 for d in n_demos),
                "n_sentences_with_fewer_than_k": sum(d < k for d in n_demos),
                "groups_given": bool(groups)} if condition == "E5" else None)}
    if condition == "E4":
        info["structure"] = summarise_structure(stats)
    else:
        info["verifier"] = {"n_fenced_outputs": sum(bool(s.get("fenced")) for s in stats),
                            "n_invalid_outputs": sum(s["status"] != "VALID" for s in stats),
                            "n_verified_spans": sum(s["n_verified"] for s in stats)}
    (out_dir / f"summary_{condition}.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"preds": preds, "info": info}


def capped_caller(model: str, prices: dict, max_usd: float, *, max_tokens: int = 300,
                  reasoning: dict | None = None, log_path: Path | None = None,
                  client_factory: Callable | None = None):
    """A `call(messages) -> raw text` for one model with a hard spending cap.

    For the small LLM steps outside extraction (the D3 adjudicator, the
    competency statement writer). Every call is priced at its worst case BEFORE
    it is made; when the next call could pass the cap, BudgetError is raised and
    nothing is sent. `call.spent()` is what was charged; `call.n_calls` how
    many calls were made. With `log_path`, every answer is appended there.
    """
    from labeling.run import (BudgetError, RunConfig, _call_cost, _default_client_factory,
                              _tokens_upper_bound, call_model)
    cfg = RunConfig(models=(model,), prices={model: prices}, max_usd=max_usd,
                    max_tokens=max_tokens, retries=1, reasoning=reasoning)
    state = {"spent": 0.0, "client": None}
    if log_path is not None:
        log_path = Path(log_path).resolve()
        if (REPO_ROOT / "DATA" / "gold_standard").resolve() in log_path.parents:
            raise ValueError("model output must not be written under DATA/gold_standard/")
        log_path.parent.mkdir(parents=True, exist_ok=True)

    def call(messages: list[dict]) -> str | None:
        worst = ((_tokens_upper_bound(messages) * prices["usd_per_m_in"]
                  + max_tokens * prices["usd_per_m_out"]) / 1e6) * 2      # one retry
        if state["spent"] + worst > max_usd:
            raise BudgetError(f"stopped at ${state['spent']:.4f}: the next call could pass "
                              f"the cap ${max_usd:.2f}")
        if state["client"] is None:
            state["client"] = (client_factory or _default_client_factory)(model)
        rec = call_model(state["client"], model, messages, cfg)
        state["spent"] += _call_cost(rec, model, cfg)
        call.n_calls += 1
        if log_path is not None:
            with log_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps({"model": model, "messages": messages, **rec},
                                    ensure_ascii=False) + "\n")
        return rec.get("raw") if rec.get("ok") else None

    call.n_calls = 0
    call.spent = lambda: state["spent"]
    return call


class StoredPredictions:
    """Predictions computed earlier, behind the `Extractor` interface. Lets the
    router use LLM answers that were already paid for, by sentence text."""

    def __init__(self, name: str, sentences: Mapping[str, str],
                 preds: Mapping[str, Sequence[Pred]], info: dict | None = None):
        self.name = name
        self._by_text = {sentences[sid]: list(p) for sid, p in preds.items() if sid in sentences}
        self.info = info or {}

    def has(self, sentence: str) -> bool:
        return sentence in self._by_text

    def extract(self, sentence: str) -> list[Pred]:
        if sentence not in self._by_text:
            raise KeyError("no stored prediction for this sentence")
        return list(self._by_text[sentence])

    def manifest(self) -> dict:
        return {"extractor": self.name, "stored": True, **self.info}
