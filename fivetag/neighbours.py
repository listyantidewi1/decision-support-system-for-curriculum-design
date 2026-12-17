"""E1 with a memory: nearest-neighbour labels mixed into the encoder's own (after NNOSE,
Zhang et al. 2024). Plan section 5, addition (iii), the researcher's "yes" of 2026-12-17.

Every token of the `train` rows is stored with its vector and its five B/I/O labels. For a
new token the k most similar stored tokens vote, and the vote is mixed with the encoder's
probability:

    p = (1 - weight) * p_encoder + weight * p_neighbours

No training: only a pass over the training rows. `weight = 0` is the encoder itself (a test
holds it), so the comparison changes one thing. k, weight and temperature are chosen on dev
with `tune`, which returns every setting tried, not only the best.

Only rows marked `"split": "train"` may be stored. A rehearsal on other data names its pool
in `stand_in`, and the manifest says so.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from itertools import product
from typing import Sequence

from . import FIVETAG_VERSION
from .base import Pred
from .encoder import N_TAGS, EncoderExtractor, _batches, _torch, check_rows, decode_labels

NEIGHBOURS_VERSION = "neighbours-v1"


@dataclass(frozen=True)
class NeighbourConfig:
    k: int = 16
    weight: float = 0.3                   # share of the neighbours' vote; 0 = the encoder alone
    temperature: float = 0.1              # on the cosine similarity
    status: str = "starting values, to be chosen on dev"
    version: str = NEIGHBOURS_VERSION

    def __post_init__(self):
        if self.k < 1 or not 0 <= self.weight <= 1 or self.temperature <= 0:
            raise ValueError(f"bad neighbour settings {self}")


class NeighbourExtractor:
    """A trained encoder plus its memory, behind the common `Extractor` interface."""

    def __init__(self, base: EncoderExtractor, train_rows: Sequence[dict],
                 config: NeighbourConfig | None = None, *, stand_in: str = ""):
        check_rows(train_rows)
        wrong = {r.get("split") for r in train_rows} - {"train"}
        if wrong and not stand_in:
            raise ValueError(f"only rows marked split=train may be stored; found {sorted(map(str, wrong))}")
        self.base, self.config, self.stand_in = base, config or NeighbourConfig(), stand_in
        self.name = f"{base.name}+kNN"
        self._fill(list(train_rows))

    def _vectors(self, b):
        torch = _torch()
        h = self.base.model.encoder(input_ids=b["input_ids"].to(self.base.device),
                                    attention_mask=b["attention_mask"].to(self.base.device)
                                    ).last_hidden_state
        return h, torch.nn.functional.normalize(h, dim=-1)

    def _fill(self, rows) -> None:
        torch = _torch()
        self.base.model.eval()
        vec, lab, own = [], [], []
        with torch.no_grad():
            for b in _batches(rows, self.base.tokenizer, self.base.cfg, with_labels=True):
                _, unit = self._vectors(b)
                keep = torch.tensor(b["special"]) == 0
                vec.append(unit.cpu()[keep])
                lab.append(b["labels"][keep])
                own += [r["sentence_id"] for r, n in zip(b["rows"], keep.sum(dim=1).tolist())
                        for _ in range(n)]
        if not own:
            raise ValueError("no token to store")
        self.vectors = torch.cat(vec).to(self.base.device)
        self.labels = torch.nn.functional.one_hot(torch.cat(lab), 3).float().to(self.base.device)
        self.owner = own

    def predict_rows(self, rows: Sequence[dict], config: NeighbourConfig | None = None
                     ) -> dict[str, list[Pred]]:
        """A sentence never gets a vote from itself (same sentence_id)."""
        torch, c, base = _torch(), config or self.config, self.base
        ids: dict[str, list[int]] = {}
        for t, sid in enumerate(self.owner):
            ids.setdefault(sid, []).append(t)
        out: dict[str, list[Pred]] = {}
        base.model.eval()
        with torch.no_grad():
            for b in _batches(list(rows), base.tokenizer, base.cfg, with_labels=False):
                h, unit = self._vectors(b)
                logits = base.model.head(h).view(h.shape[0], h.shape[1], N_TAGS, 3)
                prob = torch.softmax(logits, dim=-1)
                if c.weight > 0:
                    sim = unit @ self.vectors.T
                    for j, r in enumerate(b["rows"]):
                        if r["sentence_id"] in ids:
                            sim[j][:, ids[r["sentence_id"]]] = float("-inf")
                    top, at = sim.topk(min(c.k, sim.shape[-1]), dim=-1)
                    share = torch.nan_to_num(torch.softmax(top / c.temperature, dim=-1))
                    vote = (share[..., None, None] * self.labels[at]).sum(dim=2)
                    heard = vote.sum(dim=-1, keepdim=True) > 0      # nobody else to ask: encoder
                    prob = torch.where(heard, (1 - c.weight) * prob + c.weight * vote, prob)
                conf, tags = prob.max(dim=-1)
                for j, r in enumerate(b["rows"]):
                    out[r["sentence_id"]] = decode_labels(
                        r["text"], b["offsets"][j], b["special"][j], tags[j].tolist(),
                        conf[j].tolist(), source=self.name)
        return out

    def extract(self, sentence: str) -> list[Pred]:
        if not sentence or not sentence.strip():
            return []
        return self.predict_rows([{"sentence_id": "\0new", "text": sentence}])["\0new"]

    def extract_many(self, sentences: dict[str, str]) -> dict[str, list[Pred]]:
        return self.predict_rows([{"sentence_id": k, "text": v} for k, v in sentences.items()])

    def manifest(self) -> dict:
        return {"extractor": self.name, "fivetag_version": FIVETAG_VERSION,
                "neighbours": asdict(self.config), "n_tokens_stored": len(self.owner),
                "n_sentences_stored": len(set(self.owner)),
                "stored_from": self.stand_in or "train rows", "encoder": self.base.manifest()}


def tune(extractor: NeighbourExtractor, dev_rows: Sequence[dict], *, ks=(4, 16, 64),
         weights=(0.1, 0.3, 0.5), temperatures=(0.05, 0.1)) -> dict:
    """Strict span-F1 on dev for every setting, the encoder alone first. A tie goes to the
    setting listed first, so the encoder alone wins a tie."""
    from .evaluate import score_full
    from .synthetic import as_reference
    check_rows(dev_rows)
    if any(r.get("split") == "train" for r in dev_rows):
        raise ValueError("the settings are chosen on dev rows, not on stored train rows")
    _, ref = as_reference(list(dev_rows))
    settings = [replace(extractor.config, weight=0.0)] + [
        replace(extractor.config, k=k, weight=w, temperature=t)
        for k, w, t in product(ks, weights, temperatures)]
    tried = []
    for c in settings:
        s = score_full(ref, extractor.predict_rows(dev_rows, c), bootstrap=False)
        tried.append({"k": c.k, "weight": c.weight, "temperature": c.temperature,
                      "strict_f1": s["strict"]["f1"], "partial_f1": s["partial"]["f1"]})
    best = max(range(len(tried)), key=lambda i: (tried[i]["strict_f1"], -i))
    return {"tried": tried, "best": tried[best], "config": settings[best],
            "encoder_alone": tried[0]}
