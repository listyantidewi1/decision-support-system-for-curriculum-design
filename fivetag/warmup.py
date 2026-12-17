"""A warm-up for the encoder on NERSkill.Id, before it is trained on our own data.
Plan section 5, addition (v), the researcher's "yes" of 2026-12-17.

NERSkill.Id (Tentua, Suprapto & Afiahayati 2024, DOI 10.17632/5s8r9ndfvc.2, CC BY 4.0) marks
hard skill, soft skill and technology in Indonesian job descriptions. Its hard skill is mostly
a noun ("pemrograman"), ours is a verb with its object, so its labels are NEVER translated
into our five tags (EXP-085). The encoder learns the three labels on a layer of its own, that
layer is thrown away, and only the encoder is saved:

    python -m fivetag.warmup --data NERSkill.Id.txt --exclude held_out.txt --out runs/warm
    python -m fivetag.encoder train --model runs/warm --condition E1+warmup ...

`--exclude` is required: a text file with every dev and test sentence, one per line. A unit
that shares eight words in a row with one of them (or, for a shorter sentence, contains it
whole) is left out. Whether the warm-up helps is measured on dev, with and without it.

Meant for a GPU. On the CPU it is only good for the smoke test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
import unicodedata
from pathlib import Path
from typing import Iterable, Sequence

WARMUP_VERSION = "warmup-v1"
SOURCE = ("NERSkill.Id version 2, Tentua, Suprapto & Afiahayati (2024), "
          "DOI 10.17632/5s8r9ndfvc.2, CC BY 4.0")
SHA256 = "5506d596a885e93d315b8965dbcc619d1208f656fb8ea2755cec37ca3124cc0a"
TAGS = ("HSkill", "SSkill", "Tech")
LABELS = ("O",) + tuple(f"{p}-{t}" for t in TAGS for p in "BI")
SHARED_WORDS = 8
IGNORE = -100


def read_units(path: Path) -> list[list[tuple[str, str]]]:
    """The file's units as (word, tag) lists. An inside-tag with no beginning before it
    becomes a beginning (308 in version 2)."""
    units: list[list[tuple[str, str]]] = []
    lines = Path(path).read_text(encoding="utf-8").replace("\r", "").split("\n")
    for n, line in enumerate(lines[1:], 2):
        if not line.strip():
            continue
        head, word, tag = (x.strip() for x in line.split("\t"))
        if tag not in LABELS:
            raise ValueError(f"line {n}: unknown tag {tag!r}")
        if head or not units:
            units.append([])
        before = units[-1][-1][1] if units[-1] else "O"
        if tag.startswith("I-") and before[2:] != tag[2:]:
            tag = "B-" + tag[2:]
        units[-1].append((word, tag))
    return units


def _words(text: str) -> list[str]:
    return re.sub(r"\W+", " ", unicodedata.normalize("NFKC", text).lower()).split()


def without_overlap(units: Sequence[list], held_out: Iterable[str], n: int = SHARED_WORDS
                    ) -> tuple[list, int]:
    """(units kept, units left out)."""
    runs: dict[int, set[tuple]] = {}
    for s in held_out:
        w = _words(s)
        size = min(n, len(w))
        if size >= 3:                       # one or two words ("Job description") say nothing
            runs.setdefault(size, set()).update(
                tuple(w[i:i + size]) for i in range(len(w) - size + 1))
    kept = []
    for u in units:
        w = _words(" ".join(x for x, _ in u))
        if not any(tuple(w[i:i + size]) in found for size, found in runs.items()
                   for i in range(len(w) - size + 1)):
            kept.append(u)
    return kept, len(units) - len(kept)


def pieces(units: Sequence[list], max_words: int = 60) -> list[list[tuple[str, str]]]:
    """Units are whole postings: cut after a full stop, or at `max_words`, never in a mention."""
    out = []
    for u in units:
        cur: list[tuple[str, str]] = []
        for i, (w, t) in enumerate(u):
            cur.append((w, t))
            inside_next = i + 1 < len(u) and u[i + 1][1].startswith("I-")
            if not inside_next and (w == "." or len(cur) >= max_words):
                out.append(cur)
                cur = []
        if cur:
            out.append(cur)
    return [p for p in out if len(p) > 1]


def run(data: Path, held_out: Sequence[str], out_dir: Path, *, model_name: str = "xlm-roberta-base",
        epochs: int = 3, batch_size: int = 16, lr: float = 3e-5, head_lr: float = 1e-3,
        max_length: int = 128, seed: int = 42, tokenizer=None, encoder=None,
        device: str | None = None, check_file: bool = True, log=print) -> dict:
    import torch
    digest = hashlib.sha256(Path(data).read_bytes()).hexdigest()
    if check_file and digest != SHA256:
        raise ValueError(f"{data} is not NERSkill.Id version 2 (sha256 {digest[:16]}...)")
    if not [s for s in held_out if s.strip()]:
        raise ValueError("no held-out sentence given: the overlap with dev and test cannot be checked")
    units, left_out = without_overlap(read_units(data), held_out)
    parts = pieces(units)
    log(f"{len(units)} units ({left_out} left out: they share text with dev or test), "
        f"{len(parts)} pieces")
    random.seed(seed)
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if tokenizer is None or encoder is None:
        from transformers import AutoModel, AutoTokenizer
        tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        encoder = encoder or AutoModel.from_pretrained(model_name)
    head = torch.nn.Linear(encoder.config.hidden_size, len(LABELS)).to(device)
    encoder.to(device)
    opt = torch.optim.AdamW([{"params": encoder.parameters(), "lr": lr},
                             {"params": head.parameters(), "lr": head_lr}], weight_decay=0.01)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=IGNORE)
    order, rng, history = list(parts), random.Random(seed), []
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        encoder.train()
        rng.shuffle(order)
        total, n = 0.0, 0
        for i in range(0, len(order), batch_size):
            chunk = order[i:i + batch_size]
            texts, starts = [], []
            for p in chunk:                 # words joined by one space; where each word starts
                at, where = 0, {}
                for k, (w, _) in enumerate(p):
                    where.update({c: k for c in range(at, at + len(w))})
                    at += len(w) + 1
                texts.append(" ".join(w for w, _ in p))
                starts.append(where)
            enc = tokenizer(texts, truncation=True, max_length=max_length, padding=True,
                            return_offsets_mapping=True)
            gold = []
            for p, where, offs in zip(chunk, starts, enc["offset_mapping"]):
                seen, row = set(), []
                for a, b in offs:           # the first token of a word carries its label
                    k = next((where[c] for c in range(a, b) if c in where), None)
                    row.append(IGNORE if k is None or k in seen else LABELS.index(p[k][1]))
                    seen.add(k)
                gold.append(row)
            hidden = encoder(input_ids=torch.tensor(enc["input_ids"]).to(device),
                             attention_mask=torch.tensor(enc["attention_mask"]).to(device)
                             ).last_hidden_state
            loss = loss_fn(head(hidden).reshape(-1, len(LABELS)),
                           torch.tensor(gold).to(device).reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            opt.step()
            total, n = total + loss.item(), n + 1
        history.append({"epoch": epoch, "loss": total / max(n, 1)})
        log(f"epoch {epoch}  loss {total / max(n, 1):.4f}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    encoder.save_pretrained(out_dir)        # the three-label layer is not saved
    tokenizer.save_pretrained(out_dir)
    record = {"warmup_version": WARMUP_VERSION, "source": SOURCE, "data_sha256": digest,
              "base_model": model_name, "n_units": len(units), "units_left_out": left_out,
              "n_held_out_sentences": len(held_out), "shared_words": SHARED_WORDS,
              "n_pieces": len(parts), "epochs": epochs, "batch_size": batch_size, "lr": lr,
              "head_lr": head_lr, "seed": seed, "device": device,
              "seconds": time.perf_counter() - t0, "history": history,
              "label_layer": "discarded; its labels are not our five tags"}
    (out_dir / "warmup_log.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--exclude", required=True, help="every dev and test sentence, one per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    held = [ln.strip() for ln in Path(args.exclude).read_text(encoding="utf-8").splitlines()
            if ln.strip()]
    run(Path(args.data), held, Path(args.out), model_name=args.model, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, seed=args.seed)


if __name__ == "__main__":
    main()
