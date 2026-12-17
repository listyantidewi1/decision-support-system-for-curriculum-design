"""Tests for the additions to the model comparison (plan section 5, 2026-12-17):
fivetag.neighbours and fivetag.warmup. Invented sentences and a tiny random encoder only.

    .venv-ml\\Scripts\\python.exe tests\\test_fivetag_additions.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fivetag import encoder as E, neighbours as N, synthetic, warmup as W   # noqa: E402
from fivetag.tiny import tiny_encoder, tiny_tokenizer                       # noqa: E402

_S: dict = {}


def _raises(exc, fn):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"{exc.__name__} expected")


def _setup():
    if not _S:
        tr = [{**r, "split": "train"} for r in synthetic.generate(200, seed=31)]
        dv = [{**r, "split": "dev", "sentence_id": f"d{i}"}
              for i, r in enumerate(synthetic.generate(60, seed=32))]
        tok = tiny_tokenizer([r["text"] for r in tr + dv])
        cfg = E.EncoderConfig(model_name="tiny-random", epochs=3, batch_size=32, lr=3e-3,
                              head_lr=3e-3, seed=0)
        res = E.train(tr, dv, cfg, tokenizer=tok, encoder=tiny_encoder(len(tok)),
                      log=lambda *_: None)
        base = E.EncoderExtractor(res["model"], tok, cfg, res["log"])
        _S.update(tr=tr, dv=dv, base=base, nn=N.NeighbourExtractor(base, tr))
    return _S


def test_weight_zero_is_the_encoder_itself():
    s = _setup()
    texts = {r["sentence_id"]: r["text"] for r in s["dv"]}
    a = s["base"].extract_many(texts)
    b = s["nn"].predict_rows(s["dv"], replace(s["nn"].config, weight=0.0))
    for sid in texts:
        assert [(p.bounds, p.label) for p in a[sid]] == [(p.bounds, p.label) for p in b[sid]]


def test_the_neighbours_alone_give_a_stored_sentence_its_labels_back():
    s = _setup()
    r = next(r for r in s["tr"] if r["spans"])
    got = s["nn"].predict_rows([{"sentence_id": "another id", "text": r["text"]}],
                               N.NeighbourConfig(k=1, weight=1.0))["another id"]
    assert {(p.start, p.end, p.label) for p in got} == {(x["start"], x["end"], x["label"])
                                                       for x in r["spans"]}


def test_a_sentence_has_no_vote_from_itself():
    s = _setup()
    one = [next(r for r in s["tr"] if r["spans"])]
    nn = N.NeighbourExtractor(s["base"], one)
    alone = nn.predict_rows(one, N.NeighbourConfig(weight=1.0))
    plain = nn.predict_rows(one, N.NeighbourConfig(weight=0.0))
    assert [p.bounds for p in alone[one[0]["sentence_id"]]] == [
        p.bounds for p in plain[one[0]["sentence_id"]]]


def test_only_train_rows_are_stored_and_a_stand_in_is_named():
    s = _setup()
    _raises(ValueError, lambda: N.NeighbourExtractor(s["base"], s["dv"]))
    _raises(ValueError, lambda: N.NeighbourExtractor(s["base"], [{**s["tr"][0], "split": "test"}],
                                                     stand_in="x"))
    nn = N.NeighbourExtractor(s["base"], s["dv"], stand_in="invented sentences")
    assert nn.manifest()["stored_from"] == "invented sentences"
    assert s["nn"].manifest()["stored_from"] == "train rows"


def test_tuning_reports_every_setting_and_starts_with_the_encoder_alone():
    s = _setup()
    t = N.tune(s["nn"], s["dv"], ks=(4, 16), weights=(0.3,), temperatures=(0.1,))
    assert len(t["tried"]) == 3 and t["tried"][0]["weight"] == 0.0
    assert t["best"]["strict_f1"] >= t["encoder_alone"]["strict_f1"]
    _raises(ValueError, lambda: N.tune(s["nn"], s["tr"]))


FILE = ("Sentence #\tWord\tTag\n"
        "sentence 1\tMenguasai\tO\n\tpemrograman\tB-HSkill\n\tweb\tI-HSkill\n\t.\tO\n"
        "\tMahir\tO\n\tphp\tB-Tech\n\tdan\tO\n\tjujur\tB-SSkill\n"
        "sentence 2\tsatu\tO\n\tdua\tO\n\ttiga\tO\n\tempat\tO\n\tlima\tO\n\tenam\tO\n"
        "\ttujuh\tO\n\tdelapan\tI-Tech\n\tsembilan\tO\n")


def _file(d):
    p = Path(d) / "n.txt"
    p.write_text(FILE, encoding="utf-8")
    return p


def test_units_are_read_and_an_inside_tag_without_a_beginning_is_repaired():
    with tempfile.TemporaryDirectory() as d:
        u = W.read_units(_file(d))
    assert [len(x) for x in u] == [8, 9] and u[0][2] == ("web", "I-HSkill")
    assert u[1][7] == ("delapan", "B-Tech")


def test_a_unit_that_shares_eight_words_or_a_whole_short_sentence_is_left_out():
    with tempfile.TemporaryDirectory() as d:
        u = W.read_units(_file(d))
    kept, out = W.without_overlap(u, ["x Dua, tiga empat lima enam tujuh delapan sembilan y"])
    assert out == 1 and kept[0][0][0] == "Menguasai"
    assert W.without_overlap(u, ["tiga empat lima enam tujuh delapan sembilan sepuluh"])[1] == 0
    assert W.without_overlap(u, ["Menguasai pemrograman web"])[1] == 1
    assert W.without_overlap(u, ["php"])[1] == 0


def test_pieces_never_cut_a_mention():
    u = [[("a", "O"), ("b", "B-Tech"), ("c", "I-Tech"), ("d", "O"), ("e", "O")]]
    p = W.pieces(u, max_words=2)
    assert [[w for w, _ in x] for x in p] == [["a", "b", "c"], ["d", "e"]]


def test_the_warm_up_runs_and_saves_only_an_encoder_that_e1_can_start_from():
    from transformers import AutoModel, AutoTokenizer
    with tempfile.TemporaryDirectory() as d:
        data, out = _file(d), Path(d) / "warm"
        tok = tiny_tokenizer([FILE.replace("\t", " ")])
        kw = dict(tokenizer=tok, encoder=tiny_encoder(len(tok)), epochs=8, lr=3e-3, head_lr=3e-3,
                  log=lambda *_: None)
        _raises(ValueError, lambda: W.run(data, ["kalimat uji yang lain"], out, **kw))
        _raises(ValueError, lambda: W.run(data, [], out, check_file=False, **kw))
        rec = W.run(data, ["kalimat uji yang lain"], out, check_file=False, **kw)
        assert rec["history"][-1]["loss"] < rec["history"][0]["loss"]
        assert json.loads((out / "warmup_log.json").read_text())["label_layer"].startswith("discarded")
        assert not (out / "head.pt").exists()
        AutoTokenizer.from_pretrained(out)
        model = E.build_model(AutoModel.from_pretrained(out), 0.1)
        assert model.head.out_features == 15


def test_the_warm_up_never_names_our_tags_as_its_labels():
    from fivetag import TAG_CODES
    assert not set(W.TAGS) & set(TAG_CODES)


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
