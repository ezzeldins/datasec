import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
FIRST = HERE.parent / "real_data_test"
sys.path[:0] = [str(FIRST / "src"), str(HERE / "src")]
import numpy as np

import score as first_test
from check import FEW, MANY, reading
from compare import WordMatch, all_scores, closest
from hide import hide
from long_files import SIZE, files
from roles import SPLITS, assign

WORK = HERE / "work"
OLD = {"old-practice": "tune", "old-test": "test"}
SUMMARIES = ("english", "jobs_english", "nameless_english", "egyptian_in_english")
WHOLE = "whole_documents"
READERS = ("first", "trained")


def seeds(part, kind):
    every = SPLITS["tune" if part in ("limits", "old-practice") else "test"]
    return every[:1] if kind == WHOLE else every


def source(part):
    if part in OLD:
        return first_test.documents("frus", OLD[part])[:2]
    docs = [d for d in json.loads((HERE / "data" / "frus.json").read_text(encoding="utf-8")) if d["part"] == part]
    return docs, [[d["title"], *d["text"]] for d in docs]


def hidden(texts):
    return [hide(t, "numbers", ()) for t in texts]


def whole_files(part, records):
    found = list(files(records, seeds(part, WHOLE)[0], SIZE))
    return [f["doc"] for f in found], [hidden(f[k]) for k in ("harmless", "with_leak") for f in found]


def uploads(part, kind, records):
    if kind == WHOLE:
        return list(dict.fromkeys(piece for f in whole_files(part, records)[1] for piece in f))
    if part in OLD:
        return json.loads((FIRST / "results" / f"texts_{OLD[part]}_frus_{kind}_numbers.json").read_text(encoding="utf-8"))["uploads"]
    if kind == "english":
        return hidden([d["summary"] for d in records])
    if kind in first_test.DISGUISE:
        from models import NameTagger
        return hidden(first_test.disguise([d["summary_with_jobs"] for d in records], NameTagger(), first_test.DISGUISE[kind]))
    from models import Translator
    there = json.loads((HERE / "data" / "translated.json").read_text(encoding="utf-8"))
    return hidden(Translator()(hidden([there[d["id"]]["egyptian"] for d in records])))


def prepare(part, kinds):
    from models import Embedder, passages
    start, (records, stored) = time.time(), source(part)
    docs = [hidden(d) for d in stored]
    parts, texts, e = [passages(d) for d in docs], [" ".join(d) for d in docs], Embedder()
    flat, length = [p for ps in parts for p in ps], np.array([len(p) for p in parts])
    first = np.concatenate([[0], np.cumsum(length)[:-1]])
    order = np.argsort([len(p) for p in flat])
    v = np.zeros((len(flat), 384), np.float32)
    v[order] = e([flat[i] for i in order], "passage: ")
    opening = e([t[:first_test.OPENING] for t in texts], "passage: ")
    WORK.mkdir(exist_ok=True)
    (WORK / f"{part}_documents.json").write_text(json.dumps(dict(passages=flat, texts=texts), ensure_ascii=False), encoding="utf-8")
    for kind in kinds:
        ups = uploads(part, kind, records)
        q = e(ups, "query: ")
        sims, whole = q @ v.T, q @ opening.T
        best = np.stack([a + sims[:, a:a + n].argmax(1) for a, n in zip(first, length)], 1)
        raw = dict(whole=whole.astype(np.float64), passage=np.take_along_axis(sims, best, 1).astype(np.float64))
        match, need = WordMatch(texts, ups), {size: np.zeros(whole.shape, bool) for size in (FEW, MANY)}
        for seed in seeds(part, kind):
            role = assign(records, seed)
            scores = all_scores(raw, match, role)
            for size, table in need.items():
                with reading(size):
                    for near in closest(scores, role).values():
                        table[np.arange(len(ups))[:, None], near] = True
        np.savez_compressed(WORK / f"{part}_{kind}.npz", whole=whole, passage=raw["passage"].astype(np.float32), best=best.astype(np.int32),
                            first=first.astype(np.int32), few=need[FEW], many=need[MANY])
        (WORK / f"{part}_{kind}.json").write_text(json.dumps(ups, ensure_ascii=False), encoding="utf-8")
        print(f"{part} {kind}: {len(ups)} uploads, {len(flat)} passages, {time.time() - start:.0f} s", flush=True)


def reader(name):
    from models import DEVICE, HALF, Reranker
    r = Reranker()
    if name == "trained":
        from train_reader import load_model
        r.tok, m = load_model(trained=True)
        r.model = m.to(HALF).to(DEVICE).eval()
    return r


def read(part, name, kinds):
    r, size = reader(name), "many" if name == "trained" else "few"
    flat = json.loads((WORK / f"{part}_documents.json").read_text(encoding="utf-8"))["passages"]
    for kind in kinds:
        start, a = time.time(), np.load(WORK / f"{part}_{kind}.npz")
        ups, need, best, first = json.loads((WORK / f"{part}_{kind}.json").read_text(encoding="utf-8")), a[size], a["best"], a["first"]
        where = [(u, d, p) for u, d in zip(*np.where(need)) for p in {int(best[u, d]), int(first[d])}]
        out = np.full(need.shape, np.nan, np.float32)
        for (u, d, _), s in zip(where, r([(ups[u], flat[p]) for u, _, p in where])):
            out[u, d] = np.fmax(out[u, d], s)
        np.savez_compressed(WORK / f"{part}_{kind}_{name}.npz", reread=out)
        print(f"{part} {kind}, read by the {name} reranker: {len(where)} pairs, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    part, kinds = sys.argv[1], sys.argv[2:] or (*SUMMARIES, WHOLE)
    prepare(part, kinds)
    for name in READERS:
        read(part, name, kinds)
