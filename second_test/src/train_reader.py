import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "real_data_test" / "src"))
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from hide import hide
from models import DEVICE, Embedder, NameTagger, passages, sentences
from score import DISGUISE, OPENING, disguise

BASE, VERSION = "cross-encoder/ms-marco-MiniLM-L12-v2", "7b0235231ca2674cb8ca8f022859a6eba2b1c968"
WEIGHTS = HERE.parent / "secure-rag" / "security" / "reader.safetensors"
WORDS = "bert.embeddings.word_embeddings.weight"
WORK = HERE / "work"
NEIGHBOURS = 5


def versions(docs):
    tag, english, jobs = NameTagger(), [d["summary"] for d in docs], [d["summary_with_jobs"] for d in docs]
    out = [(i, "english", t) for i, t in enumerate(english)]
    out += [(i, "sentence", s) for i, t in enumerate(english) if len(sentences(t)) > 1 for s in sentences(t) if len(s.split()) > 5]
    for kind, words in DISGUISE.items():
        out += [(i, kind, t) for i, t in enumerate(disguise(jobs, tag, words))]
    return [(i, k, hide(t, "numbers", ())) for i, k, t in out]


def prepare():
    start = time.time()
    docs = [d for d in json.loads((HERE / "data" / "frus.json").read_text(encoding="utf-8")) if d["part"] == "learn"]
    stored = [[hide(p, "numbers", ()) for p in [d["title"], *d["text"]]] for d in docs]
    parts, ups = [passages(d) for d in stored], versions(docs)
    flat, length = [p for ps in parts for p in ps], np.array([len(p) for p in parts])
    first, e = np.concatenate([[0], np.cumsum(length)[:-1]]), Embedder()
    order = np.argsort([len(p) for p in flat])
    v = np.zeros((len(flat), 384), np.float32)
    v[order] = e([flat[i] for i in order], "passage: ")
    opening, q = e([" ".join(d)[:OPENING] for d in stored], "passage: "), e([t for *_, t in ups], "query: ")
    near, best = np.zeros((len(ups), 40), np.int32), np.zeros((len(ups), 41), np.int32)
    place = lambda s: np.argsort(np.argsort(-s, 1, kind="stable"), 1, kind="stable")
    for a in range(0, len(ups), 500):
        sims, whole = q[a:a + 500] @ v.T, q[a:a + 500] @ opening.T
        ranks = np.argsort(place(whole) + place(np.maximum.reduceat(sims, first, axis=1)), 1, kind="stable")[:, :41]
        for n, row in enumerate(ranks):
            i = ups[a + n][0]
            row = [d for d in row if d != i][:40]
            near[a + n] = row
            best[a + n] = [first[d] + sims[n, first[d]:first[d] + length[d]].argmax() for d in [i, *row]]
    WORK.mkdir(exist_ok=True)
    np.savez_compressed(WORK / "learn.npz", near=near, best=best, first=first.astype(np.int32))
    (WORK / "learn.json").write_text(json.dumps(dict(uploads=ups, passages=flat), ensure_ascii=False), encoding="utf-8")
    kinds = {k: sum(u[1] == k for u in ups) for k in dict.fromkeys(u[1] for u in ups)}
    print(f"{len(docs)} documents, {len(flat)} passages, uploads {kinds}, {time.time() - start:.0f} s", flush=True)


def load_model(trained, dtype=torch.float32):
    tok = AutoTokenizer.from_pretrained(BASE, revision=VERSION)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, revision=VERSION, dtype=dtype)
    if trained:
        missing, unexpected = model.load_state_dict(load_file(WEIGHTS), strict=False)
        if missing != [WORDS] or unexpected:
            raise ValueError(f"{WEIGHTS} doesn't fit {BASE}.")
    return tok, model


def train(epochs=2, lr=4e-5, batch=8):
    if DEVICE == "mps":
        torch.mps.set_per_process_memory_fraction(0.45)
    a, t = dict(np.load(WORK / "learn.npz")), json.loads((WORK / "learn.json").read_text(encoding="utf-8"))
    rows = {}
    for r, (i, kind, _) in enumerate(t["uploads"]):
        rows.setdefault(i, {}).setdefault(kind, []).append(r)
    ids, g = np.array(sorted(rows)), np.random.default_rng(0)
    torch.manual_seed(0)
    tok, model = load_model(trained=False)
    model.to(DEVICE).train()
    for m in model.modules():
        if "Attention" in type(m).__name__ and isinstance(getattr(m, "dropout", None), torch.nn.Dropout):
            m.dropout.p = 0.0
    model.get_input_embeddings().weight.requires_grad = False
    pars = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(pars, lr=lr, weight_decay=0.01)
    plan = np.concatenate([g.permutation(ids) for _ in range(epochs)])
    steps = len(plan) // batch
    slope = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.1 * steps), max(0.0, (steps - s) / (0.9 * steps))))
    start, seen = time.time(), []

    def lesson(i):
        other = [k for k in rows[i] if k != "english"]
        kind = "english" if g.random() < 0.5 or not other else str(g.choice(other))
        r = int(g.choice(rows[i][kind]))
        docs = [i, *a["near"][r]]
        chosen = [0, 1, 2, 3, *(4 + g.choice(9, NEIGHBOURS - 3, replace=False))]
        return [(t["uploads"][r][2], t["passages"][p]) for c in chosen for p in (a["best"][r, c], a["first"][docs[c]])]

    for s in range(steps):
        lessons = [lesson(i) for i in plan[s * batch:(s + 1) * batch]]
        for pairs in sorted(lessons, key=lambda x: max(len(u) + len(p) for u, p in x)):
            enc = tok([u for u, _ in pairs], [p for _, p in pairs], truncation="longest_first", max_length=288, padding=True,
                      pad_to_multiple_of=32, return_tensors="pt").to(DEVICE)
            z = model(**enc).logits[:, 0].view(-1, NEIGHBOURS + 1, 2).max(-1).values
            z = torch.cat([z, torch.zeros_like(z[:, :1])], 1)
            there, gone = torch.zeros(1, dtype=torch.long, device=DEVICE), torch.full((1,), NEIGHBOURS, device=DEVICE)
            loss = F.cross_entropy(z, there, reduction="sum") + F.cross_entropy(z[:, 1:], gone, reduction="sum")
            (loss / batch).backward()
            seen.append(loss.detach())
        torch.nn.utils.clip_grad_norm_(pars, 1.0)
        opt.step()
        slope.step()
        opt.zero_grad(set_to_none=True)
        if (s + 1) % 50 == 0 or s + 1 == steps:
            print(f"  step {s + 1}/{steps} loss {torch.stack(seen[-50 * batch:]).mean().item():.3f} {time.time() - start:.0f} s", flush=True)
    save_file({k: v.half().cpu().contiguous() if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items() if k != WORDS}, WEIGHTS)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        train()
