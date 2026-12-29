import json
import sys
import time
from pathlib import Path

import numpy as np

from compare import WordMatch, all_scores, closest
from hide import hide
from roles import SPLITS, assign

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "data", ROOT / "results"
OPENING = 1600


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


class Library:
    def __init__(self, docs, level, embed, tag=None):
        flat = [p for d in docs for p in d]
        spans = tag(flat) if level == "names" else [()] * len(flat)
        hidden = iter([hide(p, level, s) for p, s in zip(flat, spans)])
        self.docs = [[next(hidden) for _ in d] for d in docs]
        from models import passages
        parts = [passages(d) for d in self.docs]
        self.passages = [p for ps in parts for p in ps]
        self.length = [len(p) for p in parts]
        self.first = np.concatenate([[0], np.cumsum(self.length)[:-1]])
        self.texts = [" ".join(d) for d in self.docs]
        self.vecs = embed(self.passages, "passage: ")
        self.open_vecs = embed([t[:OPENING] for t in self.texts], "passage: ")
        self.level, self.embed, self.tag = level, embed, tag

    def hide(self, texts):
        return [hide(t, self.level, s) for t, s in
                zip(texts, self.tag(texts) if self.level == "names" else [()] * len(texts))]

    def score(self, uploads, rerank, records, seeds, same_language=True):
        q = self.embed(uploads, "query: ")
        sims, whole = q @ self.vecs.T, q @ self.open_vecs.T
        raw = dict(whole=whole, passage=np.maximum.reduceat(sims, self.first, axis=1))
        match = WordMatch(self.texts, uploads) if same_language else None
        read = np.zeros(whole.shape, bool)
        for seed in np.unique(seeds):
            role = assign(records, int(seed))
            rows = np.arange(len(uploads)) if isinstance(seeds, range) else np.where(np.array(seeds) == seed)[0]
            for docs in closest(all_scores(raw, match, role), role).values():
                read[rows[:, None], docs[rows]] = True
        pairs, where = [], []
        for u, d in zip(*np.where(read)):
            lo = self.first[d]
            best = lo + int(sims[u, lo:lo + self.length[d]].argmax())
            for p in {best, lo}:
                pairs.append((uploads[u], self.passages[p]))
                where.append((u, d))
        raw["reread"] = np.full(whole.shape, np.nan, np.float32)
        for (u, d), s in zip(where, rerank(pairs)):
            raw["reread"][u, d] = np.fmax(raw["reread"][u, d], s)
        return raw, len(pairs)


def documents(dataset, part):
    articles = [a for a in load("flores.json") if a["part"] == part]
    if dataset == "flores":
        uploads = {k: [" ".join(a[k]) for a in articles] for k in ("arabic", "egyptian")}
        uploads |= {f"{k}_sentences": [s for a in articles for s in a[k]] for k in ("arabic", "egyptian")}
        return articles, [[" ".join(a["english"])] for a in articles], uploads
    records = [d for d in load("frus.json") if d["part"] == part]
    uploads = dict(english=[d["summary"] for d in records], jobs_english=[d["summary_with_jobs"] for d in records],
                   nameless_english=[d["summary_with_jobs"] for d in records], ordinary_english=[" ".join(a["english"]) for a in articles])
    if (DATA / "translated.json").exists():
        translated = load("translated.json")
        uploads |= {k: [translated[d["id"]][k] for d in records] for k in ("arabic", "egyptian")}
    return records, [[d["title"], *d["text"]] for d in records], uploads


def origin(records, language, uploads):
    if language.startswith("ordinary"):
        return np.full(len(uploads), -1)
    if "_sentences" in language:
        return np.repeat(np.arange(len(records)), [len(r["english"]) for r in records])
    return np.arange(len(records))


def disguise(texts, tag, words):
    out = []
    for text, spans in zip(texts, tag(texts)):
        for start, end, kind in sorted(spans, reverse=True):
            if kind in words:
                text = text[:start] + words[kind] + text[end:]
        out.append(text)
    return out


DISGUISE = {"jobs_english": {"PER": "an official"}, "nameless_english": {"PER": "an official", "LOC": "a place", "ORG": "an organization"}}
ARABIC = ("arabic", "egyptian", "arabic_in_english", "egyptian_in_english")
RUNS = [("frus", "nothing", ("english",)), ("frus", "numbers", ("english", *DISGUISE, "ordinary_english", *ARABIC)), ("frus", "names", ("english",)),
        ("flores", "numbers", (*ARABIC, "arabic_sentences_in_english", "egyptian_sentences_in_english"))]


def main():
    from models import Embedder, NameTagger, Reranker, Translator
    part, wanted = sys.argv[1], sys.argv[2:]
    embed, rerank, tag, translate = Embedder(), Reranker(), None, None
    for dataset, level, languages in RUNS:
        chosen = [k for k in languages if not wanted or {f"{dataset}-{level}", f"{dataset}-{level}-{k}"} & set(wanted)]
        if not chosen:
            continue
        if level == "names":
            tag = tag or NameTagger()
        start = time.time()
        records, stored, uploads = documents(dataset, part)
        library = Library(stored, level, embed, tag)
        print(f"{part} {dataset}, {level} hidden: {len(stored)} documents read in {time.time() - start:.0f} s", flush=True)
        for language in chosen:
            start = time.time()
            seen = uploads[language.removesuffix("_in_english")]
            if language in DISGUISE:
                tag = tag or NameTagger()
                seen = disguise(seen, tag, DISGUISE[language])
            seen = library.hide(seen)
            if language.endswith("_in_english"):
                translate = translate or Translator()
                seen = library.hide(translate(seen))
            english = language.endswith("english")
            scores, pairs = library.score(seen, rerank, records, SPLITS[part], same_language=english)
            name = f"{part}_{dataset}_{language}_{level}"
            np.savez_compressed(RESULTS / f"scores_{name}.npz", origin=origin(records, language, seen), **scores)
            if english:
                (RESULTS / f"texts_{name}.json").write_text(json.dumps(
                    dict(documents=library.texts, uploads=seen), ensure_ascii=False), encoding="utf-8")
            print(f"  {language}: {pairs} pairs in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
