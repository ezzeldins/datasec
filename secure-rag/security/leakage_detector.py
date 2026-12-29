import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

import config
from ingestion.text_chunker import passages, pieces
from security.hiding import hide

HERE = Path(__file__).resolve().parent
OPENING, READ_PROTECTED, READ_RELEASED = 1600, 8, 4
SCORES = ("cosine", "share", "whole", "passage", "reread", "chance")
stem = lru_cache(None)(PorterStemmer().stem)


def tokens(text):
    return [stem(w) for w in re.findall(r"[^\W_]+", text.lower())]


def is_arabic(text):
    letters = re.findall(r"[^\W\d_]", text)
    return sum("\u0600" <= c <= "\u06ff" for c in letters) > len(letters) / 2


def can_read(text):
    words = re.findall(r"[a-z0-9']+", text.lower())
    return is_arabic(text) or len(words) < 4 or sum(w in ENGLISH_STOP_WORDS for w in words) >= 0.1 * len(words)


def places(scores):
    return sum(np.argsort(np.argsort(-s, kind="stable"), kind="stable") for s in scores)


def three(values, protected, released, following=5):
    high = np.sort(values[protected])[::-1]
    return [high[0], high[0] - values[released].max(), high[0] - high[1:following + 1].mean()]


class Stored:
    def __init__(self, doc, embed):
        self.id, self.level, self.source = doc["id"], doc["level"], doc["source"]
        paragraphs = [hide(p, "numbers") for p in [doc["source"], *doc["text"].split("\n")] if p.strip()]
        self.text = " ".join(paragraphs)
        self.passages = passages(paragraphs, config.CHUNK_WORDS)
        vectors = embed([*self.passages, self.text[:OPENING]], "passage: ")
        self.vectors, self.opening = vectors[:-1], vectors[-1]


class LeakageDetector:
    def __init__(self, embed, rerank, translate, threshold=config.THRESHOLD):
        self.embed, self.rerank, self.translate, self.threshold = embed, rerank, translate, threshold
        self.fitted = json.loads((HERE / "check_model.json").read_text(encoding="utf-8"))
        self.background = [Stored(d, embed) for d in json.loads((HERE / "background.json").read_text(encoding="utf-8"))]
        self.docs = {}
        self._words = None

    def add(self, doc):
        self.docs[doc["id"]] = Stored(doc, self.embed)
        self._words = None

    def remove(self, doc_id):
        if self.docs.pop(doc_id, None):
            self._words = None

    def _word_tables(self, docs):
        if self._words is None:
            texts = [d.text for d in docs]
            tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english")
            count = CountVectorizer(tokenizer=tokens, token_pattern=None, lowercase=False, binary=True)
            has = count.fit_transform(texts).astype(np.float64)
            rare = np.log((len(texts) + 1) / (np.asarray(has.sum(0)).ravel() + 1))
            self._words = tfidf, tfidf.fit_transform(texts), count, has, rare
        return self._words

    def _features(self, text, docs, protected, released):
        q = self.embed([text], "query: ")[0]
        sims = [d.vectors @ q for d in docs]
        tfidf, table, count, has, rare = self._word_tables(docs)
        wants = count.transform([text]).multiply(rare).tocsr()
        unknown = len(set(tokens(text)) - count.vocabulary_.keys())
        scores = dict(whole=np.array([d.opening @ q for d in docs], float), passage=np.array([s.max() for s in sims], float),
                      cosine=(tfidf.transform([text]) @ table.T).toarray()[0],
                      share=(wants @ has.T).toarray()[0] / max(wants.sum() + unknown * np.log(len(docs) + 1), 1e-9))
        order = places([scores[k] for k in ("whole", "passage", "cosine")])
        near = lambda group, k: group[np.argsort(order[group], kind="stable")[:k]]
        read = [*near(protected, READ_PROTECTED), *near(released, READ_RELEASED)]
        pairs = [(text, docs[i].passages[k]) for i in read for k in (0, int(sims[i].argmax()))]
        reread = np.full(len(docs), -np.inf)
        reread[read] = self.rerank(pairs).reshape(-1, 2).max(1)
        out = {k: three(v, protected, released) for k, v in scores.items()}
        above, below = np.array(read[:READ_PROTECTED]), np.array(read[READ_PROTECTED:])
        out["reread"] = three(reread, above, below, READ_PROTECTED - 1)
        out["chance"] = [np.logaddexp.reduce(reread[above]) - np.logaddexp(np.logaddexp.reduce(reread[below]), 0)]
        return out, order

    def score(self, text, readers):
        above = lambda level: config.LEVELS.index(level) > config.LEVELS.index(readers)
        docs = [*self.docs.values(), *self.background]
        real = np.array([d.id in self.docs and above(d.level) for d in docs])
        if not real.any():
            return 0.0, []
        released = np.where(~real)[0]
        protected = np.where(real)[0]
        if len(protected) < READ_PROTECTED:
            spare = np.arange(len(self.docs), len(docs))[:READ_PROTECTED - len(protected)]
            protected, released = np.concatenate([protected, spare]), np.setdiff1d(released, spare)
        arabic, text = is_arabic(text), hide(text, "numbers")
        if arabic:
            text = hide(self.translate(text), "numbers")
        found, order = self._features(text, docs, protected, released)
        m = self.fitted["arabic" if arabic else "english"]
        x = np.concatenate([found[k] for k in SCORES])
        p = 1 / (1 + np.exp(-(np.dot((x - np.array(m["mean"])) / np.array(m["scale"]), m["weights"]) + m["bias"])))
        best = sorted((i for i in protected if real[i]), key=lambda i: order[i])[:2]
        return float(p), [docs[i] for i in best]

    def limit(self, parts, arabic):
        m = self.fitted["arabic" if arabic else "english"]
        alarms = float(np.mean(np.array(m["harmless"]) > m[self.threshold]))
        return m[self.threshold] if parts <= 1 else float(np.quantile(m["harmless"], (1 - alarms) ** (1 / parts)))

    def check(self, text, readers):
        parts = pieces(text)
        results = []
        for part in parts:
            p, docs = self.score(part, readers)
            results.append((p - self.limit(len(parts), is_arabic(part)), p, part, docs))
        over = sorted((r for r in results if r[0] > 0), key=lambda r: -r[0])
        matches = {}
        for _, p, part, docs in over:
            if docs and docs[0].id not in matches:
                matches[docs[0].id] = dict(id=docs[0].id, source=docs[0].source, level=docs[0].level, score=round(p, 3), part=part)
        unreadable = next((p for p in parts if not can_read(p)), None)
        return dict(held=bool(over), unreadable=unreadable, score=round(max((r[1] for r in results), default=0.0), 3), matches=list(matches.values()))
