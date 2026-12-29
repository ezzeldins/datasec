import re
from functools import lru_cache

import numpy as np
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from roles import OUTSIDE, PROTECTED, RELEASED

READ = {PROTECTED: 4, RELEASED: 2}
stem = lru_cache(None)(PorterStemmer().stem)


def tokens(text):
    return [stem(w) for w in re.findall(r"[^\W_]+", text.lower())]


class WordMatch:
    def __init__(self, docs, uploads):
        self.docs, self.uploads = docs, uploads
        count = CountVectorizer(tokenizer=tokens, token_pattern=None, lowercase=False, binary=True)
        self.has = count.fit_transform(docs).astype(np.float64)
        self.wants = count.transform(uploads).astype(np.float64)
        self.unknown = np.array([len(set(tokens(u)) - count.vocabulary_.keys()) for u in uploads])

    def scores(self, stored):
        shape = (len(self.uploads), len(self.docs))
        cosine, share = np.full(shape, np.nan), np.full(shape, np.nan)
        tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english")
        table = tfidf.fit_transform([d for d, s in zip(self.docs, stored) if s])
        cosine[:, stored] = (tfidf.transform(self.uploads) @ table.T).toarray()
        rare = np.log((stored.sum() + 1) / (np.asarray(self.has[stored].sum(0)).ravel() + 1))
        w = self.wants.multiply(rare).tocsr()
        total = np.asarray(w.sum(1)).ravel() + self.unknown * np.log(stored.sum() + 1)
        share[:, stored] = (w @ self.has[stored].T).toarray() / np.maximum(total, 1e-9)[:, None]
        return dict(cosine=cosine, share=share)


def all_scores(raw, match, role):
    return {k: raw[k] for k in ("whole", "passage")} | (match.scores(role != OUTSIDE) if match else {})


def closest(scores, role):
    place = 0
    for k in ("whole", "passage", "cosine"):
        if k in scores:
            inside = np.where(role == OUTSIDE, -np.inf, scores[k])
            place = place + np.argsort(np.argsort(-inside, axis=1, kind="stable"), axis=1, kind="stable")
    out = {}
    for kind, k in READ.items():
        cols = np.where(role == kind)[0]
        out[kind] = cols[np.argsort(place[:, cols], axis=1, kind="stable")[:, :k]]
    return out


def three(m, role):
    high = -np.partition(-m[:, role == PROTECTED], range(6), axis=1)[:, :6]
    low = m[:, role == RELEASED].max(1)
    return np.stack([high[:, 0], high[:, 0] - low, high[:, 0] - high[:, 1:].mean(1)], 1)


def features(raw, match, role):
    scores = all_scores(raw, match, role)
    read = {kind: np.take_along_axis(raw["reread"], docs, 1) for kind, docs in closest(scores, role).items()}
    high = -np.sort(-read[PROTECTED], axis=1)
    if np.isnan(high).any() or np.isnan(read[RELEASED]).any():
        raise ValueError("The reranker has not read a document that the check needs. Run score.py again.")
    out = {k: three(m, role) for k, m in scores.items()}
    out["reread"] = np.stack([high[:, 0], high[:, 0] - read[RELEASED].max(1), high[:, 0] - high[:, 1:].mean(1)], 1)
    return out
