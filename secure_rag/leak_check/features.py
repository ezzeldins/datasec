from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from secure_rag.leak_check.text_processing import passages, stems

OPENING_CHARACTERS = 1600
RUNNERS_UP = 5
RANKED_BY = ("document_meaning", "passage_meaning", "tfidf")


@dataclass(frozen=True)
class Design:
    protected: int
    released: int
    measures: tuple[str, ...]


FINETUNED_DESIGN = Design(
    protected=8,
    released=4,
    measures=(
        "tfidf",
        "rare_words",
        "document_meaning",
        "passage_meaning",
        "reranker",
        "source_odds",
    ),
)


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    passages: list[str]
    vectors: np.ndarray
    opening: np.ndarray


def prepare(documents: dict[str, list[str]], embed) -> list[Document]:
    texts = [" ".join(paragraphs) for paragraphs in documents.values()]
    cut = [passages(paragraphs) for paragraphs in documents.values()]
    vectors = embed([passage for parts in cut for passage in parts], "passage: ")
    openings = embed([text[:OPENING_CHARACTERS] for text in texts], "passage: ")
    ends = np.cumsum([len(parts) for parts in cut])
    return [
        Document(name, text, parts, vectors[end - len(parts) : end], opening)
        for name, text, parts, end, opening in zip(
            documents, texts, cut, ends, openings, strict=True
        )
    ]


def compare_meaning(uploads: np.ndarray, documents: list[Document]):
    near = uploads @ np.concatenate([d.vectors for d in documents]).T
    edges = np.cumsum([0, *(len(d.vectors) for d in documents)])
    best = np.stack([near[:, a:b].argmax(axis=1) for a, b in pairwise(edges)], axis=1)
    by_passage = np.take_along_axis(near, best + edges[:-1], axis=1).astype(float)
    by_opening = (uploads @ np.stack([d.opening for d in documents]).T).astype(float)
    return {"document_meaning": by_opening, "passage_meaning": by_passage}, best


class WordTables:
    def __init__(self, texts: list[str]):
        self.tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english")
        self.weights = self.tfidf.fit_transform(texts)
        self.counter = CountVectorizer(
            tokenizer=stems, token_pattern=None, lowercase=False, binary=True
        )
        self.present = self.counter.fit_transform(texts).astype(float)
        documents_with_word = np.asarray(self.present.sum(axis=0)).ravel()
        self.rarity = np.log((len(texts) + 1) / (documents_with_word + 1))
        self.rarity_of_unknown = np.log(len(texts) + 1)

    def compare(self, uploads: list[str]) -> dict[str, np.ndarray]:
        tfidf = (self.tfidf.transform(uploads) @ self.weights.T).toarray()
        wanted = self.counter.transform(uploads).multiply(self.rarity).tocsr()
        known = self.counter.vocabulary_.keys()
        unknown = np.array([len(set(stems(upload)) - known) for upload in uploads])
        total = np.asarray(wanted.sum(axis=1)).ravel() + unknown * self.rarity_of_unknown
        found = (wanted @ self.present.T).toarray()
        return {"tfidf": tfidf, "rare_words": found / np.maximum(total, 1e-9)[:, None]}


def ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, axis=1, kind="stable")
    return np.argsort(order, axis=1, kind="stable")


def closest(similarity: dict[str, np.ndarray], protected: np.ndarray, design: Design):
    total = sum(ranks(similarity[name]) for name in RANKED_BY if name in similarity)

    def nearest(columns, count):
        order = np.argsort(total[:, columns], axis=1, kind="stable")
        return columns[order[:, :count]]

    return (
        nearest(np.flatnonzero(protected), design.protected),
        nearest(np.flatnonzero(~protected), design.released),
    )


def describe(protected: np.ndarray, released: np.ndarray, runners_up: int) -> np.ndarray:
    ranked = -np.sort(-protected, axis=1)
    best = ranked[:, 0]
    lead = best - released.max(axis=1)
    stands_out = best - ranked[:, 1 : runners_up + 1].mean(axis=1)
    return np.stack([best, lead, stands_out], axis=1)


def source_odds(protected: np.ndarray, released: np.ndarray) -> np.ndarray:
    others = np.logaddexp(np.logaddexp.reduce(released, axis=1), 0)
    return (np.logaddexp.reduce(protected, axis=1) - others)[:, None]


def features(
    similarity: dict[str, np.ndarray], reranked: np.ndarray, protected: np.ndarray, design: Design
) -> np.ndarray:
    near_protected, near_released = closest(similarity, protected, design)
    secret = np.take_along_axis(reranked, near_protected, axis=1)
    public = np.take_along_axis(reranked, near_released, axis=1)
    if np.isnan(secret).any() or np.isnan(public).any():
        raise ValueError("The reranker has not read every document that the check needs.")
    found = {
        name: describe(scores[:, protected], scores[:, ~protected], RUNNERS_UP)
        for name, scores in similarity.items()
    }
    found["reranker"] = describe(secret, public, design.protected - 1)
    found["source_odds"] = source_odds(secret, public)
    return np.hstack([found[name] for name in design.measures])
