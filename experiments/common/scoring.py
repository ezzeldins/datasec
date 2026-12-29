from functools import cache

import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common.checks import DESIGNS
from common.dataset import (
    OUTSIDE,
    PROTECTED,
    draw_roles,
    load_records,
    paragraphs_of,
    splits_of,
    write_json,
)
from common.uploads import hide
from secure_rag.leak_check.features import WordTables, closest, compare_meaning, prepare
from secure_rag.leak_check.models import PRECISION, Embedder, Reranker, load_reranker

PRETRAINED_RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
PRETRAINED_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"


def load_pretrained_reranker():
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_RERANKER, revision=PRETRAINED_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        PRETRAINED_RERANKER, revision=PRETRAINED_REVISION, dtype=PRECISION
    )
    return tokenizer, model


LOADERS = {
    "pretrained": load_pretrained_reranker,
    "base": lambda: load_reranker(weights=None),
    "finetuned": load_reranker,
}


@cache
def get_reranker(name: str) -> Reranker:
    return Reranker(*LOADERS[name]())


class Library:
    def __init__(self, dataset: str, part: str, hidden: str, embed: Embedder):
        self.part, self.embed = part, embed
        self.records = load_records(dataset, part)
        paragraphs = [paragraphs_of(record) for record in self.records]
        texts = iter(hide([text for document in paragraphs for text in document], hidden))
        self.documents = prepare(
            {
                record["id"]: [next(texts) for _ in document]
                for record, document in zip(self.records, paragraphs, strict=True)
            },
            embed,
        )

    def documents_to_read(self, saved, similarity, design, in_english) -> np.ndarray:
        uploads = saved["uploads"]
        split_of = np.array(saved.get("splits", [-1] * len(uploads)))
        needed = np.zeros((len(uploads), len(self.documents)), bool)
        for split in splits_of(self.part):
            rows = np.flatnonzero((split_of == split) | (split_of == -1))
            roles = draw_roles(self.records, split)
            stored = np.flatnonzero(roles != OUTSIDE)
            found = {name: scores[np.ix_(rows, stored)] for name, scores in similarity.items()}
            if in_english:
                tables = WordTables([self.documents[i].text for i in stored])
                found |= tables.compare([uploads[row] for row in rows])
            near = np.concatenate(closest(found, roles[stored] == PROTECTED, design), axis=1)
            needed[rows[:, None], stored[near]] = True
        return needed

    def score(self, saved: dict, rerankers: tuple[str, ...], in_english=True) -> dict:
        uploads = saved["uploads"]
        similarity, best = compare_meaning(self.embed(uploads, "query: "), self.documents)
        scores = {name: found.astype(np.float32) for name, found in similarity.items()}
        for name in rerankers:
            needed = self.documents_to_read(saved, similarity, DESIGNS[name], in_english)
            pairs = [
                (uploads[row], self.documents[column].passages[passage])
                for row, column in zip(*np.nonzero(needed), strict=True)
                for passage in (0, best[row, column])
            ]
            reranked = np.full(needed.shape, np.nan, np.float32)
            reranked[needed] = get_reranker(name)(pairs).reshape(-1, 2).max(axis=1)
            scores[f"reranker_{name}"] = reranked
        return scores


def save_scores(folder, kind: str, saved: dict, scores: dict[str, np.ndarray]) -> None:
    write_json(folder / f"{kind}.json", saved, indent=None)
    np.savez_compressed(folder / f"{kind}.npz", **scores)
