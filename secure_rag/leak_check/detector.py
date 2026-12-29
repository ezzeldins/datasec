import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from secure_rag.config import LEVELS, LIMIT, WEIGHTS
from secure_rag.leak_check.classifier import Classifier
from secure_rag.leak_check.features import (
    FINETUNED_DESIGN,
    WordTables,
    closest,
    compare_meaning,
    features,
    prepare,
)
from secure_rag.leak_check.near_copy import key_words
from secure_rag.leak_check.number_hiding import hide_numbers_and_amounts
from secure_rag.leak_check.text_processing import is_arabic, is_readable, pieces

NAME_WORDS, NEW_WORDS_IN_NAME = 6, 4
NEIGHBOUR_CLOSENESS, MOST_NEIGHBOURS = 0.8, 20


@dataclass(frozen=True)
class Verdict:
    matches: list[dict]
    unreadable: str | None


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def hidden_paragraphs(record: dict) -> list[str]:
    paragraphs = [record["source"], *record["text"].split("\n")]
    return [hide_numbers_and_amounts(paragraph) for paragraph in paragraphs if paragraph.strip()]


def name_as_piece(name: str, text: str) -> list[str]:
    title = re.sub(r"[\W_]+", " ", name.rsplit(".", 1)[0]).strip()
    adds = key_words(title) - key_words(text)
    long_enough = len(title.split()) >= NAME_WORDS and len(adds) >= NEW_WORDS_IN_NAME
    return [title] if long_enough else []


class LeakDetector:
    def __init__(self, embed, rerank, translate, weights: Path = WEIGHTS):
        self.embed, self.rerank = embed, rerank
        self.translate = lru_cache(maxsize=256)(lambda text: translate([text])[0])
        self.classifiers = {
            language: Classifier.from_json(saved)
            for language, saved in read_json(weights / "classifier.json").items()
        }
        background = {
            d["id"]: hidden_paragraphs(d) for d in read_json(weights / "background_documents.json")
        }
        self.background = prepare(background, embed)
        self.documents, self.records = {}, {}
        self.word_tables = None

    def add(self, record: dict) -> None:
        [document] = prepare({record["id"]: hidden_paragraphs(record)}, self.embed)
        self.documents[record["id"]] = document
        self.records[record["id"]] = {name: record[name] for name in ("id", "source", "level")}
        self.word_tables = None

    def remove(self, document_id: str) -> None:
        if document_id in self.documents:
            del self.documents[document_id], self.records[document_id]
            self.word_tables = None

    def in_english(self, text: str) -> str:
        hidden = hide_numbers_and_amounts(text)
        return hide_numbers_and_amounts(self.translate(hidden)) if is_arabic(text) else hidden

    def fingerprint(self, text: str, name: str = "") -> list[frozenset[str]]:
        return [key_words(self.in_english(p)) for p in [*pieces(text), *name_as_piece(name, text)]]

    def is_above(self, document_id: str, readers: str) -> bool:
        record = self.records.get(document_id)
        return bool(record) and LEVELS.index(record["level"]) > LEVELS.index(readers)

    def score(self, text: str, readers: str, skip: str | None = None) -> tuple[float, str | None]:
        library = [*self.documents.values(), *self.background]
        if self.word_tables is None:
            self.word_tables = WordTables([d.text for d in library])
        kept = np.array([i for i, d in enumerate(library) if d.id != skip])
        secret = np.array([self.is_above(library[i].id, readers) for i in kept])
        if not secret.any():
            return 0.0, None

        protected = secret.copy()
        missing = max(0, FINETUNED_DESIGN.protected - secret.sum())
        first_background = len(kept) - len(self.background)
        protected[first_background : first_background + missing] = True

        upload = self.in_english(text)
        similarity, best = compare_meaning(self.embed([upload], "query: "), library)
        similarity |= self.word_tables.compare([upload])
        similarity = {name: scores[:, kept] for name, scores in similarity.items()}

        near = np.concatenate(closest(similarity, protected, FINETUNED_DESIGN), axis=1)[0]
        pairs = [
            (upload, library[i].passages[passage])
            for i in kept[near]
            for passage in (0, best[0, i])
        ]
        reranked = np.full((1, len(kept)), np.nan)
        reranked[0, near] = self.rerank(pairs).reshape(-1, 2).max(axis=1)

        found = features(similarity, reranked, protected, FINETUNED_DESIGN)
        score = self.classifier_for(text)(found)[0]
        source = max(near[secret[near]], key=lambda i: reranked[0, i])
        return float(score), library[kept[source]].id

    def classifier_for(self, text: str) -> Classifier:
        return self.classifiers["arabic" if is_arabic(text) else "english"]

    def check(self, text: str, readers: str, name: str = "") -> Verdict:
        parts = pieces(text)
        unreadable = next((part for part in parts if not is_readable(part)), None)
        parts += name_as_piece(name, text)
        over_limit = []
        for part in parts:
            score, source = self.score(part, readers)
            excess = score - self.classifier_for(part).limit(LIMIT, len(parts))
            if excess > 0:
                match = self.records[source] | {"score": round(score, 3), "part": part}
                over_limit.append((excess, match))
        matches = {}
        for _, match in sorted(over_limit, key=lambda found: -found[0]):
            matches.setdefault(match["id"], match)
        return Verdict(list(matches.values()), unreadable)

    def older_copies(self, document_id: str) -> list[str]:
        new, nearest = self.documents[document_id], []
        for older in self.documents.values():
            closeness = (older.vectors @ new.vectors.T).max(axis=1)
            readers = self.records[older.id]["level"]
            if closeness.max() >= NEIGHBOUR_CLOSENESS and self.is_above(document_id, readers):
                nearest.append((closeness.max(), older, older.passages[closeness.argmax()]))
        nearest.sort(key=lambda found: -found[0])
        copies = []
        for _, older, passage in nearest[:MOST_NEIGHBOURS]:
            record = self.records[older.id]
            text = passage.removeprefix(hide_numbers_and_amounts(record["source"])).strip()
            score, source = self.score(text, record["level"], skip=older.id)
            limit = self.classifier_for(text).limit(LIMIT, len(older.passages))
            if score > limit and source == document_id:
                copies.append(older.id)
        return copies
