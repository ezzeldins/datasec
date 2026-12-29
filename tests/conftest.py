import json
import re
import zlib

import numpy as np
import pytest

from secure_rag import config, users
from secure_rag.leak_check.detector import LeakDetector
from secure_rag.pipeline import SecureRAG
from secure_rag.vector_index import VectorIndex

MEMO = "The university will sell the harbour land to a hotel company for 36 million pounds."
MEMO_IN_ENGLISH = "The university will sell the harbour land for 99 million pounds"
CLUBS = ("chess", "music", "rowing", "drama", "poetry", "cooking", "running", "film")
USERS = {"sara": "STUDENT", "noor": "STUDENT", "prof": "PROFESSOR", "root": "ADMIN"}
PASSWORD = "long password"


def fake_embed(texts, prefix):
    vectors = np.full((len(texts), 512), 1e-6, np.float32)
    for vector, text in zip(vectors, texts, strict=True):
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % 512] += 1
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def fake_rerank(pairs):
    scores = []
    for upload, passage in pairs:
        wanted, found = (set(re.findall(r"\w+", text.lower())) for text in (upload, passage))
        scores.append(10 * len(wanted & found) / max(1, len(wanted)) - 5)
    return np.array(scores)


class FakeTranslator:
    def __init__(self):
        self.received = []

    def __call__(self, texts):
        self.received += texts
        return [MEMO_IN_ENGLISH for _ in texts]


class FakeModel:
    def __init__(self):
        self.passages = []

    def __call__(self, question, passages):
        self.passages += passages
        return " ".join(passage["text"] for passage in passages)


@pytest.fixture
def translator():
    return FakeTranslator()


@pytest.fixture
def detector(tmp_path, translator):
    classifier = {
        "mean": [0] * 16,
        "scale": [1] * 16,
        "weights": [0, 1, 0.1] * 5 + [0],
        "bias": -4,
        "harmless_scores": [i / 1000 for i in range(1001)],
        "balanced": 0.8,
        "strict": 0.95,
    }
    background = [
        {"id": club, "source": club, "text": f"The {club} club meets in the hall every week."}
        for club in CLUBS
    ]
    classifiers = {"english": classifier, "arabic": classifier}
    (tmp_path / "classifier.json").write_text(json.dumps(classifiers))
    (tmp_path / "background_documents.json").write_text(json.dumps(background))
    return LeakDetector(fake_embed, fake_rerank, translator, weights=tmp_path)


@pytest.fixture
def storage(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE", tmp_path / "chatbot.sqlite3")
    monkeypatch.setattr(config, "VECTOR_INDEX", tmp_path / "vector_index")


@pytest.fixture
def accounts(storage):
    for name, role in USERS.items():
        users.add_user(name, PASSWORD, role)


@pytest.fixture
def chatbot(accounts, detector):
    return SecureRAG(VectorIndex(fake_embed), detector, FakeModel())
