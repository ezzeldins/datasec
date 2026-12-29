import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


def fake_embed(texts, prefix):
    out = np.zeros((len(texts), 512), np.float32)
    for row, text in zip(out, texts):
        for w in re.findall(r"\w+", text.lower()):
            row[zlib.crc32(w.encode()) % 512] += 1
        row += 1e-6
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def fake_rerank(pairs):
    words = lambda t: set(re.findall(r"\w+", t.lower()))
    return np.array([10 * len(words(a) & words(b)) / max(1, len(words(a))) - 5 for a, b in pairs], np.float32)


class FakeDetector:
    def __init__(self):
        self.docs = {}

    def add(self, doc):
        self.docs[doc["id"]] = doc

    def remove(self, doc_id):
        self.docs.pop(doc_id, None)

    def check(self, text, readers):
        held = "zebra" in text.lower() and readers == "STUDENT"
        return dict(held=held, unreadable=None, score=float(held), matches=[dict(id="x", source="memo", level="PROFESSOR", score=1.0, part=text)] if held else [])


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE", tmp_path / "app.sqlite3")
    from database import users
    for name, role in (("sara", "STUDENT"), ("omar", "STUDENT"), ("prof", "PROFESSOR"), ("root", "ADMIN")):
        users.add_user(name, "long password", role)
    return tmp_path


@pytest.fixture
def service(data):
    from rag.vector_store import VectorStore
    from service import Service
    asked = []

    def model(question, chunks):
        asked.append((question, chunks))
        return " ".join(c["text"] for c in chunks)
    s = Service(VectorStore(fake_embed, data / "chroma"), FakeDetector(), model)
    s.asked = asked
    return s
