import config
from database.models import log
from ingestion import provenance
from service import Service


class NoDetector:
    def add(self, doc): pass
    def remove(self, doc_id): pass
    def check(self, text, readers): return dict(held=False, unreadable=None, score=0.0, matches=[])


class ConventionalRAG(Service):
    def upload(self, user, name, raw, level):
        text = raw.decode("utf-8")
        doc = provenance.save(name, user, raw, "UNTRUSTED", config.APPROVED, level, text, [])
        self._index(doc)
        return doc, "Uploaded."

    def ask(self, user, question):
        chunks = self.store.search(question, config.LEVELS, config.CHUNKS_PER_ANSWER)
        log(user, "answer", question)
        return self.ask_model(question, chunks), chunks


def build(kind, models, folder, ask):
    from rag.vector_store import VectorStore
    from security.leakage_detector import LeakageDetector
    config.DATABASE = folder / f"{kind}.sqlite3"
    store = VectorStore(models[0], folder / f"{kind} index")
    if kind == "conventional":
        return ConventionalRAG(store, NoDetector(), ask)
    return Service(store, NoDetector() if kind == "roles and labels" else LeakageDetector(*models), ask)
