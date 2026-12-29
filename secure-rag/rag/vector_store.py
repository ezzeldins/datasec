import chromadb
from chromadb.config import Settings

import config
from ingestion.text_chunker import passages


class VectorStore:
    def __init__(self, embed, path=None):
        self.embed = embed
        client = chromadb.PersistentClient(path=str(path or config.CHROMA), settings=Settings(anonymized_telemetry=False))
        self.table = client.get_or_create_collection("approved", metadata={"hnsw:space": "cosine"}, embedding_function=None)

    def add(self, doc):
        if doc["status"] != config.APPROVED:
            raise ValueError("Only approved documents can be indexed.")
        self.remove(doc["id"])
        parts = passages(doc["text"].split("\n"), config.CHUNK_WORDS)
        labels = {k: doc[k] for k in ("source", "uploaded_by", "uploaded_at", "trust", "status", "level")}
        self.table.add(ids=[f"{doc['id']}:{i}" for i in range(len(parts))], documents=parts,
                       embeddings=self.embed(parts, "passage: ").tolist(), metadatas=[dict(labels, document_id=doc["id"])] * len(parts))

    def remove(self, doc_id):
        self.table.delete(where={"document_id": doc_id})

    def search(self, question, levels, k):
        found = self.table.query(query_embeddings=self.embed([question], "query: ").tolist(), n_results=k,
                                 where={"level": {"$in": list(levels)}})
        return [dict(m, text=t, distance=d) for t, m, d in
                zip(found["documents"][0], found["metadatas"][0], found["distances"][0])]
