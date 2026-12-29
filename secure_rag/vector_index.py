import chromadb
from chromadb.config import Settings

from secure_rag import config
from secure_rag.leak_check.text_processing import passages

LABELS = ("source", "uploaded_by", "uploaded_at", "trust", "status", "level")


class VectorIndex:
    def __init__(self, embed):
        self.embed = embed
        client = chromadb.PersistentClient(
            path=str(config.VECTOR_INDEX), settings=Settings(anonymized_telemetry=False)
        )
        self.collection = client.get_or_create_collection(
            "approved", metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def add(self, record: dict) -> None:
        self.remove(record["id"])
        parts = passages(record["text"].split("\n"))
        labels = {name: record[name] for name in LABELS} | {"document_id": record["id"]}
        self.collection.add(
            ids=[f"{record['id']}:{i}" for i in range(len(parts))],
            documents=parts,
            embeddings=self.embed(parts, "passage: ").tolist(),
            metadatas=[labels] * len(parts),
        )

    def remove(self, document_id: str) -> None:
        self.collection.delete(where={"document_id": document_id})

    def search(self, question: str, levels: tuple[str, ...], count: int) -> list[dict]:
        found = self.collection.query(
            query_embeddings=self.embed([question], "query: ").tolist(),
            n_results=count,
            where={"level": {"$in": list(levels)}},
        )
        pairs = zip(found["documents"][0], found["metadatas"][0], strict=True)
        return [labels | {"text": text} for text, labels in pairs]
