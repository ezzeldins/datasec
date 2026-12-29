import secrets
import sys

from common.dataset import ROOT, load_documents
from secure_rag import provenance, users
from secure_rag.config import APPROVED, PENDING
from secure_rag.leak_check.detector import LeakDetector
from secure_rag.leak_check.models import load_models
from secure_rag.pipeline import SecureRAG
from secure_rag.vector_index import VectorIndex

ACCOUNTS = {"admin": "ADMIN", "professor": "PROFESSOR", "student": "STUDENT"}
CHAPTER, DOCUMENTS = "Saudi Arabia", 40
TRY_THESE = {"leak of a protected document": 0, "another leak": 4, "harmless summary": 60}


def main() -> None:
    if users.all_users():
        sys.exit("The app already has accounts, so nothing was changed.")
    for name, role in ACCOUNTS.items():
        password = secrets.token_urlsafe(9)
        users.add_user(name, password, role)
        print(f"{name:<10} password: {password}")

    embed, rerank, translate = load_models()
    chatbot = SecureRAG(VectorIndex(embed), LeakDetector(embed, rerank, translate))
    records = [
        record
        for record in load_documents("pretrained_test")
        if CHAPTER in record["chapter"] and record["marking"] != "Unclassified"
    ]
    for i, record in enumerate(records[:DOCUMENTS]):
        text = "\n\n".join([record["title"], *record["text"]])
        level = "STUDENT" if i % 4 == 3 else "PROFESSOR"
        chatbot.upload("admin", f"{record['title'][:150]}.txt", text.encode(), level)
    ready, waiting = len(provenance.find(APPROVED)), len(provenance.find(PENDING))
    print(f"{ready} documents are ready, {waiting} wait for a review")

    folder = ROOT / "demo_uploads"
    folder.mkdir(exist_ok=True)
    for name, i in TRY_THESE.items():
        (folder / f"{name}.txt").write_text(records[i]["summary"], encoding="utf-8")
    print(f"Sign in as the student and upload the files in {folder}")


if __name__ == "__main__":
    main()
