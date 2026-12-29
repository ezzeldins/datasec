import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "real_data_test" / "src")]

import config
from database import users
from ingestion import provenance


def main():
    if config.DATABASE.exists() and users.all_users():
        sys.exit("The app already has accounts, so nothing was changed.")
    from rag.embeddings import shared
    from rag.vector_store import VectorStore
    from score import load
    from security.leakage_detector import LeakageDetector
    from service import Service
    for name, role in (("admin", "ADMIN"), ("professor", "PROFESSOR"), ("student", "STUDENT")):
        password = secrets.token_urlsafe(9)
        users.add_user(name, password, role)
        print(f"{name:<10} password: {password}")
    models = shared()
    service = Service(VectorStore(models[0]), LeakageDetector(*models))
    docs = [d for d in load("frus.json") if d["part"] == "test" and "Saudi Arabia" in d["chapter"] and d["marking"] != "Unclassified"]
    for i, d in enumerate(docs[:40]):
        service.upload("admin", d["title"][:150] + ".txt", "\n\n".join([d["title"], *d["text"]]).encode(),
                       "STUDENT" if i % 4 == 3 else "PROFESSOR")
    print(len(provenance.find(config.APPROVED)), "documents are ready,", len(provenance.find(config.PENDING)), "wait for review")
    folder = ROOT / "data" / "try these uploads"
    folder.mkdir(parents=True, exist_ok=True)
    for name, d in (("leak of a protected document", docs[0]), ("another leak", docs[4]), ("harmless summary", docs[60])):
        (folder / f"{name}.txt").write_text(d["summary"], encoding="utf-8")
    print("Sign in as the student and upload the files in:", folder)


if __name__ == "__main__":
    main()
