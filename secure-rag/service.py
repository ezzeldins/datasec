import json
from threading import Lock

import config
from database.models import log
from ingestion import document_loader, provenance
from rag.generation import ask_model
from rag.retrieval import retrieve
from security import quarantine, scanner
from security.access_control import NotAllowed, current_role, require_admin
from security.labeling import check_level, trust_of

RECEIVED = "Thanks, your file was received. It will appear in search if it is approved."
NOTHING = "I can't find that in the documents you can read."
BLOCKED = "I can't share that answer. An admin can review it."


class Service:
    def __init__(self, store, detector, ask=ask_model):
        self.store, self.detector, self.ask_model, self.lock = store, detector, ask, Lock()
        for doc in provenance.find(config.APPROVED):
            detector.add(doc)

    def upload(self, user, name, raw, level):
        role = current_role(user)
        check_level(role, level)
        text = document_loader.read(name, raw)
        found = scanner.scan(f"{name}\n{text}")
        with self.lock:
            if role != "ADMIN" and provenance.uploads_today(user) >= config.UPLOADS_PER_DAY:
                log(user, "upload limit", name)
                raise NotAllowed("You have reached today's upload limit.")
            leak = None if found else self.detector.check(text, readers=level)
            status, reasons = quarantine.decide(found, leak)
            doc = provenance.save(name, user, raw, trust_of(role), status, level, text, reasons)
            log(user, f"upload {status}", json.dumps(dict(document=doc, source=name, level=level, reasons=reasons,
                                                          score=leak and leak["score"]), ensure_ascii=False))
            if status == config.APPROVED:
                self._index(doc)
        return doc, RECEIVED

    def ask(self, user, question):
        role = current_role(user)
        with self.lock:
            chunks = retrieve(self.store, user, question)
        if not chunks:
            return NOTHING, []
        answer = self.ask_model(question, chunks)
        with self.lock:
            leak = self.detector.check(answer, readers=role)
        if leak["held"]:
            log(user, "answer BLOCKED", json.dumps(dict(question=question, matches=leak["matches"]), ensure_ascii=False))
            return BLOCKED, []
        log(user, "answer", json.dumps(dict(question=question, sources=sorted({c["document_id"] for c in chunks})), ensure_ascii=False))
        return answer, chunks

    def review(self, admin, doc_id, status=None, level=None):
        require_admin(admin)
        if status not in (None, config.APPROVED, config.REJECTED, config.QUARANTINED) or level not in (None, *config.LEVELS):
            raise ValueError("Unknown status or level.")
        with self.lock:
            provenance.update(doc_id, status, level)
            log(admin, "review", json.dumps(dict(document=doc_id, status=status, level=level)))
            self.store.remove(doc_id)
            self.detector.remove(doc_id)
            if provenance.get(doc_id)["status"] == config.APPROVED:
                self._index(doc_id)

    def _index(self, doc_id):
        doc = provenance.get(doc_id)
        self.store.add(doc)
        self.detector.add(doc)
