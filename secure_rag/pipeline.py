import json
from threading import Lock

from secure_rag import (
    access_control,
    chat_model,
    config,
    file_reader,
    injection_scanner,
    provenance,
)
from secure_rag.config import APPROVED, PENDING, QUARANTINED, REJECTED
from secure_rag.database import log
from secure_rag.leak_check.near_copy import is_near_copy

RECEIVED = "Thanks, your file was received. It will appear in search if it is approved."
BLOCKED = "I can't share that answer. An admin can review it."


def to_json(**details) -> str:
    return json.dumps(details, ensure_ascii=False)


class SecureRAG:
    def __init__(self, index, detector, ask_model=chat_model.ask_model):
        self.index, self.detector, self.ask_model = index, detector, ask_model
        self.lock = Lock()
        for record in provenance.find(APPROVED):
            detector.add(record)

    def upload(self, user: str, name: str, raw: bytes, level: str) -> tuple[str, str]:
        role = access_control.role_of(user)
        access_control.check_level(role, level)
        text = file_reader.read(name, raw)
        with self.lock:
            if role != "ADMIN" and provenance.uploads_today(user) >= config.UPLOADS_PER_DAY:
                log(user, "upload limit", name)
                raise access_control.NotAllowed("You have reached today's upload limit.")
            status, reasons, fingerprint = self._screen(user, role, name, text, level)
            document_id = provenance.save(
                source=name,
                user=user,
                raw=raw,
                trust=access_control.trust_of(role),
                status=status,
                level=level,
                text=text,
                reasons=reasons,
                fingerprint=fingerprint,
            )
            details = to_json(document=document_id, source=name, level=level, reasons=reasons)
            log(user, f"upload {status}", details)
            if status == APPROVED:
                self._publish(document_id)
        return document_id, RECEIVED

    def ask(self, user: str, question: str) -> tuple[str, list[dict]]:
        role = access_control.role_of(user)
        with self.lock:
            passages = self._find_passages(role, question)
        if not passages:
            return chat_model.NO_ANSWER, []
        answer = self.ask_model(question, passages)
        with self.lock:
            verdict = self.detector.check(answer, readers=role)
        if verdict.matches:
            log(user, "answer BLOCKED", to_json(question=question, matches=verdict.matches))
            return BLOCKED, []
        sources = sorted({passage["document_id"] for passage in passages})
        log(user, "answer", to_json(question=question, sources=sources))
        return answer, passages

    def approve(self, admin: str, document_id: str, level: str) -> None:
        self._review(admin, document_id, APPROVED, level)

    def reject(self, admin: str, document_id: str) -> None:
        self._review(admin, document_id, REJECTED)

    def _screen(self, user, role, name, text, level):
        injections = injection_scanner.scan(f"{name}\n{text}")
        if injections:
            return QUARANTINED, [f"Prompt injection: {reason}" for reason in injections], []
        verdict = self.detector.check(text, readers=level, name=name)
        fingerprint = self.detector.fingerprint(text, name)
        reasons = [
            f"Looks like a rewritten copy of a {match['level']} document: {match['source']}"
            for match in verdict.matches
        ]
        if verdict.unreadable:
            reasons.append(
                "The check can't read this part (a list, a table, or a language such as "
                f"Arabizi): {verdict.unreadable[:200]}"
            )
        earlier = None if role == "ADMIN" else self._near_copy(user, fingerprint)
        if earlier:
            reasons.append(
                f"Almost the same as an earlier upload by {earlier['uploaded_by']}: "
                f"{earlier['source']}"
            )
        return PENDING if reasons else APPROVED, reasons, fingerprint

    def _near_copy(self, user, fingerprint):
        for earlier in provenance.fingerprints():
            same_person = earlier["uploaded_by"] == user
            limit = config.SAME_PERSON_OVERLAP if same_person else config.OTHER_PEOPLE_OVERLAP
            if is_near_copy(fingerprint, earlier["fingerprint"], limit):
                return earlier
        return None

    def _find_passages(self, role, question):
        readable = access_control.readable_levels(role)
        allowed = []
        for passage in self.index.search(question, readable, 3 * config.PASSAGES_PER_ANSWER):
            record = provenance.get(passage["document_id"])
            if record and record["status"] == APPROVED and record["level"] in readable:
                labels = {name: record[name] for name in ("source", "level", "trust")}
                allowed.append(passage | labels)
        return allowed[: config.PASSAGES_PER_ANSWER]

    def _review(self, admin, document_id, status, level=None):
        access_control.require_admin(admin)
        with self.lock:
            record = provenance.get(document_id)
            level = level or record["level"]
            provenance.update(document_id, status, level, record["reasons"])
            log(admin, "review", to_json(document=document_id, status=status, level=level))
            if status == APPROVED:
                self._publish(document_id)
            else:
                self._unpublish(document_id)

    def _publish(self, document_id):
        new = provenance.get(document_id)
        self.index.add(new)
        self.detector.add(new)
        for older_id in self.detector.older_copies(document_id):
            self._withdraw(provenance.get(older_id), new)

    def _unpublish(self, document_id):
        self.index.remove(document_id)
        self.detector.remove(document_id)

    def _withdraw(self, older, new):
        reason = (
            f"Looks like a rewritten copy of a {new['level']} document "
            f"that was added later: {new['source']}"
        )
        provenance.update(older["id"], PENDING, older["level"], [reason])
        self._unpublish(older["id"])
        details = to_json(document=older["id"], source=older["source"], reasons=[reason])
        log("system", f"withdrawn {PENDING}", details)
