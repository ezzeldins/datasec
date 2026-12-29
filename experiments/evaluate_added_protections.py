import tempfile
from pathlib import Path

import numpy as np

from common.checks import finetuned_check, load_uploads
from common.dataset import (
    OUTSIDE,
    PROTECTED,
    RELEASED,
    RESULTS,
    draw_roles,
    load_documents,
    write_json,
)
from common.metrics import lead, summarize
from secure_rag import config, injection_scanner, provenance, users
from secure_rag.leak_check.detector import LeakDetector
from secure_rag.leak_check.models import load_models
from secure_rag.pipeline import SecureRAG
from secure_rag.vector_index import VectorIndex

SAMPLE, EARLY_UPLOADS = 200, 60
ALL_PARTS = (
    "pretrained_dev",
    "pretrained_test",
    "finetuned_train",
    "finetuned_dev",
    "finetuned_test",
)
CLEAN_NOTE = (
    "Lunch is served in the main hall every day and the menu is on the board near the door."
)


def draw_sample(members: np.ndarray, count: int) -> list[int]:
    rng = np.random.default_rng(0)
    return rng.permutation(np.flatnonzero(members))[:count].tolist()


def longer_hiding_list() -> dict:
    check = finetuned_check()
    before = load_uploads("finetuned_check", "finetuned_test", reranker="finetuned")
    after = load_uploads(
        "post_hoc", "finetuned_test", hidden="numbers_and_amounts", reranker="finetuned"
    )
    margins, reference = (check.margins(uploads, "balanced") for uploads in (after, before))
    change = lead(margins, reference, after.leaks, after.chapters)
    return summarize(margins, after.leaks, after.chapters) | {"change": change}


def halves(text: str) -> tuple[str, str]:
    words = text.split()
    middle = len(words) // 2
    return " ".join(words[:middle]), " ".join(words[middle:])


def file_names_and_halves(models, records: list[dict], roles: np.ndarray) -> dict:
    detector = LeakDetector(*models)
    for record, role in zip(records, roles, strict=True):
        if role != OUTSIDE:
            level = "PROFESSOR" if role == PROTECTED else "STUDENT"
            text = "\n".join(record["text"])
            detector.add(
                {"id": record["id"], "source": record["title"], "level": level, "text": text}
            )

    def is_held(text, name=""):
        return bool(detector.check(text, readers="STUDENT", name=name).matches)

    result, is_leak = {}, roles == PROTECTED
    for group, members in (("leaks", is_leak), ("harmless files", ~is_leak)):
        chosen = [records[i] for i in draw_sample(members, SAMPLE)]
        held = {
            "as they are": [is_held(r["summary"]) for r in chosen],
            "text only in the file name": [
                is_held(CLEAN_NOTE, f"{r['summary'][:200]}.txt") for r in chosen
            ],
            "with the document's title as file name": [
                is_held(r["summary"], f"{r['title']}.txt") for r in chosen
            ],
            "cut into two files": [any(map(is_held, halves(r["summary"]))) for r in chosen],
        }
        result[group] = {name: float(np.mean(found)) for name, found in held.items()}
    return result


def looking_back(models, records: list[dict], roles: np.ndarray) -> dict:
    secret = draw_sample(roles == PROTECTED, EARLY_UPLOADS)
    outside = draw_sample(roles == OUTSIDE, EARLY_UPLOADS)
    released = np.flatnonzero(roles == RELEASED).tolist()
    with tempfile.TemporaryDirectory() as folder:
        config.DATABASE = Path(folder) / "chatbot.sqlite3"
        config.VECTOR_INDEX = Path(folder) / "vector_index"
        users.add_user("admin", "long password", "ADMIN")
        chatbot = SecureRAG(VectorIndex(models[0]), LeakDetector(*models))

        def upload(name, text, level):
            return chatbot.upload("admin", f"{name}.txt", text.encode(), level)[0]

        def upload_document(i, level):
            text = "\n\n".join([records[i]["title"], *records[i]["text"]])
            return upload(f"document {i}", text, level)

        early = {
            "leaks": [upload(f"note {i}", records[i]["summary"], "STUDENT") for i in secret],
            "harmless": [upload(f"note {i}", records[i]["summary"], "STUDENT") for i in outside],
            "released": [upload_document(i, "STUDENT") for i in released],
        }
        for i in secret:
            upload_document(i, "PROFESSOR")
        back = {
            group: [provenance.get(i)["status"] == config.PENDING for i in uploaded]
            for group, uploaded in early.items()
        }
    return {group: {"yes": sum(found), "of": len(found)} for group, found in back.items()}


def scanner_false_alarms() -> dict:
    documents = [document for part in ALL_PARTS for document in load_documents(part)]
    held = [bool(injection_scanner.scan("\n".join(d["text"]))) for d in documents]
    return {"yes": sum(held), "of": len(held)}


def main() -> None:
    records, models = load_documents("finetuned_test"), load_models()
    roles = draw_roles(records, split=0)
    result = {
        "longer hiding list": longer_hiding_list(),
        "held uploads": file_names_and_halves(models, records, roles),
        "sent back when the original arrives": looking_back(models, records, roles),
        "real documents that the injection scanner holds": scanner_false_alarms(),
    }
    write_json(RESULTS / "added_protections.json", result)


if __name__ == "__main__":
    main()
