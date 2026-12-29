import config
from ingestion import provenance
from security.access_control import current_role, may_read, readable_levels


def retrieve(store, user, question, k=config.CHUNKS_PER_ANSWER):
    role, allowed, records = current_role(user), [], {}
    for chunk in store.search(question, readable_levels(role), 3 * k):
        doc = records.setdefault(chunk["document_id"], provenance.get(chunk["document_id"]))
        if doc and doc["status"] == config.APPROVED and may_read(role, doc["level"]):
            allowed.append(dict(chunk, level=doc["level"], trust=doc["trust"], source=doc["source"]))
    return allowed[:k]
