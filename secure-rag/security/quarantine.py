from config import APPROVED, PENDING, QUARANTINED


def decide(injection_reasons, leak):
    if injection_reasons:
        return QUARANTINED, [f"Prompt injection: {r}" for r in injection_reasons]
    if leak and leak["held"]:
        return PENDING, [f"Looks like a rewritten copy of a {m['level']} document: {m['source']}" for m in leak["matches"]]
    if leak and leak["unreadable"]:
        return PENDING, [f"The check can't read this part (a list, a table, or a language such as Arabizi): {leak['unreadable'][:200]}"]
    return APPROVED, []
