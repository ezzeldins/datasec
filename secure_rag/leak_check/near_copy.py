from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from secure_rag.leak_check.text_processing import stem, words

LEAST_WORDS = 4


def key_words(text: str) -> frozenset[str]:
    return frozenset(
        stem(word) for word in words(text) if word not in ENGLISH_STOP_WORDS and word != "x"
    )


def overlap(new: frozenset[str], old: frozenset[str]) -> float:
    shorter = min(len(new), len(old))
    return len(new & old) / shorter if shorter >= LEAST_WORDS else 0.0


def is_near_copy(new: list[frozenset[str]], old: list[frozenset[str]], limit: float) -> bool:
    return any(a != b and overlap(a, b) >= limit for a in new for b in old)
