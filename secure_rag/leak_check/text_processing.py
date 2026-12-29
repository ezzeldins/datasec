import re
from collections.abc import Iterable
from functools import lru_cache

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

PASSAGE_WORDS = 110
PIECE_WORDS = 120
SHORT_LINE_WORDS = 15

ABBREVIATIONS = (
    "U.S U.K U.N U.S.S.R Mr Mrs Ms Dr Gen Col Lt Maj Capt Adm Amb Sen Rep Gov Jr Sr St No Nos vs "
    "Vol pp p.m a.m Jan Feb Aug Sept Oct Nov Dec"
).split()
NOT_ABBREVIATED = "".join(rf"(?<!\b{re.escape(word)}\.)" for word in ABBREVIATIONS)
SENTENCE_END = re.compile(NOT_ABBREVIATED + r"(?<!\b[A-Z]\.)(?<=[.!?؟])[\s”\"]+(?=[^\sa-z])|\n+")

stem = lru_cache(maxsize=None)(PorterStemmer().stem)


def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower())


def stems(text: str) -> list[str]:
    return [stem(word) for word in words(text)]


def count_words(parts: Iterable[str]) -> int:
    return sum(len(part.split()) for part in parts)


def sentences(text: str) -> list[str]:
    parts = SENTENCE_END.split(text.strip())
    return [part.strip() for part in parts if part.strip()]


def passages(paragraphs: Iterable[str], size: int = PASSAGE_WORDS) -> list[str]:
    units = [" ".join(s.split()[:size]) for p in paragraphs for s in sentences(p)]
    lengths = [len(unit.split()) for unit in units]
    found, start = [], 0
    while start < len(units):
        end, total = start, 0
        while end < len(units) and (end == start or total + lengths[end] <= size):
            total += lengths[end]
            end += 1
        found.append(" ".join(units[start:end]))
        if end == len(units):
            break
        start = max(start + 1, (start + end) // 2)
    return found or [" "]


def pack(parts: Iterable[str], size: int) -> list[str]:
    found, current = [], []
    for part in parts:
        if current and count_words([*current, part]) > size:
            found.append(" ".join(current))
            current = []
        current.append(part)
    if current:
        found.append(" ".join(current))
    return found


def pieces(text: str, size: int = PIECE_WORDS) -> list[str]:
    found, short_lines = [], []
    for line in map(str.strip, text.split("\n")):
        if not line:
            continue
        if len(line.split()) >= SHORT_LINE_WORDS:
            first, *rest = pack(sentences(line), size)
            found += [" ".join([*short_lines, first]), *rest]
            short_lines = []
            continue
        if count_words([*short_lines, line]) > size:
            found += pack(short_lines, size)
            short_lines = []
        short_lines.append(line)
    if short_lines and found and count_words(short_lines) < SHORT_LINE_WORDS:
        found[-1] = " ".join([found[-1], *short_lines])
    else:
        found += pack(short_lines, size)
    return found


def is_arabic(text: str) -> bool:
    letters = re.findall(r"[^\W\d_]", text)
    return sum("\u0600" <= letter <= "\u06ff" for letter in letters) > len(letters) / 2


def is_readable(text: str) -> bool:
    found = re.findall(r"[a-z0-9']+", text.lower())
    common = sum(word in ENGLISH_STOP_WORDS for word in found)
    return is_arabic(text) or len(found) < 4 or common >= 0.1 * len(found)
