import re
from itertools import combinations

import numpy as np
from scipy.sparse import csr_matrix

from secure_rag.leak_check.text_processing import stem

WINDOW = 9
WORD_BITS = 20


def word_groups(text: str, number_of: dict[str, int]) -> np.ndarray:
    stems = [stem(word) for word in re.findall(r"\w+", text.lower())]
    words = np.array([number_of.setdefault(word, len(number_of)) for word in stems])
    found = []
    for second, third in combinations(range(1, WINDOW), 2):
        starts = max(0, len(words) - third)
        group = [words[gap : gap + starts] for gap in (0, second, third)]
        low, middle, high = np.sort(np.stack(group), axis=0)
        found.append((low << 2 * WORD_BITS) | (middle << WORD_BITS) | high)
    return np.unique(np.concatenate(found))


def shared_groups(uploads: list[str], documents: list[str]) -> tuple[csr_matrix, csr_matrix]:
    number_of = {}
    in_uploads = [word_groups(text, number_of) for text in uploads]
    in_documents = [word_groups(text, number_of) for text in documents]
    wanted = np.unique(np.concatenate(in_uploads))

    def columns_in(groups):
        places = np.searchsorted(wanted, groups).clip(max=len(wanted) - 1)
        return places[wanted[places] == groups]

    def to_table(rows):
        rows = [columns_in(groups) for groups in rows]
        ends = np.cumsum([0, *map(len, rows)])
        columns = np.concatenate(rows)
        return csr_matrix((np.ones(len(columns)), columns, ends), (len(rows), len(wanted)))

    return to_table(in_uploads), to_table(in_documents)
