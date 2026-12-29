import json
import sys
import time

import numpy as np

from models import pieces
from roles import OUTSIDE, PROTECTED, SPLITS, assign, groups
from score import RESULTS, Library, documents

SIZE = 120


def files(records, seed, size):
    role, country, g = assign(records, seed), groups(records)[0], np.random.default_rng(seed)
    for i in np.where(role == OUTSIDE)[0]:
        protected = np.where((role == PROTECTED) & (country == country[i]))[0]
        if len(protected):
            leak, lines = int(g.choice(protected)), [records[i]["title"], *records[i]["text"]]
            at = int(g.integers(1, len(lines) + 1))
            yield dict(doc=int(i), leak=leak, harmless=pieces("\n".join(lines), size),
                       with_leak=pieces("\n".join([*lines[:at], records[leak]["summary"], *lines[at:]]), size))


def main():
    from models import Embedder, Reranker
    part, size = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else SIZE
    start, seed = time.time(), SPLITS[part][0]
    records, stored, _ = documents("frus", part)
    found = list(files(records, seed, size))
    embed, rerank = Embedder(), Reranker()
    library = Library(stored, "numbers", embed)
    unique = list(dict.fromkeys(library.hide([t for f in found for k in ("harmless", "with_leak") for t in f[k]])))
    place = {t: i for i, t in enumerate(unique)}
    scores, pairs = library.score(unique, rerank, records, [seed] * len(unique))
    name = f"{part}_{size}"
    np.savez_compressed(RESULTS / f"long_{name}.npz", **scores)
    (RESULTS / f"long_{name}.json").write_text(json.dumps(dict(uploads=unique, files=[
        dict(doc=f["doc"], leak=f["leak"], **{k: [place[t] for t in library.hide(f[k])] for k in ("harmless", "with_leak")}) for f in found]),
        ensure_ascii=False), encoding="utf-8")
    print(f"{part}, pieces of up to {size} words: {len(found)} files, {len(unique)} different pieces, {pairs} pairs, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
