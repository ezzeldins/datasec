import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations

from nltk.stem import PorterStemmer

from score import RESULTS, load

N, K = 3, 6
stem = lru_cache(None)(PorterStemmer().stem)


def groups(text):
    words = [stem(w) for w in re.findall(r"\w+", text.lower())]
    for i, first in enumerate(words):
        for rest in combinations(words[i + 1:i + N + K], N - 1):
            yield tuple(sorted((first, *rest)))


def found_in(args):
    text, wanted = args
    return sorted({wanted[g] for g in groups(text) if g in wanted})


def main():
    part = sys.argv[1]
    docs = [d for d in load("frus.json") if d["part"] == part]
    wanted, uploads = {}, []
    for d in docs:
        uploads.append(sorted({wanted.setdefault(g, len(wanted)) for g in groups(d["summary"])}))
    with ProcessPoolExecutor(6) as pool:
        texts = [" ".join([d["title"], *d["text"]]) for d in docs]
        found = list(pool.map(found_in, [(t, wanted) for t in texts], chunksize=8))
    (RESULTS / f"fingerprint_{part}.json").write_text(json.dumps(dict(uploads=uploads, documents=found)))
    print(f"{part}: {len(wanted)} word groups in the uploads, {len(docs)} documents")


if __name__ == "__main__":
    main()
