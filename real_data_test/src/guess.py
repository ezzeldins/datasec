import json
import re
import sys
import time

import numpy as np

from hide import LEVELS, NUMBERS
from roles import PROTECTED, SPLITS, assign
from score import RESULTS, load

PER_KIND, OPTIONS = 100, 5
MONTHS = "January February March April May June July August September October November December".split()
COUNTS = "two three four five six seven eight nine ten eleven twelve".split()


def near(value, text, rng):
    low = value.lower()
    if value in MONTHS:
        pool = [m for m in MONTHS if m != value]
    elif low in COUNTS:
        pool = [w.capitalize() if value[0].isupper() else w for w in COUNTS if w != low]
    elif re.fullmatch(r"1[89]\d\d", value):
        pool = [str(int(value) + k) for k in (-4, -3, -2, -1, 1, 2, 3, 4)]
    elif re.fullmatch(r"\d{1,3}(,\d{3})+|\d+", value):
        n = int(value.replace(",", ""))
        day = re.search(rf"(?:{'|'.join(MONTHS)}) {value}(?!\d)", text)
        if day or n <= 31:
            pool = [str(k) for k in range(1, 29) if k != n and str(k) not in text.split()]
        else:
            pool = [f"{round(n * f):,}" if "," in value else str(round(n * f)) for f in (0.5, 0.7, 0.8, 1.25, 1.5, 2)]
            pool = [p for p in dict.fromkeys(pool) if p != value]
    else:
        return None
    return [str(p) for p in rng.permutation(pool)[:OPTIONS - 1]] if len(pool) >= OPTIONS - 1 else None


def find_secrets(docs):
    rng, found = np.random.default_rng(0), dict(numbers=[], names=[])
    people = {}
    for d in docs:
        people.setdefault(d["volume"] + d["chapter"], set()).update(d["people"])
    for i in rng.permutation(len(docs)):
        d, text = docs[i], " ".join([docs[i]["title"], *docs[i]["text"]])
        inside = lambda v: re.search(rf"(?<!\w){re.escape(v)}(?!\w)", text, re.IGNORECASE)
        if d["marking"] == "Unclassified":
            continue
        s = d["summary"]
        values = [m for m in NUMBERS.finditer(s) if m[0].lower() not in ("one", "first", "second") and inside(m[0])]
        for m in rng.permutation(np.array(values, object)) if values else []:
            options = near(m[0], s, rng)
            if options:
                found["numbers"].append(dict(doc=int(i), true=m[0], options=[m[0], *options], before=s[:m.start()], after=s[m.end():]))
                break
        names = [p for p in d["people"] if inside(p) and len(re.findall(rf"(?<!\w){re.escape(p)}(?!\w)", s)) == 1]
        pool = sorted(p for p in people[d["volume"] + d["chapter"]] if not inside(p) and p not in s)
        if names and len(pool) >= OPTIONS - 1:
            p = str(rng.choice(names))
            m = re.search(rf"(?<!\w){re.escape(p)}(?!\w)", s)
            found["names"].append(dict(doc=int(i), true=p, options=[p, *map(str, rng.permutation(pool)[:OPTIONS - 1])],
                                       before=s[:m.start()], after=s[m.end():]))
    return {k: v[:PER_KIND] for k, v in found.items()}


def versions(secret, filler):
    before, after = secret["before"], secret["after"]
    cut = lambda k: (" ".join(before.split()[-k:]), " ".join(after.split()[:k]))
    glue = lambda b, v, a: re.sub(r"\s+([,.;:’'])", r"\1", f"{b} {v} {a}".strip())
    for v in secret["options"]:
        yield [before + v + after, glue(cut(4)[0], v, cut(4)[1]), glue(cut(8)[0], v, cut(8)[1]),
               f"{filler[0]} {before}{v}{after}", f"{filler[0]} {filler[1]} {before}{v}{after} {filler[2]}"]


def main():
    from models import Embedder, NameTagger, Reranker
    from score import Library
    part, levels = sys.argv[1], sys.argv[2:] or LEVELS
    docs = [d for d in load("frus.json") if d["part"] == part]
    roles = {s: assign(docs, s) for s in SPLITS[part]}
    harmless = [s for a in load("flores.json") if a["part"] == part for s in a["english"]]
    rng, items = np.random.default_rng(1), []
    for kind, group in find_secrets(docs).items():
        for s in group:
            splits = [seed for seed, role in roles.items() if role[s["doc"]] == PROTECTED]
            if splits:
                filler = [str(x) for x in rng.choice(harmless, 3, replace=False)]
                items.append(dict(s, kind=kind, split=int(rng.choice(splits)), texts=list(versions(s, filler))))
    uploads = [(t, s["split"]) for s in items for option in s["texts"] for t in option]
    print(len(items), "secrets,", len(uploads), "uploads")
    embed, rerank, tag = Embedder(), Reranker(), NameTagger() if "names" in levels else None
    for level in levels:
        start = time.time()
        library = Library([[d["title"], *d["text"]] for d in docs], level, embed, tag)
        seen = list(zip(library.hide([t for t, _ in uploads]), [split for _, split in uploads]))
        unique = list(dict.fromkeys(seen))
        place = {u: i for i, u in enumerate(unique)}
        scores, pairs = library.score([t for t, _ in unique], rerank, docs, [split for _, split in unique])
        np.savez_compressed(RESULTS / f"guess_{part}_{level}.npz", **scores)
        (RESULTS / f"guess_{part}_{level}.json").write_text(json.dumps(
            dict(items=items, place=[place[u] for u in seen], uploads=unique), ensure_ascii=False), encoding="utf-8")
        print(f"{level} hidden: {len(unique)} different files, {pairs} pairs, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
