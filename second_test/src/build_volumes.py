import hashlib
import json
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
FIRST = HERE.parent / "real_data_test"
sys.path.insert(0, str(FIRST / "src"))
import numpy as np

from build_data import (FRUS, FRUS_COMMIT, FRUS_URL, MARKING, TEI, XML_ID, all_text, clean, own_text, paragraphs, people_and_jobs,
                        swap_names)

USABLE = {"frus1969-76ve01": 427, "frus1969-76ve02": 346, "frus1969-76ve03": 256, "frus1969-76ve04": 323, "frus1969-76ve05p1": 317,
          "frus1969-76ve05p2": 159, "frus1969-76ve06": 293, "frus1969-76ve07": 429, "frus1969-76ve08": 256, "frus1969-76ve10": 666,
          "frus1969-76ve12": 403, "frus1969-76ve13": 171, "frus1969-76ve14p1": 189, "frus1969-76ve15p1": 104}
ORDER = {"first test": 0, "sealed": 1, "limits": 2, "learn": 3}


def draw():
    names, out = [sorted(USABLE)[i] for i in np.random.default_rng(0).permutation(len(USABLE))], {"sealed": [], "limits": [], "learn": []}
    for v in names:
        total = {k: sum(USABLE[x] for x in vs) for k, vs in out.items()}
        out["sealed" if total["sealed"] < 1000 else "limits" if total["limits"] < 500 else "learn"].append(v)
    return out


def load(volume, folder):
    path = Path(folder) / f"{volume}.xml" if folder else None
    if path and path.exists():
        return path.read_bytes()
    with urllib.request.urlopen(FRUS_URL.format(FRUS_COMMIT, volume), timeout=300) as r:
        return r.read()


def read_volume(job):
    volume, part, folder = job
    raw = load(volume, folder)
    root = ET.fromstring(raw)
    listed, parent, docs = people_and_jobs(root), {c: p for p in root.iter() for c in p}, []
    for div in root.iter(TEI + "div"):
        if div.get("type") != "document" or div.get("subtype") == "editorial-note" or div.find(TEI + "head") is None:
            continue
        notes = {k: next((n for n in div.iter(TEI + "note") if n.get("type") == k), None) for k in ("summary", "source")}
        if any(n is None or not all_text(n) for n in notes.values()):
            continue
        summary = re.sub(r"^\W*Summary\s*:\s*", "", all_text(notes["summary"]))
        marking = MARKING.search(all_text(notes["source"]))
        date = (div.get(FRUS + "doc-dateTime-min") or "")[:10]
        named = [(all_text(p), *listed.get((p.get("corresp") or "").lstrip("#"), (all_text(p),) * 2))
                 for p in notes["summary"].iter(TEI + "persName") if all_text(p) in summary]
        chapter = parent[div]
        while chapter is not None and (chapter.tag != TEI + "div" or chapter.find(TEI + "head") is None):
            chapter = parent.get(chapter)
        docs.append(dict(id=f"{volume}/{div.get(XML_ID)}", volume=volume, part=part,
                         chapter=clean(own_text(chapter.find(TEI + "head"))) if chapter is not None else volume,
                         title=re.sub(r"^\d+\.\s*", "", clean(own_text(div.find(TEI + "head")))), date=date,
                         marking=marking[1] if marking else None, summary=summary, people=sorted({n[0] for n in named}),
                         summary_with_jobs=swap_names(summary, named, int(date[:4] or 1972)), text=paragraphs(div)))
    return docs, hashlib.sha256(raw).hexdigest()


def runs(doc):
    w = re.findall(r"[a-z0-9]+", " ".join(doc["text"]).lower())
    return {" ".join(w[i:i + 8]) for i in range(max(1, len(w) - 7))}


def twins(docs, share=0.3):
    sets, where, out = [runs(d) for d in docs], defaultdict(list), []
    for j, s in enumerate(sets):
        for r in s:
            where[r].append(j)
    for i, s in enumerate(sets):
        common = Counter(j for r in s if len(where[r]) < 20 for j in where[r] if j > i)
        out += [(i, j) for j, k in common.items() if k > share * max(1, min(len(s), len(sets[j])))]
    return out


def main():
    folder, jobs = sys.argv[1] if len(sys.argv) > 1 else None, [(v, part) for part, vs in draw().items() for v in vs]
    with ProcessPoolExecutor(4) as pool:
        found = list(pool.map(read_volume, [(*j, folder) for j in jobs]))
    docs = [d for one, _ in found for d in one]
    print(len(docs), "documents with a summary")
    repeated = Counter(d["summary"] for d in docs)
    rules = {
        "no marking on the document": lambda d: d["marking"] in (None, "No classification marking"),
        "summary used for more than one document": lambda d: repeated[d["summary"]] > 1,
        "summary printed inside the document": lambda d: d["summary"][:60] in " ".join(d["text"]),
        "under 30 words of text": lambda d: sum(len(p.split()) for p in d["text"]) < 30,
    }
    for reason, bad in rules.items():
        print(f"  left out, {reason}: {sum(map(bad, docs))}")
        docs = [d for d in docs if not bad(d)]
    old = json.loads((FIRST / "data" / "frus.json").read_text(encoding="utf-8"))
    both, drop = [dict(d, part="first test") for d in old] + docs, set()
    for i, j in twins(both):
        if i in drop or j in drop or both[i]["part"] == both[j]["part"] == "first test":
            continue
        drop.add(max((i, j), key=lambda k: (ORDER[both[k]["part"]], k)))
    print(f"  left out, shares long passages with another document: {len(drop)} {dict(Counter(both[i]['part'] for i in drop))}")
    docs = [d for i, d in enumerate(both) if i not in drop and d["part"] != "first test"]
    for part, volumes in draw().items():
        mine = [d for d in docs if d["part"] == part]
        print(f"  {part}: {len(mine)} documents, {', '.join(volumes)}")
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "frus.json").write_text(json.dumps(docs, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "data" / "sources.json").write_text(json.dumps(dict(
        frus_commit=FRUS_COMMIT, sha256={f"{v}.xml": h for (v, _), (_, h) in zip(jobs, found)}), indent=1))


if __name__ == "__main__":
    main()
