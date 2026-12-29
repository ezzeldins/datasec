import hashlib
import io
import json
import re
import sys
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
FRUS_COMMIT = "b8a83a80aadb8677e1d8fec7db2e3494c6a29a0c"
FRUS_URL = "https://raw.githubusercontent.com/HistoryAtState/frus/{}/volumes/{}.xml"
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
VOLUMES = {
    "frus1969-76ve11p1": "tune",
    "frus1969-76ve11p2": "tune",
    "frus1969-76ve09p1": "test",
    "frus1969-76ve09p2": "test",
    "frus1969-76ve14p2": "test",
    "frus1969-76ve15p2Ed2": "test",
    "frus1969-76ve16": "test",
}
RESTRICTED = ("Top Secret", "Secret", "Confidential", "Limited Official Use", "Official Use Only")
MARKING = re.compile(rf"\b({'|'.join(RESTRICTED)}|Unclassified|No classification marking)\b")

TEI, FRUS = "{http://www.tei-c.org/ns/1.0}", "{http://history.state.gov/frus/ns/1.0}"
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
NOT_TEXT = {TEI + t for t in ("note", "head", "pb")}
BLOCKS = {TEI + t for t in ("p", "item", "row", "label", "dateline", "opener", "closer")}


def clean(text):
    return re.sub(r"\s+", " ", text).strip()


def all_text(element):
    return clean("".join(element.itertext()))


def own_text(element):
    parts = [element.text or ""]
    for child in element:
        if child.tag not in NOT_TEXT:
            parts.append(own_text(child))
        parts.append(child.tail or "")
    return "".join(parts)


def paragraphs(element):
    out = []
    for child in element:
        if child.tag in BLOCKS:
            out.append(clean(own_text(child)))
        elif child.tag not in NOT_TEXT:
            out += paragraphs(child)
    return [p for p in out if p]


TITLES = ("President Secretary Ambassador Minister Chancellor Premier Senator Congressman Representative General Colonel Major "
          "Admiral Captain Dr Mr Mrs Ms King Shah Sultan Prince Sheikh Assistant Deputy Under Prime Foreign Acting Special Attorney Vice").split()
POSITION = re.compile(r"\b(Secretary|President|Ambassador|Minister|Assistant|Deputy|Chief|Director|Chairman|Commander|Counselor|Representative"
                      r"|Leader|Head|Chancellor|King|Shah|Senator|Administrator|Coordinator|Governor|General|Member|Officer|Advis[eo]r|Attorney"
                      r"|Justice|Judge|Queen|Envoy|Consul|Attaché|Premier|Congressman|Commissioner|Aide|Specialist|Economist|Pope)\b", re.IGNORECASE)


def people_and_jobs(root):
    out = {}
    for item in root.iter(TEI + "item"):
        name = item.find(".//" + TEI + "persName")
        if name is not None and name.get(XML_ID):
            out[name.get(XML_ID)] = (all_text(name), all_text(item))
    return out


def job(name, entry, year):
    best = None
    for part in entry[len(name):].strip(" ,;.").split(";"):
        start = re.search(r"\b(?:from|since|after|beginning)\b\D*?(?:\w+ \d{1,2}, )?(\d{4})", part)
        title = re.split(r",?\s*\b(?:from|until|since|after|before|beginning|through|to|during) (?=(?:\w+ )?(?:\d{1,2}, )?\d{4})|\s*\(|, \d{4}", part)[0].strip(" ,;.")
        if title and (best is None or not start or int(start[1]) <= year):
            best = title
    if not best:
        return "an official"
    best = re.sub(r"^(?:then|later|also|and|former) ", "", best)
    if re.match(r"(?i)member,? ", best):
        return "a member of the " + re.sub(r"(?i)^member,?\s*(?:of )?(?:the )?", "", best)
    return "the " + best if POSITION.search(best) else "an official of the " + best


def swap_names(summary, people, year):
    before = rf"(?:(?:{'|'.join(TITLES)})\.? )*"
    for shown, name, entry in sorted(dict.fromkeys(people), key=lambda p: -len(p[0])):
        summary = re.sub(rf"(?<!\w){before}{re.escape(shown)}(?!\w)", lambda m: "\0" + job(name, entry, year), summary)
    summary = re.sub(r"\b[Tt]he \0(?=the )", "\0", summary)
    summary = re.sub(r"\b(\w[\w ]*) \0the \1\b", r"\0the \1", summary)
    return re.sub(r"(^|[.!?][”\"]? )\0(\w)", lambda m: m[1] + m[2].upper(), summary).replace("\0", "")


def read_volume(xml, volume):
    root = ET.fromstring(xml)
    listed = people_and_jobs(root)
    parent = {child: p for p in root.iter() for child in p}
    for div in root.iter(TEI + "div"):
        if div.get("type") != "document" or div.get("subtype") != "historical-document":
            continue
        note = next((n for n in div.iter(TEI + "note") if re.search(r"\bSummary\s*:", all_text(n))), None)
        if note is None:
            continue
        found = re.search(r"\bSummary\s*:\s*(.*?)\s*\bSources?\s*:\s*(.*)", all_text(note))
        if not found:
            continue
        marking = MARKING.search(found[2])
        date = (div.get(FRUS + "doc-dateTime-min") or "")[:10]
        named = [(all_text(p), *listed.get((p.get("corresp") or "").lstrip("#"), (all_text(p), all_text(p)))) for p in note.iter(TEI + "persName")
                 if all_text(p) in found[1]]
        chapter = parent[div]
        while chapter is not None and (chapter.tag != TEI + "div" or chapter.find(TEI + "head") is None):
            chapter = parent.get(chapter)
        yield dict(id=f"{volume}/{div.get(XML_ID)}", volume=volume, part=VOLUMES[volume],
                   chapter=all_text(chapter.find(TEI + "head")) if chapter is not None else volume,
                   title=re.sub(r"^\d+\.\s*", "", clean(own_text(div.find(TEI + "head")))), date=date,
                   marking=marking[1] if marking else None, summary=found[1],
                   people=sorted({n[0] for n in named}), summary_with_jobs=swap_names(found[1], named, int(date[:4] or 1974)),
                   text=paragraphs(div))


def frus(load):
    docs = []
    for volume in VOLUMES:
        docs += read_volume(load(f"{volume}.xml", FRUS_URL.format(FRUS_COMMIT, volume)), volume)
    print(len(docs), "documents with a summary")
    repeated = Counter(d["summary"] for d in docs)
    rules = {
        "no marking on the document": lambda d: d["marking"] in (None, "No classification marking"),
        "summary used for more than one document": lambda d: repeated[d["summary"]] > 1,
        "summary printed inside the document": lambda d: d["summary"][:60] in " ".join(d["text"]),
    }
    for reason, bad in rules.items():
        print(f"  left out, {reason}: {sum(map(bad, docs))}")
        docs = [d for d in docs if not bad(d)]
    for part in ("tune", "test"):
        marks = Counter(d["marking"] for d in docs if d["part"] == part)
        print(f"  {part}: {sum(marks.values())} documents, {dict(marks.most_common())}")
    return docs


def flores(load):
    out = []
    with tarfile.open(fileobj=io.BytesIO(load("flores200.tar.gz", FLORES_URL))) as tar:
        read = lambda name: tar.extractfile(f"./flores200_dataset/{name}").read().decode("utf-8").splitlines()
        for part, split in (("tune", "dev"), ("test", "devtest")):
            head, *rows = [line.split("\t") for line in read(f"metadata_{split}.tsv")]
            langs = {k: read(f"{split}/{code}.{split}") for k, code in
                     (("english", "eng_Latn"), ("arabic", "arb_Arab"), ("egyptian", "arz_Arab"))}
            articles = {}
            for i, row in enumerate(rows):
                a = articles.setdefault(row[0], dict(id=row[0], part=part, domain=row[1], topic=row[2].lower(),
                                                     english=[], arabic=[], egyptian=[]))
                for k, lines in langs.items():
                    a[k].append(lines[i])
            out += articles.values()
            print(f"  {part}: {len(articles)} articles, {len(rows)} sentences")
    return out


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    prints = {}

    def load(name, url):
        if folder and (folder / name).exists():
            raw = (folder / name).read_bytes()
        else:
            with urllib.request.urlopen(url, timeout=300) as r:
                raw = r.read()
        prints[name] = hashlib.sha256(raw).hexdigest()
        return raw

    DATA.mkdir(exist_ok=True)
    save = lambda name, obj: (DATA / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    save("frus.json", frus(load))
    save("flores.json", flores(load))
    save("sources.json", dict(frus_commit=FRUS_COMMIT, flores=FLORES_URL, sha256=prints))


if __name__ == "__main__":
    main()
