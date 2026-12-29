import hashlib
import io
import re
import tarfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import numpy as np

from common.dataset import DATA, LANGUAGE_CODES, download, write_json
from common.job_titles import replace_by_jobs

COMMIT = "b8a83a80aadb8677e1d8fec7db2e3494c6a29a0c"
FRUS_URL = "https://raw.githubusercontent.com/HistoryAtState/frus/{}/volumes/{}"
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES_FILE = "flores200.tar.gz"
FLORES_SPLITS = {"pretrained_dev": "dev", "pretrained_test": "devtest"}

VOLUME = "frus1969-76ve{}"
PRETRAINED_CHECK_VOLUMES = {
    "pretrained_dev": ("11p1", "11p2"),
    "pretrained_test": ("09p1", "09p2", "14p2", "15p2Ed2", "16"),
}
USABLE_DOCUMENTS = {
    "01": 427,
    "02": 346,
    "03": 256,
    "04": 323,
    "05p1": 317,
    "05p2": 159,
    "06": 293,
    "07": 429,
    "08": 256,
    "10": 666,
    "12": 403,
    "13": 171,
    "14p1": 189,
    "15p1": 104,
}

MARKING = re.compile(
    r"\b(Top Secret|Secret|Confidential|Limited Official Use|Official Use Only|Unclassified"
    r"|No classification marking)\b"
)
TEI, FRUS = "{http://www.tei-c.org/ns/1.0}", "{http://history.state.gov/frus/ns/1.0}"
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
DIVISION, NOTE, HEAD, PERSON = (TEI + tag for tag in ("div", "note", "head", "persName"))
NOT_TEXT = {NOTE, HEAD, TEI + "pb"}
BLOCKS = {TEI + tag for tag in ("p", "item", "row", "label", "dateline", "opener", "closer")}
UNKNOWN_YEAR = 1972

RUN_WORDS, SHARED_RUNS, COMMON_RUN = 8, 0.3, 20
FEWEST_WORDS = 30


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def all_text(element) -> str:
    return clean("".join(element.itertext()))


def without_notes(element) -> str:
    parts = [element.text or ""]
    for child in element:
        if child.tag not in NOT_TEXT:
            parts.append(without_notes(child))
        parts.append(child.tail or "")
    return "".join(parts)


def paragraphs(element) -> list[str]:
    found = []
    for child in element:
        if child.tag in BLOCKS:
            found.append(clean(without_notes(child)))
        elif child.tag not in NOT_TEXT:
            found += paragraphs(child)
    return [paragraph for paragraph in found if paragraph]


def list_of_people(root) -> dict[str, tuple[str, str]]:
    found = {}
    for item in root.iter(TEI + "item"):
        name = item.find(".//" + PERSON)
        if name is not None and name.get(XML_ID):
            found[name.get(XML_ID)] = (all_text(name), all_text(item))
    return found


def notes_of(document):
    for note in document.iter(NOTE):
        both = re.search(r"\bSummary\s*:\s*(.*?)\s*\bSources?\s*:\s*(.*)", all_text(note))
        if both:
            return note, both[1], both[2]
    notes = {note.get("type"): note for note in reversed(list(document.iter(NOTE)))}
    summary, source = notes.get("summary"), notes.get("source")
    if summary is None or source is None or not all_text(summary) or not all_text(source):
        return None
    return summary, re.sub(r"^\W*Summary\s*:\s*", "", all_text(summary)), all_text(source)


def chapter_of(document, parent_of) -> str | None:
    chapter = parent_of[document]
    while chapter is not None and (chapter.tag != DIVISION or chapter.find(HEAD) is None):
        chapter = parent_of.get(chapter)
    return None if chapter is None else clean(without_notes(chapter.find(HEAD)))


def read_volume(xml: bytes, volume: str, part: str):
    root = ET.fromstring(xml)
    people = list_of_people(root)
    parent_of = {child: parent for parent in root.iter() for child in parent}
    for document in root.iter(DIVISION):
        is_document = document.get("type") == "document" and document.find(HEAD) is not None
        if not is_document or document.get("subtype") == "editorial-note":
            continue
        notes = notes_of(document)
        if notes is None:
            continue
        note, summary, source = notes
        named = []
        for person in note.iter(PERSON):
            shown = all_text(person)
            if shown in summary:
                key = (person.get("corresp") or "").lstrip("#")
                named.append((shown, *people.get(key, (shown, shown))))
        marking = MARKING.search(source)
        date = (document.get(FRUS + "doc-dateTime-min") or "")[:10]
        yield {
            "id": f"{volume}/{document.get(XML_ID)}",
            "volume": volume,
            "part": part,
            "chapter": chapter_of(document, parent_of) or volume,
            "title": re.sub(r"^\d+\.\s*", "", clean(without_notes(document.find(HEAD)))),
            "date": date,
            "marking": marking[1] if marking else None,
            "summary": summary,
            "people": sorted({shown for shown, _, _ in named}),
            "summary_with_jobs": replace_by_jobs(summary, named, int(date[:4] or UNKNOWN_YEAR)),
            "text": paragraphs(document),
        }


def read_volumes(volumes: dict[str, tuple[str, ...]]) -> tuple[list[dict], dict[str, str]]:
    documents, checksums = [], {}
    for part, numbers in volumes.items():
        for volume in map(VOLUME.format, numbers):
            name = f"{volume}.xml"
            xml = download(name, FRUS_URL.format(COMMIT, name))
            checksums[name] = hashlib.sha256(xml).hexdigest()
            documents += read_volume(xml, volume, part)
    return leave_out_unusable(documents), checksums


def leave_out_unusable(documents: list[dict]) -> list[dict]:
    uses = Counter(document["summary"] for document in documents)
    rules = {
        "no secrecy marking": lambda d: d["marking"] in (None, "No classification marking"),
        "summary shared by several documents": lambda d: uses[d["summary"]] > 1,
        "summary printed inside the text": lambda d: d["summary"][:60] in " ".join(d["text"]),
        "too little text": lambda d: sum(len(p.split()) for p in d["text"]) < FEWEST_WORDS,
    }
    print(len(documents), "documents with a summary")
    for reason, applies in rules.items():
        kept = [document for document in documents if not applies(document)]
        print(f"  left out, {reason}: {len(documents) - len(kept)}")
        documents = kept
    return documents


def word_runs(document: dict) -> set[str]:
    words = re.findall(r"[a-z0-9]+", " ".join(document["text"]).lower())
    starts = range(max(1, len(words) - RUN_WORDS + 1))
    return {" ".join(words[start : start + RUN_WORDS]) for start in starts}


def leave_out_copies(earlier: list[dict], new: list[dict]) -> list[dict]:
    runs, found_in = [word_runs(document) for document in earlier + new], defaultdict(list)
    for i, own in enumerate(runs):
        for run in own:
            found_in[run].append(i)
    dropped = set()
    for i, own in enumerate(runs):
        rare = [found_in[run] for run in own if len(found_in[run]) < COMMON_RUN]
        shared = Counter(j for places in rare for j in places if j > i)
        for j, count in shared.items():
            is_copy = count > SHARED_RUNS * max(1, min(len(own), len(runs[j])))
            if is_copy and i not in dropped and j >= len(earlier):
                dropped.add(j)
    print("  left out, shares long passages with another document:", len(dropped))
    return [document for i, document in enumerate(new, len(earlier)) if i not in dropped]


def draw_finetuned_check_volumes() -> dict[str, list[str]]:
    drawn = {"finetuned_test": [], "finetuned_dev": [], "finetuned_train": []}
    documents = Counter()
    volumes = sorted(USABLE_DOCUMENTS)
    for i in np.random.default_rng(0).permutation(len(volumes)):
        if documents["finetuned_test"] < 1000:
            part = "finetuned_test"
        else:
            part = "finetuned_dev" if documents["finetuned_dev"] < 500 else "finetuned_train"
        drawn[part].append(volumes[i])
        documents[part] += USABLE_DOCUMENTS[volumes[i]]
    return drawn


def read_flores() -> tuple[list[dict], str]:
    raw, articles = download(FLORES_FILE, FLORES_URL), []
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:

        def lines_of(name):
            text = archive.extractfile(f"./flores200_dataset/{name}").read().decode("utf-8")
            return text.splitlines()

        for part, split in FLORES_SPLITS.items():
            _, *rows = [line.split("\t") for line in lines_of(f"metadata_{split}.tsv")]
            sentences = {
                language: lines_of(f"{split}/{code}.{split}")
                for language, code in LANGUAGE_CODES.items()
            }
            by_url = {}
            for i, (url, domain, topic, *_) in enumerate(rows):
                article = {"id": url, "part": part, "domain": domain, "topic": topic.lower()}
                article |= {language: [] for language in LANGUAGE_CODES}
                for language, lines in sentences.items():
                    by_url.setdefault(url, article)[language].append(lines[i])
            articles += by_url.values()
    return articles, hashlib.sha256(raw).hexdigest()


def main() -> None:
    for_pretrained, checksums = read_volumes(PRETRAINED_CHECK_VOLUMES)
    articles, checksums[FLORES_FILE] = read_flores()
    sources = {"frus_commit": COMMIT, "flores": FLORES_URL, "sha256": checksums}
    write_json(DATA / "flores" / "articles.json", articles)
    write_json(DATA / "pretrained_check" / "documents.json", for_pretrained)
    write_json(DATA / "pretrained_check" / "sources.json", sources)

    for_finetuned, checksums = read_volumes(draw_finetuned_check_volumes())
    for_finetuned = leave_out_copies(for_pretrained, for_finetuned)
    sources = {"frus_commit": COMMIT, "sha256": checksums}
    write_json(DATA / "finetuned_check" / "documents.json", for_finetuned)
    write_json(DATA / "finetuned_check" / "sources.json", sources)
    print("documents per part:", dict(Counter(d["part"] for d in for_pretrained + for_finetuned)))


if __name__ == "__main__":
    main()
