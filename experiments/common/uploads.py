from functools import cache

import numpy as np

from common.dataset import (
    OUTSIDE,
    PROTECTED,
    chapters_of,
    data_folder,
    draw_roles,
    load_documents,
    load_flores,
    read_json,
    splits_of,
)
from common.guessing import make_guesses
from common.name_tagger import NameTagger, replace_names
from secure_rag.leak_check.models import Translator
from secure_rag.leak_check.number_hiding import hide_numbers, hide_numbers_and_amounts
from secure_rag.leak_check.text_processing import pieces

DISGUISES = {
    "names_to_jobs": {"PER": "an official"},
    "names_removed": {"PER": "an official", "LOC": "a place", "ORG": "an organization"},
}
PLACEHOLDERS = {"PER": "a person", "LOC": "a place", "ORG": "an organization"}

name_tagger, translator = cache(NameTagger), cache(Translator)


def replace_all_names(texts: list[str], words: dict[str, str]) -> list[str]:
    found = name_tagger()(texts)
    return [replace_names(text, names, words) for text, names in zip(texts, found, strict=True)]


def hide(texts: list[str], hidden: str) -> list[str]:
    if hidden == "nothing":
        return texts
    if hidden == "numbers_and_amounts":
        return [hide_numbers_and_amounts(text) for text in texts]
    if hidden == "numbers_and_names":
        texts = replace_all_names(texts, PLACEHOLDERS)
    return [hide_numbers(text) for text in texts]


def summaries(part: str, kind: str) -> list[str]:
    records = load_documents(part)
    if kind == "english_summary":
        return [record["summary"] for record in records]
    if kind in DISGUISES:
        return replace_all_names([r["summary_with_jobs"] for r in records], DISGUISES[kind])
    arabic = read_json(data_folder(part) / "arabic_summaries.json")
    language, *_ = kind.split("_")
    return [arabic[record["id"]][language] for record in records]


def human_translations(part: str, kind: str) -> tuple[list[str], list[int]]:
    language, *_ = kind.split("_")
    articles = [article[language] for article in load_flores(part)]
    if "sentences" in kind:
        origin = [i for i, sentences in enumerate(articles) for _ in sentences]
        return [sentence for sentences in articles for sentence in sentences], origin
    return [" ".join(sentences) for sentences in articles], list(range(len(articles)))


def make_short_uploads(dataset: str, part: str, kind: str, hidden: str) -> dict:
    if dataset == "flores":
        texts, origin = human_translations(part, kind)
    elif kind == "ordinary_articles":
        texts = [" ".join(article["english"]) for article in load_flores(part)]
        origin = [-1] * len(texts)
    else:
        texts = summaries(part, kind)
        origin = list(range(len(texts)))
    texts = hide(texts, hidden)
    if kind.endswith("_translated"):
        texts = hide(translator()(texts), hidden)
    return {"uploads": texts, "origin": origin}


def insert_leaks(part: str) -> list[dict]:
    split, records = splits_of(part)[0], load_documents(part)
    roles, chapters = draw_roles(records, split), chapters_of(records)
    rng, clean, leaked = np.random.default_rng(split), [], []
    for i in np.flatnonzero(roles == OUTSIDE).tolist():
        nearby = np.flatnonzero((roles == PROTECTED) & (chapters == chapters[i]))
        if len(nearby):
            leak = int(rng.choice(nearby))
            lines = [records[i]["title"], *records[i]["text"]]
            place = int(rng.integers(1, len(lines) + 1))
            with_leak = [*lines[:place], records[leak]["summary"], *lines[place:]]
            clean.append({"origin": i, "inserted": -1, "text": "\n".join(lines)})
            leaked.append({"origin": i, "inserted": leak, "text": "\n".join(with_leak)})
    return clean + leaked


def make_complete_documents(part: str, hidden: str) -> dict:
    documents, number_of = insert_leaks(part), {}
    files = [
        [number_of.setdefault(piece, len(number_of)) for piece in hide(pieces(d["text"]), hidden)]
        for d in documents
    ]
    return {
        "uploads": list(number_of),
        "splits": [splits_of(part)[0]] * len(number_of),
        "files": files,
        "origin": [document["origin"] for document in documents],
        "inserted": [document["inserted"] for document in documents],
    }


def make_guess_files(part: str, hidden: str) -> dict:
    guesses, number_of = make_guesses(part), {}
    texts = hide([text for g in guesses for files in g["files"] for text in files], hidden)
    splits = [g["split"] for g in guesses for files in g["files"] for _ in files]
    pairs = zip(texts, splits, strict=True)
    place = [number_of.setdefault(pair, len(number_of)) for pair in pairs]
    return {
        "uploads": [text for text, _ in number_of],
        "splits": [split for _, split in number_of],
        "kinds": [guess["kind"] for guess in guesses],
        "place": np.reshape(place, (len(guesses), len(guesses[0]["files"]), -1)).tolist(),
    }


def make_uploads(dataset: str, part: str, kind: str, hidden: str) -> dict:
    if kind == "complete_documents":
        return make_complete_documents(part, hidden)
    if kind == "guesses":
        return make_guess_files(part, hidden)
    return make_short_uploads(dataset, part, kind, hidden)
