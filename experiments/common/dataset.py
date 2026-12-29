import json
import urllib.request
from functools import cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA, RESULTS = ROOT / "data", ROOT / "results"
DOWNLOADS, RAW_SCORES = ROOT / "downloads", ROOT / "raw_scores"

DEV_PARTS = ("pretrained_dev", "finetuned_dev")
PROTECTED, RELEASED, OUTSIDE = 0, 1, 2

LANGUAGE_CODES = {"english": "eng_Latn", "arabic": "arb_Arab", "egyptian": "arz_Arab"}
SUMMARY_UPLOADS = ("english_summary", "names_to_jobs", "names_removed", "egyptian_translated")
HUMAN_TRANSLATIONS = (
    "egyptian_translated",
    "arabic_translated",
    "egyptian_sentences_translated",
    "arabic_sentences_translated",
)


def download(name: str, url: str) -> bytes:
    saved = DOWNLOADS / name
    if not saved.exists():
        saved.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=300) as response:
            saved.write_bytes(response.read())
    return saved.read_bytes()


@cache
def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value, indent: int | None = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=indent), encoding="utf-8")


def data_folder(part: str) -> Path:
    check, _ = part.split("_")
    return DATA / f"{check}_check"


def load_documents(part: str) -> list[dict]:
    documents = read_json(data_folder(part) / "documents.json")
    return [document for document in documents if document["part"] == part]


def load_flores(part: str) -> list[dict]:
    articles = read_json(DATA / "flores" / "articles.json")
    return [article for article in articles if article["part"] == part]


def load_records(dataset: str, part: str) -> list[dict]:
    if dataset == "news":
        return read_json(DATA / "news" / "articles.json")
    return load_documents(part) if dataset == "frus" else load_flores(part)


def paragraphs_of(record: dict) -> list[str]:
    if "english" in record:
        return [" ".join(record["english"])]
    return [record["title"], *record["text"]] if record["title"] else record["text"]


def summary_lengths(records: list[dict]) -> np.ndarray:
    return np.array([len(record["summary"].split()) for record in records])


def splits_of(part: str) -> range:
    return range(100, 110) if part in DEV_PARTS else range(10)


def chapters_of(records: list[dict]) -> np.ndarray:
    if "domain" in records[0]:
        return np.array([record["domain"] for record in records])
    return np.array([record["volume"] + record["chapter"] for record in records])


def draw_roles(records: list[dict], split: int) -> np.ndarray:
    chapters = chapters_of(records)
    restricted = np.array([record.get("marking") != "Unclassified" for record in records])
    rng = np.random.default_rng(split)
    roles = np.full(len(records), RELEASED)
    for chapter in np.unique(chapters):
        members = rng.permutation(np.flatnonzero((chapters == chapter) & restricted))
        half, three_quarters = round(len(members) / 2), round(0.75 * len(members))
        roles[members[:half]] = PROTECTED
        roles[members[three_quarters:]] = OUTSIDE
    return roles
