import re

import numpy as np

from common.checks import FittedCheck, RawScores
from common.dataset import PROTECTED, draw_roles, load_documents, load_flores, splits_of
from secure_rag.leak_check.number_hiding import NUMBERS

SECRETS_PER_KIND, OPTIONS = 100, 5
MONTHS = (
    "January February March April May June July August September October November December"
).split()
COUNTS = ("two three four five six seven eight nine ten eleven twelve").split()
TOO_COMMON = ("one", "first", "second")
YEAR, NUMBER = re.compile(r"1[89]\d\d"), re.compile(r"\d{1,3}(,\d{3})+|\d+")


def whole_word(value: str) -> str:
    return rf"(?<!\w){re.escape(value)}(?!\w)"


def similar_numbers(value: str, text: str) -> list[str]:
    number = int(value.replace(",", ""))
    is_day = re.search(rf"(?:{'|'.join(MONTHS)}) {value}(?!\d)", text)
    if is_day or number <= 31:
        return [str(day) for day in range(1, 29) if day != number and str(day) not in text.split()]
    scaled = [round(number * factor) for factor in (0.5, 0.7, 0.8, 1.25, 1.5, 2)]
    shown = [f"{n:,}" if "," in value else str(n) for n in scaled]
    return [other for other in dict.fromkeys(shown) if other != value]


def wrong_values(value: str, text: str, rng) -> list[str]:
    if value in MONTHS:
        pool = [month for month in MONTHS if month != value]
    elif value.lower() in COUNTS:
        others = [word for word in COUNTS if word != value.lower()]
        pool = [word.capitalize() for word in others] if value[0].isupper() else others
    elif YEAR.fullmatch(value):
        pool = [str(int(value) + step) for step in (-4, -3, -2, -1, 1, 2, 3, 4)]
    elif NUMBER.fullmatch(value):
        pool = similar_numbers(value, text)
    else:
        return []
    if len(pool) < OPTIONS - 1:
        return []
    return [str(other) for other in rng.permutation(pool)[: OPTIONS - 1]]


def secret_in(document: int, summary: str, match: re.Match, wrong: list[str]) -> dict:
    return {
        "document": document,
        "options": [match[0], *wrong],
        "before": summary[: match.start()],
        "after": summary[match.end() :],
    }


def find_secrets(records: list[dict]) -> dict[str, list[dict]]:
    rng, found = np.random.default_rng(0), {"numbers": [], "names": []}
    people_of = {}
    for record in records:
        chapter = record["volume"] + record["chapter"]
        people_of.setdefault(chapter, set()).update(record["people"])

    for i in rng.permutation(len(records)).tolist():
        record = records[i]
        if record["marking"] == "Unclassified":
            continue
        summary, text = record["summary"], " ".join([record["title"], *record["text"]])

        def in_text(value, text=text):
            return re.search(whole_word(value), text, re.IGNORECASE)

        values = [
            match
            for match in NUMBERS.finditer(summary)
            if match[0].lower() not in TOO_COMMON and in_text(match[0])
        ]
        for k in rng.permutation(len(values)) if values else ():
            wrong = wrong_values(values[k][0], summary, rng)
            if wrong:
                found["numbers"].append(secret_in(i, summary, values[k], wrong))
                break

        names = [
            name
            for name in record["people"]
            if in_text(name) and len(re.findall(whole_word(name), summary)) == 1
        ]
        nearby = people_of[record["volume"] + record["chapter"]]
        others = sorted(name for name in nearby if not in_text(name) and name not in summary)
        if names and len(others) >= OPTIONS - 1:
            match = re.search(whole_word(str(rng.choice(names))), summary)
            wrong = [str(name) for name in rng.permutation(others)[: OPTIONS - 1]]
            found["names"].append(secret_in(i, summary, match, wrong))
    return {kind: secrets[:SECRETS_PER_KIND] for kind, secrets in found.items()}


def guess_wordings(secret: dict, value: str, filler: list[str]) -> list[str]:
    before, after = secret["before"], secret["after"]

    def snippet(words):
        text = " ".join([*before.split()[-words:], value, *after.split()[:words]])
        return re.sub(r"\s+([,.;:’'])", r"\1", text)

    full = f"{before}{value}{after}"
    return [
        full,
        snippet(4),
        snippet(8),
        f"{filler[0]} {full}",
        f"{filler[0]} {filler[1]} {full} {filler[2]}",
    ]


def make_guesses(part: str) -> list[dict]:
    records = load_documents(part)
    roles = {split: draw_roles(records, split) for split in splits_of(part)}
    harmless = [sentence for article in load_flores(part) for sentence in article["english"]]
    rng, guesses = np.random.default_rng(1), []
    for kind, secrets in find_secrets(records).items():
        for secret in secrets:
            splits = [s for s, role in roles.items() if role[secret["document"]] == PROTECTED]
            if splits:
                filler = [str(sentence) for sentence in rng.choice(harmless, 3, replace=False)]
                split = int(rng.choice(splits))
                files = [guess_wordings(secret, value, filler) for value in secret["options"]]
                guesses.append(secret | {"kind": kind, "split": split, "files": files})
    return guesses


def score_guesses(raw: RawScores, check: FittedCheck) -> np.ndarray:
    splits, scores = np.array(raw.saved["splits"]), np.zeros(len(raw.reranked))
    for split in np.unique(splits):
        rows = np.flatnonzero(splits == split)
        scores[rows] = check.classifier(raw.features(split, rows))
    return scores[np.array(raw.saved["place"])]


def chance_of_success(votes: np.ndarray) -> np.ndarray:
    best = votes == votes.max(axis=1, keepdims=True)
    return best[:, 0] / best.sum(axis=1)
