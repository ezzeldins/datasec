import numpy as np

from common.checks import FittedCheck, RawScores, finetuned_check, fit_check, load_uploads
from common.dataset import RESULTS, chapters_of, load_documents, write_json
from common.guessing import chance_of_success, score_guesses
from common.metrics import interval
from secure_rag.config import OTHER_PEOPLE_OVERLAP, SAME_PERSON_OVERLAP
from secure_rag.leak_check.near_copy import is_near_copy, key_words
from secure_rag.leak_check.number_hiding import hide_numbers_and_amounts
from secure_rag.leak_check.text_processing import pieces

HIDDEN = ("nothing", "numbers", "numbers_and_names")
SECRET_KINDS = ("numbers", "names")
SHORT_FILES_FIRST = (1, 2, 0, 3, 4)
ORDERS, EARLIER_FILES, SAMPLE = 20, 19, 200
LIMITS = {"same person": SAME_PERSON_OVERLAP, "another person": OTHER_PEOPLE_OVERLAP}
ACCOUNTS = {"one account": SAME_PERSON_OVERLAP, "a new account each time": OTHER_PEOPLE_OVERLAP}


def fingerprint(text: str) -> list[frozenset[str]]:
    return [key_words(hide_numbers_and_amounts(piece)) for piece in pieces(text)]


def held_guesses(raw: RawScores, check: FittedCheck) -> np.ndarray:
    return score_guesses(raw, check) > check.classifier.limits["balanced"]


def guess_without_rule(held: np.ndarray) -> np.ndarray:
    rounds = range(1, held.shape[2] + 1)
    return np.stack([chance_of_success(held[:, :, :done].sum(axis=2)) for done in rounds], axis=1)


def guess_with_rule(held: np.ndarray, files: list, place: np.ndarray, limit: float, rng):
    secrets, options, versions = held.shape
    found = np.zeros((secrets, versions))
    for secret in range(secrets):
        seen, tries, votes = [], np.zeros(options), np.zeros(options)
        for done, version in enumerate(SHORT_FILES_FIRST):
            for option in rng.permutation(options):
                file = files[place[secret, option, version]]
                if not any(is_near_copy(file, old, limit) for old in seen):
                    tries[option] += 1
                    votes[option] += held[secret, option, version]
                seen.append(file)
            belief = np.where(tries == 0, 0.5, votes / np.maximum(tries, 1))
            found[secret, done] = chance_of_success(belief[None])[0]
    return found


def summarize_rounds(found: np.ndarray, kinds: np.ndarray) -> dict:
    rng, result = np.random.default_rng(0), {}
    for kind in SECRET_KINDS:
        mine = found[kinds == kind]
        resampled = mine[rng.integers(0, len(mine), (2000, len(mine)))].mean(axis=1)
        result[kind] = {
            "found": mine.mean(axis=0).tolist(),
            "range": [interval(after_round) for after_round in resampled.T],
        }
    return result


def guessing_by_uploads() -> dict:
    result = {}
    for hidden in HIDDEN:
        check = fit_check([load_uploads("pretrained_check", "pretrained_dev", hidden=hidden)])
        raw = RawScores("pretrained_check", "pretrained_test", "guesses", hidden)
        found, kinds = guess_without_rule(held_guesses(raw, check)), np.array(raw.saved["kinds"])
        result[f"pretrained check, {hidden} hidden"] = summarize_rounds(found, kinds)

    raw = RawScores("post_hoc", "pretrained_test", "guesses", reranker="finetuned")
    held, kinds = held_guesses(raw, finetuned_check()), np.array(raw.saved["kinds"])
    result["fine-tuned check"] = summarize_rounds(guess_without_rule(held), kinds)
    files = [fingerprint(text) for text in raw.saved["uploads"]]
    place = np.array(raw.saved["place"])
    for accounts, limit in ACCOUNTS.items():
        rng = np.random.default_rng(0)
        games = [guess_with_rule(held, files, place, limit, rng) for _ in range(ORDERS)]
        found = summarize_rounds(np.mean(games, axis=0), kinds)
        result[f"fine-tuned check, near copies held, {accounts}"] = found
    return result


def false_alarms(files: list, chapters: np.ndarray, limit: float, same_topic: bool) -> float:
    rng, alarms = np.random.default_rng(0), []
    for new in rng.permutation(len(files))[:SAMPLE]:
        others = chapters == chapters[new] if same_topic else np.full(len(files), True)
        others[new] = False
        earlier = rng.permutation(np.flatnonzero(others))[:EARLIER_FILES]
        alarms.append(any(is_near_copy(files[new], files[old], limit) for old in earlier))
    return float(np.mean(alarms))


def main() -> None:
    records = load_documents("finetuned_test")
    chapters = chapters_of(records)
    summaries = [fingerprint(record["summary"]) for record in records]
    documents = [fingerprint("\n".join(record["text"])) for record in records]
    translated = RawScores(
        "finetuned_check", "finetuned_test", "egyptian_translated", reranker="finetuned"
    )
    from_arabic = [fingerprint(text) for text in translated.saved["uploads"]]
    linked = [
        is_near_copy(new, old, SAME_PERSON_OVERLAP)
        for new, old in zip(from_arabic, summaries, strict=True)
    ]
    result = {
        "guessing": guessing_by_uploads(),
        "translated copies linked": float(np.mean(linked)),
        "false alarms": {
            f"{length}, {topic}, {person}": false_alarms(files, chapters, limit, same_topic)
            for length, files in (("summary", summaries), ("complete document", documents))
            for topic, same_topic in (("same topic", True), ("any topic", False))
            for person, limit in LIMITS.items()
        },
    }
    write_json(RESULTS / "near_copy_rule.json", result)


if __name__ == "__main__":
    main()
