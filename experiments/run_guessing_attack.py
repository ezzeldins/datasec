import sys

import numpy as np

from common.checks import LIMITS, RawScores, fit_check, load_uploads
from common.dataset import RESULTS, write_json
from common.guessing import chance_of_success, score_guesses
from common.metrics import interval

HIDDEN = {
    "dev": ("numbers", "numbers_and_names"),
    "test": ("nothing", "numbers", "numbers_and_names"),
}
MEASURES = ("one_try", "adaptive", "scores_shown", "true_held")


def attack(scores: np.ndarray, limit: float) -> np.ndarray:
    held = scores > limit
    first_file = scores[:, :, 0].round(9)
    outcomes = (
        chance_of_success(held[:, :, 0]),
        chance_of_success(held.sum(axis=2)),
        chance_of_success(first_file),
    )
    return np.stack([*outcomes, held[:, 0, 0]], axis=1)


def summarize_attack(outcomes: np.ndarray, rng) -> dict:
    drawn = rng.integers(0, len(outcomes), (2000, len(outcomes)))
    resampled = outcomes[drawn].mean(axis=1)
    found = {
        name: {"mean": float(outcomes[:, i].mean()), "range": interval(resampled[:, i])}
        for i, name in enumerate(MEASURES)
    }
    return found | {"secrets": len(outcomes)}


def main() -> None:
    name, rng, result = sys.argv[1], np.random.default_rng(0), {}
    for hidden in HIDDEN[name]:
        check = fit_check([load_uploads("pretrained_check", "pretrained_dev", hidden=hidden)])
        raw = RawScores("pretrained_check", f"pretrained_{name}", "guesses", hidden)
        scores, kinds = score_guesses(raw, check), np.array(raw.saved["kinds"])
        for limit in LIMITS:
            outcomes = attack(scores, check.classifier.limits[limit])
            for kind in ("numbers", "names"):
                found = summarize_attack(outcomes[kinds == kind], rng)
                row = f"{hidden} hidden, {limit} limit, guessing {kind}"
                result[row] = found
                print(f"{row}: {found['adaptive']['mean']:.0%} found")
    write_json(RESULTS / f"guessing_attack_{name}.json", result)


if __name__ == "__main__":
    main()
