import numpy as np

BASE_RATES = (0.5, 0.1, 0.01)
LENGTHS = {
    "under 15 words": (0, 15),
    "15 to 30 words": (15, 31),
    "over 30 words": (31, 10**6),
}


def auroc(scores: np.ndarray, leaks: np.ndarray) -> float:
    above, below = scores[leaks == 1][:, None], scores[leaks == 0][None]
    return float((above > below).mean() + 0.5 * (above == below).mean())


def precision(caught: float, wrongly_held: float, base_rate: float) -> float:
    leaks, harmless = caught * base_rate, wrongly_held * (1 - base_rate)
    return leaks / max(leaks + harmless, 1e-12)


class GroupedRates:
    def __init__(self, held: np.ndarray, leaks: np.ndarray, chapters: np.ndarray):
        self.names = np.unique(chapters)
        self.caught = self._count(held & (leaks == 1), chapters)
        self.leaks = self._count(leaks == 1, chapters)
        self.wrongly_held = self._count(held & (leaks == 0), chapters)
        self.harmless = self._count(leaks == 0, chapters)

    def _count(self, chosen, chapters):
        counts = [[split[chapters == name].sum() for name in self.names] for split in chosen]
        return np.array(counts, float).T

    def rates(self, weights: np.ndarray) -> dict[str, np.ndarray]:
        caught = (weights @ self.caught) / np.maximum(weights @ self.leaks, 1e-9)
        wrong = (weights @ self.wrongly_held) / np.maximum(weights @ self.harmless, 1e-9)
        return {
            "accuracy": ((caught + 1 - wrong) / 2).mean(axis=1),
            "caught": caught.mean(axis=1),
            "wrongly_held": wrong.mean(axis=1),
        }

    def observed(self) -> dict[str, float]:
        everything = np.ones((1, len(self.names)))
        return {name: float(value[0]) for name, value in self.rates(everything).items()}

    def resampled(self, repeats: int = 2000) -> dict[str, np.ndarray]:
        chapters = len(self.names)
        rng = np.random.default_rng(0)
        weights = rng.multinomial(chapters, [1 / chapters] * chapters, size=repeats)
        return self.rates(weights)


def interval(values: np.ndarray) -> list[float]:
    return [float(value) for value in np.percentile(values, [2.5, 97.5])]


def summarize(scores, leaks, chapters, limit: float = 0) -> dict:
    held = scores > limit
    if not leaks.any():
        return {"wrongly_held": float(held.mean()), "uploads": leaks.shape[1]}
    grouped = GroupedRates(held, leaks, chapters)
    result = grouped.observed()
    result |= {f"{name}_range": interval(v) for name, v in grouped.resampled().items()}
    caught, wrong = result["caught"], result["wrongly_held"]
    per_split = [
        (h[y == 1].mean() + 1 - h[y == 0].mean()) / 2 for h, y in zip(held, leaks, strict=True)
    ]
    return result | {
        "missed": 1 - caught,
        "auroc": float(np.mean([auroc(s, y) for s, y in zip(scores, leaks, strict=True)])),
        "uploads": leaks.shape[1],
        "precision": {f"{int(100 * p)}% leaks": precision(caught, wrong, p) for p in BASE_RATES},
        "splits": float(np.std(per_split)),
    }


def lead(scores, other_scores, leaks, chapters) -> dict:
    ours = GroupedRates(scores > 0, leaks, chapters)
    other = GroupedRates(other_scores > 0, leaks, chapters)
    gap = ours.resampled()["accuracy"] - other.resampled()["accuracy"]
    points = ours.observed()["accuracy"] - other.observed()["accuracy"]
    return {"points": points, "range": interval(gap)}


def by_length(scores, leaks, words: np.ndarray, limit: float = 0) -> dict:
    found = {}
    for name, (shortest, longest) in LENGTHS.items():
        chosen = (words >= shortest) & (words < longest)
        if chosen.any():
            held, y = scores[:, chosen] > limit, leaks[:, chosen]
            caught, wrong = float(held[y == 1].mean()), float(held[y == 0].mean())
            found[name] = {
                "uploads": int(chosen.sum()),
                "accuracy": (caught + 1 - wrong) / 2,
                "caught": caught,
                "wrongly_held": wrong,
            }
    return found


def by_volume(scores, leaks, chapters, volumes: np.ndarray, limit: float = 0) -> dict:
    found = {}
    for volume in dict.fromkeys(volumes):
        mine = volumes == volume
        grouped = GroupedRates(scores[:, mine] > limit, leaks[:, mine], chapters[mine])
        found[str(volume)] = grouped.observed()["accuracy"]
    return found
