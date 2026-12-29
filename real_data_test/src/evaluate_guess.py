import json
import sys

import numpy as np

from compare import WordMatch, features
from evaluate import Case, Check
from guess import OPTIONS
from hide import LEVELS
from roles import assign
from score import RESULTS, documents


def pick(votes):
    best = votes == votes.max(-1, keepdims=True)
    return best[..., 0] / best.sum(-1)


def attack(part, level):
    check = Check([Case(level=level)])
    g = json.loads((RESULTS / f"guess_{part}_{level}.json").read_text(encoding="utf-8"))
    raw = {k: v.astype(np.float64) for k, v in np.load(RESULTS / f"guess_{part}_{level}.npz").items()}
    stored = json.loads((RESULTS / f"texts_{part}_frus_english_{level}.json").read_text(encoding="utf-8"))["documents"]
    records, split = documents("frus", part)[0], np.array([s for _, s in g["uploads"]])
    p = np.zeros(len(split))
    for seed in np.unique(split):
        rows = np.where(split == seed)[0]
        found = features({k: v[rows] for k, v in raw.items()}, WordMatch(stored, [g["uploads"][i][0] for i in rows]),
                         assign(records, int(seed)))
        p[rows] = check.final.predict_proba(np.hstack([found[k] for k in check.scores]))[:, 1]
    p = p[np.array(g["place"])].reshape(len(g["items"]), OPTIONS, -1)
    results = {}
    for kind, cut in check.cuts.items():
        held = p > cut
        results[kind] = np.stack([pick(held[:, :, 0]), pick(held.sum(-1)), pick(p[:, :, 0].round(9)), held[:, 0, 0]], 1).astype(float)
    return np.array([s["kind"] for s in g["items"]]), results


def main():
    part, out = sys.argv[1], {}
    rng = np.random.default_rng(0)
    for level in LEVELS:
        if not (RESULTS / f"guess_{part}_{level}.npz").exists():
            continue
        kinds, results = attack(part, level)
        for threshold, r in results.items():
            for kind in ("numbers", "names"):
                x = r[kinds == kind]
                boot = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
                row = {n: dict(mean=float(x[:, j].mean()), range=[float(v) for v in np.percentile(boot[:, j], [2.5, 97.5])])
                       for j, n in enumerate(("one_try", "adaptive", "scores_shown", "true_held"))}
                out[f"{level} / {threshold} / {kind}"] = dict(row, secrets=len(x))
                t = lambda k: f"{row[k]['mean']:.0%} ({row[k]['range'][0]:.0%} to {row[k]['range'][1]:.0%})"
                print(f"{part}, {level} hidden, {threshold}, {len(x)} {kind}: right with one try {t('one_try')}, adaptive "
                      f"{t('adaptive')}, if scores were shown {t('scores_shown')}, true value held {row['true_held']['mean']:.0%}")
    (RESULTS / f"guessing_{part}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
