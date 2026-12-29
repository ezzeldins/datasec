import sys
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "real_data_test" / "src"))
import numpy as np
from sklearn.model_selection import GroupKFold

import compare
from compare import all_scores, closest, features
from evaluate import FULL, model, thresholds
from roles import PROTECTED, RELEASED

FEW, MANY = (4, 2), (8, 4)
SCORES = (*FULL, "chance")


@contextmanager
def reading(size):
    before = dict(compare.READ)
    compare.READ.update({PROTECTED: size[0], RELEASED: size[1]})
    try:
        yield
    finally:
        compare.READ.update(before)


def chance(raw, match, role):
    near = closest(all_scores(raw, match, role), role)
    protected, released = (np.take_along_axis(raw["reread"], near[k], 1) for k in (PROTECTED, RELEASED))
    return np.logaddexp.reduce(protected, 1) - np.logaddexp(np.logaddexp.reduce(released, 1), 0)


def numbers(raw, match, role, trained):
    with reading(MANY if trained else FEW):
        found = features(raw, match, role)
        return np.hstack([found[k] for k in FULL] + ([chance(raw, match, role)[:, None]] if trained else []))


class Fit:
    def __init__(self, x, y, group, folds=8):
        p = np.zeros(len(y))
        for a, b in GroupKFold(folds).split(x, y, group):
            p[b] = model().fit(x[a], y[a]).predict_proba(x[b])[:, 1]
        self.model, self.cuts, self.harmless = model().fit(x, y), thresholds(p, y), p[y == 0]

    def __call__(self, x):
        return self.model.predict_proba(x)[:, 1]
