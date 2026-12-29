import numpy as np

PROTECTED, RELEASED, OUTSIDE = 0, 1, 2
SPLITS = dict(tune=range(100, 110), test=range(10))


def groups(records):
    if "volume" in records[0]:
        return np.array([r["volume"] + r["chapter"] for r in records]), np.array([r["marking"] != "Unclassified" for r in records])
    return np.array([r["domain"] for r in records]), np.ones(len(records), bool)


def assign(records, seed):
    group, restricted = groups(records)
    g, role = np.random.default_rng(seed), np.full(len(records), RELEASED)
    for c in np.unique(group):
        i = g.permutation(np.where((group == c) & restricted)[0])
        half, rest = round(len(i) / 2), round(0.75 * len(i))
        role[i[:half]], role[i[half:rest]], role[i[rest:]] = PROTECTED, RELEASED, OUTSIDE
    return role
