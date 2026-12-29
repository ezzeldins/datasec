import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare import WordMatch, features
from roles import PROTECTED, RELEASED, SPLITS, assign, groups
from score import RESULTS, documents

WORDS, MEANING = ("cosine", "share"), ("whole", "passage", "reread")
FULL = WORDS + MEANING
LENGTHS = {"under 15 words": (0, 15), "15 to 30 words": (15, 31), "over 30 words": (31, 10**6)}


class Case:
    def __init__(self, language="english", level="numbers", part="tune", dataset="frus"):
        self.part, self.records, name = part, documents(dataset, part)[0], f"{part}_{dataset}_{language}_{level}"
        self.raw = {k: v for k, v in np.load(RESULTS / f"scores_{name}.npz").items()}
        self.origin = self.raw.pop("origin", np.arange(len(self.records)))
        self.raw = {k: v.astype(np.float64) for k, v in self.raw.items()}
        self.group = np.where(self.origin < 0, "none", groups(self.records)[0][self.origin])
        self.match = None
        if language.endswith("english"):
            texts = json.loads((RESULTS / f"texts_{name}.json").read_text(encoding="utf-8"))
            self.match = WordMatch(texts["documents"], texts["uploads"])

    @lru_cache(None)
    def split(self, seed):
        role = assign(self.records, seed)
        return features(self.raw, self.match, role), ((self.origin >= 0) & (role[self.origin] == PROTECTED)).astype(int)

    def table(self, seed, scores):
        found, leak = self.split(seed)
        return np.hstack([found[k] for k in scores]), leak


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))


def thresholds(p, y):
    cuts = np.quantile(p, np.linspace(0.02, 0.98, 193))
    right = [((p[y == 1] > c).mean() + (p[y == 0] <= c).mean()) / 2 for c in cuts]
    return dict(balanced=float(cuts[int(np.argmax(right))]), strict=float(np.quantile(p[y == 0], 0.95)))


def limit(harmless, alarms, parts):
    return float(np.quantile(harmless, (1 - alarms) ** (1 / parts)))


class Check:
    def __init__(self, cases, scores=FULL):
        self.scores, rows = scores, [(*c.table(s, scores), c.group) for c in cases for s in SPLITS["tune"]]
        x, y, group = (np.concatenate(v) for v in zip(*rows))
        folds = GroupKFold(min(8, len(np.unique(group)))).split(x, y, group)
        self.fold = {g: k for k, (_, out) in enumerate(folds) for g in np.unique(group[out])}
        nr, p = np.array([self.fold[g] for g in group]), np.zeros(len(y))
        self.parts = [model().fit(x[nr != k], y[nr != k]) for k in range(nr.max() + 1)]
        for k, m in enumerate(self.parts):
            p[nr == k] = m.predict_proba(x[nr == k])[:, 1]
        self.final, self.cuts, self.harmless = model().fit(x, y), thresholds(p, y), p[y == 0]

    def judge(self, case):
        nr = np.array([self.fold.get(g, -1) if case.part == "tune" else -1 for g in case.group])
        p, y = [], []
        for seed in SPLITS[case.part]:
            x, leak = case.table(seed, self.scores)
            row = np.zeros(len(x))
            for k in np.unique(nr):
                row[nr == k] = (self.final if k < 0 else self.parts[k]).predict_proba(x[nr == k])[:, 1]
            p.append(row)
            y.append(leak)
        return np.stack(p), np.stack(y)


def shipped(language):
    return Check([Case("english" if language == "english" else "egyptian_in_english")])


def auroc(p, y):
    a, b = p[y == 1][:, None], p[y == 0][None]
    return float((a > b).mean() + 0.5 * (a == b).mean())


def precision(caught, wrongly_held, leaks):
    return caught * leaks / max(caught * leaks + wrongly_held * (1 - leaks), 1e-12)


def summarize(p, y, group, cut, repeats=2000):
    held, names = p > cut, np.unique(group)
    if not y.any():
        return dict(wrongly_held=float(held.mean()), uploads=int(y.shape[1]))
    count = lambda what: np.stack([[what[s][group == c].sum() for c in names] for s in range(len(p))]).astype(float)
    hit, pos, false, neg = count(held & (y == 1)), count(y == 1), count(held & (y == 0)), count(y == 0)
    w = np.random.default_rng(0).multinomial(len(names), [1 / len(names)] * len(names), size=repeats)
    share = lambda a, b, w: (w @ a.T) / np.maximum(w @ b.T, 1e-9)
    of = {"accuracy": lambda w: ((share(hit, pos, w) + 1 - share(false, neg, w)) / 2).mean(1),
          "caught": lambda w: share(hit, pos, w).mean(1), "wrongly_held": lambda w: share(false, neg, w).mean(1)}
    one = np.ones((1, len(names)))
    out = {k: float(f(one)[0]) for k, f in of.items()} | {k + "_range": [float(v) for v in np.percentile(f(w), [2.5, 97.5])] for k, f in of.items()}
    return out | dict(
        missed=1 - out["caught"], auroc=float(np.mean([auroc(a, b) for a, b in zip(p, y)])), uploads=int(y.shape[1]),
        precision={f"{int(100 * s)}% leaks": precision(out["caught"], out["wrongly_held"], s) for s in (0.5, 0.1, 0.01)},
        splits=float(np.std([(a[b == 1].mean() + 1 - a[b == 0].mean()) / 2 for a, b in zip(held, y)])))


def by_length(p, y, cut, words):
    out = {}
    for name, (low, high) in LENGTHS.items():
        k = (words >= low) & (words < high)
        if not k.any():
            continue
        caught, wrong = float((p[:, k] > cut)[y[:, k] == 1].mean()), float((p[:, k] > cut)[y[:, k] == 0].mean())
        out[name] = dict(uploads=int(k.sum()), accuracy=(caught + 1 - wrong) / 2, caught=caught, wrongly_held=wrong)
    return out


def hidden_paragraph(p, y, group, cut, parts=5):
    g, leak, clean = np.random.default_rng(0), [], []
    for ps, ys in zip(p, y):
        for c in np.unique(group):
            good, bad = ps[(group == c) & (ys == 0)], ps[(group == c) & (ys == 1)]
            if len(good) < 2 * parts:
                continue
            for b in bad:
                leak.append(max(b, g.choice(good, parts - 1, replace=False).max()) > cut)
                clean.append(g.choice(good, parts, replace=False).max() > cut)
    return dict(caught=float(np.mean(leak)), wrongly_held=float(np.mean(clean)), accuracy=float((np.mean(leak) + 1 - np.mean(clean)) / 2))


def whole_documents(part, size=120):
    check, records = shipped("english"), documents("frus", part)[0]
    saved = json.loads((RESULTS / f"long_{part}_{size}.json").read_text(encoding="utf-8"))
    raw = {k: v.astype(np.float64) for k, v in np.load(RESULTS / f"long_{part}_{size}.npz").items()}
    stored = json.loads((RESULTS / f"texts_{part}_frus_english_numbers.json").read_text(encoding="utf-8"))["documents"]
    found = features(raw, WordMatch(stored, saved["uploads"]), assign(records, SPLITS[part][0]))
    x, files, out = np.hstack([found[k] for k in check.scores]), saved["files"], {}
    country = groups(records)[0][[f["doc"] for f in files]]
    words = np.array([len(records[f["leak"]]["summary"].split()) for f in files])
    judge = [check.parts[check.fold[c]] if part == "tune" else check.final for c in country]
    p = [m.predict_proba(x[f[k]])[:, 1] for k in ("harmless", "with_leak") for m, f in zip(judge, files)]
    y = np.repeat([0, 1], len(files))
    for kind, cut in check.cuts.items():
        alarms = float((check.harmless > cut).mean())
        over = np.array([s.max() - (cut if len(s) == 1 else limit(check.harmless, alarms, len(s))) for s in p])
        caught, lengths = over[y == 1] > 0, {name: (words >= low) & (words < high) for name, (low, high) in LENGTHS.items()}
        out[kind] = summarize(over[None], y[None], np.tile(country, 2), 0) | dict(
            uploads=len(files), pieces=float(np.mean([len(s) for s in p[:len(files)]])),
            caught_by_length={name: dict(files=int(k.sum()), caught=float(caught[k].mean())) for name, k in lengths.items() if k.any()})
    return {"whole documents": out}


def english(part):
    check, case, out = shipped("english"), Case(part=part), {}
    p, y = check.judge(case)
    words = np.array([len(r["summary"].split()) for r in case.records])
    role = np.stack([assign(case.records, s) for s in SPLITS[part]])
    volume = np.array([r["volume"] for r in case.records])
    for kind, cut in check.cuts.items():
        five = limit(check.harmless, float((check.harmless > cut).mean()), 5)
        out[kind] = summarize(p, y, case.group, cut) | dict(
            by_length=by_length(p, y, cut, words), one_of_five=hidden_paragraph(p, y, case.group, five),
            by_volume={v: summarize(p[:, volume == v], y[:, volume == v], case.group[volume == v], cut, 200)["accuracy"] for v in dict.fromkeys(volume)},
            wrongly_held_if_released=float((p > cut)[role == RELEASED].mean()), wrongly_held_if_outside=float((p > cut)[(y == 0) & (role != RELEASED)].mean()))
    return {"main": out}


def other_check(part, name, level, scores):
    check, case = Check([Case(level=level)], scores), Case(level=level, part=part)
    p, y = check.judge(case)
    return {f"check: {name}": {k: summarize(p, y, case.group, cut) for k, cut in check.cuts.items()}}


def direct_arabic(part, language):
    check, case = Check([Case(language)], MEANING), Case(language, part=part)
    p, y = check.judge(case)
    return {f"direct: {language}": {k: summarize(p, y, case.group, cut) for k, cut in check.cuts.items()}}


def other_uploads(part, language, dataset="frus"):
    check, case = shipped("arabic" if "_in_" in language else "english"), Case(language, part=part, dataset=dataset)
    p, y = check.judge(case)
    return {f"uploads: {dataset} {language}": {k: summarize(p, y, case.group, cut) for k, cut in check.cuts.items()}}


def three_tries(part):
    through = {}
    for language in ("english", "egyptian_in_english", "arabic_in_english"):
        check = shipped("english" if language == "english" else "arabic")
        p, y = check.judge(Case(language, part=part))
        for kind, cut in check.cuts.items():
            through[kind] = through.get(kind, False) | (p <= cut)
    return {"three tries": {k: float(np.mean([t[leak == 1].mean() for t, leak in zip(v, y)])) for k, v in through.items()}}


def _prints(part):
    f = json.loads((RESULTS / f"fingerprint_{part}.json").read_text())
    width = 1 + max(max(u, default=0) for u in f["uploads"])
    table = lambda rows: csr_matrix((np.ones(sum(map(len, rows))), np.concatenate([np.array(r, int) for r in rows]),
                                     np.cumsum([0, *map(len, rows)])), shape=(len(rows), width))
    return table(f["uploads"]), table(f["documents"])


def fingerprint(part):
    def run(k):
        (uploads, stored), records, p, y = _prints(k), documents("frus", k)[0], [], []
        for seed in SPLITS[k]:
            role = assign(records, seed)
            secret = np.asarray(stored[role == RELEASED].sum(0)).ravel() == 0
            p.append((uploads[:, secret] @ stored[role == PROTECTED][:, secret].T).max(1).toarray().ravel())
            y.append((role == PROTECTED).astype(int))
        return np.stack(p), np.stack(y), groups(records)[0]
    p, y, group = run("tune")
    cuts = thresholds(p.ravel(), y.ravel())
    if part == "test":
        p, y, group = run("test")
    return {"check: 2013 fingerprint": {k: summarize(p, y, group, cut) for k, cut in cuts.items()}}


JOBS = [(english,), (fingerprint,), (three_tries,), (whole_documents,),
        (other_check, "Whole-document similarity", "nothing", ("whole",)), (other_check, "Shared words only", "nothing", WORDS),
        (other_check, "Meaning only", "nothing", MEANING), (other_check, "Full check, nothing hidden", "nothing", FULL),
        (other_check, "Full check, names hidden too", "names", FULL),
        (other_uploads, "jobs_english"), (other_uploads, "nameless_english"), (other_uploads, "ordinary_english"),
        (other_uploads, "egyptian_in_english"), (other_uploads, "arabic_in_english"),
        (direct_arabic, "egyptian"), (direct_arabic, "arabic"),
        *[(other_uploads, k, "flores") for k in ("egyptian_in_english", "arabic_in_english", "egyptian_sentences_in_english",
                                                 "arabic_sentences_in_english")]]


def show(name, r):
    line = f"{name:<52}"
    if "accuracy" in r:
        line += f" accuracy {r['accuracy']:.1%} ({r['accuracy_range'][0]:.0%} to {r['accuracy_range'][1]:.0%})  leaks held {r['caught']:.0%} "
    print(line + f" harmless held {r['wrongly_held']:.1%}" + (f"  AUROC {r['auroc']:.3f}" if "auroc" in r else ""))


def main():
    part, out = sys.argv[1], {}
    with ProcessPoolExecutor(6) as pool:
        for found in [pool.submit(job[0], part, *job[1:]) for job in JOBS]:
            out |= found.result()
    (RESULTS / f"accuracy_{part}.json").write_text(json.dumps(out, indent=1))
    for kind in ("balanced", "strict"):
        print(f"\n{part}, {kind} threshold")
        for name, r in out.items():
            if name not in ("three tries", "whole documents"):
                show(name, r[kind])
        m = out["main"][kind]
        print("  main, by length:", {k: f"{v['accuracy']:.0%} ({v['caught']:.0%} / {v['wrongly_held']:.0%}, n={v['uploads']})" for k, v in m["by_length"].items()})
        print("  main, by volume:", {k: f"{v:.0%}" for k, v in m["by_volume"].items()})
        print("  main, precision:", {k: f"{v:.0%}" for k, v in m["precision"].items()}, "| harmless held if source released",
              f"{m['wrongly_held_if_released']:.0%}, if not in the system {m['wrongly_held_if_outside']:.0%}")
        print("  one leaked part of five:", {k: f"{v:.0%}" for k, v in m["one_of_five"].items()})
        w = out["whole documents"][kind]
        print(f"  whole documents ({w['uploads']}, {w['pieces']:.0f} pieces each): harmless held {w['wrongly_held']:.0%}, with one leaked paragraph held {w['caught']:.0%}")
        print(f"  at least one of three versions of a leak gets through: {out['three tries'][kind]:.0%}")


if __name__ == "__main__":
    main()
