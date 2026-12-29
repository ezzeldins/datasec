import json
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE.parent / "real_data_test" / "src"), str(HERE / "src")]
import numpy as np

from check import Fit, numbers
from compare import WordMatch
from evaluate import auroc, by_length, limit, shipped, summarize
from roles import OUTSIDE, PROTECTED, RELEASED, assign, groups
from score_uploads import READERS, SUMMARIES, WHOLE, WORK, seeds, source, whole_files

PRACTICE = ("old-practice", "limits")
LIMITS = ("balanced", "strict")


class Uploads:
    def __init__(self, part, kind, reader):
        self.records = source(part)[0]
        self.group, self.volume = groups(self.records)[0], np.array([d["volume"] for d in self.records])
        name, self.files = f"{part}_{kind}", None
        a, texts = np.load(WORK / f"{name}.npz"), json.loads((WORK / f"{name}.json").read_text(encoding="utf-8"))
        raw = dict(whole=a["whole"].astype(np.float64), passage=a["passage"].astype(np.float64),
                   reread=np.load(WORK / f"{name}_{reader}.npz")["reread"].astype(np.float64))
        match = WordMatch(json.loads((WORK / f"{part}_documents.json").read_text(encoding="utf-8"))["texts"], texts)
        self.role = np.stack([assign(self.records, s) for s in seeds(part, kind)])
        self.x = np.stack([numbers(raw, match, r, trained=reader == "trained") for r in self.role])
        self.y = (self.role == PROTECTED).astype(int)
        if kind == WHOLE:
            place, (docs, found) = {t: i for i, t in enumerate(texts)}, whole_files(part, self.records)
            self.files, self.y = [[place[t] for t in f] for f in found], np.repeat([0, 1], len(docs))[None]
            self.group, self.volume = np.tile(self.group[docs], 2), np.tile(self.volume[docs], 2)


def learn(cases, keep=lambda c: slice(None)):
    rows = [(c.x[s][keep(c)], c.y[s][keep(c)], c.group[keep(c)]) for c in cases for s in range(len(c.x))]
    return Fit(*(np.concatenate(v) for v in zip(*rows)))


@lru_cache(None)
def fitted(reader, arabic):
    if reader == "first":
        return shipped("arabic" if arabic else "english")
    return learn([Uploads(p, "egyptian_in_english" if arabic else "english", "trained") for p in PRACTICE])


def above(check, u, name):
    run, cut = check if isinstance(check, Fit) else lambda x: check.final.predict_proba(x)[:, 1], check.cuts[name]
    if u.files is None:
        return np.stack([run(x) for x in u.x]) - cut
    p, alarms = run(u.x[0]), float((check.harmless > cut).mean())
    return np.array([[p[f].max() - (cut if len(f) == 1 else limit(check.harmless, alarms, len(f))) for f in u.files]])


def lead(p, q, y, group, repeats=2000):
    names = np.unique(group)
    w = np.random.default_rng(0).multinomial(len(names), [1 / len(names)] * len(names), size=repeats)
    count = lambda what: np.stack([[what[s][group == c].sum() for c in names] for s in range(len(y))]).astype(float)
    pos, neg = count(y == 1), count(y == 0)

    def accuracy(held, w):
        hit, false = count(held & (y == 1)), count(held & (y == 0))
        return (((w @ hit.T) / np.maximum(w @ pos.T, 1e-9) + 1 - (w @ false.T) / np.maximum(w @ neg.T, 1e-9)) / 2).mean(1)

    one = np.ones((1, len(names)))
    gap = accuracy(p > 0, w) - accuracy(q > 0, w)
    return dict(points=float((accuracy(p > 0, one) - accuracy(q > 0, one))[0]), range=[float(v) for v in np.percentile(gap, [2.5, 97.5])])


def percent(low_high):
    return "{:.1f} to {:.1f}".format(*(100 * v for v in low_high))


def show(what, name, r):
    print(f"{what:<42}{name:<9} accuracy {100 * r['accuracy']:.1f}% ({percent(r['accuracy_range'])})  leaks held {100 * r['caught']:.1f}%  "
          f"harmless held {100 * r['wrongly_held']:.1f}%  AUROC {r['auroc']:.3f}", flush=True)


def practice(kind, reader):
    cases, parts, area = [Uploads(p, kind, reader) for p in PRACTICE], {k: ([], [], []) for k in LIMITS}, []
    for c in cases:
        for v in dict.fromkeys(c.volume):
            fit, mine = learn(cases, lambda k: k.volume != v), c.volume == v
            p, y = np.stack([fit(x[mine]) for x in c.x]), c.y[:, mine]
            area.append(np.mean([auroc(a, b) for a, b in zip(p, y)]))
            for name in LIMITS:
                for store, value in zip(parts[name], (p - fit.cuts[name], y, c.group[mine])):
                    store.append(value)
    out = {k: summarize(np.hstack(p), np.hstack(y), np.concatenate(g), 0) | dict(auroc=float(np.mean(area))) for k, (p, y, g) in parts.items()}
    for name, r in out.items():
        show(f"practice {kind} {reader}", name, r)
    return {f"{kind} {reader}": out}


def test(part, kind):
    out, margins = {k: {} for k in LIMITS}, {}
    for reader in READERS:
        check, u = fitted(reader, "_in_" in kind), Uploads(part, kind, reader)
        for name in LIMITS:
            p = margins[reader, name] = above(check, u, name)
            r = summarize(p, u.y, u.group, 0) | dict(by_volume={
                v: summarize(p[:, u.volume == v], u.y[:, u.volume == v], u.group[u.volume == v], 0, 50)["accuracy"] for v in dict.fromkeys(u.volume)})
            if u.files is None:
                r |= dict(by_length=by_length(p, u.y, 0, np.array([len(d["summary"].split()) for d in u.records])),
                          wrongly_held_if_released=float((p > 0)[u.role == RELEASED].mean()), wrongly_held_if_outside=float((p > 0)[u.role == OUTSIDE].mean()))
            out[name][reader] = r
            show(f"{part} {kind} {reader}", name, r)
    for name in LIMITS:
        gap = out[name]["lead"] = lead(margins["trained", name], margins["first", name], u.y, u.group)
        print(f"{'':<42}{name:<9} lead of the trained check: {100 * gap['points']:+.1f} points ({percent(gap['range'])})", flush=True)
    return {f"{part} {kind}": out}


def main():
    if sys.argv[1] == "practice":
        found = [practice(kind, reader) for kind in ("english", "egyptian_in_english") for reader in READERS]
    else:
        found = [test("sealed", kind) for kind in (*SUMMARIES, WHOLE)] + [test("old-test", kind) for kind in SUMMARIES]
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"{sys.argv[1]}.json").write_text(json.dumps({k: v for f in found for k, v in f.items()}, indent=1))


if __name__ == "__main__":
    main()
