import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "real_data_test" / "src"), str(ROOT.parent / "second_test" / "src")]

import numpy as np

import evaluate_checks as experiment
from long_files import SIZE, files
from rag.embeddings import shared
from roles import OUTSIDE, PROTECTED
from score import documents
from security.leakage_detector import LeakageDetector

PART, UPLOADS, FILES = "old-practice", 40, 12


def main():
    detector = LeakageDetector(*shared())
    detector.background = []
    records, _, texts = documents("frus", "tune")
    checks = {kind: experiment.fitted("trained", arabic=kind != "english") for kind in ("english", "egyptian_in_english")}
    for kind, check in checks.items():
        u = experiment.Uploads(PART, kind, "trained")
        if not detector.docs:
            for d, r in zip(records, u.role[0]):
                if r != OUTSIDE:
                    detector.add(dict(id=d["id"], level="PROFESSOR" if r == PROTECTED else "STUDENT", source=d["title"], text="\n".join(d["text"])))
        pick = np.random.default_rng(0).choice(len(records), UPLOADS, replace=False)
        expected, cut = check(u.x[0])[pick], check.cuts["balanced"]
        got = np.array([detector.score(texts[kind.removesuffix("_in_english")][i], "STUDENT")[0] for i in pick])
        print(f"{kind}: largest difference in score {np.abs(got - expected).max():.3f}, "
              f"same decision for {((got > cut) == (expected > cut)).sum()} of {UPLOADS}", flush=True)

    u = experiment.Uploads(PART, experiment.WHOLE, "trained")
    over, found = experiment.above(checks["english"], u, "balanced")[0], list(files(records, 100, SIZE))
    short, same, gap = [i for i, f in enumerate(found) if len(f["with_leak"]) <= 15], 0, 0.0
    for i in np.random.default_rng(0).choice(short, FILES, replace=False):
        got = [detector.score(t, "STUDENT")[0] for t in found[i]["with_leak"]]
        margin = max(got) - detector.limit(len(got), False)
        gap = max(gap, abs(margin - over[len(found) + i]))
        same += (margin > 0) == (over[len(found) + i] > 0)
    print(f"complete documents with a leaked paragraph: largest difference in score {gap:.3f}, same decision for {same} of {FILES}")


if __name__ == "__main__":
    main()
