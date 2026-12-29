from functools import partial

import numpy as np
from sklearn.metrics import roc_curve

from common.checks import (
    CHECKS,
    WORD_MEASURES,
    FittedCheck,
    UploadSet,
    finetuned_check,
    fit_check,
    load_uploads,
    pretrained_check,
)
from common.dataset import (
    DEV_PARTS,
    OUTSIDE,
    PROTECTED,
    RELEASED,
    RESULTS,
    SUMMARY_UPLOADS,
    draw_roles,
    splits_of,
    write_json,
)
from common.metrics import GroupedRates, lead, summarize
from secure_rag.leak_check.features import closest

LEFT_OUT = {
    "Shared words": lambda measure, _: measure not in WORD_MEASURES,
    "Meaning of whole texts": lambda measure, _: measure != "document_meaning",
    "Meaning of passages": lambda measure, _: measure != "passage_meaning",
    "Reranker": lambda measure, _: measure not in ("reranker", "source_odds"),
    "Chance of a protected source": lambda measure, _: measure != "source_odds",
    "Comparison with released documents": lambda _, statistic: statistic != "against released",
}
FALSE_ALARMS = np.linspace(0, 1, 201)
SCORE_BINS = np.linspace(0, 1, 41)
FILE_SIZES = {"1–5": (1, 5), "6–15": (6, 15), "16–40": (16, 40), ">40": (41, 10**6)}
load = partial(load_uploads, "finetuned_check")
load_with_base_model = partial(load_uploads, "post_hoc", reranker="base")


def compare_with(
    full: FittedCheck, check: FittedCheck, uploads: UploadSet, full_uploads: UploadSet
) -> dict:
    margins = check.margins(uploads, "balanced")
    reference = full.margins(full_uploads, "balanced")
    return {
        **summarize(margins, uploads.leaks, uploads.chapters),
        "change": lead(margins, reference, uploads.leaks, uploads.chapters),
    }


def ablation(uploads: UploadSet) -> dict:
    full = finetuned_check()
    dev = [load(part, "english_summary", reranker="finetuned") for part in DEV_PARTS]
    result = {"Nothing": compare_with(full, full, uploads, uploads)}
    for name, keep in LEFT_OUT.items():
        result[name] = compare_with(full, fit_check(dev, keep), uploads, uploads)
    base_check = fit_check([load_with_base_model(part) for part in DEV_PARTS])
    base_uploads = load_with_base_model("finetuned_test")
    result["Fine-tuning of the reranker"] = compare_with(full, base_check, base_uploads, uploads)
    return result


def curve(check: FittedCheck, uploads: UploadSet) -> dict:
    caught = []
    for scores, leaks in zip(check.scores(uploads), uploads.leaks, strict=True):
        false_alarms, found, _ = roc_curve(leaks, scores)
        caught.append(np.interp(FALSE_ALARMS, false_alarms, found))
    return {
        "false_alarms": FALSE_ALARMS.round(3).tolist(),
        "caught": np.mean(caught, axis=0).round(4).tolist(),
    }


def score_histogram(check: FittedCheck, uploads: UploadSet) -> dict:
    scores = check.scores(uploads)
    groups = {
        "leaks": uploads.roles == PROTECTED,
        "source released": uploads.roles == RELEASED,
        "source not in the system": uploads.roles == OUTSIDE,
    }
    counts = {
        name: (np.histogram(scores[chosen], SCORE_BINS)[0] / chosen.sum()).round(5).tolist()
        for name, chosen in groups.items()
    }
    return {"edges": SCORE_BINS.round(3).tolist(), "limits": check.classifier.limits, **counts}


def by_file_size() -> dict:
    result = {}
    for reranker, fitted in CHECKS.items():
        uploads = load("finetuned_test", "complete_documents", reranker=reranker)
        held = fitted().margins(uploads, "balanced") > 0
        sizes = np.array([len(file) for file in uploads.files])
        result[reranker] = {}
        for name, (fewest, most) in FILE_SIZES.items():
            mine = (sizes >= fewest) & (sizes <= most)
            rates = GroupedRates(held[:, mine], uploads.leaks[:, mine], uploads.chapters[mine])
            result[reranker][name] = {"files": int(mine.sum()), **rates.observed()}
    return result


def finding_the_source(kind: str) -> dict:
    uploads, found = load("finetuned_test", kind, reranker="finetuned"), []
    for split in splits_of("finetuned_test"):
        roles = draw_roles(uploads.records, split)
        leaks, stored = np.flatnonzero(roles == PROTECTED), np.flatnonzero(roles != OUTSIDE)
        cells = np.ix_(leaks, stored)
        similarity, protected = uploads.similarity(split, cells), roles[stored] == PROTECTED
        near, _ = closest(similarity, protected, uploads.design)
        reranked = np.take_along_axis(uploads.reranked[cells], near, axis=1)
        is_source = stored[near] == leaks[:, None]
        by_reranker = is_source[np.arange(len(leaks)), reranked.argmax(axis=1)]
        ranked = [is_source[:, :count].any(axis=1).mean() for count in (1, 4, 8)]
        found.append([*ranked, by_reranker.mean()])
    names = ("closest", "among 4 closest", "among 8 closest", "best for the reranker")
    return dict(zip(names, np.mean(found, axis=0).tolist(), strict=True))


def main() -> None:
    uploads = {
        reranker: load("finetuned_test", "english_summary", reranker=reranker)
        for reranker in CHECKS
    }
    result = {
        "left out": ablation(uploads["finetuned"]),
        "roc curves": {
            "pretrained": curve(pretrained_check(), uploads["pretrained"]),
            "finetuned": curve(finetuned_check(), uploads["finetuned"]),
        },
        "scores": score_histogram(finetuned_check(), uploads["finetuned"]),
        "file sizes": by_file_size(),
        "source": {kind: finding_the_source(kind) for kind in SUMMARY_UPLOADS},
    }
    write_json(RESULTS / "finetuned_check_analysis.json", result)
    for name, found in result["left out"].items():
        print(f"without {name.lower():<40} balanced accuracy {found['accuracy']:.1%}")


if __name__ == "__main__":
    main()
