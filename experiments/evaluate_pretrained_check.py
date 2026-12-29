import sys
from functools import cache, partial

import numpy as np

from common.checks import (
    LIMITS,
    MEANING_MEASURES,
    WORD_MEASURES,
    FittedCheck,
    UploadSet,
    choose_limits,
    fit_check,
    load_uploads,
    pretrained_check,
)
from common.dataset import (
    HUMAN_TRANSLATIONS,
    PROTECTED,
    RELEASED,
    RESULTS,
    chapters_of,
    draw_roles,
    load_documents,
    splits_of,
    summary_lengths,
    write_json,
)
from common.fingerprinting import shared_groups
from common.metrics import LENGTHS, by_length, by_volume, summarize

ALL_MEASURES = WORD_MEASURES + MEANING_MEASURES
OTHER_CHECKS = {
    "whole-document similarity": ("nothing", ("document_meaning",)),
    "shared words only": ("nothing", WORD_MEASURES),
    "meaning only": ("nothing", MEANING_MEASURES),
    "pretrained check, nothing hidden": ("nothing", ALL_MEASURES),
    "pretrained check, names hidden too": ("numbers_and_names", ALL_MEASURES),
}
OTHER_UPLOADS = (
    "names_to_jobs",
    "names_removed",
    "ordinary_articles",
    "egyptian_translated",
    "arabic_translated",
)
THREE_VERSIONS = ("english_summary", "egyptian_translated", "arabic_translated")
PARAGRAPHS = 5
DEV = "pretrained_dev"
load = partial(load_uploads, "pretrained_check")


def measure(check: FittedCheck, uploads: UploadSet) -> dict:
    return {
        limit: summarize(check.margins(uploads, limit), uploads.leaks, uploads.chapters)
        for limit in LIMITS
    }


def leaked_paragraph_among_five(check: FittedCheck, uploads: UploadSet, limit: str) -> dict:
    rng, with_leak, clean = np.random.default_rng(0), [], []
    limit = check.classifier.limit(limit, PARAGRAPHS)
    for scores, leaks in zip(check.scores(uploads), uploads.leaks, strict=True):
        for chapter in np.unique(uploads.chapters):
            mine = uploads.chapters == chapter
            harmless = scores[mine & (leaks == 0)]
            if len(harmless) < 2 * PARAGRAPHS:
                continue
            for leak in scores[mine & (leaks == 1)]:
                others = rng.choice(harmless, PARAGRAPHS - 1, replace=False)
                with_leak.append(max(leak, others.max()) > limit)
                clean.append(rng.choice(harmless, PARAGRAPHS, replace=False).max() > limit)
    caught, wrong = float(np.mean(with_leak)), float(np.mean(clean))
    return {"caught": caught, "wrongly_held": wrong, "accuracy": (caught + 1 - wrong) / 2}


def english_summaries(part: str) -> dict:
    check, uploads = pretrained_check(), load(part)
    result = measure(check, uploads)
    for limit in LIMITS:
        margins = check.margins(uploads, limit)
        held, released = margins > 0, uploads.roles == RELEASED
        result[limit] |= {
            "by_length": by_length(margins, uploads.leaks, summary_lengths(uploads.records)),
            "one_of_five": leaked_paragraph_among_five(check, uploads, limit),
            "by_volume": by_volume(margins, uploads.leaks, uploads.chapters, uploads.volumes),
            "wrongly_held_if_released": float(held[released].mean()),
            "wrongly_held_if_outside": float(held[(uploads.leaks == 0) & ~released].mean()),
        }
    return result


def complete_documents(part: str) -> dict:
    check, uploads = pretrained_check(), load(part, "complete_documents")
    result = measure(check, uploads)
    leaked = uploads.leaks[0] == 1
    lengths = summary_lengths(uploads.records)[uploads.inserted[leaked]]
    pieces = [len(file) for file, leak in zip(uploads.files, leaked, strict=True) if not leak]
    for limit in LIMITS:
        caught = check.margins(uploads, limit)[0, leaked] > 0
        by_leak_length = {}
        for name, (shortest, longest) in LENGTHS.items():
            chosen = (lengths >= shortest) & (lengths < longest)
            by_leak_length[name] = {
                "files": int(chosen.sum()),
                "caught": float(caught[chosen].mean()),
            }
        result[limit] |= {
            "uploads": len(pieces),
            "pieces": float(np.mean(pieces)),
            "caught_by_length": by_leak_length,
        }
    return result


@cache
def fingerprint_scores(part: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    records = load_documents(part)
    uploads, documents = shared_groups(
        [record["summary"] for record in records],
        [" ".join([record["title"], *record["text"]]) for record in records],
    )
    roles = np.stack([draw_roles(records, split) for split in splits_of(part)])
    scores = []
    for role in roles:
        secret = documents[role == RELEASED].getnnz(axis=0) == 0
        shared = uploads[:, secret] @ documents[role == PROTECTED][:, secret].T
        scores.append(shared.max(axis=1).toarray().ravel())
    return np.stack(scores), (roles == PROTECTED).astype(int), chapters_of(records)


def fingerprinting(part: str) -> dict:
    scores, leaks, _ = fingerprint_scores(DEV)
    limits = choose_limits(scores.ravel(), leaks.ravel())
    return {name: summarize(*fingerprint_scores(part), limit) for name, limit in limits.items()}


def three_tries(part: str) -> dict:
    versions = {kind: load(part, kind) for kind in THREE_VERSIONS}
    leaks = versions["english_summary"].leaks == 1
    result = {}
    for limit in LIMITS:
        accepted = [
            pretrained_check(kind).margins(uploads, limit) <= 0
            for kind, uploads in versions.items()
        ]
        slipped_through = np.any(accepted, axis=0)
        per_split = [found[leak].mean() for found, leak in zip(slipped_through, leaks, strict=True)]
        result[limit] = float(np.mean(per_split))
    return result


def evaluate(part: str) -> dict:
    result = {
        "english_summary": english_summaries(part),
        "other check: extended fingerprinting": fingerprinting(part),
        "three tries": three_tries(part),
        "complete_documents": complete_documents(part),
    }
    for name, (hidden, measures) in OTHER_CHECKS.items():
        dev = [load(DEV, hidden=hidden)]
        check = fit_check(dev, lambda measure, _, used=measures: measure in used)
        result[f"other check: {name}"] = measure(check, load(part, hidden=hidden))
    for kind in OTHER_UPLOADS:
        result[kind] = measure(pretrained_check(kind), load(part, kind))
    for kind in ("egyptian_untranslated", "arabic_untranslated"):
        result[kind] = measure(fit_check([load(DEV, kind)]), load(part, kind))
    for kind in HUMAN_TRANSLATIONS:
        articles = load(part, kind, dataset="flores")
        result[f"flores {kind}"] = measure(pretrained_check(kind), articles)
    return result


def main() -> None:
    result = evaluate(f"pretrained_{sys.argv[1]}")
    write_json(RESULTS / f"pretrained_check_{sys.argv[1]}.json", result)
    for name, found in result.items():
        if name != "three tries" and "accuracy" in found["balanced"]:
            print(f"{name:<50} balanced accuracy {found['balanced']['accuracy']:.1%}")


if __name__ == "__main__":
    main()
