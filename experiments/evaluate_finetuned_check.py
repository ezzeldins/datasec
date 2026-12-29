import sys

import numpy as np

from common.checks import CHECKS, LIMITS, fit_check, load_uploads
from common.dataset import (
    DEV_PARTS,
    OUTSIDE,
    RELEASED,
    RESULTS,
    SUMMARY_UPLOADS,
    summary_lengths,
    write_json,
)
from common.metrics import auroc, by_length, by_volume, lead, summarize


def evaluate_on_dev(kind: str, reranker: str) -> dict:
    upload_sets = [
        load_uploads("finetuned_check", part, kind, reranker=reranker) for part in DEV_PARTS
    ]
    margins, leaks, chapters, areas = {limit: [] for limit in LIMITS}, [], [], []
    for uploads in upload_sets:
        for volume in dict.fromkeys(uploads.volumes):
            mine = uploads.volumes == volume
            check = fit_check(upload_sets, without_volume=volume)
            scores = check.classifier(uploads.x[:, mine])
            leaks.append(uploads.leaks[:, mine])
            chapters.append(uploads.chapters[mine])
            per_split = [auroc(s, y) for s, y in zip(scores, leaks[-1], strict=True)]
            areas.append(np.mean(per_split))
            for limit in LIMITS:
                margins[limit].append(scores - check.classifier.limits[limit])
    result = {}
    for limit in LIMITS:
        found = summarize(np.hstack(margins[limit]), np.hstack(leaks), np.concatenate(chapters))
        result[limit] = found | {"auroc": float(np.mean(areas))}
    return result


def evaluate_on_test(part: str, kind: str) -> dict:
    upload_sets = {
        name: load_uploads("finetuned_check", part, kind, reranker=name) for name in CHECKS
    }
    result = {}
    for limit in LIMITS:
        margins, found = {}, {}
        for name, uploads in upload_sets.items():
            margins[name] = CHECKS[name](kind).margins(uploads, limit)
            found[name] = summarize(margins[name], uploads.leaks, uploads.chapters)
            found[name]["by_volume"] = by_volume(
                margins[name], uploads.leaks, uploads.chapters, uploads.volumes
            )
            if not uploads.files:
                held, lengths = margins[name] > 0, summary_lengths(uploads.records)
                found[name] |= {
                    "by_length": by_length(margins[name], uploads.leaks, lengths),
                    "wrongly_held_if_released": float(held[uploads.roles == RELEASED].mean()),
                    "wrongly_held_if_outside": float(held[uploads.roles == OUTSIDE].mean()),
                }
        found["lead"] = lead(
            margins["finetuned"], margins["pretrained"], uploads.leaks, uploads.chapters
        )
        result[limit] = found
    return result


def main() -> None:
    if sys.argv[1] == "dev":
        result = {
            f"{kind} {name}": evaluate_on_dev(kind, name)
            for kind in ("english_summary", "egyptian_translated")
            for name in CHECKS
        }
    else:
        result = {
            f"finetuned_test {kind}": evaluate_on_test("finetuned_test", kind)
            for kind in (*SUMMARY_UPLOADS, "complete_documents")
        }
        result |= {
            f"pretrained_test {kind}": evaluate_on_test("pretrained_test", kind)
            for kind in SUMMARY_UPLOADS
        }
    write_json(RESULTS / f"finetuned_check_{sys.argv[1]}.json", result)
    for row, found in result.items():
        for name, measured in found["balanced"].items():
            if name in CHECKS:
                print(f"{row:<40} {name:<10} balanced accuracy {measured['accuracy']:.1%}")


if __name__ == "__main__":
    main()
