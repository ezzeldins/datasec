import resource
import sys
import time

import numpy as np
import torch

from common.dataset import (
    DATA,
    OUTSIDE,
    PROTECTED,
    RESULTS,
    draw_roles,
    load_documents,
    read_json,
    write_json,
)
from secure_rag.leak_check.detector import LeakDetector
from secure_rag.leak_check.models import load_models
from secure_rag.leak_check.text_processing import pieces

FILES = 40
GIGABYTE = 1e9


def measure_seconds(action) -> float:
    start = time.perf_counter()
    action()
    return time.perf_counter() - start


def percentiles(values: list[float]) -> dict[str, float]:
    low, median, high = np.percentile(values, [10, 50, 90]).round(3).tolist()
    return {"median": median, "10th percentile": low, "90th percentile": high}


def memory() -> dict[str, float]:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak *= 1 if sys.platform == "darwin" else 1024
    on_gpu = torch.mps.driver_allocated_memory() if torch.backends.mps.is_available() else 0
    return {"program": round(peak / GIGABYTE, 2), "models on the GPU": round(on_gpu / GIGABYTE, 2)}


def main() -> None:
    models = []
    loading = measure_seconds(lambda: models.extend(load_models()))
    detector, records = LeakDetector(*models), load_documents("finetuned_test")
    arabic = read_json(DATA / "finetuned_check" / "arabic_summaries.json")
    roles = draw_roles(records, split=0)
    adding = []
    for record, role in zip(records, roles, strict=True):
        if role != OUTSIDE:
            level = "PROFESSOR" if role == PROTECTED else "STUDENT"
            text = "\n".join(record["text"])
            stored = {"id": record["id"], "source": record["title"], "level": level, "text": text}
            adding.append(measure_seconds(lambda stored=stored: detector.add(stored)))

    def check(text):
        detector.word_tables = None
        return measure_seconds(lambda: detector.check(text, readers="STUDENT"))

    order = np.random.default_rng(0).permutation(len(records))
    chosen = [records[i] for i in order[:FILES]]
    protected = [records[i]["id"] for i in order if roles[i] == PROTECTED][:FILES]
    complete = ["\n".join(record["text"]) for record in chosen]
    check(arabic[chosen[0]["id"]]["egyptian"])
    result = {
        "stored documents": len(detector.documents),
        "loading the models": round(loading, 1),
        "adding a document": percentiles(adding),
        "looking back at older files": percentiles(
            [measure_seconds(lambda new=new: detector.older_copies(new)) for new in protected]
        ),
        "short English file": percentiles([check(record["summary"]) for record in chosen]),
        "short Arabic file": percentiles([check(arabic[r["id"]]["egyptian"]) for r in chosen]),
        "complete document": percentiles([check(text) for text in complete]),
        "pieces in a complete document": percentiles([len(pieces(text)) for text in complete]),
        "gigabytes": memory(),
    }
    write_json(RESULTS / "speed.json", result)
    print(result)


if __name__ == "__main__":
    main()
