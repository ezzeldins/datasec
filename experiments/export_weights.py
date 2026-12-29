import json

import numpy as np

from common.checks import FittedCheck, finetuned_check
from common.dataset import load_documents, write_json
from secure_rag.config import WEIGHTS
from secure_rag.leak_check.features import FINETUNED_DESIGN

UPLOADS_IN = {"english": "english_summary", "arabic": "egyptian_translated"}
STORED_QUANTILES = 1001


def as_json(check: FittedCheck) -> dict:
    classifier = check.classifier
    harmless = np.quantile(classifier.harmless_scores, np.linspace(0, 1, STORED_QUANTILES))
    return {
        "measures": FINETUNED_DESIGN.measures,
        "mean": classifier.mean.tolist(),
        "scale": classifier.scale.tolist(),
        "weights": classifier.weights.tolist(),
        "bias": classifier.bias,
        "harmless_scores": harmless.round(5).tolist(),
        **classifier.limits,
    }


def main() -> None:
    checks = {language: as_json(finetuned_check(kind)) for language, kind in UPLOADS_IN.items()}
    (WEIGHTS / "classifier.json").write_text(json.dumps(checks))
    background = [
        {
            "id": f"background {document['id']}",
            "level": "PUBLIC",
            "source": document["title"],
            "text": "\n".join(document["text"]),
        }
        for document in load_documents("pretrained_dev") + load_documents("pretrained_test")
        if document["marking"] == "Unclassified"
    ]
    write_json(WEIGHTS / "background_documents.json", background)


if __name__ == "__main__":
    main()
