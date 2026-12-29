import sys

from tqdm import tqdm

from common.checks import scores_folder
from common.dataset import HUMAN_TRANSLATIONS, SUMMARY_UPLOADS, write_json
from common.scoring import Library, save_scores
from common.uploads import make_uploads
from secure_rag.leak_check.models import Embedder

NUMBERS_HIDDEN = (
    *SUMMARY_UPLOADS,
    "ordinary_articles",
    "arabic_translated",
    "arabic_untranslated",
    "egyptian_untranslated",
    "complete_documents",
    "guesses",
)
PRETRAINED, BOTH = ("pretrained",), ("pretrained", "finetuned")
SOMETHING_HIDDEN = [
    ("frus", "numbers", NUMBERS_HIDDEN, PRETRAINED),
    ("frus", "numbers_and_names", ("english_summary", "guesses"), PRETRAINED),
    ("flores", "numbers", HUMAN_TRANSLATIONS, PRETRAINED),
]
BOTH_ON_DEV = ("frus", "numbers", ("english_summary", "egyptian_translated"), BOTH)
BASE_MODEL = ("frus", "numbers", ("english_summary",), ("base",))
PLANS = {
    "pretrained_check": {
        "pretrained_dev": [
            ("frus", "nothing", ("english_summary",), PRETRAINED),
            *SOMETHING_HIDDEN,
        ],
        "pretrained_test": [
            ("frus", "nothing", ("english_summary", "guesses"), PRETRAINED),
            *SOMETHING_HIDDEN,
        ],
    },
    "finetuned_check": {
        "pretrained_dev": [BOTH_ON_DEV],
        "finetuned_dev": [BOTH_ON_DEV],
        "finetuned_test": [("frus", "numbers", (*SUMMARY_UPLOADS, "complete_documents"), BOTH)],
        "pretrained_test": [("frus", "numbers", SUMMARY_UPLOADS, BOTH)],
    },
    "post_hoc": {
        "pretrained_dev": [BASE_MODEL],
        "finetuned_dev": [BASE_MODEL],
        "finetuned_test": [
            BASE_MODEL,
            ("frus", "numbers_and_amounts", ("english_summary",), ("finetuned",)),
        ],
        "pretrained_test": [("frus", "numbers", ("guesses",), ("finetuned",))],
    },
}


def compute(experiment: str, part: str, embed: Embedder) -> None:
    for dataset, hidden, kinds, rerankers in PLANS[experiment][part]:
        folder = scores_folder(experiment, dataset, part, hidden)
        library = Library(dataset, part, hidden, embed)
        write_json(folder / "documents.json", [d.text for d in library.documents], indent=None)
        for kind in tqdm(kinds, desc=folder.name):
            saved = make_uploads(dataset, part, kind, hidden)
            in_english = not kind.endswith("_untranslated")
            save_scores(folder, kind, saved, library.score(saved, rerankers, in_english))


def main() -> None:
    experiment, *parts = sys.argv[1:]
    embed = Embedder()
    for part in parts or PLANS[experiment]:
        compute(experiment, part, embed)


if __name__ == "__main__":
    main()
