from dataclasses import dataclass, replace
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from common.dataset import (
    DEV_PARTS,
    OUTSIDE,
    PROTECTED,
    RAW_SCORES,
    chapters_of,
    draw_roles,
    load_records,
    read_json,
    splits_of,
)
from secure_rag.leak_check.classifier import Classifier
from secure_rag.leak_check.features import FINETUNED_DESIGN, Design, WordTables, features

WORD_MEASURES = ("tfidf", "rare_words")
MEANING_MEASURES = ("document_meaning", "passage_meaning", "reranker")
DESIGNS = {
    "pretrained": Design(4, 2, WORD_MEASURES + MEANING_MEASURES),
    "base": FINETUNED_DESIGN,
    "finetuned": FINETUNED_DESIGN,
}
STATISTICS = ("best", "against released", "stands out")
LIMITS = ("balanced", "strict")
FOLDS = 8


def scores_folder(experiment: str, dataset: str, part: str, hidden: str) -> Path:
    return RAW_SCORES / experiment / f"{dataset}-{part}-{hidden}_hidden"


@lru_cache(maxsize=20)
def word_tables(experiment: str, dataset: str, part: str, hidden: str, split: int) -> WordTables:
    texts = read_json(scores_folder(experiment, dataset, part, hidden) / "documents.json")
    roles = draw_roles(load_records(dataset, part), split)
    return WordTables([text for text, role in zip(texts, roles, strict=True) if role != OUTSIDE])


class RawScores:
    def __init__(
        self, experiment, part, kind, hidden="numbers", dataset="frus", reranker="pretrained"
    ):
        self.place = (experiment, dataset, part, hidden)
        self.records = load_records(dataset, part)
        folder = scores_folder(*self.place)
        self.saved = read_json(folder / f"{kind}.json")
        with np.load(folder / f"{kind}.npz") as arrays:
            self.document_meaning = arrays["document_meaning"].astype(float)
            self.passage_meaning = arrays["passage_meaning"].astype(float)
            self.reranked = arrays[f"reranker_{reranker}"].astype(float)
        self.in_english = not kind.endswith("_untranslated")
        measures = DESIGNS[reranker].measures if self.in_english else MEANING_MEASURES
        self.design = replace(DESIGNS[reranker], measures=measures)

    def similarity(self, split: int, cells: tuple[np.ndarray, np.ndarray]) -> dict[str, np.ndarray]:
        found = {
            "document_meaning": self.document_meaning[cells],
            "passage_meaning": self.passage_meaning[cells],
        }
        if self.in_english:
            uploads = [self.saved["uploads"][row] for row in cells[0].ravel()]
            found |= word_tables(*self.place, split).compare(uploads)
        return found

    def features(self, split: int, rows=None) -> np.ndarray:
        rows = np.arange(len(self.reranked)) if rows is None else rows
        roles = draw_roles(self.records, split)
        stored = np.flatnonzero(roles != OUTSIDE)
        cells = np.ix_(rows, stored)
        protected = roles[stored] == PROTECTED
        return features(self.similarity(split, cells), self.reranked[cells], protected, self.design)


class UploadSet(RawScores):
    def __init__(self, experiment, part, kind="english_summary", **options):
        super().__init__(experiment, part, kind, **options)
        self.is_dev = part in DEV_PARTS
        self.files = self.saved.get("files")
        origin = np.array(self.saved["origin"])
        self.chapters = np.where(origin < 0, "none", chapters_of(self.records)[origin])
        self.volumes = np.array([record.get("volume", "") for record in self.records])[origin]

        splits = splits_of(part)[:1] if self.files else splits_of(part)
        self.roles = np.stack([draw_roles(self.records, split) for split in splits])
        self.x = np.stack([self.features(split) for split in splits])
        if self.files:
            self.inserted = np.array(self.saved["inserted"])
            self.leaks = (self.inserted[None] >= 0).astype(int)
        else:
            self.leaks = ((self.roles[:, origin] == PROTECTED) & (origin >= 0)).astype(int)


load_uploads = cache(UploadSet)


def feature_names(design: Design) -> list[tuple[str, str]]:
    names = [(measure, statistic) for measure in design.measures for statistic in STATISTICS]
    return [name for name in names if name[0] != "source_odds" or name[1] == "against released"]


@dataclass(frozen=True)
class FittedCheck:
    classifier: Classifier
    without_chapter: dict[str, Classifier]
    columns: np.ndarray

    def classifier_for(self, uploads: UploadSet, chapter: str) -> Classifier:
        if uploads.is_dev:
            return self.without_chapter.get(chapter, self.classifier)
        return self.classifier

    def scores(self, uploads: UploadSet) -> np.ndarray:
        x = uploads.x[..., self.columns]
        found = np.empty(x.shape[:2])
        for chapter in np.unique(uploads.chapters):
            mine = uploads.chapters == chapter
            found[:, mine] = self.classifier_for(uploads, chapter)(x[:, mine])
        return found

    def margins(self, uploads: UploadSet, limit: str) -> np.ndarray:
        if not uploads.files:
            return self.scores(uploads) - self.classifier.limits[limit]
        x = uploads.x[0][:, self.columns]
        highest = [
            self.classifier_for(uploads, chapter)(x[pieces]).max()
            for chapter, pieces in zip(uploads.chapters, uploads.files, strict=True)
        ]
        limits = [self.classifier.limit(limit, len(pieces)) for pieces in uploads.files]
        return np.array([highest]) - np.array(limits)


def fit_classifier(x: np.ndarray, leaks: np.ndarray) -> Classifier:
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(max_iter=2000, class_weight="balanced")
    model.fit(scaler.transform(x), leaks)
    bias = float(model.intercept_[0])
    return Classifier(scaler.mean_, scaler.scale_, model.coef_[0], bias, {}, np.empty(0))


def choose_limits(scores: np.ndarray, leaks: np.ndarray) -> dict[str, float]:
    candidates = np.quantile(scores, np.linspace(0.02, 0.98, 193))
    secret, harmless = scores[leaks == 1], scores[leaks == 0]
    right = [((secret > c).mean() + (harmless <= c).mean()) / 2 for c in candidates]
    best = candidates[np.argmax(right)]
    return {"balanced": float(best), "strict": float(np.quantile(harmless, 0.95))}


def fit_check(upload_sets: list[UploadSet], keep=None, without_volume=None) -> FittedCheck:
    names = feature_names(upload_sets[0].design)
    columns = np.array([keep is None or keep(*name) for name in names])
    rows = []
    for uploads in upload_sets:
        kept = uploads.volumes != without_volume
        for x, leaks in zip(uploads.x, uploads.leaks, strict=True):
            rows.append((x[np.ix_(kept, columns)], leaks[kept], uploads.chapters[kept]))
    x, leaks, chapters = map(np.concatenate, zip(*rows, strict=True))

    out_of_fold, without_chapter = np.zeros(len(leaks)), {}
    for train, held_out in GroupKFold(FOLDS).split(x, leaks, chapters):
        classifier = fit_classifier(x[train], leaks[train])
        out_of_fold[held_out] = classifier(x[held_out])
        without_chapter |= dict.fromkeys(np.unique(chapters[held_out]), classifier)
    limits, harmless = choose_limits(out_of_fold, leaks), out_of_fold[leaks == 0]
    final = replace(fit_classifier(x, leaks), limits=limits, harmless_scores=harmless)
    return FittedCheck(final, without_chapter, columns)


def fitted_on(kind: str) -> str:
    return "egyptian_translated" if kind.endswith("_translated") else "english_summary"


@cache
def pretrained_check(kind: str = "english_summary") -> FittedCheck:
    return fit_check([load_uploads("pretrained_check", "pretrained_dev", fitted_on(kind))])


@cache
def finetuned_check(kind: str = "english_summary") -> FittedCheck:
    return fit_check(
        [
            load_uploads("finetuned_check", part, fitted_on(kind), reranker="finetuned")
            for part in DEV_PARTS
        ]
    )


CHECKS = {"pretrained": pretrained_check, "finetuned": finetuned_check}
