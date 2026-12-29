from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer

from secure_rag.config import WEIGHTS
from secure_rag.leak_check.text_processing import sentences

EMBEDDER = "intfloat/multilingual-e5-small"
RERANKER = "cross-encoder/ms-marco-MiniLM-L12-v2"
TRANSLATOR = "Helsinki-NLP/opus-mt-tc-big-ar-en"
REVISIONS = {
    EMBEDDER: "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    RERANKER: "7b0235231ca2674cb8ca8f022859a6eba2b1c968",
    TRANSLATOR: "bcb4acd39ee8e3552e171653a8e31a10729b4330",
}
FINETUNED_WEIGHTS = WEIGHTS / "reranker.safetensors"
FROZEN_LAYER = "bert.embeddings.word_embeddings.weight"

PAIR_TOKENS, BATCH_TOKENS = 512, 6144
SMALLEST_BATCH, LARGEST_BATCH = 4, 64


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


DEVICE = pick_device()
PRECISION = torch.float32 if DEVICE == "cpu" else torch.float16


class Embedder:
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDER, revision=REVISIONS[EMBEDDER], device=DEVICE)
        self.model.to(PRECISION)

    def __call__(self, texts: list[str], prefix: str) -> np.ndarray:
        vectors = self.model.encode(
            [prefix + text for text in texts],
            batch_size=128,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)


def load_reranker(weights: Path | None = FINETUNED_WEIGHTS):
    revision = REVISIONS[RERANKER]
    tokenizer = AutoTokenizer.from_pretrained(RERANKER, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        RERANKER, revision=revision, dtype=torch.float32
    )
    if weights:
        missing, unexpected = model.load_state_dict(load_file(weights), strict=False)
        if missing != [FROZEN_LAYER] or unexpected:
            raise ValueError(f"{weights} does not fit {RERANKER}.")
    return tokenizer, model


class Reranker:
    def __init__(self, tokenizer, model):
        self.tokenizer = tokenizer
        self.model = model.to(PRECISION).to(DEVICE).eval()

    def __call__(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        unique = list(dict.fromkeys(pairs))
        score_of = dict(zip(unique, self.read(unique), strict=True))
        return np.array([score_of[pair] for pair in pairs])

    @torch.inference_mode()
    def read(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        lengths = np.array([len(upload) + len(passage) for upload, passage in pairs])
        order = np.argsort(lengths, kind="stable")
        scores = np.zeros(len(pairs), np.float32)
        start = 0
        while start < len(order):
            longest = lengths[order[start : start + LARGEST_BATCH][-1]]
            tokens = min(PAIR_TOKENS, longest // 3 + 8)
            size = min(max(BATCH_TOKENS // tokens, SMALLEST_BATCH), LARGEST_BATCH)
            batch = order[start : start + size]
            inputs = self.tokenizer(
                [pairs[i][0] for i in batch],
                [pairs[i][1] for i in batch],
                truncation="longest_first",
                max_length=PAIR_TOKENS,
                padding=True,
                pad_to_multiple_of=32,
                return_tensors="pt",
            ).to(DEVICE)
            scores[batch] = self.model(**inputs).logits[:, 0].float().cpu().numpy()
            start += size
        return scores


@torch.inference_mode()
def translate(texts: list[str], tokenizer, model, **options) -> list[str]:
    parts = [(i, sentence) for i, text in enumerate(texts) for sentence in sentences(text)]
    order = sorted(range(len(parts)), key=lambda p: len(parts[p][1]))
    translated = [""] * len(parts)
    for start in range(0, len(order), LARGEST_BATCH):
        batch = order[start : start + LARGEST_BATCH]
        inputs = tokenizer(
            [parts[p][1] for p in batch],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(DEVICE)
        output = model.generate(
            **inputs,
            num_beams=1,
            do_sample=False,
            max_new_tokens=2 * inputs["input_ids"].shape[1] + 16,
            **options,
        )
        decoded = tokenizer.batch_decode(output, skip_special_tokens=True)
        for p, sentence in zip(batch, decoded, strict=True):
            translated[p] = sentence.strip()
    joined = [[] for _ in texts]
    for (i, _), sentence in zip(parts, translated, strict=True):
        joined[i].append(sentence)
    return [" ".join(found) for found in joined]


class Translator:
    def __init__(self):
        revision = REVISIONS[TRANSLATOR]
        self.tokenizer = AutoTokenizer.from_pretrained(TRANSLATOR, revision=revision)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            TRANSLATOR, revision=revision, dtype=PRECISION
        )
        model.lm_head.weight = model.model.decoder.embed_tokens.weight
        model.generation_config.max_length = None
        self.model = model.to(DEVICE).eval()

    def __call__(self, texts: list[str]) -> list[str]:
        return translate(texts, self.tokenizer, self.model)


def load_models() -> tuple[Embedder, Reranker, Translator]:
    return Embedder(), Reranker(*load_reranker()), Translator()
