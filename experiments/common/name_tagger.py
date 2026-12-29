import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from secure_rag.leak_check.models import DEVICE, PRECISION

TAGGER = "Davlan/distilbert-base-multilingual-cased-ner-hrl"
REVISION = "d421f57d5b1d36b375408588669e9340f9b11a89"
KINDS = ("PER", "LOC", "ORG")
PART_CHARACTERS, BATCH = 900, 64


def cut(text: str) -> list[tuple[int, str]]:
    parts, start = [], 0
    while start < len(text):
        end = min(len(text), start + PART_CHARACTERS)
        if end < len(text):
            end = max(text.rfind(" ", start + 1, end), start + 1)
        parts.append((start, text[start:end]))
        start = end
    return parts


def join_tokens(text: str, tokens: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    names, current = [], None
    for start, end, label in tokens:
        kind = label[2:]
        if current:
            same_word = start == current[1] and text[start - 1 : start + 1].isalnum()
            if same_word or (label.startswith("I-") and kind == current[2]):
                current[1] = end
                continue
            names.append(tuple(current))
        current = [start, end, kind] if kind in KINDS else None
    return [*names, tuple(current)] if current else names


class NameTagger:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(TAGGER, revision=REVISION)
        model = AutoModelForTokenClassification.from_pretrained(
            TAGGER, revision=REVISION, dtype=PRECISION
        )
        self.model = model.to(DEVICE).eval()

    @torch.inference_mode()
    def __call__(self, texts: list[str]) -> list[list[tuple[int, int, str]]]:
        parts = [(i, *part) for i, text in enumerate(texts) for part in cut(text)]
        parts.sort(key=lambda part: len(part[2]))
        found = [[] for _ in texts]
        for batch_start in range(0, len(parts), BATCH):
            batch = parts[batch_start : batch_start + BATCH]
            inputs = self.tokenizer(
                [text for _, _, text in batch],
                truncation=True,
                max_length=512,
                padding=True,
                pad_to_multiple_of=32,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = inputs.pop("offset_mapping").tolist()
            labels = self.model(**inputs.to(DEVICE)).logits.argmax(-1).tolist()
            for (i, shift, text), spans, row in zip(batch, offsets, labels, strict=True):
                tokens = [
                    (start, end, self.model.config.id2label[label])
                    for (start, end), label in zip(spans, row, strict=True)
                    if start < end
                ]
                for start, end, kind in join_tokens(text, tokens):
                    found[i].append((start + shift, end + shift, kind))
        return found


def replace_names(text: str, names: list[tuple[int, int, str]], words: dict[str, str]) -> str:
    for start, end, kind in sorted(names, reverse=True):
        if kind in words:
            text = text[:start] + words[kind] + text[end:]
    return text
