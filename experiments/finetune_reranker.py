from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tqdm import trange

from common.dataset import load_documents
from common.uploads import DISGUISES, hide, summaries
from secure_rag.leak_check.features import Document, compare_meaning, prepare, ranks
from secure_rag.leak_check.models import (
    DEVICE,
    FINETUNED_WEIGHTS,
    FROZEN_LAYER,
    Embedder,
    load_reranker,
)
from secure_rag.leak_check.text_processing import sentences

EPOCHS, LEARNING_RATE, BATCH = 2, 4e-5, 8
WARM_UP, WEIGHT_DECAY, LARGEST_GRADIENT = 0.1, 0.01, 1.0
PAIR_TOKENS = 288
CLOSEST, NEXT_CLOSEST, DRAWN = 3, 9, 2
NEIGHBOURS = CLOSEST + DRAWN
SHORTEST_SENTENCE = 6
COMPARED_AT_ONCE = 500


@dataclass(frozen=True)
class Example:
    text: str
    candidates: list[tuple[str, str]]


def reworded_versions() -> list[tuple[int, str, str]]:
    english = summaries("finetuned_train", "english_summary")
    versions = [(i, "english_summary", text) for i, text in enumerate(english)]
    for i, text in enumerate(english):
        parts = sentences(text)
        if len(parts) > 1:
            long_enough = [part for part in parts if len(part.split()) >= SHORTEST_SENTENCE]
            versions += [(i, "sentence", part) for part in long_enough]
    for kind in DISGUISES:
        versions += [(i, kind, text) for i, text in enumerate(summaries("finetuned_train", kind))]
    hidden = hide([text for _, _, text in versions], "numbers")
    return [(i, kind, text) for (i, kind, _), text in zip(versions, hidden, strict=True)]


def make_examples(embed: Embedder) -> list[dict[str, list[Example]]]:
    records, versions = load_documents("finetuned_train"), reworded_versions()
    documents = prepare(
        {r["id"]: hide([r["title"], *r["text"]], "numbers") for r in records}, embed
    )
    vectors = embed([text for _, _, text in versions], "query: ")
    examples = [defaultdict(list) for _ in records]
    for start in range(0, len(versions), COMPARED_AT_ONCE):
        chunk = slice(start, start + COMPARED_AT_ONCE)
        similarity, best = compare_meaning(vectors[chunk], documents)
        total = ranks(similarity["document_meaning"]) + ranks(similarity["passage_meaning"])
        order = np.argsort(total, axis=1, kind="stable")
        for row, (source, kind, text) in enumerate(versions[chunk]):
            others = order[row][order[row] != source][: CLOSEST + NEXT_CLOSEST]
            candidates = [passages_to_read(documents[d], best[row, d]) for d in (source, *others)]
            examples[source][kind].append(Example(text, candidates))
    return examples


def passages_to_read(document: Document, best: int) -> tuple[str, str]:
    return document.passages[best], document.passages[0]


def draw_pairs(examples: dict[str, list[Example]], rng) -> list[tuple[str, str]]:
    harder = [kind for kind in examples if kind != "english_summary"]
    use_summary = rng.random() < 0.5 or not harder
    kind = "english_summary" if use_summary else str(rng.choice(harder))
    example = examples[kind][rng.choice(len(examples[kind]))]
    further = 1 + CLOSEST + rng.choice(NEXT_CLOSEST, DRAWN, replace=False)
    chosen = [*range(1 + CLOSEST), *further]
    return [(example.text, passage) for c in chosen for passage in example.candidates[c]]


def loss_of(scores: torch.Tensor) -> torch.Tensor:
    best = scores.view(1, NEIGHBOURS + 1, 2).max(-1).values
    choices = torch.cat([best, torch.zeros_like(best[:, :1])], 1)
    source = torch.zeros(1, dtype=torch.long, device=scores.device)
    none_of_them = torch.full((1,), NEIGHBOURS, device=scores.device)
    finds_source = F.cross_entropy(choices, source, reduction="sum")
    finds_nothing = F.cross_entropy(choices[:, 1:], none_of_them, reduction="sum")
    return finds_source + finds_nothing


def ready_for_training(model):
    model.to(DEVICE).train()
    model.get_input_embeddings().weight.requires_grad = False
    for module in model.modules():
        if "Attention" in type(module).__name__ and hasattr(module, "dropout"):
            module.dropout.p = 0.0
    return [weights for weights in model.parameters() if weights.requires_grad]


def train(examples: list[dict[str, list[Example]]]):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    tokenizer, model = load_reranker(weights=None)
    weights = ready_for_training(model)
    optimizer = torch.optim.AdamW(weights, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    plan = np.concatenate([rng.permutation(len(examples)) for _ in range(EPOCHS)])
    steps = len(plan) // BATCH
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min((step + 1) / (WARM_UP * steps), (steps - step) / ((1 - WARM_UP) * steps)),
    )
    progress = trange(steps)
    for step in progress:
        batch = [draw_pairs(examples[i], rng) for i in plan[step * BATCH : (step + 1) * BATCH]]
        total = 0.0
        for pairs in sorted(batch, key=lambda pairs: max(len(a) + len(b) for a, b in pairs)):
            inputs = tokenizer(
                [text for text, _ in pairs],
                [passage for _, passage in pairs],
                truncation="longest_first",
                max_length=PAIR_TOKENS,
                padding=True,
                pad_to_multiple_of=32,
                return_tensors="pt",
            ).to(DEVICE)
            loss = loss_of(model(**inputs).logits[:, 0]) / BATCH
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(weights, LARGEST_GRADIENT)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        progress.set_postfix(loss=f"{total:.3f}")
    return model


def main() -> None:
    model = train(make_examples(Embedder()))
    weights_by_layer = {
        name: weights.half().cpu().contiguous()
        for name, weights in model.state_dict().items()
        if name != FROZEN_LAYER
    }
    save_file(weights_by_layer, FINETUNED_WEIGHTS)


if __name__ == "__main__":
    main()
