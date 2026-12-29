from functools import lru_cache
from pathlib import Path

import numpy as np

from ingestion.text_chunker import sentences

EMBED_MODEL = "intfloat/multilingual-e5-small"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L12-v2"
TRAINED = Path(__file__).resolve().parents[1] / "security" / "reader.safetensors"
TRANSLATE_MODEL = "Helsinki-NLP/opus-mt-tc-big-ar-en"
VERSIONS = {
    EMBED_MODEL: "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    RERANK_MODEL: "7b0235231ca2674cb8ca8f022859a6eba2b1c968",
    TRANSLATE_MODEL: "bcb4acd39ee8e3552e171653a8e31a10729b4330",
}


class Embedder:
    def __init__(self):
        import torch
        from sentence_transformers import SentenceTransformer
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = SentenceTransformer(EMBED_MODEL, revision=VERSIONS[EMBED_MODEL], device=self.device)
        if self.device == "mps":
            self.model.half()

    def __call__(self, texts, prefix):
        return self.model.encode([prefix + t for t in texts], batch_size=64, normalize_embeddings=True,
                                 show_progress_bar=False).astype(np.float32)


class Reranker:
    def __init__(self):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.device = torch, "mps" if torch.backends.mps.is_available() else "cpu"
        half = torch.float16 if self.device == "mps" else torch.float32
        version = VERSIONS[RERANK_MODEL]
        self.tok = AutoTokenizer.from_pretrained(RERANK_MODEL, revision=version)
        model = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL, revision=version, dtype=half)
        missing, unexpected = model.load_state_dict(load_file(TRAINED), strict=False)
        if missing != ["bert.embeddings.word_embeddings.weight"] or unexpected:
            raise ValueError(f"{TRAINED} doesn't fit {RERANK_MODEL}.")
        self.model = model.to(self.device).eval()

    def __call__(self, pairs):
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(pairs), 32):
                part = pairs[i:i + 32]
                enc = self.tok([a for a, _ in part], [b for _, b in part], truncation="longest_first", max_length=512,
                               padding=True, pad_to_multiple_of=32, return_tensors="pt").to(self.device)
                out.append(self.model(**enc).logits[:, 0].float().cpu().numpy())
        return np.concatenate(out)


class Translator:
    model = None

    def _load(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch, self.device = torch, "mps" if torch.backends.mps.is_available() else "cpu"
        half, version = torch.float16 if self.device == "mps" else torch.float32, VERSIONS[TRANSLATE_MODEL]
        self.tok = AutoTokenizer.from_pretrained(TRANSLATE_MODEL, revision=version)
        model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATE_MODEL, revision=version, dtype=half)
        model.lm_head.weight = model.model.decoder.embed_tokens.weight
        model.generation_config.max_length = None
        self.model = model.to(self.device).eval()

    def __call__(self, text):
        if self.model is None:
            self._load()
        parts = sentences(text)
        with self.torch.inference_mode():
            enc = self.tok(parts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
            ids = self.model.generate(**enc, num_beams=1, do_sample=False, max_new_tokens=int(enc["input_ids"].shape[1] * 2) + 16)
        return " ".join(t.strip() for t in self.tok.batch_decode(ids, skip_special_tokens=True))


@lru_cache(None)
def shared():
    return Embedder(), Reranker(), Translator()
