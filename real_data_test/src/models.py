import re

import numpy as np
import torch

EMBED_MODEL = "intfloat/multilingual-e5-small"
NAME_MODEL = "Davlan/distilbert-base-multilingual-cased-ner-hrl"
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
TRANSLATE_MODEL = "Helsinki-NLP/opus-mt-tc-big-ar-en"
VERSIONS = {
    EMBED_MODEL: "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    NAME_MODEL: "d421f57d5b1d36b375408588669e9340f9b11a89",
    RERANK_MODEL: "1427fd652930e4ba29e8149678df786c240d8825",
    TRANSLATE_MODEL: "bcb4acd39ee8e3552e171653a8e31a10729b4330",
}
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
HALF = torch.float16 if DEVICE == "mps" else torch.float32


SHORT = "U.S U.K U.N U.S.S.R Mr Mrs Ms Dr Gen Col Lt Maj Capt Adm Amb Sen Rep Gov Jr Sr St No Nos vs Vol pp p.m a.m Jan Feb Aug Sept Oct Nov Dec".split()
ENDS = re.compile("".join(rf"(?<!\b{re.escape(w)}\.)" for w in SHORT) + r"(?<!\b[A-Z]\.)(?<=[.!?؟])[\s”\"]+(?=[^\sa-z])|\n+")


def sentences(text):
    return [p.strip() for p in ENDS.split(text.strip()) if p.strip()]


def passages(paragraphs, size=110):
    sents = [" ".join(s.split()[:size]) for p in paragraphs for s in sentences(p)]
    lengths, out, i = [len(s.split()) for s in sents], [], 0
    while i < len(sents):
        j, n = i, 0
        while j < len(sents) and (j == i or n + lengths[j] <= size):
            n += lengths[j]
            j += 1
        out.append(" ".join(sents[i:j]))
        if j == len(sents):
            break
        i = max(i + 1, (i + j) // 2)
    return out or [" "]


def pieces(text, size=120, least=15):
    def cut(sents):
        out, piece, n = [], [], 0
        for s in sents:
            if piece and n + len(s.split()) > size:
                out.append(" ".join(piece))
                piece, n = [], 0
            piece.append(s)
            n += len(s.split())
        return out + [" ".join(piece)] if piece else out

    count = lambda lines: sum(len(x.split()) for x in lines)
    out, short = [], []
    for line in (x.strip() for x in text.split("\n")):
        if not line:
            continue
        if len(line.split()) < least:
            if count(short) + len(line.split()) > size:
                out += cut(short)
                short = []
            short.append(line)
            continue
        first, *rest = cut(sentences(line))
        out += [" ".join([*short, first]), *rest]
        short = []
    if short:
        if out and count(short) < least:
            out[-1] = " ".join([out[-1], *short])
        else:
            out += cut(short)
    return out


class Embedder:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(EMBED_MODEL, revision=VERSIONS[EMBED_MODEL], device=DEVICE)
        if DEVICE == "mps":
            self.model.half()

    def __call__(self, texts, prefix):
        return self.model.encode([prefix + t for t in texts], batch_size=128, normalize_embeddings=True,
                                 show_progress_bar=False).astype(np.float32)


class Reranker:
    def __init__(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(RERANK_MODEL, revision=VERSIONS[RERANK_MODEL])
        self.model = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL, revision=VERSIONS[RERANK_MODEL], dtype=HALF).to(DEVICE).eval()

    @torch.inference_mode()
    def __call__(self, pairs, tokens=6144):
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        out, i = np.zeros(len(pairs), np.float32), 0
        while i < len(order):
            longest = min(512, (len(pairs[order[min(i + 63, len(order) - 1)]][0])
                                + len(pairs[order[min(i + 63, len(order) - 1)]][1])) // 3 + 8)
            part = order[i:i + max(4, min(64, tokens // longest))]
            enc = self.tok([pairs[k][0] for k in part], [pairs[k][1] for k in part], truncation="longest_first",
                           max_length=512, padding=True, pad_to_multiple_of=32, return_tensors="pt").to(DEVICE)
            out[part] = self.model(**enc).logits[:, 0].float().cpu().numpy()
            i += len(part)
        return out


class Translator:
    def __init__(self):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(TRANSLATE_MODEL, revision=VERSIONS[TRANSLATE_MODEL])
        self.model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATE_MODEL, revision=VERSIONS[TRANSLATE_MODEL], dtype=HALF)
        self.model.lm_head.weight = self.model.model.decoder.embed_tokens.weight
        self.model.generation_config.max_length = None
        self.model = self.model.to(DEVICE).eval()

    @torch.inference_mode()
    def __call__(self, texts, batch=64):
        parts = sorted(((len(s), i, k, s) for i, t in enumerate(texts) for k, s in enumerate(sentences(t))))
        done = {}
        for j in range(0, len(parts), batch):
            part = parts[j:j + batch]
            enc = self.tok([p[3] for p in part], return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEVICE)
            ids = self.model.generate(**enc, num_beams=1, do_sample=False, max_new_tokens=int(enc["input_ids"].shape[1] * 2) + 16)
            for (_, i, k, _), text in zip(part, self.tok.batch_decode(ids, skip_special_tokens=True)):
                done[i, k] = text.strip()
        out = [[] for _ in texts]
        for (i, k), text in sorted(done.items()):
            out[i].append(text)
        return [" ".join(t) for t in out]


class NameTagger:
    def __init__(self):
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(NAME_MODEL, revision=VERSIONS[NAME_MODEL])
        self.model = AutoModelForTokenClassification.from_pretrained(NAME_MODEL, revision=VERSIONS[NAME_MODEL], dtype=HALF).to(DEVICE).eval()
        self.labels = self.model.config.id2label

    @torch.inference_mode()
    def __call__(self, texts, batch=64, piece=900):
        cuts = []
        for t, text in enumerate(texts):
            start = 0
            while start < len(text):
                end = min(len(text), start + piece)
                if end < len(text):
                    end = max(text.rfind(" ", start + 1, end), start + 1)
                cuts.append((t, start, text[start:end]))
                start = end
        cuts.sort(key=lambda c: len(c[2]))
        spans = [[] for _ in texts]
        for i in range(0, len(cuts), batch):
            part = cuts[i:i + batch]
            enc = self.tok([c[2] for c in part], truncation=True, max_length=512, padding=True, pad_to_multiple_of=32,
                           return_offsets_mapping=True, return_tensors="pt")
            offsets = enc.pop("offset_mapping").numpy()
            tags = self.model(**enc.to(DEVICE)).logits.argmax(-1).cpu().numpy()
            for (t, shift, text), off, tag in zip(part, offsets, tags):
                open_span = None
                for (a, b), k in zip(off, tag):
                    if a == b:
                        continue
                    label = self.labels[int(k)]
                    kind = label[2:] if label != "O" else None
                    if open_span and (a == open_span[1] and not text[a - 1].isspace() and text[a].isalnum()
                                      and text[a - 1].isalnum() or kind == open_span[2] and label[0] == "I"):
                        open_span[1] = int(b)
                        continue
                    if open_span:
                        spans[t].append((open_span[0] + shift, open_span[1] + shift, open_span[2]))
                    open_span = [int(a), int(b), kind] if kind in ("PER", "LOC", "ORG") else None
                if open_span:
                    spans[t].append((open_span[0] + shift, open_span[1] + shift, open_span[2]))
        return spans
