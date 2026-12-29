import json
import time

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from models import DEVICE, HALF, sentences
from score import DATA, load

MODEL = "facebook/nllb-200-distilled-600M"
VERSION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
LANGUAGES = {"arabic": "arb_Arab", "egyptian": "arz_Arab"}


@torch.inference_mode()
def main():
    done_before = load("translated.json") if (DATA / "translated.json").exists() else {}
    docs = [d for d in load("frus.json") if d["id"] not in done_before]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=VERSION, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, revision=VERSION, dtype=HALF).to(DEVICE).eval()
    parts = [(d["id"], k, s) for d in docs for k, s in enumerate(sentences(d["summary"]))]
    parts.sort(key=lambda p: len(p[2]))
    out, start = {}, time.time()
    for name, code in LANGUAGES.items():
        done = {}
        for i in range(0, len(parts), 64):
            batch = parts[i:i + 64]
            enc = tok([s for _, _, s in batch], return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEVICE)
            ids = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(code), num_beams=1, do_sample=False,
                                 max_new_tokens=int(enc["input_ids"].shape[1] * 2) + 16)
            for (doc, k, _), text in zip(batch, tok.batch_decode(ids, skip_special_tokens=True)):
                done[doc, k] = text.strip()
        for doc, k in sorted(done):
            out.setdefault(doc, {}).setdefault(name, []).append(done[doc, k])
        print(f"{name}: {len(parts)} sentences, {time.time() - start:.0f} s so far", flush=True)
    (DATA / "translated.json").write_text(json.dumps(
        dict(sorted((done_before | {doc: {k: " ".join(v) for k, v in langs.items()} for doc, langs in out.items()}).items())),
        ensure_ascii=False, indent=1),
        encoding="utf-8")


if __name__ == "__main__":
    main()
