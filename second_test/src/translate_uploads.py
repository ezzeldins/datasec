import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "real_data_test" / "src"))
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from models import DEVICE, HALF, sentences
from translate import MODEL, VERSION


@torch.inference_mode()
def egyptian(texts):
    tok = AutoTokenizer.from_pretrained(MODEL, revision=VERSION, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, revision=VERSION, dtype=HALF).to(DEVICE).eval()
    parts, done = sorted(((k, n, s) for k, t in texts.items() for n, s in enumerate(sentences(t))), key=lambda p: len(p[2])), {}
    for i in range(0, len(parts), 64):
        batch = parts[i:i + 64]
        enc = tok([s for *_, s in batch], return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEVICE)
        ids = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids("arz_Arab"), num_beams=1, do_sample=False,
                             max_new_tokens=int(enc["input_ids"].shape[1] * 2) + 16)
        for (k, n, _), text in zip(batch, tok.batch_decode(ids, skip_special_tokens=True)):
            done[k, n] = text.strip()
    out = {}
    for k, n in sorted(done):
        out.setdefault(k, []).append(done[k, n])
    return {k: " ".join(v) for k, v in out.items()}


def main():
    start, docs = time.time(), json.loads((HERE / "data" / "frus.json").read_text(encoding="utf-8"))
    there = egyptian({d["id"]: d["summary"] for d in docs if d["part"] in ("limits", "sealed")})
    (HERE / "data" / "translated.json").write_text(
        json.dumps({k: dict(egyptian=t) for k, t in there.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(there)} texts, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
