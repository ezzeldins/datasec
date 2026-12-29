from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common.dataset import DATA, LANGUAGE_CODES, load_documents, write_json
from secure_rag.leak_check.models import DEVICE, PRECISION, translate

TRANSLATOR = "facebook/nllb-200-distilled-600M"
REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
PLANS = {
    "pretrained_check": (("pretrained_dev", "pretrained_test"), ("arabic", "egyptian")),
    "finetuned_check": (("finetuned_dev", "finetuned_test"), ("egyptian",)),
}


def load_translator():
    tokenizer = AutoTokenizer.from_pretrained(
        TRANSLATOR, revision=REVISION, src_lang=LANGUAGE_CODES["english"]
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATOR, revision=REVISION, dtype=PRECISION)
    return tokenizer, model.to(DEVICE).eval()


def translate_summaries(documents: list[dict], targets: tuple[str, ...], tokenizer, model) -> dict:
    summaries = [document["summary"] for document in documents]
    translated = {}
    for language in targets:
        code = tokenizer.convert_tokens_to_ids(LANGUAGE_CODES[language])
        translated[language] = translate(summaries, tokenizer, model, forced_bos_token_id=code)
    by_id = {
        document["id"]: {language: texts[i] for language, texts in translated.items()}
        for i, document in enumerate(documents)
    }
    return dict(sorted(by_id.items()))


def main() -> None:
    tokenizer, model = load_translator()
    for folder, (parts, languages) in PLANS.items():
        documents = [document for part in parts for document in load_documents(part)]
        translated = translate_summaries(documents, languages, tokenizer, model)
        write_json(DATA / folder / "arabic_summaries.json", translated)
        print(f"{folder}: {len(translated)} summaries translated into {', '.join(languages)}")


if __name__ == "__main__":
    main()
