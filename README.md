# RAG Leak Check

Access control in a document chatbot (RAG) depends on correct labels. Anyone who may read a confidential file can reword or translate it, upload the copy under a lower label, and the chatbot will give the secret away.

This repository has an **upload check** that holds such copies for a person to review, a **chatbot** that uses it, and the **experiments** that test both.

<p align="center"><img src="results/figures/whole_system.svg" width="830" alt="The path of an upload and of a question through nine security layers"></p>

The check cannot see numbers or dates. Otherwise someone could upload guesses ("the offer was 35 million", "36 million") and learn the secret from which file is held.

<p align="center"><img src="results/figures/upload_check.svg" width="480" alt="Numbers are hidden, then the upload is compared with protected and released documents"></p>

## Results

Balanced accuracy is the average of leaks held and harmless files accepted. Guessing gives 50%. The target, set before each test, was 80%.

| Version of the check | Tested on | Balanced accuracy (95% range) |
|---|---|---|
| Pretrained reranker | 1,025 documents | **79.0%** (77.1 to 80.5) |
| Fine-tuned reranker, used in the chatbot | 884 new documents | **84.0%** (81.2 to 86.6) |

After reworded copies were uploaded, a chatbot with roles and labels gave away 48 of 50 secrets. With the check it was 9 of 50, but 15 of 50 harmless documents were held too.

**Limits**

- The fine-tuned check let 19% of the leaks through and held 13% of the harmless files.
- It held 53% of long files with one leaked paragraph, but also 28% of the clean ones.
- Names stay visible to the check and can be guessed: 56% after 25 uploads, or 32% with the near-copy rule. A blind guess is right 20% of the time.
- Both tests use American diplomatic papers from 1969 to 1976, and their Arabic uploads are machine translations.

More in [docs/results.md](docs/results.md).

## Run the chatbot

Needs Python 3.12, about 8 GB of free memory and [Ollama](https://ollama.com). The models are a 5 GB download.

```bash
git clone https://github.com/ezzeldins/datasec.git
cd datasec
python3.12 -m venv .venv
.venv/bin/python -m pip install -e .
ollama pull qwen3.5:4b
.venv/bin/python -m streamlit run secure_rag/app.py
```

To start with three accounts and 40 documents, run `.venv/bin/python experiments/create_demo.py` before the last command.

## Folders

| | |
|---|---|
| [`secure_rag`](secure_rag) | The chatbot, with the check in [`leak_check`](secure_rag/leak_check) |
| [`experiments`](experiments/README.md) | The scripts behind every number and figure |
| [`protocols`](protocols/README.md) | The rules fixed before each test, with checksums |
| [`data`](data/README.md) | Documents, summaries and translations |
| [`results`](results) | Results as JSON, and the figures |
| [`docs`](docs) | [Results](docs/results.md) and [related work](docs/related_work.md) |
| [`tests`](tests) | Run with `pip install -e ".[dev]"`, then `pytest` |

## Licences

The code is under the [MIT licence](LICENSE). Data and models keep their own:

| | Licence |
|---|---|
| [Foreign Relations of the United States](https://github.com/HistoryAtState/frus) | Public domain |
| [FLORES-200](https://github.com/facebookresearch/flores), not included | CC BY-SA 4.0 |
| [CrossSum](https://huggingface.co/datasets/csebuetnlp/CrossSum), not included | CC BY-NC-SA 4.0 |
| [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | MIT |
| [ms-marco-MiniLM-L12-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L12-v2), fine-tuned in [`weights`](secure_rag/leak_check/weights) | [Apache 2.0](secure_rag/leak_check/weights/LICENSE) |
| [mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) | Apache 2.0 |
| [opus-mt-tc-big-ar-en](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-ar-en) | CC BY 4.0 |
| [distilbert-base-multilingual-cased-ner-hrl](https://huggingface.co/Davlan/distilbert-base-multilingual-cased-ner-hrl) | AFL 3.0 |
| [nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M), made `data/*/arabic_summaries.json` | CC BY-NC 4.0, no commercial use |
