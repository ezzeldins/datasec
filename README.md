# Secure RAG

A document chatbot (RAG) can refuse to show a confidential file to the wrong person. But anyone who may read that file can reword or translate it and upload the copy under a lower label. The copy contains nothing suspicious, so ordinary access control lets it in, and the chatbot starts to give the secret away.

This repository has:

- **an upload check** that compares each new file with the documents its readers may not see, and holds likely copies for a person to review
- **a chatbot** that uses the check together with eleven other protections, and runs on one laptop
- **the experiments**: two tests with rules fixed in advance on declassified government documents, attacks on the check, and attacks on the whole chatbot

**What is new, to our knowledge:** the check cannot see numbers or dates. If it could, someone could upload guesses ("the offer was 35 million", "36 million") and learn the secret from which file is held.

<p align="center"><img src="results/figures/system_diagram.svg" width="760" alt="The upload path, the question path, the steps inside the leak check, and how the check was built and tested"></p>

## Results

There are two versions of the check. The **pretrained check** uses a published reranker as it is. The **fine-tuned check** uses one that we trained further for this task, and it is the version in the chatbot.

Each version had its own test, on documents that it had never seen. Balanced accuracy is the average of two shares: leaks held, and harmless files accepted. Guessing gives 50%, and the target we set in advance was 80%.

| Balanced accuracy (95% range) | Pretrained check | Fine-tuned check |
|---|---|---|
| **Test of the pretrained check,** 1,025 documents | **79.0%** (77.1 to 80.5) | 84.4% (82.4 to 86.1)\* |
| **Test of the fine-tuned check,** 884 new documents | 78.3% (75.2 to 81.0) | **84.0%** (81.2 to 86.6) |

\* The fine-tuned check was built after this test, so these documents were no longer new. They were not used for any choice.

- **The harmless files are hard on purpose.** They are about the same places and years as the leaks, and the same historians wrote them. In its own test, the fine-tuned check held 81% of the leaks and 13% of the harmless files.
- **Hiding numbers costs little.** It lowered the accuracy of the pretrained check by 1.3 points, and 25 guesses told an attacker nothing about a hidden number.
- **In the whole chatbot,** labels alone don't help once a copy is in. After reworded copies had been uploaded, a chatbot with roles and labels gave away 48 of 50 secrets. With the check it was 9 of 50. The check also held 15 of 50 harmless documents.

All tables and figures are in [docs/results.md](docs/results.md).

## Run the chatbot

You need Python 3.12, about 8 GB of free memory and [Ollama](https://ollama.com), which has to be running.

```bash
git clone https://github.com/ezzeldins/datasec.git
cd datasec
python3.12 -m venv .venv
.venv/bin/python -m pip install -e .
ollama pull qwen3.5:4b
.venv/bin/python -m streamlit run secure_rag/app.py
```

The chat model is a 4 GB download, and the first start downloads another 1.2 GB of models. The page asks for an admin account first. To start with three accounts and 40 real documents instead, run `experiments/create_demo.py` before the last command.

It was only tested on a laptop with an Apple M3 chip. There, checking a short file takes about half a second with 671 documents in the system. The models of the check can also use an NVIDIA card. Without either, they run on the processor, which is slower.

## What is where

| Folder | What it has |
|---|---|
| [`secure_rag`](secure_rag) | The chatbot. The upload check is in [`secure_rag/leak_check`](secure_rag/leak_check) |
| [`experiments`](experiments/README.md) | The scripts behind every number and figure, in order |
| [`protocols`](protocols/README.md) | The rules that were fixed before each test, with checksums |
| [`data`](data/README.md) | Declassified documents, historians' summaries and their translations |
| [`results`](results) | Results as JSON, and the figures |
| [`docs`](docs) | [Results](docs/results.md) and [related work](docs/related_work.md) |
| [`tests`](tests) | Tests that need no models |

```bash
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest
.venv/bin/ruff check
```

## Limits

- **It makes mistakes in both directions.** In its test it let 19% of the leaks through and held 13% of the harmless files. A person has to look at the held files.
- **One leaked paragraph in a long file is a weak spot.** It held 53% of such files, but also 28% of the clean ones.
- **Names can still be guessed.** They stay visible to the check, because hiding them cost 11 points of accuracy. With 25 uploads, a guesser found 56% of the names, and 32% when near copies of earlier uploads were held too. A blind guess is right 20% of the time.
- **Nearly all text is from one archive:** American diplomatic papers from 1969 to 1976. The reranker was fine-tuned on the same archive. On BBC news the check reached 88%, but there the fine-tuning helped little, so other kinds of text may give other results.
- **The Arabic uploads in both tests are machine translations.** Arabic written in Latin letters is not read at all, and goes to a reviewer.

## Data and licences

The code is under the [MIT licence](LICENSE). The data and models keep their own:

| | Used for | Licence |
|---|---|---|
| [Foreign Relations of the United States](https://github.com/HistoryAtState/frus) | Documents, markings and historians' summaries | Public domain |
| [FLORES-200](https://github.com/facebookresearch/flores) | Articles translated by people into Arabic | CC BY-SA 4.0. Not included, because [its maintainers ask](https://huggingface.co/datasets/openlanguagedata/flores_plus) people not to publish unprotected copies |
| [CrossSum](https://huggingface.co/datasets/csebuetnlp/CrossSum) | BBC articles and Arabic summaries, in one test | CC BY-NC-SA 4.0. Not included |
| [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | Closeness in meaning | MIT |
| [ms-marco-MiniLM-L12-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L12-v2) | The base of [`reranker.safetensors`](secure_rag/leak_check/weights), which we fine-tuned | Apache 2.0 ([text](secure_rag/leak_check/weights/LICENSE)) |
| [mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) | The reranker of the pretrained check | Apache 2.0 |
| [opus-mt-tc-big-ar-en](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-ar-en) | Arabic to English | CC BY 4.0 |
| [distilbert-base-multilingual-cased-ner-hrl](https://huggingface.co/Davlan/distilbert-base-multilingual-cased-ner-hrl) | Finding names, in the experiments only | AFL 3.0 |
| [nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) | Made the Arabic uploads in `data/*/arabic_summaries.json` | CC BY-NC 4.0, no commercial use |

Every model is pinned to an exact version in the code.
