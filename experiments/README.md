# Experiments

These scripts make every number and figure in [the results](../docs/results.md). The data, the fine-tuned weights and the results are in the repository, so nothing has to be run again to read them.

Install the extra packages once, then run each script from the repository folder:

```bash
.venv/bin/python -m pip install -e ".[experiments]"
.venv/bin/python experiments/plot_results.py
```

## The steps in order

Times are rough and come from a laptop with an Apple M3 chip and 24 GB of memory. `dev` and `test` stand for the development and test documents, which are listed in [the data folder](../data/README.md).

| | Script | What it does | Time |
|---|---|---|---|
| 1 | `build_dataset.py` | Downloads the volumes (140 MB) and FLORES-200, and writes the documents to `data/` | 2 min |
| 2 | `translate_summaries.py` | Translates the summaries into Arabic: `data/*/arabic_summaries.json` | 15 min |
| 3 | `compute_scores.py pretrained_check` | Compares all uploads with all documents: `raw_scores/` | a few hours |
| 4 | `evaluate_pretrained_check.py dev`, then `test` | Tests the pretrained check: `results/pretrained_check_*.json` | 3 min |
| 5 | `run_guessing_attack.py dev`, then `test` | Attacks the pretrained check with guesses: `results/guessing_attack_*.json` | 1 min |
| 6 | `finetune_reranker.py` | Fine-tunes the reranker. It replaces the weights in `secure_rag`, so keep a copy | 35 min |
| 7 | `compute_scores.py finetuned_check` | Compares the uploads for step 8: `raw_scores/` | 2 h |
| 8 | `evaluate_finetuned_check.py dev`, then `test` | Tests the fine-tuned check: `results/finetuned_check_*.json` | 3 min |
| 9 | `export_weights.py` | Writes the fitted classifier into the chatbot | 1 min |
| 10 | `compute_scores.py post_hoc` | Compares the uploads for steps 11 and 12: `raw_scores/` | 25 min |
| 11 | `analyze_finetuned_check.py` | What each part adds, ROC curves, long files: `results/finetuned_check_analysis.json` | 2 min |
| 12 | `evaluate_near_copy_rule.py`, `evaluate_added_protections.py` | The protections that were added after the tests: `results/near_copy_rule.json`, `results/added_protections.json` | 30 min |
| 13 | `evaluate_on_news.py` | Tries both checks on BBC news (downloads 10 MB): `results/news_articles.json` | 20 min |
| 14 | `run_chatbot_attack.py` | Attacks the whole chatbot. Needs Ollama: `results/chatbot_attack.json` | 1 h |
| 15 | `measure_speed.py` | Time and memory: `results/speed.json` | 5 min |
| 16 | `plot_results.py`, `draw_system_diagram.py` | All figures: `results/figures/` | 10 s |

`compute_scores.py` runs every part of the data. To run only one, add its name, for example `pretrained_dev`. Steps 4, 5, 8, 9, 11 and 12 read `raw_scores/`, which is too large for git. The same code and weights give the same decisions again. A new translation in step 2 can differ in a few words, and new fine-tuning in step 6 gives slightly different weights, so the results can then move a little.

`create_demo.py` is not an experiment. It fills an empty chatbot with three accounts and 40 declassified documents.

## Shared code in `common`

| Module | What it has |
|---|---|
| `dataset.py` | Reads the documents and divides them into protected, released and outside |
| `uploads.py` | Makes every kind of upload: summaries, disguises, translations, complete documents, guesses |
| `job_titles.py`, `name_tagger.py` | Replace names by jobs or placeholders |
| `guessing.py` | Picks the secrets, writes the guessing files and counts the right guesses |
| `scoring.py` | Runs the models on the uploads and documents |
| `checks.py` | Fits a check on the development documents and applies its limits |
| `metrics.py` | Balanced accuracy, ranges, AUROC and precision |
| `fingerprinting.py` | The fingerprint method from 2013, used for comparison |
| `plotting.py` | The style of the figures |
