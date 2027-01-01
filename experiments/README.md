# Experiments

Run each script from the repository folder. The results are already included, so this is only needed to repeat them.

```bash
.venv/bin/python -m pip install -e ".[experiments]"
.venv/bin/python experiments/draw_figures.py
```

`dev` and `test` are the development and test documents, listed in [data](../data/README.md). Times are for a laptop with an Apple M-series chip.

| | Script | What it does | Time |
|---|---|---|---|
| 1 | `build_dataset.py` | Downloads the sources and writes `data/` | 2 min |
| 2 | `translate_summaries.py` | Translates the summaries into Arabic | 15 min |
| 3 | `compute_scores.py pretrained_check` | Compares uploads with documents, for steps 4 and 5 | a few hours |
| 4 | `evaluate_pretrained_check.py dev`, then `test` | Tests the pretrained check | 3 min |
| 5 | `run_guessing_attack.py dev`, then `test` | Attacks the pretrained check with guesses | 1 min |
| 6 | `finetune_reranker.py` | Fine-tunes the reranker. **Replaces the weights in `secure_rag`** | 35 min |
| 7 | `compute_scores.py finetuned_check` | Compares uploads with documents, for step 8 | 2 h |
| 8 | `evaluate_finetuned_check.py dev`, then `test` | Tests the fine-tuned check | 3 min |
| 9 | `export_weights.py` | Writes the fitted classifier into the chatbot | 1 min |
| 10 | `compute_scores.py post_hoc` | Compares uploads with documents, for steps 11 and 12 | 25 min |
| 11 | `analyze_finetuned_check.py` | What each part adds, ROC curves, long files | 2 min |
| 12 | `evaluate_near_copy_rule.py`, `evaluate_added_protections.py` | Protections added after the tests | 30 min |
| 13 | `evaluate_on_news.py` | Tries both checks on BBC news | 20 min |
| 14 | `run_chatbot_attack.py` | Attacks the whole chatbot. Needs Ollama | 1 h |
| 15 | `measure_speed.py` | Time and memory | 5 min |
| 16 | `draw_figures.py` | Draws `results/figures/` | 10 s |

`compute_scores.py` writes to `raw_scores/`, which is too large for git. Steps 4, 5, 8, 9, 11 and 12 read it. Repeating steps 2 or 6 can move the results a little.

`create_demo.py` is not an experiment. It fills an empty chatbot with three accounts and 40 documents.
