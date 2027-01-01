# Data

Declassified papers from *Foreign Relations of the United States*, 1969 to 1976. Each has a summary by a State Department historian, which the tests use as the reworded copy. The original page of a document is `https://history.state.gov/historicaldocuments/` plus its `id`.

| File | What it has |
|---|---|
| `documents.json` | The documents |
| `arabic_summaries.json` | Machine translations of the summaries. None for `finetuned_train` |
| `sources.json` | The source files, with checksums |

| `part` | Documents | Used for |
|---|---|---|
| `pretrained_dev` | 853 | Setting up both checks |
| `pretrained_test` | 1,025 | The test of the pretrained check |
| `finetuned_train` | 2,205 | Fine-tuning the reranker |
| `finetuned_dev` | 816 | Setting up the fine-tuned check |
| `finetuned_test` | 884 | The test of the fine-tuned check |

| Field | What it means |
|---|---|
| `volume`, `chapter` | Where the document was published |
| `marking` | The original secrecy marking |
| `summary` | The historian's summary |
| `people` | The people named in the summary |
| `summary_with_jobs` | The summary with names replaced by jobs |
| `text` | The paragraphs, without the editors' notes |

Licences are in the [main README](../README.md#licences).
