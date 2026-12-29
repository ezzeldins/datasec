# Data

Declassified papers from *Foreign Relations of the United States*, 1969 to 1976. Each one has a summary by a State Department historian, which the tests use as the reworded copy. To see the original page of a document, add its `id` to `https://history.state.gov/historicaldocuments/`.

[`pretrained_check`](pretrained_check) has the documents for the test of the pretrained check, and [`finetuned_check`](finetuned_check) has the new ones for the fine-tuned check.

| File | What it has |
|---|---|
| `documents.json` | The documents |
| `arabic_summaries.json` | Machine translations of the summaries into Egyptian Arabic, and in `pretrained_check` also into standard Arabic. None for `finetuned_train` |
| `sources.json` | The exact source files, with checksums |

Every document belongs to one `part`:

| `part` | Documents | Used for |
|---|---|---|
| `pretrained_dev` | 853 | Setting up both checks |
| `pretrained_test` | 1,025 | The test of the pretrained check |
| `finetuned_train` | 2,205 | Fine-tuning the reranker |
| `finetuned_dev` | 816 | Setting up the fine-tuned check |
| `finetuned_test` | 884 | The test of the fine-tuned check |

| Field | What it means |
|---|---|
| `volume`, `chapter` | Where the document was published. Roles are drawn within each chapter |
| `marking` | The secrecy marking of the original |
| `summary` | The historian's summary |
| `people` | The people named in the summary |
| `summary_with_jobs` | The summary with these names replaced by jobs |
| `text` | The paragraphs of the document, without the editors' notes |

The licences are listed in the [main README](../README.md#data-and-licences).
