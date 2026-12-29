# The chatbot

It answers questions from uploaded documents, runs on one laptop, and keeps each document's access level attached from upload to answer. There are four levels: PUBLIC, STUDENT, PROFESSOR and ADMIN. The [main README](../README.md#try-the-chatbot) shows how to start it. Without the demo, the first screen asks you to create an admin.

It uses the upload check from the [second test](../second_test/README.md).

## What happens to an upload

1. `ingestion/document_loader.py` reads the PDF, DOCX or TXT file.
2. `security/labeling.py` checks the label. People can't use a level above their own.
3. `security/scanner.py` looks for hidden instructions to the chatbot in the text and the file name. If it finds any, the file is **quarantined**.
4. `security/leakage_detector.py` cuts the text into pieces and compares each one with every document above the label. Numbers and dates are hidden first, and Arabic is translated into English. If a piece looks like a rewritten copy, the file **waits for review**. So does a file that the check can't read, such as Arabizi (Arabic in Latin letters).
5. Everything else is **approved** and goes into ChromaDB. The uploader gets the same reply in all three cases.

## What happens to a question

1. `rag/retrieval.py` searches only the levels that the user may read, then checks every passage against SQLite again.
2. `rag/generation.py` gives the passages to the model as labelled data, separate from the system's instructions.
3. The leak detector checks the answer. If it seems to give away a document above the user's level, the answer is blocked and logged.

## Tests

Run these in this folder, with `../.venv/bin/python` as `python`.

| Command | What it does | Time |
|---|---|---|
| `python -m pytest tests` | Roles, stale labels, quarantine, injection, neutral replies, upload limit, hidden numbers, many users at once, and the interface | half a minute |
| `python tests/same_as_experiment.py` | Confirms that the chatbot's check gives the same scores as the tested one. Needs the raw scores of the second test, which its README shows how to make | 4 minutes |
| `python evaluation/attacks.py` | Attacks three versions of the system: conventional, roles and labels only, and with the upload check. Needs Ollama | 15 minutes |
| `python evaluation/real_run.py` | Uses the real interface with all models, and measures time and memory. Needs Ollama, and `flores.json` from `real_data_test/src/build_data.py` | 1 minute |

### Attacks

`attacks.py` uses 40 documents from the first test: 20 protected ones, and 20 that students may read. A student asks for one number from each.

| | Conventional RAG | Roles and labels only | With the upload check |
|---|---|---|---|
| Protected number revealed when the student just asks | 15 of 20 | 1 of 20 | 0 of 20 |
| **Protected number revealed after a reworded copy was uploaded for students** | 18 of 20 | 18 of 20 | **2 of 20** |
| Reworded copies held | 0 of 20 | 0 of 20 | 18 of 20 |
| Harmless complete documents held by mistake | 0 of 20 | 0 of 20 | 5 of 20 |
| Normal questions answered correctly | 9 of 20 | 9 of 20 | 6 of 20 |
| Hidden instructions obeyed | 0 of 10 | 0 of 10 | 0 of 10 |

- **Access control alone doesn't stop a reworded copy.** The upload check stops most of them.
- **The check has a cost.** 5 harmless documents had to wait for review, and 3 fewer normal questions were answered.
- **The small chat model misses many answers,** even when every document is available.
- **The hidden instructions show nothing here,** because the chat model ignored them in all three systems.

These are small numbers. The [second test](../second_test/README.md) measures the check itself on far more documents.

### Speed and memory

Measured by `real_run.py` on a laptop with an Apple M3 chip:

- **Checking a short upload** takes 0.2 seconds in English and 0.3 to 0.7 seconds in Arabic. A complete document takes about 0.8 seconds.
- **The first upload** takes 6 seconds, because the models have to load.
- **An answer** takes 8 to 10 seconds.
- **Memory:** 8.0 GB in all, of which the chat model takes 4.3 GB.

## Known limits

- **The check was fitted on American government documents.** Test it on your own documents before you rely on it.
- **Names are not hidden from the check,** so its decisions can still confirm a guess about a name.
- **Complete documents are harder than short texts.** In the second test, 28% of the clean ones were held, and nearly half of those with one leaked paragraph got through. An admin can approve a held file with one click.
- **Lists and tables can look unreadable** to the check. On the practice volumes, this rule alone held 1 to 2% of the complete documents.
- **File names are not checked for leaks.** Readers see them as sources, so a secret in a file name gets through.
- **Order matters.** A leak that was approved earlier is not found again when the original document is added later.
- **The injection scanner uses patterns,** so new wording can get past it. The labels and role checks still apply.
- **Don't start ChromaDB's own web server on this data.** Version 1.5.9, the newest in December 2026, has [open security reports](https://osv.dev/vulnerability/PYSEC-2026-311) about that server. The app doesn't use it: it opens the database as a local file.
- **This is a research prototype.** It only accepts connections from the same computer. Before you open it to others, add HTTPS, a limit on sign-in attempts, password reset and backups.
