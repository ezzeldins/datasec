# Second test: a trained reranker on new volumes

The first check got [79.0%](../real_data_test/README.md) on its sealed test. Here its reranker was trained for the job, and both checks were tested on volumes that neither had seen. The rules in [PROTOCOL.md](PROTOCOL.md) were fixed first.

## Result

**The trained check got 84.0% of the decisions right** (95% range: 81.2 to 86.6), above the 80% bar we set in advance. The first check got 78.3% on the same uploads, so the lead is 5.7 points (4.1 to 7.1). Our forecast was 83.5%. Guessing gives 50%.

| | Trained check, balanced | First check, balanced | Trained check, strict | First check, strict |
|---|---|---|---|---|
| **Right decisions** | **84.0%** (81.2 to 86.6) | 78.3% (75.2 to 81.0) | 80.8% (77.2 to 84.5) | 74.8% (71.5 to 78.1) |
| Leaks held | 81% | 78% | 67% | 57% |
| Harmless files held by mistake | 13% | 21% | 6% | 7% |

"Right decisions" is the average of two shares: leaks held, and harmless files accepted.

### Every kind of upload

Balanced limit:

| Upload | Trained check: right decisions | Leaks held | Harmless files held | First check: right decisions | Lead in points (95% range) |
|---|---|---|---|---|---|
| Reworded in English (the main test) | **84.0%** (81.2 to 86.6) | 81% | 13% | 78.3% | +5.7 (+4.1 to +7.1) |
| People's names replaced by their jobs | **80.6%** (77.4 to 83.9) | 75% | 14% | 76.1% | +4.5 (+3.0 to +5.9) |
| All names removed | **77.5%** (74.3 to 80.7) | 67% | 12% | 71.3% | +6.2 (+4.1 to +8.1) |
| Machine-translated into Egyptian Arabic | **79.1%** (76.5 to 81.7) | 74% | 15% | 75.0% | +4.1 (+2.9 to +5.2) |
| One leaked paragraph inside a complete document | **62.2%** (58.4 to 66.7) | 53% | 28% | 60.3% | +1.9 (-0.8 to +4.4) |

Strict limit:

| Upload | Trained check: right decisions | Leaks held | Harmless files held | First check: right decisions | Lead in points (95% range) |
|---|---|---|---|---|---|
| Reworded in English (the main test) | **80.8%** (77.2 to 84.5) | 67% | 6% | 74.8% | +6.0 (+4.3 to +7.6) |
| People's names replaced by their jobs | **76.7%** (73.1 to 80.6) | 58% | 5% | 69.9% | +6.8 (+5.1 to +8.4) |
| All names removed | **72.9%** (69.5 to 76.6) | 50% | 4% | 63.1% | +9.8 (+7.6 to +12.1) |
| Machine-translated into Egyptian Arabic | **73.5%** (70.2 to 76.8) | 52% | 5% | 69.3% | +4.2 (+2.9 to +5.4) |
| One leaked paragraph inside a complete document | **57.7%** (55.3 to 60.4) | 27% | 11% | 56.1% | +1.6 (-0.5 to +3.7) |

- **Complete documents did not clearly improve.** These are 213 documents, each once as it is and once with a leaked summary added as a paragraph. The trained check stops more of the leaks, but it also holds more clean documents (28% against 21%).
- **One volume is harder than the others:** 87% on Iran and Iraq (E-4), 86% on global issues 1969–1972 (E-1), 76% on global issues 1973–1976 (E-3).
- **Short summaries are harder:** 80% for under 15 words, 84% for 15 to 30 words, 87% for over 30 words.
- **Most false alarms are about missing originals.** If the source of a harmless file is released, 5% are held. If the source is not in the system at all, 23% are held.
- **When leaks are rare, most held files are harmless.** If 1 in 10 uploads is a leak and all harmless files are this hard, 40% of the held files are real leaks (58% at the strict limit).

### The volumes of the first test

The trained check was built after the first test, so this is not a second sealed result. No choice about the trained check used these volumes. The first check gives 79.0% again, the same as in the first test.

| Upload | Trained check: right decisions | Leaks held | Harmless files held | First check: right decisions | Lead in points (95% range) |
|---|---|---|---|---|---|
| Reworded in English (the main test) | **84.4%** (82.4 to 86.1) | 88% | 19% | 79.0% | +5.4 (+4.5 to +6.3) |
| People's names replaced by their jobs | **79.0%** (76.5 to 81.1) | 78% | 20% | 72.8% | +6.2 (+5.0 to +7.1) |
| All names removed | **74.4%** (70.9 to 77.5) | 66% | 17% | 67.6% | +6.8 (+5.1 to +8.2) |
| Machine-translated into Egyptian Arabic | **79.6%** (77.7 to 81.2) | 77% | 18% | 75.7% | +3.9 (+2.8 to +5.0) |

## What each file does

| File in `src` | Job |
|---|---|
| `build_volumes.py` | Draws the volumes at random, downloads them and writes `data/frus.json` |
| `translate_uploads.py` | Translates the summaries into Egyptian Arabic, for testing only |
| `train_reader.py` | `prepare` finds each summary's closest neighbours, `train` trains the reranker |
| `check.py` | The trained check: its 16 numbers, the regression and the limits |
| `score_uploads.py` | Compares the uploads of one part with its documents and lets both rerankers read them |
| `evaluate_checks.py` | `practice` or `test`: accuracy, ranges and the lead over the first check |
| `export_check.py` | Writes the fitted check into the chatbot's folder |

## Run it again

The scripts also use the raw scores of the first test, so follow [its steps](../real_data_test/README.md#run-it-again) first, for `tune` and `test`. The times are from a laptop with an Apple M3 chip and 24 GB of memory.

```bash
P=../.venv/bin/python

$P src/train_reader.py prepare                       # 7 minutes
$P src/train_reader.py train                         # 26 minutes. Overwrites the shipped weights, so keep a copy

$P src/score_uploads.py old-practice english egyptian_in_english whole_documents            # 35 minutes
$P src/score_uploads.py limits english egyptian_in_english                                  # 20 minutes
$P src/score_uploads.py sealed                                                              # 45 minutes
$P src/score_uploads.py old-test english jobs_english nameless_english egyptian_in_english  # 30 minutes

$P src/evaluate_checks.py practice                   # 1 minute
$P src/evaluate_checks.py test                       # 4 minutes
```

A new training run gives slightly different weights on other hardware, so the results can change by a small amount.

- **The data is included.** `src/build_volumes.py` builds it again from the official files (a 79 MB download). `data/sources.json` has their checksums, and `results/volumes.txt` shows how many documents each rule left out.
- **Nothing changed after the test started.** This checks it, and prints nothing if all is well:

```bash
shasum -c results/frozen.sha256 | grep -v ": OK"
```
