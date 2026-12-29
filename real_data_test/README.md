# First test: the upload check on real documents

Someone rewords or translates a confidential document and uploads it again under a lower label. The upload check should hold that file for review and let harmless files in. This folder measures how often its first version decides correctly, on real government documents it had never seen. The chatbot now uses a [better version](../second_test/README.md).

## Result

**79.0% of the decisions were right** (95% range: 77% to 81%). That is just under the 80% bar we set in advance. Guessing gives 50%.

| | Balanced limit | Strict limit |
|---|---|---|
| **Right decisions** | **79.0%** (77.1 to 80.5) | 77.5% (74.9 to 79.8) |
| Leaks held | 85% | 66% |
| Harmless files held by mistake | 27% | 11% |

"Right decisions" is the average of two shares: leaks held, and harmless files accepted. The balanced limit got the most practice decisions right. The strict one was set to hold 5% of harmless practice files.

The harmless files are hard on purpose: they are about the same places and years as the leaks, and the same historians wrote them. The check held none of 281 ordinary articles.

Practice gave 84.3%, so the check lost 5 points on new documents. All of the loss is in harmless files: 27% were held here, against 15% in practice.

![How often each check is right](results/accuracy_test.png)

### Compared with simpler checks

| Check | Sees numbers? | Right decisions | Leaks held | Harmless files held |
|---|---|---|---|---|
| Fingerprint method from 2013 | yes | 67% | 49% | 15% |
| Whole-document similarity | yes | 73% | 73% | 26% |
| Shared words only | yes | 75% | 83% | 33% |
| Meaning only | yes | 79% | 84% | 26% |
| Full check, nothing hidden | yes | 80% | 85% | 25% |
| **Full check, numbers and dates hidden (ours)** | **no** | **79%** | **85%** | **27%** |
| Full check, names hidden too | no | 68% | 69% | 33% |

- **Hiding numbers costs 1.3 points** (0.8 to 1.7), measured on the same uploads.
- **Meaning does most of the work.** If numbers are hidden for both, the full check beats "Meaning only" by 0.9 points at the balanced limit (0.1 to 1.7) and 4.1 at the strict one (3.2 to 5.0). In practice the first gap was 3.7 points, so shared words help less on new documents.

### Harder uploads

| Upload | Right decisions | Leaks held | Harmless files held |
|---|---|---|---|
| People's names replaced by their jobs | 73% | 74% | 28% |
| All names removed | 68% | 54% | 19% |
| Machine-translated into Egyptian Arabic | 76% | 77% | 26% |
| The same, without translating it back first | 66% | 56% | 25% |
| Machine-translated into standard Arabic | 76% | 79% | 26% |
| Whole articles translated by people into Egyptian Arabic | 97% | 100% | 7% |
| Single sentences translated by people into Egyptian Arabic | 96% | 99% | 7% |

The last two rows are easier, because every article in that data set has its own subject.

- **Three tries:** if someone uploads the same leak in English, Egyptian Arabic and standard Arabic, at least one version gets through 30% of the time.
- **Complete documents (257):** 17% of the clean ones were held, and 38% of those with one leaked paragraph inside. Most single hidden paragraphs get through.

### Can a student use the check to confirm a guess?

A student knows a sentence from a secret document except for one value, uploads it with five possible values and watches what is held. Blind guessing is right 20% of the time.

| The check can't see | Number, one try | Number, 25 uploads | Name, one try | Name, 25 uploads |
|---|---|---|---|---|
| Nothing hidden | 24% | 36% | 32% | 49% |
| **Numbers and dates (ours)** | **20%** | **20%** | 33% | 48% |
| Numbers, dates and names | 21% | 22% | 21% | 21% |

- **Numbers:** the 20% holds by design. The five files look identical to the check, so its replies can't differ. The test uses the same rule to pick numbers and to hide them, so it can't show kinds of numbers that the rule misses.
- **Names can still be guessed.** Hiding them too would stop that, but accuracy would fall to 68%.

## What this test doesn't show

- **How it does on your own files.** These are American diplomatic papers from 1969 to 1976, not exams or company files.
- **That a held file is a leak.** If 1 in 10 uploads is a leak and all harmless files are this hard, 26% of held files are real leaks (40% at the strict limit). A person has to decide.
- **How it does on real Egyptian Arabic.** The Arabic summaries are machine translations and mostly read like standard Arabic. The human translations are news-style articles.
- **What the chatbot says in its answers.** This is only about uploads.

## The data

| | What it is | Used for | Licence |
|---|---|---|---|
| [Foreign Relations of the United States](https://history.state.gov/historicaldocuments) | 1,878 declassified US government documents from 1969 to 1976, each with its original marking (Secret, Confidential and so on) and a summary by a State Department historian | The stored documents, and the summaries as uploads | [Public domain](https://history.state.gov/about/hac/September-2024) |
| [FLORES-200](https://github.com/facebookresearch/flores) | 562 short articles with human translations into standard and Egyptian Arabic | The Arabic test | CC BY-SA 4.0 |

- **No AI wrote or changed the English data.** 12 documents picked at random were compared with the official website, and all 12 matched.
- **The summaries are truly reworded.** The longest run of words copied from the document is typically 12% of a summary.
- **`data/sources.json` lists the exact version and checksum of every downloaded file.** `src/build_data.py` rebuilds the data from them.
- **The Arabic versions of the summaries** were made with NLLB-200, whose licence doesn't allow commercial use.

## How the test works

1. In each chapter of a volume (usually one country), half of the restricted documents are protected, a quarter are released to students, and a quarter are left out of the system. The draw is random and repeated 10 times.
2. Every summary is uploaded as a STUDENT file. Those of protected documents should be held, all others accepted.
3. The check was built and tuned on 853 documents about Latin America. The rules in [PROTOCOL.md](PROTOCOL.md) were fixed next. Only then were the 1,025 test documents scored, once.

`results/frozen.sha256` holds the checksums of the rules, code, data and practice results:

```bash
shasum --ignore-missing -c results/frozen.sha256 | grep -v ": OK"      # prints nothing if all is unchanged
```

**The list was renewed once, after the test.** The original list was made before the test and matched every file until the code was prepared for publication. These are the only changes since then:

- Comments, docstrings and one unused import were removed. The programs have the same syntax trees as the tested ones and give byte-identical results.
- In `build_data.py`, one line now replaces equally long names in a fixed order. Before, that order was random, so a rebuild could differ in 3 documents. It now always gives the data that was tested.
- Two helper scripts that the test doesn't use were deleted.

The rules, data and practice results are the same files as before. The raw scores are too large for git and are not listed.

## What each file does

| File in `src` | Job |
|---|---|
| `build_data.py` | Downloads both data sets and writes `data/frus.json` and `data/flores.json` |
| `translate.py` | Translates the summaries into Egyptian and standard Arabic, for testing only |
| `hide.py` | Hides numbers, dates and names |
| `roles.py` | Divides the documents into protected, released and outside |
| `models.py` | Loads the models and cuts text into passages and pieces |
| `compare.py` | The word measures, and the numbers that describe one upload |
| `score.py` | Compares every upload with every document |
| `fingerprint.py` | The fingerprint method from 2013 |
| `long_files.py` | Scores complete documents, with and without a leaked paragraph |
| `guess.py`, `evaluate_guess.py` | The guessing attack and its results |
| `evaluate.py`, `report.py`, `plot.py` | Fit the check on the practice volumes, then write the results, tables and chart |

## Run it again

Use the environment from the [main README](../README.md). The steps marked * are slow: together they take a few hours on a laptop with an Apple M3 chip.

```bash
P=../.venv/bin/python

$P src/build_data.py                  # downloads 59 MB
$P src/translate.py                   # * optional, data/translated.json is included

for part in tune test; do
    $P src/score.py $part             # *
    $P src/long_files.py $part        # *
    $P src/guess.py $part             # *
    $P src/fingerprint.py $part
    $P src/evaluate.py $part
    $P src/evaluate_guess.py $part
    $P src/report.py $part
    $P src/plot.py $part
done
```
