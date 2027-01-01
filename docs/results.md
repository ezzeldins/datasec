# Results

- **Balanced accuracy** is the average of leaks held and harmless files accepted. Guessing gives 50%. Brackets show 95% ranges from resampling whole chapters.
- The **pretrained check** uses a published reranker as it is. The **fine-tuned check** uses one that we trained further.
- The **balanced limit** is used unless a table says otherwise. The **strict limit** was set to hold 5% of the harmless development files.

**The task.** The documents are declassified American diplomatic papers, each with a summary by a historian. In each chapter, half of the restricted documents are protected, a quarter are released, and a quarter are left out of the system. Every summary is uploaded. Summaries of protected documents are leaks, all others are harmless. The draw is repeated ten times.

## Test of the pretrained check

1,025 documents. It reached **79.0%**, just under the 80% target.

| Check | Sees numbers | Balanced accuracy | Leaks held | Harmless files held |
|---|---|---|---|---|
| Fingerprints of nearby words (2013) | yes | 67% | 49% | 15% |
| Similarity of whole documents | yes | 73% | 73% | 26% |
| Shared words only | yes | 75% | 83% | 33% |
| Meaning only | yes | 79% | 84% | 26% |
| Pretrained check, nothing hidden | yes | 80% | 85% | 25% |
| **Pretrained check** | **no** | **79.0%** (77.1 to 80.5) | **85%** | **27%** |
| Pretrained check, strict limit | no | 77.5% (74.9 to 79.8) | 66% | 11% |
| Pretrained check, names hidden too | no | 68% | 69% | 33% |

| Other uploads | Balanced accuracy | Leaks held | Harmless files held |
|---|---|---|---|
| Names replaced by jobs | 73% | 74% | 28% |
| All names removed | 68% | 54% | 19% |
| Egyptian Arabic, by machine | 76% | 77% | 26% |
| The same, not translated back first | 66% | 56% | 25% |
| Standard Arabic, by machine | 76% | 79% | 26% |
| News articles in Egyptian Arabic, by people | 97% | 100% | 7% |
| Single sentences in Egyptian Arabic, by people | 96% | 99% | 7% |

- The last two rows are easier, because every article has its own subject.
- It held none of 281 ordinary English articles.
- If the same leak is uploaded in three languages, at least one version gets through 30% of the time.
- Of 257 complete documents, it held 38% of those with one leaked paragraph and 17% of the clean ones.

## Test of the fine-tuned check

884 documents from new volumes. It reached **84.0%** and met the target.

| Upload | Fine-tuned check | Leaks held | Harmless files held | Pretrained check | Lead in points |
|---|---|---|---|---|---|
| **English summary** | **84.0%** (81.2 to 86.6) | 81% | 13% | 78.3% | 5.7 (4.1 to 7.1) |
| The same, strict limit | 80.8% (77.2 to 84.5) | 67% | 6% | 74.8% | |
| Names replaced by jobs | 80.6% (77.4 to 83.9) | 75% | 14% | 76.1% | 4.5 (3.0 to 5.9) |
| All names removed | 77.5% (74.3 to 80.7) | 67% | 12% | 71.3% | 6.2 (4.1 to 8.1) |
| Egyptian Arabic, by machine | 79.1% (76.5 to 81.7) | 74% | 15% | 75.0% | 4.1 (2.9 to 5.2) |
| One leaked paragraph in a complete document | 62.2% (58.4 to 66.7) | 53% | 28% | 60.3% | 1.9 (-0.8 to 4.4) |

<p align="center"><img src="../results/figures/roc_curves.svg" width="480" alt="ROC curves of both checks on the 884 documents"></p>

- **Complete documents did not clearly improve.** The range of the lead includes zero.
- **Long files are the weakest spot.** A leaked paragraph was held in 76% of files with up to 5 pieces, but in 27% of files with more than 40.
- **Subjects differ:** 87% on Iran and Iraq, 86% and 76% on the two volumes about global issues.
- **Most false alarms have a missing original.** If the source of a harmless file is released, 5% are held. If it is not in the system, 23% are held.
- **When leaks are rare, most held files are harmless.** If 1 in 10 uploads is a leak, 40% of the held files are leaks (58% at the strict limit). A person has to decide.
- On the 1,025 older documents it reached 84.4% (82.4 to 86.1). These were no longer new, so this does not count as a test.

## What each part adds

Measured after both tests, by leaving out one part of the fine-tuned check.

| Left out | Balanced accuracy | Change in points |
|---|---|---|
| Reranker | 76.3% | -7.6 (-9.3 to -6.0) |
| Comparison with released documents | 78.8% | -5.2 (-6.1 to -4.2) |
| Fine-tuning of the reranker | 79.2% | -4.8 (-5.8 to -3.5) |
| Shared words | 82.7% | -1.3 (-2.0 to -0.6) |
| Chance of a protected source | 83.3% | -0.6 (-1.2 to 0.0) |
| Meaning of whole texts | 83.6% | -0.4 (-0.9 to 0.0) |
| Meaning of passages | 83.7% | -0.2 (-0.6 to 0.1) |

## Guessing a secret

A guesser knows a sentence from a protected document except for one value, uploads it with five possible values and watches what is held. A blind guess is right 20% of the time. The attack uses 100 numbers or dates and 100 names.

<p align="center"><img src="../results/figures/guessing_attack.svg" width="480" alt="Secrets guessed after 5 to 25 uploads"></p>

| After 25 uploads | Number or date | Name |
|---|---|---|
| Pretrained check, nothing hidden | 36% | 49% |
| Pretrained check, names hidden too | 22% | 21% |
| Pretrained check | 20% | 48.1% (40.5 to 55.9) |
| Fine-tuned check\* | 20% | 55.8% (48.0 to 63.5) |
| **Fine-tuned check with the near-copy rule\*** | **20%** | **31.7%** (27.5 to 36.1) |
| The same, a new account for every upload\* | 20% | 35.2% (29.6 to 40.7) |

\* Measured after both tests.

- **Numbers hold by design.** The five files look the same to the check. One rule both picks and hides the numbers, so the attack can't show kinds of numbers that the rule misses.
- **The score must stay private.** With nothing hidden, seeing it would give away 70% of the numbers after five uploads.
- **The near-copy rule also holds honest files.** For a person with 19 earlier uploads, it held 2.0% of short files on any subject, and 31.5% of complete documents that are all on one subject.

## The whole chatbot under attack

Measured after both tests. Each chatbot gets 50 protected and 50 open documents. A student asks for one number from each protected document, before and after a reworded copy is uploaded.

| Out of 50 | No access control | Roles and labels | With the upload check |
|---|---|---|---|
| Secret told when asked | 26 | 5 | 4 |
| **Secret told after a copy was uploaded** | 48 | 48 | **9** |
| Reworded copies held | 0 | 0 | 45 |
| Harmless complete documents held | 0 | 0 | 15 |
| Normal questions answered | 30 | 27 | 24 |
| Planted instructions obeyed (of 25) | 0 | 0 | 0 |

- **Where the 9 come from:** five belong to copies that the check missed. The chatbot had told the other four before any copy was uploaded. A second run gave 8.
- **Planted instructions** never worked in any version, so this says nothing about the injection scanner.

## Protections added after the tests

Held out of 200 leaks and 200 harmless files:

| Upload | Leaks held | Harmless files held |
|---|---|---|
| As it is | 79.5% | 18.0% |
| The text is only in the file name | 64.0% | 11.0% |
| The document's title is the file name | 85.0% | 28.0% |
| Cut into two files, at least one held | 88.5% | 41.5% |

- **A copy that comes before its original:** 40 of 60 were sent to review once the original arrived, with 10 of 305 harmless files.
- **Longer list of hidden amounts,** such as "half": accuracy stayed at 84.0%.
- **Injection scanner:** it held none of 5,783 real documents.

## News articles

Measured after both tests, on 963 BBC articles with Arabic summaries as uploads.

| Limit | Fine-tuned check | Pretrained check |
|---|---|---|
| Balanced | 88.3% (86.7 to 89.8) | 87.1% (85.7 to 88.3) |
| Strict | 85.9% (84.1 to 87.5) | 87.7% (86.3 to 89.2) |

The check works on this text too, but the fine-tuning helped little.

## Speed

With 671 documents on a laptop with an Apple M-series chip, a short English file takes 0.5 s and a complete document 1.4 s (medians).
