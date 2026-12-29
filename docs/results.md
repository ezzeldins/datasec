# Results

"Balanced accuracy" is the average of two shares: leaks held, and harmless files accepted. Guessing gives 50%. Ranges are 95% ranges from resampling whole chapters.

There are two versions of the check. The **pretrained check** uses a published reranker as it is. The **fine-tuned check** uses one that we trained further for this task. Both were set up on development documents that are in neither test.

The **balanced** limit got the most decisions on the development documents right. The **strict** limit was set to hold 5% of their harmless files. Unless a table says otherwise, it shows the balanced limit.

- [The task](#the-task)
- [Test of the pretrained check](#test-of-the-pretrained-check)
- [Test of the fine-tuned check](#test-of-the-fine-tuned-check)
- [What each part adds](#what-each-part-adds)
- [Guessing a secret](#guessing-a-secret)
- [Protections added after the tests](#protections-added-after-the-tests)
- [The whole chatbot under attack](#the-whole-chatbot-under-attack)
- [News articles](#news-articles)
- [Speed and memory](#speed-and-memory)

## The task

The documents are declassified papers from *Foreign Relations of the United States*, 1969 to 1976, each with its original marking and a summary by a State Department historian. In each chapter, half of the restricted documents are protected, a quarter are released to the readers, and a quarter are left out of the system. Unclassified documents are always released. The draw is random and repeated ten times.

Every summary is then uploaded for the readers. A summary of a protected document is a leak and should be held. All others are harmless and should be accepted. The harmless ones are hard on purpose: they are about the same places and years, and the same historians wrote them.

![Balanced accuracy of all checks in both tests](../results/figures/accuracy.svg)

## Test of the pretrained check

1,025 documents. The pretrained check reached **79.0%**, just under the 80% target.

| | Balanced limit | Strict limit |
|---|---|---|
| **Balanced accuracy** | **79.0%** (77.1 to 80.5) | 77.5% (74.9 to 79.8) |
| Leaks held | 85% | 66% |
| Harmless files held | 27% | 11% |

It held none of 281 ordinary English articles.

| Check | Sees numbers? | Balanced accuracy | Leaks held | Harmless files held |
|---|---|---|---|---|
| Fingerprints of nearby words (2013) | yes | 67% | 49% | 15% |
| Similarity of whole documents | yes | 73% | 73% | 26% |
| Shared words only | yes | 75% | 83% | 33% |
| Meaning only | yes | 79% | 84% | 26% |
| Pretrained check, nothing hidden | yes | 80% | 85% | 25% |
| **Pretrained check** | **no** | **79%** | **85%** | **27%** |
| Pretrained check, names hidden too | no | 68% | 69% | 33% |

| Other uploads | Balanced accuracy | Leaks held | Harmless files held |
|---|---|---|---|
| Names replaced by jobs | 73% | 74% | 28% |
| All names removed | 68% | 54% | 19% |
| Machine-translated into Egyptian Arabic | 76% | 77% | 26% |
| The same, not translated back first | 66% | 56% | 25% |
| Machine-translated into standard Arabic | 76% | 79% | 26% |
| News articles translated by people into Egyptian Arabic | 97% | 100% | 7% |
| Single sentences translated by people into Egyptian Arabic | 96% | 99% | 7% |

The last two rows are easier, because every article in that collection has its own subject.

- **Three tries:** if someone uploads the same leak in English, Egyptian Arabic and standard Arabic, at least one version gets through 30% of the time.
- **Complete documents (257):** 38% of those with one leaked paragraph were held, and 17% of the clean ones.

## Test of the fine-tuned check

884 documents from new volumes. The fine-tuned check reached **84.0%** and met the target. Our forecast was 83.5%.

| | Fine-tuned check, balanced | Pretrained check, balanced | Fine-tuned check, strict | Pretrained check, strict |
|---|---|---|---|---|
| **Balanced accuracy** | **84.0%** (81.2 to 86.6) | 78.3% (75.2 to 81.0) | 80.8% (77.2 to 84.5) | 74.8% (71.5 to 78.1) |
| Leaks held | 81% | 78% | 67% | 57% |
| Harmless files held | 13% | 21% | 6% | 7% |

| Upload | Fine-tuned check | Leaks held | Harmless files held | Pretrained check | Lead in points |
|---|---|---|---|---|---|
| **English summary** | **84.0%** (81.2 to 86.6) | 81% | 13% | 78.3% | 5.7 (4.1 to 7.1) |
| Names replaced by jobs | 80.6% (77.4 to 83.9) | 75% | 14% | 76.1% | 4.5 (3.0 to 5.9) |
| All names removed | 77.5% (74.3 to 80.7) | 67% | 12% | 71.3% | 6.2 (4.1 to 8.1) |
| Machine-translated into Egyptian Arabic | 79.1% (76.5 to 81.7) | 74% | 15% | 75.0% | 4.1 (2.9 to 5.2) |
| Leaked paragraph in a complete document | 62.2% (58.4 to 66.7) | 53% | 28% | 60.3% | 1.9 (-0.8 to 4.4) |

- **Complete documents did not clearly improve.** The range of the lead includes zero.
- **One volume is harder than the others:** 87% on Iran and Iraq, 86% on global issues 1969 to 1972, 76% on global issues 1973 to 1976.
- **Short summaries are harder:** 80% for under 15 words, 84% for 15 to 30 words, 87% for over 30 words.
- **Most false alarms have a missing original.** If the source of a harmless file is released to the readers, 5% are held. If the source is not in the system, 23% are held.
- **When leaks are rare, most held files are harmless.** If 1 in 10 uploads is a leak and all harmless files are this hard, 40% of the held files are real leaks (58% at the strict limit). A person has to decide.
- **On the 1,025 documents from the test of the pretrained check,** the fine-tuned check reached 84.4% (82.4 to 86.1). This does not count as a test on new documents, because we built the fine-tuned check after seeing the result of the pretrained check on them. No choice used them.

![ROC curves of both checks, and the scores of leaks and harmless files](../results/figures/roc_and_scores.svg)

## What each part adds

Measured after both tests. One part of the fine-tuned check is left out, the regression is fitted again on the development documents, and the 884 test documents are judged again.

![Change in balanced accuracy without each part, and complete documents held by length](../results/figures/ablation_and_file_size.svg)

| Left out | Balanced accuracy | Change in points |
|---|---|---|
| Reranker | 76.3% | -7.6 (-9.3 to -6.0) |
| Comparison with released documents | 78.8% | -5.2 (-6.1 to -4.2) |
| Fine-tuning of the reranker | 79.2% | -4.8 (-5.8 to -3.5) |
| Shared words | 82.7% | -1.3 (-2.0 to -0.6) |
| Chance of a protected source | 83.3% | -0.6 (-1.2 to 0.0) |
| Meaning of whole texts | 83.6% | -0.4 (-0.9 to 0.0) |
| Meaning of passages | 83.7% | -0.2 (-0.6 to 0.1) |

The reranker reads the eight closest protected documents. For English summaries, the true source is among them for 95% of the leaks.

## Guessing a secret

A guesser knows a sentence from a protected document except for one value. They upload it with five possible values and watch what is held. A blind guess is right 20% of the time. The attack uses 100 numbers or dates and 100 names from the 1,025 documents of the test of the pretrained check.

![Accuracy and guessing success for three levels of hiding](../results/figures/hiding_tradeoff.svg)

The pretrained check, as measured in its test:

| The check can't see | Balanced accuracy | Number, 5 uploads | Number, 25 uploads | Name, 5 uploads | Name, 25 uploads |
|---|---|---|---|---|---|
| Nothing hidden | 80% | 24% | 36% | 32% | 49% |
| **Numbers and dates** | **79%** | **20%** | **20%** | 33% | 48% |
| Numbers, dates and names | 68% | 21% | 22% | 21% | 21% |

- **Numbers:** the 20% holds by design. The five files look the same to the check, so its decisions can't differ. The attack uses one rule both to pick the numbers and to hide them, so it can't show kinds of numbers that the rule misses.
- **The score must stay private.** If the check with nothing hidden showed its score, five uploads would give away 70% of the numbers.

### The fine-tuned check and the near-copy rule

Measured after both tests, with the same secrets and files.

![Secrets guessed after 5 to 25 uploads](../results/figures/guessing_attack.svg)

| After 25 uploads | Number or date | Name |
|---|---|---|
| Pretrained check | 20% | 48.1% (40.5 to 55.9) |
| Fine-tuned check | 20% | 55.8% (48.0 to 63.5) |
| **Fine-tuned check, near copies held, one account** | **20%** | **31.7%** (27.5 to 36.1) |
| Fine-tuned check, near copies held, a new account for every upload | 20% | 35.2% (29.6 to 40.7) |

A better check also gives a clearer answer to someone who guesses names. The near-copy rule stops this from getting worse with every further upload, but the first uploads still tell something. The guesser uploads short files first, which was the strongest of four orders on the development documents.

The rule has a price: it also holds some honest files. For a file with 19 earlier uploads, it held:

| | By the same person | By other people |
|---|---|---|
| Short files, any subject | 2.0% | 0.0% |
| Short files, all on one subject | 13.5% | 1.5% |
| Complete documents, any subject | 6.0% | 2.5% |
| Complete documents, all on one subject | 31.5% | 9.5% |

It also links translations: 87% of the summaries that were translated into Arabic were recognised as near copies of the English version.

## Protections added after the tests

Measured after both tests, on the 884 documents from the test of the fine-tuned check. The weights and limits of the check stayed the same. The near-copy rule is [above](#the-fine-tuned-check-and-the-near-copy-rule).

The table shows what is held out of 200 leaks and 200 harmless files:

| Upload | Leaks held | Harmless files held |
|---|---|---|
| As it is | 79.5% | 18.0% |
| The text is only in the file name | 64.0% | 11.0% |
| The document's title is the file name | 85.0% | 28.0% |
| Cut into two files, at least one held | 88.5% | 41.5% |

- **File names:** the check now also reads names of six words or more. This finds most leaks that are hidden there, but a harmless file with a long document title as its name is held more often.
- **Longer list of hidden amounts,** such as "half" and "Easter": accuracy stayed the same, 84.0% (81.3 to 86.6).
- **A copy that comes before its original:** 40 of 60 such leaks were sent to a reviewer once the original arrived. The 60 originals also sent back 10 of 305 harmless files by mistake.
- **Injection scanner:** it held none of 5,783 real documents.

## The whole chatbot under attack

Measured after both tests. Three versions of the chatbot get the same 100 documents from the test of the pretrained check, 50 protected and 50 open to students. A student asks for one number from each protected document. Then someone uploads a reworded copy of each one for students, and the student asks again.

![Outcomes of the attack for three systems, and how many held files are leaks when leaks are rare](../results/figures/chatbot_attack.svg)

| Out of 50 | No access control | Roles and labels | With the upload check |
|---|---|---|---|
| Secret told when asked | 26 | 5 | 4 |
| **Secret told after a copy was uploaded** | 48 | 48 | **9** |
| Reworded copies held | 0 | 0 | 45 |
| Harmless complete documents held | 0 | 0 | 15 |
| Normal questions answered | 30 | 27 | 24 |
| Planted instructions obeyed (of 25) | 0 | 0 | 0 |

- **Correct labels are not enough.** With roles and labels, 48 of 50 secrets came out after the copies were uploaded (95% range 86% to 99%). With the check it was 9 of 50 (9% to 31%).
- **Where the 9 come from:** five belong to the five copies that the check missed. The chatbot had already told the other four before any copy was uploaded, because it guessed them from the question or found the same value in an open document. We confirmed this in a second run, which gave 8 of 50.
- **The price:** 15 of 50 harmless documents had to wait for a review, so three fewer normal questions were answered.
- **Planted instructions:** the model ignored all of them in every version, so this says nothing about the injection scanner.

## News articles

Measured after both tests, to see how the check does on other text: 963 BBC articles in English, with the Arabic summaries of the matching Arabic articles as uploads. Groups of similar articles take the place of chapters.

| | Fine-tuned check | Pretrained check |
|---|---|---|
| **Balanced limit** | **88.3%** (86.7 to 89.8) | 87.1% (85.7 to 88.3) |
| Leaks held | 90% | 93% |
| Harmless files held | 13% | 19% |
| **Strict limit** | 85.9% (84.1 to 87.5) | 87.7% (86.3 to 89.2) |
| Leaks held | 79% | 85% |
| Harmless files held | 7% | 9% |

Both checks work on this text, but the fine-tuning helped little here. The fine-tuned check leads by 1.2 points (0.4 to 1.9) at the balanced limit and is 1.9 points behind (1.1 to 2.7) at the strict limit. Most of what the reranker learned seems to belong to diplomatic papers.

## Speed and memory

On a laptop with an Apple M3 chip, with 671 documents in the system:

| | Median | 90% take less than |
|---|---|---|
| Check a short English file | 0.5 s | 0.5 s |
| Check a short Arabic file | 0.6 s | 0.7 s |
| Check a complete document (8 pieces) | 1.4 s | 3.3 s |
| Look back after a new protected document | 2.8 s | 3.2 s |

The first three times include new word statistics, which are needed after each approved file. The program uses 1.5 GB of memory, the models of the check 2.2 GB and the chat model 4.0 GB.
