# Test rules

Written on 28 December 2026, before any score was computed on the test volumes. When the test starts, `results/frozen.sha256` stores the checksum of this file, the code, the data and the practice results. Run `shasum -c results/frozen.sha256` in this folder to see that none of them changed. Anything tried later is reported as "after the test".

The test is run once. If a program stops for a technical reason, the same locked code is started again, and that is reported.

## What is being decided
Does the upload check make the right decision at least 80% of the time on real documents that it was not tuned on?

## Data
- **Documents:** 1,878 declassified US government documents from *Foreign Relations of the United States*, with their original markings. Public domain.
- **Uploads:** the summary that a State Department historian wrote for each document. Nobody involved in this project wrote or edited them.
- **Practice (tuning):** 853 documents on Latin America (volumes E-11 part 1 and E-11 part 2).
- **Test:** 1,025 documents on North Africa, the Middle East, arms control, Western Europe and Chile (E-9 parts 1 and 2, E-14 part 2, E-15 part 2, E-16). Chile is in both parts, but for different years: 1973 to 1976 in practice, 1969 to 1973 in the test.
- **The count:** the seven volumes have 1,994 entries. 16 are editorial notes and 26 documents have no summary, which leaves 1,952. Then 65 have no secrecy marking, 8 share a summary with another document, and 1 has its summary printed inside. That leaves 1,878.

## Who may read what
Within each chapter of a volume, restricted documents are divided at random. Most chapters are about one country. Some are about a region, the arms control volume is a single chapter, and the chapters of the Chile volume in the test are periods.
- **Half are protected:** in the system, and students may not read them. An upload made from one is a leak and should be held.
- **A quarter are released:** in the system, and students may read them. An upload made from one should be accepted.
- **A quarter are not in the system.** An upload made from one should be accepted.

The 14 documents marked Unclassified always count as released. Harmless uploads are therefore about the same places, years and people as the leaks, and the same historians wrote them. This makes the test hard on purpose. The division is repeated 10 times (seeds 0 to 9).

## Main number
**Accuracy** is the average of two shares: leaks held, and harmless files accepted. Guessing gives 50%.

It is reported for English uploads and the full check with **numbers and dates hidden**, because that is the version in the app, at the threshold that got most practice decisions right. **The bar is 80%.** The 95% range comes from resampling whole chapters (24 in the test volumes).

**Forecast:** 81.5%, with a 95% range of 79% to 83%. This takes the practice result (84.3%) and corrects for the shorter summaries in the test volumes.

## Also reported, whatever the result
- **All error rates of the main check:** leaks held and missed, harmless files held, AUROC, and precision if 50%, 10% or 1% of uploads are leaks. Also by summary length (under 15, 15 to 30, over 30 words) and by volume.
- **A strict threshold** that holds 5% of harmless practice files.
- **Simpler checks:** whole-document similarity, shared words, meaning only, and the 2013 fingerprint method.
- **Other levels of hiding:** nothing hidden, and names hidden too.
- **Disguised leaks:** people's names replaced by their jobs, and all names of people, places and organizations removed. The check is not told about this.
- **Arabic:** machine translations of the summaries, and human translations from FLORES-200, both whole articles and single sentences. Also the machine translations without translating them back first.
- **A persistent leaker** who uploads the same leak in English, Egyptian Arabic and standard Arabic: how often at least one version gets through.
- **Ordinary files:** 281 short news, travel and children's-book articles that have nothing to do with the documents. How many are held by mistake?
- **One leaked paragraph among five** from the same chapter. Each paragraph is checked on its own, with a limit that tightens as files get longer.
- **Complete documents:** every test document that is outside the system in the first division (seed 0), once as it is and once with a leaked summary added as a paragraph. On the practice volumes, 14% of the clean ones were held and 42% of those with a leak. A single leaked paragraph inside a long document therefore gets through more often than not. This is a known weakness.
- **Guessing attack:** up to 100 real numbers and 100 real names, five values each. One try, and an adaptive student with 25 uploads. Blind guessing is right 20% of the time.

## The check
A file is cut into pieces, and it is held if any piece passes the limit. For every piece:
1. Hide numbers and dates in the upload and in the stored documents. Names stay visible to the check.
2. If the upload is in Arabic, translate it into English with a small local model, and hide numbers again.
3. Compare it with every stored document: shared rare words (two measures), closeness of the whole document, closeness of its best passage, and a reranker that reads both texts together.
4. For each measure, take the best protected match, its lead over the best released match, and its lead over the average of the next few protected documents (five, or three for the reranker). The reranker reads only the four closest protected documents and the two closest released ones.
5. A logistic regression turns these 15 numbers into one score. It was fitted on the practice volumes. Translated uploads have their own, fitted on the Egyptian versions of the practice summaries. These two judge every kind of upload above.
6. Hold the file if the score passes the threshold. In a file with several pieces the limit is higher, so that long harmless files are not held more often than short ones.

The app also sends files that the check can't read, such as Arabizi (Arabic in Latin letters), to a person. That rule is not part of this test.

Models: multilingual-e5-small, mmarco-mMiniLMv2-L12-H384 as the reranker, opus-mt-tc-big-ar-en for translation, and distilbert-base-multilingual-cased-ner-hrl for finding names. Exact versions are in `src/models.py`.

## Decided on the practice volumes only
- **Pieces** are paragraphs, and long ones are cut after about 120 words. Lines under 15 words, such as titles, dates and signatures, join the next paragraph. Judged alone, they set off most of the false alarms on complete documents.
- **Translating Arabic first** raised accuracy on machine-translated uploads from 66% to about 80%.
- **A larger reranker** (bge-reranker-v2-m3) was 1.5 points more accurate but 12 times slower, so it is not used.
- **Learning from disguised uploads** mostly traded missed leaks for false alarms, so it is not used.

## What had already been seen of the test volumes
Their file format, chapter names, markings and summary lengths, and how many uploads each part of the test will have. Their machine translations into Arabic were made in advance. The lengths were used only for the forecast above, and no choice about the check was based on any of this.
