# Rules of the second test

Written on 28 December 2026, after the first test (79.0%, see [`../real_data_test`](../real_data_test/README.md)) and before any score was computed on the new sealed volumes. `results/frozen.sha256` holds the checksums of this file, the code, the data, the practice results and the trained reranker from before the test. The test is run once. If a program stops for a technical reason, the same locked code is started again, and that is reported.

## What is being decided
1. Does the improved check decide correctly at least 80% of the time on documents it has never seen?
2. Is it better than the first check on the same uploads?

## New data
Fourteen more volumes of *Foreign Relations of the United States, 1969–1976* have summaries by State Department historians. The first test missed them, because they keep the summary and the source in two separate notes. They have 4,413 documents with a summary.

**The volumes were divided at random (seed 0) before any text was read.** Only the number of usable documents was known. `draw()` in `src/build_volumes.py` repeats the draw.

| Part | Volumes | Documents | Used for |
|---|---|---|---|
| **Sealed** | E-1 and E-3 (global issues), E-4 (Iran and Iraq) | 884 in 21 chapters | This test |
| **Limits** | E-5 parts 1 and 2 (Africa), E-7 (South Asia 1969–1972) | 816 in 16 chapters | Fitting the check and choosing its limits, together with the two practice volumes of the first test |
| **Training** | E-2, E-6, E-8, E-10, E-12, E-13, E-14 part 1, E-15 part 1 | 2,205 in 62 chapters | Training the reranker |

**Left out:** 410 documents without a secrecy marking, 36 whose summary belongs to more than one document, 8 with the summary printed inside, 2 with under 30 words, and 52 that share long passages with another document. The last rule covers documents within a part, in different parts, and in the first test.

## What changed in the check
1. **The reranker was trained for this job.** It is `ms-marco-MiniLM-L12-v2` (33 million parameters). From the summaries of the training volumes it learned to pick the source among close neighbours, or to say that none of them is the source. Half of the time it saw a harder version: a single sentence, names replaced by jobs, or no names at all.
2. **It reads more documents:** the 8 closest protected and the 4 closest released ones, instead of 4 and 2.
3. **There is a 16th number:** how likely it is that the source is one of the protected documents, and not a released one or none of them.
4. **The weights and limits are new.** They come from five volumes that the reranker never saw.

Everything else is as in the first test. Numbers and dates are hidden first, names stay visible, Arabic is translated into English, and a file is cut into pieces.

**On the practice volumes** the improved check got 87.0% right and the first check 83.7%. Each volume was judged by a check fitted on the other four. For machine-translated Egyptian Arabic it was 82.9% against 79.4%.

**A known weakness stays.** On 211 complete practice documents, the improved check held 40% of those with one leaked paragraph inside and 12% of the clean ones. For the first check it was 42% and 14%. Most single hidden paragraphs still get through.

## How it is measured
As in the first test. In every chapter, half of the restricted documents are protected, a quarter are released and a quarter are outside the system. The division is random and repeated 10 times (seeds 0 to 9). Every summary is uploaded once. **Accuracy** is the average of two shares: leaks held, and harmless files accepted. Guessing gives 50%.

**Main number:** accuracy of the improved check on the sealed volumes, English uploads, balanced limit. The bar is 80%. The 95% range comes from resampling whole chapters.

**Second number:** its lead over the first check on the same uploads, with a 95% range. The first check is used exactly as it was tested.

**Forecast:** 83.5%, with a 95% range of 79% to 88%. The practice result is 85.4% after correcting for the shorter summaries in the sealed volumes. The first test came out 2.5 points below its forecast, so 2 points are taken off here.

## Also reported, whatever the result
- The strict limit, leaks held, harmless files held, AUROC, and precision if 50%, 10% or 1% of uploads are leaks.
- Results by volume and by length of the summary.
- **Disguised leaks:** names replaced by jobs, all names removed, and machine translation into Egyptian Arabic.
- **Complete documents:** every sealed document that is outside the system in the first division, once as it is and once with a leaked summary added as a paragraph.
- **The volumes of the first test, judged by the improved check,** with the same English, disguised and Arabic uploads. These are "after the first test", because their results with the first check were known when the improvement was made. No choice about the improvement used them.
- **A control:** the first check on the English uploads of the first test has to give 79.0% again.

## What had already been seen of the sealed volumes
Their number of documents, chapters, markings and summary lengths, and which documents share passages. Their machine translations into Arabic were made in advance. The lengths were used for the forecast above. No text was read by a person or used for a choice, and no score was computed.
