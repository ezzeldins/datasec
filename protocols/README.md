# Rules that were fixed before each test

| | Rules | Checksums | Result |
|---|---|---|---|
| Test of the pretrained check, 1,025 documents | [PROTOCOL.md](pretrained_check/PROTOCOL.md) | [checksums.sha256](pretrained_check/checksums.sha256) | 79.0%, below the 80% target |
| Test of the fine-tuned check, 884 new documents | [PROTOCOL.md](finetuned_check/PROTOCOL.md) | [checksums.sha256](finetuned_check/checksums.sha256) | 84.0%, above the 80% target |

Each protocol was written before its test and names the main measure, the target, a forecast and what had already been seen. The checksum lists cover the rules, code, data and practice results. [volume_draw.txt](finetuned_check/volume_draw.txt) is the record of the random draw of volumes for the fine-tuned check. The protocols were not registered with an outside body.

## Names in the protocols

The protocols are unchanged since the tests, so they use the names from that time:

| In the protocols | In this repository |
|---|---|
| The first test, the first check | The test of the pretrained check, `pretrained_check` |
| The second test, the improved check | The test of the fine-tuned check, `finetuned_check` |
| Practice and test volumes of the first test | `pretrained_dev` and `pretrained_test` |
| Training, limits and sealed volumes | `finetuned_train`, `finetuned_dev` and `finetuned_test` |

## The locked version

The checksums belong to the version of the repository that was tested: commit [`091875d`](https://github.com/ezzeldins/datasec/tree/091875d). To compare that version with its checksums:

```bash
git worktree add ../datasec-locked 091875d
cd ../datasec-locked/real_data_test && shasum --ignore-missing -c results/frozen.sha256
cd ../second_test && shasum -c results/frozen.sha256
```

## What changed afterwards

**The checksum list of the pretrained check was renewed once, after its test.** Comments and one unused import were removed for publication, two unused helper scripts were deleted, and one line of the data script now puts equally long names in a fixed order. The programs still gave byte-identical results.

**The code was reorganised after both tests.** The chatbot and the experiments now share one copy of the check, and files, folders and labels have clearer names. The new code gives the same numbers. These commands compare them with the locked version and print nothing if they are the same:

```bash
without_names() { sed 's/"[^"]*"//g' "$@"; }
git show 091875d:real_data_test/results/accuracy_test.json | without_names | cmp - <(without_names results/pretrained_check_test.json)
git show 091875d:real_data_test/results/guessing_test.json | without_names | cmp - <(without_names results/guessing_attack_test.json)
git show 091875d:second_test/results/test.json | without_names | cmp - <(without_names results/finetuned_check_test.json)
```

In the data, only the label of each part has a new name:

```bash
without_part() { grep -v '"part":' "$@"; }
git show 091875d:real_data_test/data/frus.json | without_part | cmp - <(without_part data/pretrained_check/documents.json)
git show 091875d:second_test/data/frus.json | without_part | cmp - <(without_part data/finetuned_check/documents.json)
```
