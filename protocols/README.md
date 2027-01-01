# Rules fixed before each test

| Test | Rules | Checksums | Result |
|---|---|---|---|
| Pretrained check, 1,025 documents | [PROTOCOL.md](pretrained_check/PROTOCOL.md) | [checksums.sha256](pretrained_check/checksums.sha256) | 79.0%, below the 80% target |
| Fine-tuned check, 884 new documents | [PROTOCOL.md](finetuned_check/PROTOCOL.md) | [checksums.sha256](finetuned_check/checksums.sha256) | 84.0%, above the 80% target |

Each protocol was written before its test and names the main measure, the target and a forecast. They were not registered with an outside body. [volume_draw.txt](finetuned_check/volume_draw.txt) records the random draw of volumes.

The protocols are unchanged, so they use older names:

| In the protocols | In this repository |
|---|---|
| The first test, the first check | `pretrained_check` |
| The second test, the improved check | `finetuned_check` |
| Practice and test volumes of the first test | `pretrained_dev`, `pretrained_test` |
| Training, limits and sealed volumes | `finetuned_train`, `finetuned_dev`, `finetuned_test` |

## Check the locked version

The checksums belong to the tested version, commit [`091875d`](https://github.com/ezzeldins/datasec/tree/091875d):

```bash
git worktree add ../locked 091875d
(cd ../locked/real_data_test && shasum --ignore-missing -c results/frozen.sha256)
(cd ../locked/second_test && shasum -c results/frozen.sha256)
```

## Changes after the tests

- **The checksum list of the pretrained check was renewed once, after its test.** Comments, an unused import and two unused scripts were removed, and one line of the data script now puts equally long names in a fixed order. The results stayed byte-identical.
- **The code was reorganised after both tests** and gives the same numbers. These commands compare results and data with the locked version, and print nothing if they match:

```bash
without_names() { sed 's/"[^"]*"//g' "$@"; }
without_part() { grep -v '"part":' "$@"; }
git show 091875d:real_data_test/results/accuracy_test.json | without_names | cmp - <(without_names results/pretrained_check_test.json)
git show 091875d:real_data_test/results/guessing_test.json | without_names | cmp - <(without_names results/guessing_attack_test.json)
git show 091875d:second_test/results/test.json | without_names | cmp - <(without_names results/finetuned_check_test.json)
git show 091875d:real_data_test/data/frus.json | without_part | cmp - <(without_part data/pretrained_check/documents.json)
git show 091875d:second_test/data/frus.json | without_part | cmp - <(without_part data/finetuned_check/documents.json)
```
