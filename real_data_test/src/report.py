import json
import sys

from score import RESULTS

CHECKS = [("2013 fingerprint", "check: 2013 fingerprint"), ("Whole-document similarity", "check: Whole-document similarity"),
          ("Shared words only", "check: Shared words only"), ("Meaning only", "check: Meaning only"),
          ("Full check, nothing hidden", "check: Full check, nothing hidden"), ("**Full check, numbers and dates hidden**", "main"),
          ("Full check, names hidden too", "check: Full check, names hidden too")]
UPLOADS = [("English summaries (the main test)", "main"), ("People's names replaced by their jobs", "uploads: frus jobs_english"),
           ("All names removed", "uploads: frus nameless_english"),
           ("Machine-translated into Egyptian Arabic", "uploads: frus egyptian_in_english"),
           ("Machine-translated into standard Arabic", "uploads: frus arabic_in_english"),
           ("The Egyptian version, not translated back first", "direct: egyptian"),
           ("Single sentences, translated by people into Egyptian Arabic", "uploads: flores egyptian_sentences_in_english"),
           ("Whole articles, translated by people into Egyptian Arabic", "uploads: flores egyptian_in_english")]


def main():
    part = sys.argv[1]
    read = lambda name: json.loads((RESULTS / f"{name}_{part}.json").read_text()) if (RESULTS / f"{name}_{part}.json").exists() else None
    accuracy, guess = read("accuracy"), read("guessing")
    pct = lambda v: f"{v:.0%}"
    row = lambda name, r: (f"| {name} | {pct(r['accuracy'])} ({pct(r['accuracy_range'][0])} to {pct(r['accuracy_range'][1])}) | {pct(r['caught'])} | "
                           f"{pct(r['missed'])} | {pct(r['wrongly_held'])} | {r['auroc']:.2f} |")
    for kind in ("balanced", "strict"):
        m = accuracy["main"][kind]
        for title, rows in (("Check", CHECKS), ("Upload", UPLOADS)):
            print(f"\n{kind}\n\n| {title} | Accuracy (95% range) | Leaks held | Leaks missed | Harmless files held | AUROC |\n|---|---|---|---|---|---|")
            for name, key in rows:
                print(row(name, accuracy[key][kind]))
        print("\n| Length of the summary | Uploads | Accuracy | Leaks held | Harmless files held |\n|---|---|---|---|---|")
        for name, r in m["by_length"].items():
            print(f"| {name.capitalize()} | {r['uploads']} | {pct(r['accuracy'])} | {pct(r['caught'])} | {pct(r['wrongly_held'])} |")
        print("\nBy volume:", {k: pct(v) for k, v in m["by_volume"].items()})
        print("Share of held files that are real leaks:", {k: pct(v) for k, v in m["precision"].items()})
        print(f"Harmless files held if their source is released {pct(m['wrongly_held_if_released'])}, if it isn't in the system {pct(m['wrongly_held_if_outside'])},",
              f"ordinary articles {accuracy['uploads: frus ordinary_english'][kind]['wrongly_held']:.1%}")
        five = m["one_of_five"]
        print(f"One leaked paragraph among five: {pct(five['caught'])} held, harmless files of that length {pct(five['wrongly_held'])} held.",
              f"At least one of three versions gets through: {pct(accuracy['three tries'][kind])}")
        w = accuracy["whole documents"][kind]
        between = lambda k: f"{pct(w[k])} ({pct(w[k + '_range'][0])} to {pct(w[k + '_range'][1])})"
        print(f"Complete documents ({w['uploads']}, {w['pieces']:.0f} pieces each): clean ones held {between('wrongly_held')}, with one leaked paragraph",
              f"held {between('caught')}. By length of that paragraph:", {k: f"{pct(v['caught'])} of {v['files']}" for k, v in w["caught_by_length"].items()})
        if guess:
            print("\n| What the check can't see | Numbers: one try | Numbers: 25 uploads | Names: one try | Names: 25 uploads |\n|---|---|---|---|---|")
            for name, level in (("Nothing hidden", "nothing"), ("**Numbers and dates**", "numbers"), ("Numbers, dates and names", "names")):
                if f"{level} / {kind} / names" in guess:
                    cells = [pct(guess[f"{level} / {kind} / {k}"][t]["mean"]) for k in ("numbers", "names") for t in ("one_try", "adaptive")]
                    print(f"| {name} | {' | '.join(cells)} |")


if __name__ == "__main__":
    main()
