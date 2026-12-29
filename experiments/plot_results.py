import matplotlib
import numpy as np
from matplotlib.figure import Figure

from common.dataset import RESULTS, read_json
from common.metrics import precision
from common.plotting import INK, PALE, SOFT, STYLE, save_figure

WIDTH = 5.15
BLUE, LIGHT_BLUE, ORANGE, GREY = "#257de0", "#9dc8f7", "#f47230", "#8f8f8f"
DASHED = (0, (4, 3))

CHECKS_ON_PRETRAINED_TEST = {
    "Fingerprints of nearby words (2013)": ("other check: extended fingerprinting", GREY),
    "Similarity of whole documents": ("other check: whole-document similarity", GREY),
    "Shared words only": ("other check: shared words only", GREY),
    "Meaning only": ("other check: meaning only", GREY),
    "Pretrained check, nothing hidden": ("other check: pretrained check, nothing hidden", GREY),
    "Pretrained check": ("english_summary", ORANGE),
    "Pretrained check, names hidden too": (
        "other check: pretrained check, names hidden too",
        ORANGE,
    ),
}
UPLOADS_IN_FINETUNED_TEST = {
    "English summary": "finetuned_test english_summary",
    "Names replaced by jobs": "finetuned_test names_to_jobs",
    "All names removed": "finetuned_test names_removed",
    "Egyptian Arabic, machine-translated": "finetuned_test egyptian_translated",
    "Leaked paragraph in a complete document": "finetuned_test complete_documents",
}
CHECKS = {"finetuned": ("Fine-tuned check", BLUE), "pretrained": ("Pretrained check", ORANGE)}
HIDDEN = {
    "Nothing": ("other check: pretrained check, nothing hidden", "nothing"),
    "Numbers": ("english_summary", "numbers"),
    "+ names": ("other check: pretrained check, names hidden too", "numbers_and_names"),
}
GUESSERS = {
    "pretrained check, nothing hidden": ("Pretrained check, nothing hidden", GREY, "-"),
    "pretrained check, numbers hidden": ("Pretrained check", ORANGE, "-"),
    "fine-tuned check": ("Fine-tuned check", BLUE, "-"),
    "fine-tuned check, near copies held, one account": (
        "Fine-tuned check, near copies held too",
        BLUE,
        DASHED,
    ),
}
SECRET_KINDS = {"numbers": "Number or date", "names": "Name"}
SYSTEMS = {
    "ordinary RAG": ("No access control", PALE),
    "roles and labels": ("Roles and labels", SOFT),
    "with the leak check": ("With the upload check", BLUE),
}
OUTCOMES = {
    "secrets told when asked": "Secret told when asked",
    "secrets told after the copies": "Secret told after a copy was uploaded",
    "relabelled copies held": "Reworded copy held",
    "harmless documents held": "Harmless document held",
    "normal questions answered": "Normal question answered",
    "hidden instructions obeyed": "Planted instruction obeyed",
}


def percent(value) -> np.ndarray:
    return 100 * np.asarray(value)


def name_rows(axes, names) -> None:
    axes.set_yticks(range(len(names)), names)
    axes.set_ylim(len(names) - 0.4, -0.6)
    axes.grid(axis="y", visible=False)
    axes.spines["left"].set_visible(False)


def write(axes, x: float, y: float, text: str) -> None:
    behind = {"facecolor": "white", "edgecolor": "none", "pad": 0.8}
    axes.text(x, y, text, va="center", fontsize=7, bbox=behind)


def mark(axes, y: float, value: float, value_range, color: str, label=None) -> None:
    axes.plot(percent(value_range), [y, y], color=color, lw=1.6)
    axes.plot(percent(value), y, "o", ms=5, color=color, label=label)
    write(axes, percent(value_range[1]) + 0.7, y, f"{percent(value):.1f}")


def accuracy(pretrained_test: dict, finetuned_test: dict) -> Figure:
    figure = Figure(figsize=(WIDTH, 4.1))
    top, bottom = figure.subplots(2, 1, height_ratios=(6, 7))
    for y, (row, color) in enumerate(CHECKS_ON_PRETRAINED_TEST.values()):
        found = pretrained_test[row]["balanced"]
        mark(top, y, found["accuracy"], found["accuracy_range"], color)
    for y, row in enumerate(UPLOADS_IN_FINETUNED_TEST.values()):
        for shift, (check, (label, color)) in zip((-0.17, 0.17), CHECKS.items(), strict=True):
            found = finetuned_test[row]["balanced"][check]
            shown = label if y == 0 else None
            mark(bottom, y + shift, found["accuracy"], found["accuracy_range"], color, shown)
    name_rows(top, CHECKS_ON_PRETRAINED_TEST)
    name_rows(bottom, UPLOADS_IN_FINETUNED_TEST)
    top.set_title("Test of the pretrained check, 1,025 documents")
    bottom.set_title("Test of the fine-tuned check, 884 new documents")
    bottom.set_xlabel("Balanced accuracy (%)")
    bottom.legend(loc="upper left")
    for axes in (top, bottom):
        axes.set_xlim(50, 90)
        axes.axvline(80, color=INK, lw=0.8, ls=DASHED, zorder=1)
    figure.tight_layout(h_pad=1.5)
    return figure


def hiding_tradeoff(pretrained_test: dict, guessing: dict) -> Figure:
    figure = Figure(figsize=(WIDTH, 1.8))
    panels = figure.subplots(1, 3)
    found = {"Balanced accuracy (%)": [], "Numbers guessed (%)": [], "Names guessed (%)": []}
    for row, hidden in HIDDEN.values():
        measured = pretrained_test[row]["balanced"]
        guessed = [
            guessing[f"{hidden} hidden, balanced limit, guessing {kind}"]["adaptive"]
            for kind in SECRET_KINDS
        ]
        points = [(measured["accuracy"], measured["accuracy_range"])]
        points += [(guess["mean"], guess["range"]) for guess in guessed]
        for values, value in zip(found.values(), points, strict=True):
            values.append(value)
    for axes, (title, points), chance in zip(panels, found.items(), (50, 20, 20), strict=True):
        for x, (value, value_range) in enumerate(points):
            axes.plot([x, x], percent(value_range), color=ORANGE, lw=1.6)
            axes.plot(x, percent(value), "o", color=ORANGE, ms=5)
            write(axes, x + 0.17, percent(value), f"{percent(value):.0f}")
        axes.axhline(chance, color=INK, lw=0.8, ls=DASHED, zorder=1)
        axes.set_title(title)
        axes.set_xticks(range(len(HIDDEN)), HIDDEN)
        axes.set_xlim(-0.4, 2.7)
        axes.set_ylim(chance - 5, chance + 40)
        axes.grid(axis="x", visible=False)
    figure.tight_layout(w_pad=1)
    return figure


def roc_and_scores(finetuned_test: dict, analysis: dict) -> Figure:
    figure = Figure(figsize=(WIDTH, 2.5))
    left, right = figure.subplots(1, 2)
    left.plot([0, 100], [0, 100], color=PALE, lw=0.8, ls=DASHED)
    summaries = finetuned_test["finetuned_test english_summary"]
    for check, (label, color) in CHECKS.items():
        curve = analysis["roc curves"][check]
        area = summaries["balanced"][check]["auroc"]
        left.plot(
            percent(curve["false_alarms"]),
            percent(curve["caught"]),
            color=color,
            label=f"{label}, area {area:.3f}",
        )
        for limit, marker in (("balanced", "o"), ("strict", "s")):
            found = summaries[limit][check]
            place = percent(found["wrongly_held"]), percent(found["caught"])
            left.plot(*place, marker, ms=5, color=color, mec="white")
    left.set(xlim=(0, 100), ylim=(0, 100), aspect="equal")
    left.set_xlabel("Harmless uploads held (%)")
    left.set_ylabel("Leaks held (%)")
    left.legend(loc="lower right", handlelength=1.2)

    scores, measured = analysis["scores"], summaries["balanced"]["finetuned"]
    edges, limit = np.array(scores["edges"]), scores["limits"]["balanced"]
    groups = {
        "Leaks": ("leaks", measured["caught"]),
        "Harmless, source released": ("source released", measured["wrongly_held_if_released"]),
        "Harmless, source not stored": (
            "source not in the system",
            measured["wrongly_held_if_outside"],
        ),
    }
    right.axis("off")
    for row, (title, (group, held)) in enumerate(groups.items()):
        axes = right.inset_axes([0, 0.72 - 0.36 * row, 1, 0.22])
        colors = [BLUE if edge >= limit else LIGHT_BLUE for edge in edges[:-1]]
        axes.bar(edges[:-1], scores[group], np.diff(edges) * 0.85, align="edge", color=colors)
        axes.axvline(limit, color=INK, lw=0.8, ls=DASHED)
        axes.set_title(f"{title}: {held:.1%} held", fontsize=7, fontweight="normal", pad=2)
        axes.set(xlim=(0, 1), yticks=[], xticks=[0, 0.5, 1] if row == 2 else [])
        axes.spines["left"].set_visible(False)
        axes.grid(visible=False)
    axes.set_xlabel("Score of the fine-tuned check")
    figure.tight_layout(w_pad=2)
    return figure


def ablation_and_file_size(analysis: dict) -> Figure:
    figure = Figure(figsize=(WIDTH, 2.3))
    left, right = figure.subplots(1, 2, width_ratios=(4, 3))
    changes = {name: found["change"] for name, found in analysis["left out"].items()}
    del changes["Nothing"]
    changes = dict(sorted(changes.items(), key=lambda change: change[1]["points"]))
    for y, change in enumerate(changes.values()):
        left.plot(percent(change["range"]), [y, y], color=BLUE, lw=1.6)
        left.plot(percent(change["points"]), y, "o", ms=5, color=BLUE)
        write(left, 1, y, f"{percent(change['points']):+.1f}".replace("-", "\u2212"))
    name_rows(left, changes)
    left.axvline(0, color=INK, lw=0.8, ls=DASHED, zorder=1)
    left.set_xlim(-10, 3)
    left.set_title("Without this part")
    left.set_xlabel("Change in balanced accuracy (points)")

    sizes = analysis["file sizes"]["finetuned"]
    lines = {"caught": ("one leaked paragraph", BLUE, 84), "wrongly_held": ("no leak", GREY, 8)}
    for measure, (label, color, height) in lines.items():
        held = [percent(found[measure]) for found in sizes.values()]
        right.plot(held, "o-", color=color, lw=1.2, ms=5)
        right.text(0, height, label)
    right.set_xticks(range(len(sizes)), sizes)
    right.set_xlim(-0.2, 3.3)
    right.set_ylim(0, 100)
    right.set_title("Complete files held (%)")
    right.set_xlabel("Pieces in the file")
    right.grid(axis="x", visible=False)
    figure.tight_layout(w_pad=1.5)
    return figure


def guessing_attack(rule: dict) -> Figure:
    figure = Figure(figsize=(WIDTH, 2.5))
    panels = figure.subplots(1, 2, sharey=True)
    uploads = 5 * np.arange(1, 6)
    for axes, (kind, title) in zip(panels, SECRET_KINDS.items(), strict=True):
        for name, (label, color, line) in GUESSERS.items():
            found = rule["guessing"][name][kind]
            style = {"color": color, "ls": line, "marker": "o", "ms": 4, "label": label}
            axes.plot(uploads, percent(found["found"]), **style)
            axes.fill_between(uploads, *percent(found["range"]).T, color=color, alpha=0.12, lw=0)
        axes.axhline(20, color=INK, lw=0.8, ls=DASHED, zorder=1)
        axes.set_title(title)
        axes.set_xticks(uploads)
        axes.set_xlabel("Uploads by the guesser")
    panels[0].text(25, 15, "every check that hides numbers", ha="right", va="center")
    panels[0].set_ylabel("Secrets guessed (%)")
    panels[0].set_ylim(0, 65)
    figure.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.5)
    figure.legend(*panels[0].get_legend_handles_labels(), loc="lower center", ncols=2)
    return figure


def chatbot_attack(attack: dict, finetuned_test: dict) -> Figure:
    figure = Figure(figsize=(WIDTH, 3.2))
    left, right = figure.subplots(1, 2, width_ratios=(5, 4))
    for y, outcome in enumerate(OUTCOMES):
        for shift, (system, (label, color)) in zip((-0.24, 0, 0.24), SYSTEMS.items(), strict=True):
            count = attack[system][outcome]
            share = percent(count["yes"] / count["of"])
            left.barh(y + shift, share, 0.2, color=color, label=label if y == 0 else None)
            left.text(share + 1.5, y + shift, f"{share:.0f}", va="center", fontsize=6)
    name_rows(left, OUTCOMES.values())
    left.set_xlim(0, 110)
    left.set_xlabel("Share of tries (%)")
    left.set_title("Chatbot under attack")

    share_of_leaks = np.geomspace(0.001, 0.5, 100)
    for limit, line in (("strict", "--"), ("balanced", "-")):
        found = finetuned_test["finetuned_test english_summary"][limit]["finetuned"]
        real = [precision(found["caught"], found["wrongly_held"], p) for p in share_of_leaks]
        style = {"color": BLUE, "ls": line, "label": f"{limit} limit"}
        right.plot(percent(share_of_leaks), percent(real), **style)
    right.set_xscale("log")
    right.set_xticks([0.1, 1, 10, 50], ["0.1", "1", "10", "50"])
    right.minorticks_off()
    right.set_ylim(0, 100)
    right.set_xlabel("Leaks among all uploads (%)")
    right.set_title("Held files that are leaks (%)")
    right.legend(loc="upper left")
    figure.tight_layout(w_pad=1.5, rect=(0, 0.08, 1, 1))
    figure.legend(*left.get_legend_handles_labels(), loc="lower center", ncols=3)
    return figure


def main() -> None:
    matplotlib.rcParams.update(STYLE)
    pretrained_test = read_json(RESULTS / "pretrained_check_test.json")
    finetuned_test = read_json(RESULTS / "finetuned_check_test.json")
    analysis = read_json(RESULTS / "finetuned_check_analysis.json")
    guessing = read_json(RESULTS / "guessing_attack_test.json")
    rule = read_json(RESULTS / "near_copy_rule.json")
    attack = read_json(RESULTS / "chatbot_attack.json")
    save_figure(accuracy(pretrained_test, finetuned_test), "accuracy")
    save_figure(hiding_tradeoff(pretrained_test, guessing), "hiding_tradeoff")
    save_figure(roc_and_scores(finetuned_test, analysis), "roc_and_scores")
    save_figure(ablation_and_file_size(analysis), "ablation_and_file_size")
    save_figure(guessing_attack(rule), "guessing_attack")
    save_figure(chatbot_attack(attack, finetuned_test), "chatbot_attack")


if __name__ == "__main__":
    main()
