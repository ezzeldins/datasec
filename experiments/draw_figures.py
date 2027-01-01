import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from common.dataset import RESULTS, read_json

FIGURES = RESULTS / "figures"

WIDTH, PAGE_WIDTH = 3.45, 7.16
BLACK, GREY, PALE, BLUE = "#000000", "#7a7a7a", "#f1f1f1", "#1f5fa8"
STYLE = {
    "font.family": ["Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.2,
    "lines.markersize": 3.5,
    "legend.frameon": False,
    "svg.hashsalt": "figures",
}


def save(figure, name):
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / f"{name}.svg", metadata={"Date": None}, facecolor="white")


def empty_axes(size, right, top):
    figure = Figure(figsize=size)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set(xlim=(0, right), ylim=(0, top))
    axes.axis("off")
    return figure, axes


def box(axes, x, y, width, height, text="", color=BLACK, fill="white", size=8):
    axes.add_patch(Rectangle((x, y), width, height, facecolor=fill, edgecolor=color, linewidth=0.7))
    middle = x + width / 2, y + height / 2
    axes.text(*middle, text, ha="center", va="center", linespacing=1.15, fontsize=size)


def arrow(axes, start, end, line="-"):
    style = {"arrowstyle": "-|>,head_width=0.14,head_length=0.28", "shrinkA": 0, "shrinkB": 0}
    axes.annotate("", end, start, arrowprops={**style, "lw": 0.7, "ls": line, "color": BLACK})


def note(axes, x, y, text, side="left"):
    axes.text(x, y, text, ha=side, va="center", color=GREY, fontsize=7.5, style="italic")


def step(axes, x, y, title, details, number=None, width=12, height=6.5, fill="white"):
    box(axes, x, y, width, height, color=BLUE if number else BLACK, fill=fill)
    middle = x + width / 2
    axes.text(middle, y + 0.34 * height, details, ha="center", va="center", fontsize=7)
    axes.text(middle + (0.5 if number else 0), y + 0.77 * height, title, ha="center", va="center")
    if number:
        axes.text(x + 0.6, y + 0.77 * height, number, color=BLUE, ha="left", va="center")


def whole_system():
    figure, axes = empty_axes((PAGE_WIDTH, 1.98), 100, 29)
    left = [0.2 + 14.6 * column for column in range(7)]
    middle = [x + 6 for x in left]
    upload, storage, question = 19.2, 8.9, 0.2
    top_of_upload, top_of_storage, top_of_question = upload + 6.5, storage + 5.8, question + 6.5

    step(axes, left[0], upload, "User", "uploads a file\nand picks its label")
    step(axes, left[1], upload, "User rights", "label not above role,\n20 files a day", 1)
    step(axes, left[2], upload, "Injection scan", "instructions\nto the model?", 2)
    step(axes, left[3], upload, "Upload check", "copy of a\nprotected file?", 3)
    step(axes, left[4], upload, "Near-copy rule", "almost the same as\nan earlier file?", 4)
    step(axes, left[5], upload, "Review", "a person sees the\nreasons and decides", 5)
    box(axes, left[6], upload + 1.75, 12, 3, "Rejected", size=7)

    step(axes, left[1], storage, "Vector index", "approved files only", height=5.8, fill=PALE)
    details = (
        "label, status, source, user, time and checksum of every file,\n"
        "log of all uploads, answers and reviews"
    )
    step(axes, left[2], storage, "Database", details, width=41.2, height=5.8, fill=PALE)

    step(axes, left[0], question, "User", "asks a question")
    step(axes, left[1], question, "Role filter", "search only levels\nthe user may read", 6)
    step(axes, left[2], question, "Label recheck", "label and status\nfrom the database", 7)
    step(axes, left[3], question, "Prompt", "passages as data,\napart from the rules", 8)
    step(axes, left[4], question, "Language model", "qwen3.5, 4 billion\nparameters")
    step(axes, left[5], question, "Answer check", "copy of a\nprotected file?", 9)
    box(axes, left[6], question + 3.5, 12, 3, "Answer with sources", size=7)
    box(axes, left[6], question, 12, 3, "Blocked", size=7)

    for column in range(4):
        arrow(axes, (left[column] + 12, upload + 3.25), (left[column + 1], upload + 3.25))
    for column in range(5):
        arrow(axes, (left[column] + 12, question + 3.25), (left[column + 1], question + 3.25))
    arrow(axes, (left[5] + 12, upload + 3.25), (left[6], upload + 3.25))
    for height in (5, 1.5):
        arrow(axes, (left[5] + 12, question + height), (left[6], question + height))

    above = top_of_upload + 1.3
    for column in (2, 3, 4):
        axes.plot([middle[column]] * 2, [top_of_upload, above], color=BLACK, lw=0.7)
    axes.plot([middle[2], middle[5]], [above, above], color=BLACK, lw=0.7)
    arrow(axes, (middle[5], above), (middle[5], top_of_upload))
    note(axes, middle[3], above + 1, "a suspicious file waits for review")

    arrow(axes, (middle[4], upload), (middle[4], top_of_storage))
    note(axes, middle[4] + 0.8, upload - 2.3, "clean")
    axes.plot([middle[5]] * 2, [upload, storage + 2.9], color=BLACK, lw=0.7)
    arrow(axes, (middle[5], storage + 2.9), (left[4] + 12, storage + 2.9))
    note(axes, middle[5] + 0.8, upload - 2.3, "approved")
    arrow(axes, (left[2], storage + 2.9), (left[1] + 12, storage + 2.9))
    arrow(axes, (middle[3], top_of_storage), (middle[3], upload), "--")
    again = "after a new protected file, older files are checked again"
    note(axes, middle[3] - 0.8, upload - 2.3, again, "right")
    note(axes, middle[0], upload - 2.3, "gets the same reply,\nheld or not", "center")
    for column in (1, 2):
        arrow(axes, (middle[column], storage), (middle[column], top_of_question))
    save(figure, "whole_system")


def upload_check():
    figure, axes = empty_axes((WIDTH, 1.85), 100, 80)
    box(axes, 18, 70, 64, 9, "upload: “The offer was 35 million.”")
    arrow(axes, (50, 70), (50, 61))
    note(axes, 52, 65.7, "hide numbers and dates")
    box(axes, 18, 52, 64, 9, "“The offer was X.”")
    arrow(axes, (30, 52), (24, 43.5))
    arrow(axes, (70, 52), (76, 43.5))
    note(axes, 50, 47.3, "compare", "center")
    box(axes, 4, 29.5, 40, 14, "protected documents\n(readers may not see)")
    box(axes, 56, 29.5, 40, 14, "released documents\n(readers may see)")
    arrow(axes, (24, 29.5), (40, 23))
    arrow(axes, (76, 29.5), (60, 23))
    note(axes, 27, 25.5, "best match", "right")
    note(axes, 73, 25.5, "best match")
    box(axes, 33, 14, 34, 9, "score of the upload")
    arrow(axes, (40, 14), (24, 8.5))
    arrow(axes, (60, 14), (76, 8.5))
    note(axes, 27, 12.7, "over the limit", "right")
    note(axes, 73, 12.7, "under the limit")
    box(axes, 4, 0.5, 40, 8, "hold for review")
    box(axes, 56, 0.5, 40, 8, "accept into the chatbot")
    save(figure, "upload_check")


def roc_curves():
    curves = read_json(RESULTS / "finetuned_check_analysis.json")["roc curves"]
    measured = read_json(RESULTS / "finetuned_check_test.json")["finetuned_test english_summary"]
    figure = Figure(figsize=(WIDTH, 1.4), layout="constrained")
    axes = figure.subplots()
    looks = {
        "finetuned": ("fine-tuned check", BLUE, "-"),
        "pretrained": ("pretrained check", GREY, "--"),
    }
    for name, (label, color, line) in looks.items():
        curve = curves[name]
        x, y = 100 * np.array(curve["false_alarms"]), 100 * np.array(curve["caught"])
        area = measured["balanced"][name]["auroc"]
        axes.plot(x, y, color=color, ls=line, label=f"{label} (AUROC {area:.3f})")
        for limit, marker in (("balanced", "o"), ("strict", "s")):
            found = measured[limit][name]
            point = 100 * found["wrongly_held"], 100 * found["caught"]
            axes.plot(*point, marker, color=color, mec="white", mew=0.6, ms=5.5, zorder=3)
    for limit, marker in (("balanced limit", "o"), ("strict limit", "s")):
        axes.plot([], [], marker, color=BLACK, ms=4.5, label=limit)
    axes.legend(loc="lower right", handlelength=2.2, borderaxespad=0.2)
    axes.set(xlim=(0, 100), ylim=(0, 101), xticks=range(0, 101, 20), yticks=range(0, 101, 20))
    axes.set_xlabel("Harmless files held (%)")
    axes.set_ylabel("Leaks held (%)")
    save(figure, "roc_curves")


def guessing_attack():
    guessing = read_json(RESULTS / "near_copy_rule.json")["guessing"]
    uploads = 5 * np.arange(1, 6)
    panels = {
        "numbers": {
            "pretrained check, nothing hidden": ("nothing hidden", BLACK, "s-", BLACK, 47),
            "fine-tuned check": ("numbers hidden", BLUE, "o-", BLUE, 12.5),
        },
        "names": {
            "fine-tuned check": ("fine-tuned check", BLUE, "o-", BLUE, 69),
            "fine-tuned check, near copies held, one account": (
                "with near-copy rule",
                BLUE,
                "o--",
                "white",
                41,
            ),
        },
    }
    figure = Figure(figsize=(WIDTH, 1.42), layout="constrained")
    both = figure.subplots(1, 2, sharey=True)
    for axes, (kind, lines) in zip(both, panels.items(), strict=True):
        axes.axhline(20, color=GREY, lw=0.6)
        for name, (label, color, line, fill, height) in lines.items():
            found = 100 * np.array(guessing[name][kind]["found"])
            low, high = 100 * np.array(guessing[name][kind]["range"]).T
            axes.vlines(uploads, low, high, color=color, lw=0.6)
            axes.plot(uploads, found, line, color=color, mfc=fill)
            axes.text(26, height, label, ha="right", va="center")
        axes.set(xlim=(3.5, 26.5), ylim=(0, 74), xticks=uploads, yticks=range(0, 61, 20))
        axes.set_xlabel("Uploads by the guesser")
    both[1].text(26, 13.5, "blind guess", color=GREY, ha="right", va="center")
    both[0].set_title("Numbers and dates", fontsize=8)
    both[1].set_title("Names", fontsize=8)
    both[0].set_ylabel("Secrets guessed (%)")
    save(figure, "guessing_attack")


if __name__ == "__main__":
    matplotlib.rcParams.update(STYLE)
    whole_system()
    upload_check()
    roc_curves()
    guessing_attack()
