import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from report import CHECKS, UPLOADS
from score import RESULTS

INK, SOFT, GRID, OURS, OTHER = "#191919", "#666666", "#e6e6e6", "#257de0", "#8f8f8f"
BAR = 0.80


def main():
    part = sys.argv[1]
    accuracy = json.loads((RESULTS / f"accuracy_{part}.json").read_text())
    rows = [(name.strip("*"), accuracy[key]["balanced"]) for name, key in CHECKS]
    others = [(name, accuracy[key]["balanced"]) for name, key in UPLOADS[1:5] + UPLOADS[6:]]
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                         "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK})
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.4), dpi=200, sharex=True, height_ratios=[len(rows), len(others)])
    for ax, group, title in ((axes[0], rows, "Different checks, same uploads"), (axes[1], others, "Same check (numbers and dates hidden), harder or different uploads")):
        for y, (name, r) in enumerate(group):
            ours = name == "Full check, numbers and dates hidden"
            color = OURS if ours else OTHER
            ax.plot(r["accuracy_range"], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(r["accuracy"], y, "o", ms=9, color=color, mec="white", mew=2, zorder=3)
            ax.text(1.01, y, f"{r['accuracy']:.0%}", va="center", color=INK, fontweight="bold" if ours else "normal",
                    transform=ax.get_yaxis_transform())
        ax.axvline(BAR, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.set_yticks(range(len(group)), [n for n, _ in group])
        ax.set_ylim(len(group) - 0.5, -0.5)
        ax.set_title(title, fontsize=11, color=SOFT, loc="left", pad=8)
        ax.set_xlim(0.5, 1.0)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(length=0)
        for label in ax.get_yticklabels():
            if label.get_text() == "Full check, numbers and dates hidden":
                label.set_fontweight("bold")
    axes[0].text(BAR + 0.004, len(rows) - 0.55, "80% bar", color=INK, fontsize=10, va="bottom")
    axes[1].set_xlabel("Right decisions (guessing gives 50%). Lines show the 95% range")
    fig.tight_layout(h_pad=1.2)
    fig.savefig(RESULTS / f"accuracy_{part}.png", facecolor="white")


if __name__ == "__main__":
    main()
