from matplotlib.figure import Figure

from common.dataset import RESULTS

FIGURES = RESULTS / "figures"
INK, SOFT, GRID, PALE = "#191919", "#666666", "#e6e6e6", "#b9b9b9"
STYLE = {
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.titlesize": 7.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": PALE,
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "legend.frameon": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "pdf.fonttype": 42,
    "svg.hashsalt": "figures",
}


def save_figure(figure: Figure, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    options = {"bbox_inches": "tight", "pad_inches": 0.03, "facecolor": "white"}
    figure.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None}, **options)
    figure.savefig(FIGURES / f"{name}.svg", metadata={"Date": None}, **options)
