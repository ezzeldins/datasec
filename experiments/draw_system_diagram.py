import matplotlib
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch

from common.plotting import INK, SOFT, STYLE, save_figure

WIDTH, HEIGHT = 371, 490
BLUE, PALE_BLUE, SKY = "#1b64be", "#eaf3fe", "#d5e7fc"
RED, PALE_RED = "#a3262a", "#fdeceb"
GREEN, PALE_GREEN = "#1c6b2c", "#e8f5ea"
LINE, PALE_GREY = "#8f8f8f", "#f3f3f3"
LEFT, RIGHT, LAYER_WIDTH = 14, 203, 152
DOTTED = (0, (3, 2))

UPLOAD_LAYERS = [
    (1, "Rights and limits", "Label not above the role,\n20 files a day", "Guesser"),
    (2, "Injection scanner", "Looks for instructions\nto the model", "Injector"),
    (3, "Leak check (see C)", "Is it a copy of a file that\nits readers may not see?", "Leaker"),
    (4, "Near-copy check", "Is it almost the same as\nan earlier upload?", "Guesser"),
]
QUESTION_LAYERS = [
    (8, "Role filter", "Vector search, only in\nlabels the user may read", "Curious user"),
    (9, "Label recheck", "Label and status are read\nagain from the database", "Curious user"),
    (10, "Context as data", "Labelled passages, kept\napart from the rules", "Injector"),
]
CHECK_STEPS = [
    ("Cut", "Pieces of about\n120 words, and\nthe file name"),
    ("Hide", "Numbers and dates\nbecome X, so guesses\nlook the same"),
    ("Translate", "Arabic into English,\nthen numbers are\nhidden again"),
    ("Compare", "With every document:\nshared words, rare\nwords, meaning"),
    ("Choose", "8 closest protected\nand 4 closest\nreleased documents"),
    ("Read again", "A fine-tuned reranker\nreads the piece next\nto each of the 12"),
    ("Describe", "16 numbers, such as\nthe lead over\nreleased text"),
    ("Score", "Logistic regression\ngives a number\nfrom 0 to 1"),
    ("Limit", "Rises with the\nnumber of pieces\nin the file"),
    ("Hold", "If one piece is over\nthe limit, a person\ndecides"),
]
STUDY = [
    ("Pretrained check", "Set up with\n853 documents", 62),
    ("Test", "1,025 documents,\n79.0% accuracy", 53),
    ("Fine-tuning", "2,205 documents\nfor the reranker", 51),
    ("Fine-tuned check", "Set up with 853\n+ 816 documents", 62),
    ("Test", "884 documents,\n84.0% accuracy", 52),
    ("Attacks", "Guessed secrets,\nwhole chatbot", 52),
]
ATTACKERS = {
    "Leaker": "uploads a reworded or translated copy under a lower label",
    "Guesser": "uploads guesses and watches which is held",
    "Injector": "hides instructions to the model in a file",
    "Curious user": "asks for what they may not read",
}


class Drawing:
    def __init__(self):
        self.figure = Figure(figsize=(WIDTH / 72, HEIGHT / 72))
        self.axes = self.figure.add_axes([0, 0, 1, 1])
        self.axes.set(xlim=(-1, WIDTH + 1), ylim=(HEIGHT, 0))
        self.axes.axis("off")

    def write(self, x, y, text, size=6, color=INK, weight="normal", align="center"):
        self.axes.text(
            x,
            y,
            text,
            size=size,
            color=color,
            weight=weight,
            ha=align,
            va="center",
            linespacing=1.2,
        )

    def panel(self, x, y, width, height, fill="white", edge=LINE):
        shape = "round,pad=0,rounding_size=2.5"
        self.axes.add_patch(
            FancyBboxPatch((x, y), width, height, boxstyle=shape, fc=fill, ec=edge, lw=0.8)
        )

    def box(self, x, y, width, height, title, text="", fill="white", edge=LINE, color=INK):
        self.panel(x, y, width, height, fill, edge)
        middle = x + width / 2
        self.write(middle, y + (6.5 if text else height / 2), title, 6.4, color, "bold")
        self.write(middle, y + 5.5 + height / 2, text)

    def arrow(self, *points, color=INK, line="-"):
        *start, last = points
        if len(points) > 2:
            self.axes.plot(*zip(*start, strict=True), color=color, lw=0.8, ls=line)
        style = {"arrowstyle": "-|>", "color": color, "lw": 0.8, "ls": line, "mutation_scale": 6}
        style |= {"shrinkA": 0, "shrinkB": 0}
        self.axes.annotate("", last, start[-1], arrowprops=style)

    def number(self, x, y, number):
        self.axes.add_patch(Circle((x, y), 5.2, fc=BLUE, ec="none"))
        self.write(x, y + 0.2, str(number), 6, "white", "bold")

    def tag(self, right, y, attacker):
        width = 6 + 2.95 * len(attacker)
        self.panel(right - width, y - 4.2, width, 8.4, PALE_RED, "none")
        self.write(right - width / 2, y + 0.2, attacker, 5.4, RED)

    def layer(self, x, y, number, title, text, attacker, width=LAYER_WIDTH, height=27):
        self.panel(x, y, width, height, PALE_BLUE, BLUE)
        self.number(x + 9, y + height / 2, number)
        self.write(x + 19, y + height / 2 - 7, title, 6.4, INK, "bold", "left")
        self.write(x + 19, y + height / 2 + 4, text, 6, INK, "normal", "left")
        if attacker:
            self.tag(x + width - 3, y + height / 2 - 7, attacker)

    def heading(self, x, y, letter, text):
        self.write(x, y, letter, 8, BLUE, "bold", "left")
        self.write(x + 10, y, text, 7.2, INK, "bold", "left")


def upload_path(drawing: Drawing) -> None:
    drawing.heading(LEFT, 8, "A", "Someone uploads a file")
    drawing.box(LEFT, 16, LAYER_WIDTH, 18, "Signed-in person, file and label")
    for row, layer in enumerate(UPLOAD_LAYERS):
        top = 42 + 35 * row
        drawing.arrow((LEFT + 40, top - 8), (LEFT + 40, top))
        drawing.layer(LEFT, top, *layer)
        if row:
            drawing.arrow((166, top + 13), (174, top + 13), (174, 183), color=RED)
    drawing.arrow((LEFT + 40, 174), (LEFT + 40, 183))
    drawing.box(LEFT, 183, 72, 16, "Approved", fill=PALE_GREEN, edge=GREEN, color=GREEN)
    drawing.box(98, 183, 82, 16, "Held", fill=PALE_RED, edge=RED, color=RED)
    drawing.arrow((139, 199), (139, 208))
    drawing.layer(98, 208, 6, "Admin review", "Sees the reasons,\napproves or rejects", "", 82)
    drawing.arrow((98, 222), (74, 222), (74, 199))
    drawing.arrow((LEFT + 40, 199), (LEFT + 40, 254))
    drawing.axes.plot((86, 98), (191, 191), color=SOFT, lw=0.8, ls=DOTTED)
    drawing.arrow((LEFT, 191), (5, 191), (5, 25), (LEFT, 25), color=SOFT, line=DOTTED)
    drawing.axes.text(
        5,
        110,
        "same reply in every case",
        size=6,
        ha="center",
        va="center",
        rotation=90,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )
    drawing.number(5, 63, 5)


def question_path(drawing: Drawing) -> None:
    drawing.heading(RIGHT, 8, "B", "Someone asks a question")
    drawing.box(RIGHT, 16, LAYER_WIDTH, 18, "Signed-in person, question")
    for row, layer in enumerate(QUESTION_LAYERS):
        top = 42 + 35 * row
        drawing.arrow((RIGHT + 76, top - 8), (RIGHT + 76, top))
        drawing.layer(RIGHT, top, *layer)
    drawing.arrow((RIGHT + 76, 139), (RIGHT + 76, 147))
    drawing.box(
        RIGHT, 147, LAYER_WIDTH, 24, "Local language model", "qwen3.5, 4 billion parameters"
    )
    drawing.arrow((RIGHT + 76, 171), (RIGHT + 76, 179))
    drawing.layer(
        RIGHT, 179, 11, "Answer check", "The leak check reads\nthe answer as well", "Curious user"
    )
    drawing.arrow((RIGHT + 36, 206), (RIGHT + 36, 215))
    drawing.arrow((RIGHT + 116, 206), (RIGHT + 116, 215), color=RED)
    drawing.box(RIGHT, 215, 72, 16, "Answer and sources", fill=PALE_GREEN, edge=GREEN, color=GREEN)
    drawing.box(RIGHT + 80, 215, 72, 16, "Blocked", fill=PALE_RED, edge=RED, color=RED)
    drawing.arrow((74, 254), (74, 245), (190, 245), (190, 55), (RIGHT, 55))
    drawing.arrow((160, 254), (160, 249.5), (196, 249.5), (196, 90), (RIGHT, 90))


def stores(drawing: Drawing) -> None:
    drawing.box(
        0,
        254,
        88,
        32,
        "Vector index",
        "approved files, cut and\nembedded, with labels",
        PALE_GREY,
    )
    drawing.box(
        96,
        254,
        88,
        32,
        "Provenance database",
        "every upload: source,\nperson, time, label",
        PALE_GREY,
    )
    drawing.layer(
        192,
        254,
        7,
        "Look back",
        "A new protected file: older\nfiles are checked again",
        "Leaker",
        100,
        32,
    )
    drawing.layer(300, 254, 12, "Audit log", "uploads, answers,\nreviews", "", 71, 32)


def inside_the_check(drawing: Drawing) -> None:
    drawing.panel(0, 295, WIDTH, 107, SKY, "none")
    drawing.heading(7, 304, "C", "Inside the leak check")
    for step, (title, text) in enumerate(CHECK_STEPS):
        row, place = divmod(step, 5)
        x, y = 7 + 72.5 * place, 313 + 45 * row
        drawing.box(x, y, 66, 38, title, text)
        if place:
            drawing.arrow((x - 6.5, y + 19), (x, y + 19))
    drawing.arrow((330, 351), (330, 354.5), (40, 354.5), (40, 358))


def study(drawing: Drawing) -> None:
    drawing.panel(0, 410, WIDTH, 53, PALE_GREY, "none")
    drawing.heading(7, 419, "D", "How the check was built and tested")
    x = 7
    for title, text, width in STUDY:
        drawing.box(x, 427, width, 30, title, text, edge=BLUE if title == "Test" else LINE)
        if x > 7:
            drawing.arrow((x - 5, 442), (x, 442))
        x += width + 5
    drawing.write(364, 419, "Rules, code and data were locked before each test", 6, align="right")


def attackers(drawing: Drawing) -> None:
    for place, (name, does) in enumerate(ATTACKERS.items()):
        row, column = divmod(place, 2)
        x, y = 40 + 208 * column, 472 + 11 * row
        drawing.tag(x, y, name)
        drawing.write(x + 3, y + 0.2, does, 5.8, INK, "normal", "left")


def main() -> None:
    matplotlib.rcParams.update(STYLE)
    drawing = Drawing()
    for part in (upload_path, question_path, stores, inside_the_check, study, attackers):
        part(drawing)
    save_figure(drawing.figure, "system_diagram")


if __name__ == "__main__":
    main()
