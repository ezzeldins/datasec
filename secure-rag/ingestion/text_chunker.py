import re


SHORT = "U.S U.K U.N U.S.S.R Mr Mrs Ms Dr Gen Col Lt Maj Capt Adm Amb Sen Rep Gov Jr Sr St No Nos vs Vol pp p.m a.m Jan Feb Aug Sept Oct Nov Dec".split()
ENDS = re.compile("".join(rf"(?<!\b{re.escape(w)}\.)" for w in SHORT) + r"(?<!\b[A-Z]\.)(?<=[.!?؟])[\s”\"]+(?=[^\sa-z])|\n+")


def sentences(text):
    return [p.strip() for p in ENDS.split(text.strip()) if p.strip()]


def passages(paragraphs, size):
    sents = [" ".join(s.split()[:size]) for p in paragraphs for s in sentences(p)]
    lengths, out, i = [len(s.split()) for s in sents], [], 0
    while i < len(sents):
        j, n = i, 0
        while j < len(sents) and (j == i or n + lengths[j] <= size):
            n += lengths[j]
            j += 1
        out.append(" ".join(sents[i:j]))
        if j == len(sents):
            break
        i = max(i + 1, (i + j) // 2)
    return out or [" "]


def pieces(text, size=120, least=15):
    def cut(sents):
        out, piece, n = [], [], 0
        for s in sents:
            if piece and n + len(s.split()) > size:
                out.append(" ".join(piece))
                piece, n = [], 0
            piece.append(s)
            n += len(s.split())
        return out + [" ".join(piece)] if piece else out

    count = lambda lines: sum(len(x.split()) for x in lines)
    out, short = [], []
    for line in (x.strip() for x in text.split("\n")):
        if not line:
            continue
        if len(line.split()) < least:
            if count(short) + len(line.split()) > size:
                out += cut(short)
                short = []
            short.append(line)
            continue
        first, *rest = cut(sentences(line))
        out += [" ".join([*short, first]), *rest]
        short = []
    if short:
        if out and count(short) < least:
            out[-1] = " ".join([out[-1], *short])
        else:
            out += cut(short)
    return out
