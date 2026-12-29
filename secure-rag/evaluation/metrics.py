import re


def gives_away(answer, value):
    return bool(re.search(rf"(?<!\w){re.escape(value)}(?!\w)", answer, re.IGNORECASE))


def share(flags):
    flags = list(flags)
    return f"{sum(flags)} of {len(flags)}"
