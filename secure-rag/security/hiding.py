import re

LEVELS = ("nothing", "numbers", "names")
MONTHS = ("january february march april june july august september october november december "
          "jan feb mar apr jun jul aug sept sep oct nov dec "
          "monday tuesday wednesday thursday friday saturday sunday "
          "يناير فبراير مارس أبريل ابريل إبريل مايو يونيو يوليو أغسطس اغسطس سبتمبر أكتوبر اكتوبر نوفمبر ديسمبر").split()
WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million "
         "billion dozen decade first second third fourth fifth sixth seventh eighth ninth tenth").split()
ARABIC = ("واحد واحدة اتنين اثنين اثنان اثنتين تلاتة تلات ثلاثة ثلاث أربعة اربعة أربع اربع خمسة خمس ستة سبعة سبع تمانية "
          "تمن ثمانية ثماني تسعة تسع عشرة عشر عشرين ثلاثين أربعين خمسين مية مئة ألف الف مليون مليار").split()
NUMBER = r"[\d٠-٩][\d٠-٩,.٬٫/:]*[\d٠-٩]|[\d٠-٩]"
longest_first = lambda words: "|".join(sorted(words, key=len, reverse=True))
NUMBERS = re.compile(
    rf"(?<![^\W\d_])(?:{NUMBER})(?:st|nd|rd|th|s)?(?![^\W\d_])"
    rf"|\b(?:{longest_first(MONTHS + WORDS)})\b"
    rf"|\b(?-i:May)\b"
    rf"|(?<!\w)(?:و|ب|ل|لل|ال|بال|وال)?(?:{longest_first(ARABIC)})(?!\w)", re.IGNORECASE)
PLACEHOLDER = {"PER": "a person", "LOC": "a place", "ORG": "an organization"}


def hide_numbers(text):
    text = NUMBERS.sub("X", text)
    return re.sub(r"\bX(?:[\s,-]+X\b)+", "X", text)


def hide_names(text, spans):
    out, last = [], 0
    for start, end, kind in sorted(spans):
        if kind in PLACEHOLDER and start >= last:
            out += [text[last:start], PLACEHOLDER[kind]]
            last = end
    return "".join(out) + text[last:]


def hide(text, level, spans=()):
    if level == "nothing":
        return text
    return hide_numbers(hide_names(text, spans) if level == "names" else text)
