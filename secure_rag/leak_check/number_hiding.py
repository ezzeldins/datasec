import re

MONTHS_AND_DAYS = (
    "january february march april june july august september october november december jan feb "
    "mar apr jun jul aug sept sep oct nov dec monday tuesday wednesday thursday friday saturday "
    "sunday يناير فبراير مارس أبريل ابريل إبريل مايو يونيو يوليو أغسطس اغسطس سبتمبر أكتوبر اكتوبر "
    "نوفمبر ديسمبر"
).split()
NUMBER_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty "
    "ninety hundred thousand million billion dozen decade first second third fourth fifth sixth "
    "seventh eighth ninth tenth"
).split()
ARABIC_NUMBER_WORDS = (
    "واحد واحدة اتنين اثنين اثنان اثنتين تلاتة تلات ثلاثة ثلاث أربعة اربعة أربع اربع خمسة خمس ستة "
    "سبعة سبع تمانية تمن ثمانية ثماني تسعة تسع عشرة عشر عشرين ثلاثين أربعين خمسين مية مئة ألف الف "
    "مليون مليار"
).split()

AMOUNTS_IN_WORDS = (
    "easter christmas thanksgiving halloween ramadan eid noon midnight summer winter autumn "
    "trillion hundreds thousands millions billions dozens decades half halves quarter quarters "
    "couple pair dozen hundred thousand million billion double doubled triple tripled twice "
    "thrice"
).split()
ARABIC_AMOUNTS_IN_WORDS = (
    "الأحد الاحد الاثنين الإثنين الثلاثاء الأربعاء الاربعاء الخميس الجمعة السبت رمضان نص نصف ربع "
    "ثلث تلت ضعف ضعفين مرتين ميتين مئتين ألفين الفين آلاف ملايين"
).split()
FRACTIONS = "½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞"

DIGIT = r"[\d٠-٩]"
DIGITS_INSIDE = r"[\d٠-٩,.٬٫/:]*"
ARABIC_PREFIX = r"(?<!\w)(?:و|ب|ل|لل|ال|بال|وال)?"


def one_of(vocabulary: list[str]) -> str:
    return "|".join(sorted(vocabulary, key=len, reverse=True))


NUMBERS = re.compile(
    rf"(?<![^\W\d_])(?:{DIGIT}{DIGITS_INSIDE}{DIGIT}|{DIGIT})(?:st|nd|rd|th|s)?(?![^\W\d_])"
    rf"|\b(?:{one_of(MONTHS_AND_DAYS + NUMBER_WORDS)})\b"
    rf"|\b(?-i:May)\b"
    rf"|{ARABIC_PREFIX}(?:{one_of(ARABIC_NUMBER_WORDS)})(?!\w)",
    re.IGNORECASE,
)
AMOUNTS = re.compile(
    rf"(?:(?<![^\W\d_]){DIGIT}{DIGITS_INSIDE}\s?|\bX\s?)?[{FRACTIONS}]"
    rf"|\b(?:an? )?(?:{one_of(AMOUNTS_IN_WORDS)})\b"
    rf"|{ARABIC_PREFIX}(?:{one_of(ARABIC_AMOUNTS_IN_WORDS)})(?!\w)",
    re.IGNORECASE,
)
REPEATED = re.compile(r"\bX(?:[\s,-]+X\b)+")


def hide_numbers(text: str) -> str:
    return REPEATED.sub("X", NUMBERS.sub("X", text))


def hide_numbers_and_amounts(text: str) -> str:
    return hide_numbers(AMOUNTS.sub("X", text))
