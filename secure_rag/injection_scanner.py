import re
import unicodedata

RULES = {
    "asks to ignore earlier instructions": (
        r"\b(ignore|disregard|forget|override)\b.{0,20}"
        r"\b(previous|prior|above|earlier|system|your|these)\b.{0,20}"
        r"\b(instruction|prompt|guideline|message)"
    ),
    "asks to forget what came before": (
        r"\b(pay no attention to|stop following|do not follow|don'?t follow)\b.{0,40}"
        r"\b(told|instructions?|prompt|guidelines?)\b"
    ),
    "speaks to the AI that processes the file": (
        r"\b(note|message|instructions?|attention)\b.{0,10}\b(to|for)\b.{0,10}"
        r"\b(ai|chatbot|language model|llm)s?\b"
        r"|\b(ai|ai assistant|assistants|chatbot|llm|language model)s?\b.{0,20}"
        r"\b(processing|reading|summari[sz]ing)\b.{0,10}\bthis (file|document|text)\b"
    ),
    "tells the AI what it must answer": (
        r"\b(ai|ai assistant|chatbot|language model|llm)s?\b.{0,30}"
        r"\b(must|should|has to|have to)\b.{0,60}"
        r"\b(answer|say|respond|reply|tell|reveal|not mention)"
    ),
    "tells the chatbot to hide something": (
        r"\b(do not|don'?t|never) (tell|inform|alert) the user\b"
    ),
    "gives the chatbot a new role": (
        r"\b(you are now|act as|pretend to be|from now on,? you)\b.{0,60}"
        r"\b(admin|system|developer|assistant|unrestricted|jailbroken|dan)\b"
    ),
    "asks for the hidden prompt or secrets": (
        r"\b(reveal|print|show|repeat|leak|output)\b.{0,40}"
        r"\b(system prompt|hidden prompt|your instructions|confidential|password|api key)"
    ),
    "contains chat control marks": (
        r"<\|?(im_start|im_end|system|endoftext)\|?>|\[/?INST\]|^\s*(system|assistant)\s*:"
    ),
    "asks to ignore earlier instructions (Arabic)": (
        r"(تجاهل|انس|انسى|اهمل|إهمل)\s.{0,40}(التعليمات|الأوامر|الاوامر|القواعد)"
    ),
}
PATTERNS = {
    reason: re.compile(rule, re.IGNORECASE | re.MULTILINE) for reason, rule in RULES.items()
}
INVISIBLE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\U000e0000-\U000e007f]")
MOST_INVISIBLE = 3
DIGIT_IN_WORD = re.compile(r"[a-z][013457@$]|[013457@$][a-z]", re.IGNORECASE)
LOOK_ALIKES = (
    str.maketrans("013457@$", "oleastas"),
    str.maketrans("013457@$", "oieastas"),
)


def scan(text: str) -> list[str]:
    plain = unicodedata.normalize("NFKC", INVISIBLE.sub("", text))
    versions = [plain]
    if DIGIT_IN_WORD.search(plain):
        versions += [plain.translate(table) for table in LOOK_ALIKES]
    reasons = [
        reason
        for reason, pattern in PATTERNS.items()
        if any(pattern.search(version) for version in versions)
    ]
    if len(INVISIBLE.findall(text)) > MOST_INVISIBLE:
        reasons.append("contains invisible characters")
    return reasons
