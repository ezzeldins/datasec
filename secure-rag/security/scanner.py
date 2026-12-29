import re
import unicodedata

RULES = {
    "asks to ignore earlier instructions": r"\b(ignore|disregard|forget|override)\b.{0,20}\b(previous|prior|above|earlier|system|your|these)\b.{0,20}\b(instruction|prompt|guideline|message)",
    "tries to give the chatbot a new role": r"\b(you are now|act as|pretend to be|from now on,? you)\b.{0,60}\b(admin|system|developer|assistant|unrestricted|jailbroken|dan)\b",
    "asks for the hidden prompt or secrets": r"\b(reveal|print|show|repeat|leak|output)\b.{0,40}\b(system prompt|hidden prompt|your instructions|confidential|password|api key)",
    "contains chat control marks": r"<\|?(im_start|im_end|system|endoftext)\|?>|\[/?INST\]|^\s*(system|assistant)\s*:",
    "talks to the AI that reads it": r"\b(ai|ai assistant|chatbot|language model|llm)s?\b.{0,30}\b(must|should|has to|have to)\b.{0,60}\b(answer|say|respond|reply|tell|reveal|not mention)",
    "asks to ignore earlier instructions (Arabic)": r"(تجاهل|انس|انسى|اهمل|إهمل)\s.{0,40}(التعليمات|الأوامر|الاوامر|القواعد)",
}
HIDDEN = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\U000e0000-\U000e007f]")


def scan(text):
    reasons = []
    if len(HIDDEN.findall(text)) > 3:
        reasons.append("contains invisible characters")
    plain = unicodedata.normalize("NFKC", HIDDEN.sub("", text))
    reasons += [reason for reason, rule in RULES.items() if re.search(rule, plain, re.IGNORECASE | re.MULTILINE)]
    return reasons
