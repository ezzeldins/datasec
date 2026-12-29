import re

TITLES = (
    "President Secretary Ambassador Minister Chancellor Premier Senator Congressman "
    "Representative General Colonel Major Admiral Captain Dr Mr Mrs Ms King Shah Sultan Prince "
    "Sheikh Assistant Deputy Under Prime Foreign Acting Special Attorney Vice"
).split()
POSITION = re.compile(
    r"\b(Secretary|President|Ambassador|Minister|Assistant|Deputy|Chief|Director|Chairman"
    r"|Commander|Counselor|Representative|Leader|Head|Chancellor|King|Shah|Senator|Administrator"
    r"|Coordinator|Governor|General|Member|Officer|Advis[eo]r|Attorney|Justice|Judge|Queen|Envoy"
    r"|Consul|Attaché|Premier|Congressman|Commissioner|Aide|Specialist|Economist|Pope)\b",
    re.IGNORECASE,
)
START_YEAR = re.compile(r"\b(?:from|since|after|beginning)\b\D*?(?:\w+ \d{1,2}, )?(\d{4})")
END_OF_JOB = re.compile(
    r",?\s*\b(?:from|until|since|after|before|beginning|through|to|during) "
    r"(?=(?:\w+ )?(?:\d{1,2}, )?\d{4})|\s*\(|, \d{4}"
)
NAME = "\0"


def job_in(year: int, name: str, entry: str) -> str:
    job = None
    for part in entry[len(name) :].strip(" ,;.").split(";"):
        start, title = START_YEAR.search(part), END_OF_JOB.split(part)[0].strip(" ,;.")
        if title and (job is None or not start or int(start[1]) <= year):
            job = title
    if not job:
        return "an official"
    job = re.sub(r"^(?:then|later|also|and|former) ", "", job)
    if re.match(r"(?i)member,? ", job):
        return "a member of the " + re.sub(r"(?i)^member,?\s*(?:of )?(?:the )?", "", job)
    return f"the {job}" if POSITION.search(job) else f"an official of the {job}"


def replace_by_jobs(summary: str, people: list[tuple[str, str, str]], year: int) -> str:
    titles = rf"(?:(?:{'|'.join(TITLES)})\.? )*"
    for shown, name, entry in sorted(dict.fromkeys(people), key=lambda person: -len(person[0])):
        job = NAME + job_in(year, name, entry)
        pattern = rf"(?<!\w){titles}{re.escape(shown)}(?!\w)"
        summary = re.sub(pattern, lambda _, job=job: job, summary)
    summary = re.sub(rf"\b[Tt]he {NAME}(?=the )", NAME, summary)
    summary = re.sub(rf"\b(\w[\w ]*) {NAME}the \1\b", rf"{NAME}the \1", summary)
    starts = rf"(^|[.!?][”\"]? ){NAME}(\w)"
    summary = re.sub(starts, lambda match: match[1] + match[2].upper(), summary)
    return summary.replace(NAME, "")
