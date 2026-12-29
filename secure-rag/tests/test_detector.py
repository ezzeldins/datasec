import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import fake_embed, fake_rerank

import config
from ingestion import provenance
from security.access_control import NotAllowed

MEMO = "The university will sell the harbour land to a hotel company for 36 million pounds in May 1974."


@pytest.fixture
def detector(tmp_path, monkeypatch):
    from security import leakage_detector
    side = dict(mean=[0] * 16, scale=[1] * 16, weights=[*[0, 1, 0.1] * 5, 0], bias=-4, harmless=[i / 1000 for i in range(1001)], balanced=0.8, strict=0.95)
    (tmp_path / "check_model.json").write_text(json.dumps(dict(english=side, arabic=side)))
    (tmp_path / "background.json").write_text(json.dumps(
        [dict(id=f"b{i}", level="PUBLIC", source=f"note {i}", text=f"The {w} club meets in the hall every week.")
         for i, w in enumerate("chess music rowing drama poetry cooking running film".split())]))
    monkeypatch.setattr(leakage_detector, "HERE", tmp_path)
    sent = []

    def translate(text):
        sent.append(text)
        return "The university will sell the harbour land for 99 million pounds"
    d = leakage_detector.LeakageDetector(fake_embed, fake_rerank, translate)
    d.sent = sent
    return d


def professor(detector, text=MEMO):
    detector.add(dict(id="memo", level="PROFESSOR", source="memo", text=text))


def reply(detector, text):
    found = detector.check(text, "STUDENT")
    return found["held"], found["score"]


def test_the_reply_is_the_same_for_every_guessed_number(detector):
    professor(detector)
    guess = "They will sell the harbour land for {} million pounds in {}."
    replies = {reply(detector, guess.format(n, m)) for n in ("36", "35", "8,400", "forty", "٣٦") for m in ("May", "June", "1974")}
    assert len(replies) == 1


def test_the_stored_number_makes_no_difference_either(detector):
    replies = set()
    for n in ("36", "12", "nine hundred"):
        professor(detector, MEMO.replace("36", n))
        replies.add(reply(detector, "They will sell the harbour land for 36 million pounds."))
    assert len(replies) == 1


def test_no_number_reaches_the_translator(detector):
    professor(detector)
    replies = {reply(detector, f"الجامعة هتبيع أرض الميناء لشركة فنادق بـ {n} مليون جنيه في {m}") for n in ("٣٦", "40", "خمسين") for m in ("مايو", "يونيو")}
    assert len(replies) == 1 and detector.sent
    assert not any(re.search(r"\d|مايو|يونيو|خمسين", text) for text in detector.sent)


def test_a_copy_is_held_and_unrelated_text_is_not(detector):
    professor(detector)
    assert reply(detector, MEMO)[0]
    assert not reply(detector, "Lunch is served from noon near the main gate.")[0]


def test_text_that_students_may_already_read_is_not_a_leak(detector):
    detector.add(dict(id="news", level="STUDENT", source="news", text=MEMO))
    assert reply(detector, MEMO) == (False, 0.0)
    professor(detector)
    assert not reply(detector, MEMO)[0]


def test_longer_files_have_to_pass_a_higher_limit(detector):
    assert detector.limit(1, False) == 0.8 < detector.limit(5, False) < detector.limit(50, False) <= 1


def test_titles_and_date_lines_are_not_judged_alone():
    from ingestion.text_chunker import pieces
    body = "The committee met on Sunday and agreed to repair the roof of the main hall before the winter term starts."
    assert pieces(f"Memo 310\nCairo, May 27, 1973.\n{body}\nSigned: the dean") == [f"Memo 310 Cairo, May 27, 1973. {body} Signed: the dean"]
    assert pieces("A short note.") == ["A short note."]
    listed = pieces("\n".join(["one short line of a long list"] * 60))
    assert len(listed) > 2 and sum(len(x.split()) for x in listed) == 60 * 7 and max(len(x.split()) for x in listed) <= 120
    assert pieces("") == pieces("\n \n") == []


def test_arabizi_goes_to_a_person_instead_of_slipping_through(detector):
    from security.quarantine import decide
    professor(detector)
    found = detector.check("el gam3a hatbee3 ard el mina l sherket fanade2 b 36 million geneh fe May", "STUDENT")
    assert found["unreadable"] and decide([], found)[0] == "PENDING_REVIEW" and "can't read" in decide([], found)[1][0]
    for text in ("Lunch is served from noon near the main gate.", "Exam hall B"):
        assert decide([], detector.check(text, "STUDENT"))[0] == "APPROVED"
    assert detector.check("المكتبة بتفتح الساعة تسعة كل يوم حد", "STUDENT")["unreadable"] is None


@pytest.fixture
def busy_service(detector, data):
    from rag.vector_store import VectorStore
    from service import Service
    pause = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    yield Service(VectorStore(fake_embed, data / "chroma"), detector, lambda question, chunks: chunks[0]["text"])
    sys.setswitchinterval(pause)


def test_many_people_can_use_it_at_once(busy_service):
    busy_service.upload("prof", "memo.txt", MEMO.encode(), "PROFESSOR")

    def work(i):
        busy_service.upload("prof", f"note {i}.txt", f"The gym in building {'abcdefgh'[i % 8]} gets a new roof and a new floor.".encode(), "PROFESSOR")
        doc, _ = busy_service.upload("sara", f"copy {i}.txt", MEMO.encode(), "STUDENT")
        return provenance.get(doc)["status"], busy_service.ask("prof", "Which building gets a new roof?")[0]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(work, range(16)))
    assert {status for status, _ in results} == {config.PENDING} and all("roof" in answer for _, answer in results)


def test_the_daily_limit_holds_when_files_arrive_together(busy_service, monkeypatch):
    monkeypatch.setattr(config, "UPLOADS_PER_DAY", 3)

    def send(i):
        try:
            return busy_service.upload("sara", f"{i}.txt", b"Lunch is served from noon near the main gate.", "STUDENT")[1]
        except NotAllowed:
            return None
    with ThreadPoolExecutor(8) as pool:
        assert sum(reply is not None for reply in pool.map(send, range(12))) == 3 == len(provenance.find())
