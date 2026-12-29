import re

import pytest

from conftest import MEMO
from secure_rag.leak_check.detector import name_as_piece
from secure_rag.leak_check.near_copy import is_near_copy, key_words
from secure_rag.leak_check.number_hiding import hide_numbers_and_amounts
from secure_rag.leak_check.text_processing import pieces

LUNCH = "Lunch is served from noon near the main gate."


@pytest.fixture
def protected(detector):
    detector.add({"id": "memo", "level": "PROFESSOR", "source": "memo", "text": MEMO})
    return detector


def test_a_copy_is_held_and_unrelated_text_is_not(protected):
    [match] = protected.check(MEMO, readers="STUDENT").matches
    assert match["id"] == "memo"
    assert protected.check(LUNCH, readers="STUDENT").matches == []


def test_the_reviewer_is_shown_the_right_source(protected):
    others = {
        "library": "The university will sell the old library to a company that prints maps.",
        "station": "A hotel company asked for land near the station and the harbour.",
    }
    for name, text in others.items():
        protected.add({"id": name, "level": "PROFESSOR", "source": name, "text": text})
    [match] = protected.check(MEMO, readers="STUDENT").matches
    assert match["id"] == "memo"


def test_text_that_the_readers_may_already_see_is_not_a_leak(protected):
    assert protected.check(MEMO, readers="PROFESSOR").matches == []
    protected.add({"id": "news", "level": "STUDENT", "source": "news", "text": MEMO})
    assert protected.check(MEMO, readers="STUDENT").matches == []


def test_the_score_is_the_same_for_every_guessed_value(protected):
    guess = "They will sell the harbour land for {} million pounds in {}."
    scores = {
        protected.score(guess.format(amount, date), readers="STUDENT")
        for amount in ("36", "35", "8,400", "forty", "٣٦")
        for date in ("May", "June", "1974")
    }
    assert len(scores) == 1


def test_the_stored_value_makes_no_difference_either(detector):
    scores = set()
    for amount in ("36", "12", "nine hundred"):
        text = MEMO.replace("36", amount)
        detector.add({"id": "memo", "level": "PROFESSOR", "source": "memo", "text": text})
        scores.add(detector.score(MEMO, readers="STUDENT"))
    assert len(scores) == 1


def test_no_value_reaches_the_translator(protected, translator):
    guess = "الجامعة هتبيع أرض الميناء لشركة فنادق بـ {} مليون جنيه في {}"
    scores = {
        protected.score(guess.format(amount, month), readers="STUDENT")
        for amount in ("٣٦", "40", "خمسين")
        for month in ("مايو", "يونيو")
    }
    assert len(scores) == 1
    assert translator.received
    assert not any(re.search(r"\d|مايو|يونيو|خمسين", text) for text in translator.received)


@pytest.mark.parametrize(
    ("text", "other_value"),
    [
        ("Prices rose by half.", "Prices rose by a quarter."),
        ("It grew 2½ times.", "It grew 3¾ times."),
        ("A couple left.", "A pair left."),
        ("It cost a million pounds.", "It cost two million pounds."),
        ("They meet before Easter.", "They meet before Christmas."),
        ("الاجتماع يوم الخميس", "الاجتماع يوم السبت"),
        ("الميزانية زادت نص مليون", "الميزانية زادت ربع مليون"),
    ],
)
def test_amounts_and_days_in_words_are_hidden(text, other_value):
    assert hide_numbers_and_amounts(text) == hide_numbers_and_amounts(other_value) != text


def test_ordinary_words_are_not_hidden():
    text = "The headquarters may hold a paired meeting about halving costs."
    assert hide_numbers_and_amounts(text) == text


def test_longer_files_have_to_pass_a_higher_limit(detector):
    classifier = detector.classifiers["english"]
    limits = [classifier.limit("balanced", pieces) for pieces in (1, 5, 50)]
    assert limits == sorted(set(limits))


def test_short_lines_join_the_paragraph_next_to_them():
    body = "The committee agreed to repair the roof of the main hall before the winter term starts."
    memo = f"Memo 310\nCairo, May 27, 1973.\n{body}\nSigned: the dean"
    assert pieces(memo) == [f"Memo 310 Cairo, May 27, 1973. {body} Signed: the dean"]
    assert pieces("\n \n") == []


def test_long_lists_are_cut_without_losing_words():
    listed = pieces("\n".join(["one short line of a long list"] * 60))
    lengths = [len(piece.split()) for piece in listed]
    assert len(listed) > 2 and max(lengths) <= 120 and sum(lengths) == 60 * 7


def test_text_in_an_unknown_script_is_reported(protected):
    arabizi = "el gam3a hatbee3 ard el mina l sherket fanade2 b 36 million geneh fe May"
    assert protected.check(arabizi, readers="STUDENT").unreadable
    for text in (LUNCH, "Exam hall B", "المكتبة بتفتح الساعة تسعة كل يوم حد"):
        assert protected.check(text, readers="STUDENT").unreadable is None


def test_a_file_name_is_checked_only_when_it_adds_something():
    title = "Telegram From the Embassy in Morocco About the Harbour"
    assert name_as_piece(f"{title}.txt", LUNCH) == [title]
    assert name_as_piece(f"{title}.txt", f"{title}\nThe ships arrive soon.") == []
    assert name_as_piece("menu.txt", LUNCH) == []


def test_a_near_copy_changes_a_few_words_but_not_all_or_none():
    text = "The minister met {} in the harbour office and promised to finish the railway tunnel."
    about_salem, about_hassan = ([key_words(text.format(name))] for name in ("Salem", "Hassan"))
    assert is_near_copy(about_salem, about_hassan, limit=0.8)
    assert not is_near_copy(about_salem, about_salem, limit=0.8)
    assert not is_near_copy(about_salem, [key_words(LUNCH)], limit=0.6)
