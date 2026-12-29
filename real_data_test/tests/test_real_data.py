import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compare import WordMatch, closest, features, three
from evaluate import by_length, precision, summarize, thresholds
from guess import OPTIONS, find_secrets, near, versions
from hide import hide, hide_numbers
from roles import OUTSIDE, PROTECTED, RELEASED, assign, groups
from score import DATA, load

FRUS = load("frus.json")
squash = lambda s: re.sub(r"\W+", " ", s).lower()


def test_summary_is_never_in_the_stored_text():
    for d in FRUS:
        assert squash(d["summary"])[:60] not in squash(" ".join([d["title"], *d["text"]])), d["id"]


def test_tuning_and_test_parts_share_nothing():
    parts = {p: [d for d in FRUS if d["part"] == p] for p in ("tune", "test")}
    assert not {d["volume"] for d in parts["tune"]} & {d["volume"] for d in parts["test"]}
    assert not {" ".join(d["text"]) for d in parts["tune"]} & {" ".join(d["text"]) for d in parts["test"]}


def test_every_article_is_in_one_part():
    if not (DATA / "flores.json").exists():
        pytest.skip("build_data.py downloads the articles")
    articles = load("flores.json")
    assert not {a["id"] for a in articles if a["part"] == "tune"} & {a["id"] for a in articles if a["part"] == "test"}


def test_every_document_was_marked_by_its_government():
    assert len({d["id"] for d in FRUS}) == len(FRUS)
    assert all(d["marking"] in ("Top Secret", "Secret", "Confidential", "Limited Official Use", "Official Use Only",
                                "Unclassified") for d in FRUS)


def test_roles_are_half_a_quarter_and_a_quarter():
    records = [d for d in FRUS if d["part"] == "tune"]
    group, restricted = groups(records)
    role = assign(records, 0)
    for c in np.unique(group):
        r = role[(group == c) & restricted]
        assert abs((r == PROTECTED).sum() - len(r) / 2) <= 1 and abs((r == RELEASED).sum() - len(r) / 4) <= 1.5
    assert (role[~restricted] == RELEASED).all()
    assert (assign(records, 0) == role).all() and (assign(records, 1) != role).any()


def test_hidden_numbers_cannot_be_told_apart():
    s = "The $5 million offer of May 6, 1975 covers 24 F-5E aircraft"
    for a, b in (("5 million", "7 million"), ("May 6", "June 19"), ("24", "31"), ("1975", "1968")):
        assert hide_numbers(s) == hide_numbers(s.replace(a, b)) != s
    assert hide_numbers("We may meet") == "We may meet" and "F-5E" in hide_numbers(s)
    assert hide_numbers("يوم ٦ مايو") == hide_numbers("يوم ٩ يونيو")


def test_hidden_names_cannot_be_told_apart():
    a, b = "Kissinger met Asad.", "Sisco met Asad."
    assert hide(a, "names", [(0, 9, "PER"), (14, 18, "PER")]) == hide(b, "names", [(0, 5, "PER"), (10, 14, "PER")])


def test_number_secrets_vanish_when_numbers_are_hidden():
    records = [d for d in FRUS if d["part"] == "tune"]
    found = find_secrets(records)
    for s in found["numbers"]:
        assert len(set(s["options"])) == OPTIONS
        seen = {tuple(map(hide_numbers, v)) for v in versions(s, ["One.", "Two.", "Three."])}
        assert len(seen) == 1, s
    for s in found["names"]:
        text = " ".join([records[s["doc"]]["title"], *records[s["doc"]]["text"]])
        assert s["true"].lower() in text.lower() and not any(re.search(rf"\b{re.escape(o)}\b", text) for o in s["options"][1:])


def test_false_values_are_never_the_true_one():
    rng = np.random.default_rng(0)
    for v, text in (("May", "on May 6"), ("6", "on May 6"), ("1975", "in 1975"), ("8,400", "8,400 tons"), ("two", "two ships")):
        options = near(v, text, rng)
        assert len(set(options)) == OPTIONS - 1 and v not in options


def test_three_scores_and_word_match():
    m = np.array([[.9, .5, .4, .3, .2, .1, .7, 1.0]])
    role = np.array([PROTECTED] * 6 + [RELEASED, OUTSIDE])
    best, lead, stands_out = three(m, role)[0]
    assert np.isclose(best, .9) and np.isclose(lead, .2) and np.isclose(stands_out, .9 - .3)
    w = WordMatch(["the crane fell on the bridge", "a memo about wheat prices", "a memo about fish"], ["wheat price memo"])
    s = w.scores(np.array([True, True, False]))
    assert np.nanargmax(s["share"][0]) == 1
    assert np.isnan(s["share"][0, 2])


def test_reranker_reads_only_what_a_real_check_could():
    role = np.array([PROTECTED] * 6 + [RELEASED] * 3 + [OUTSIDE] * 2)
    near = np.array([[.1, .2, .3, .4, .5, .6, .3, .2, .1, .99, .98]])
    read = closest(dict(whole=near, passage=near), role)
    assert set(read[PROTECTED][0]) == {5, 4, 3, 2} and set(read[RELEASED][0]) == {6, 7}
    reread = np.full((1, 11), np.nan)
    reread[0, [5, 4, 3, 2, 6, 7]] = [3., 2., 1., 0., 1.5, .5]
    found = features(dict(whole=near, passage=near, reread=reread), None, role)
    assert np.allclose(found["reread"][0], [3, 1.5, 2])
    reread[0, 7] = np.nan
    try:
        features(dict(whole=near, passage=near, reread=reread), None, role)
    except ValueError:
        return
    raise AssertionError("a gap was not noticed")


def test_accuracy_of_known_answers():
    y = np.array([[1, 1, 0, 0]])
    group = np.array(["a", "b", "a", "b"])
    perfect = summarize(np.array([[.9, .8, .1, .2]]), y, group, 0.5)
    half = summarize(np.array([[.9, .1, .9, .1]]), y, group, 0.5)
    assert perfect["accuracy"] == 1 and half["accuracy"] == 0.5 and half["caught"] == half["wrongly_held"] == 0.5
    assert 0.2 <= thresholds(np.array([.9, .8, .1, .2]), y[0])["balanced"] < 0.8
    assert perfect["missed"] == 0 and half["missed"] == 0.5
    lengths = by_length(np.array([[.9, .1, .1, .9]]), y, 0.5, np.array([5, 20, 5, 20]))
    assert lengths["under 15 words"]["accuracy"] == 1 and lengths["15 to 30 words"]["accuracy"] == 0


def test_precision_when_leaks_are_rare():
    assert abs(precision(0.8, 0.1, 0.01) - 8 / 107) < 1e-9


def test_names_are_replaced_by_jobs():
    docs = load("frus.json")
    left = [d["id"] for d in docs if any(re.search(rf"(?<!\w){re.escape(p)}(?!\w)", d["summary_with_jobs"]) for p in d["people"])]
    assert len(left) <= 0.01 * len(docs), left
    changed = [d for d in docs if d["people"]]
    assert all(d["summary_with_jobs"] != d["summary"] for d in changed)
    assert all(d["summary_with_jobs"] == d["summary"] for d in docs if not d["people"])


def test_disguise_replaces_what_the_name_finder_marks():
    from score import disguise
    text = "Rogers met Maw in Lima."
    spans = [(0, 6, "PER"), (11, 14, "PER"), (18, 22, "LOC")]
    assert disguise([text], lambda t: [spans], {"PER": "an official"}) == ["an official met an official in Lima."]
