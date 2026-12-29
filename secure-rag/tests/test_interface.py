import json
from pathlib import Path

import pytest
import streamlit as st
from conftest import FakeDetector, fake_embed
from streamlit.testing.v1 import AppTest

import config
from database import users
from ingestion import provenance
from service import NOTHING, RECEIVED

# Needed global variables
KINDS = ("english", "jobs_english", "egyptian_in_english", "whole_documents")
APP = str(Path(__file__).resolve().parents[1] / "app.py")


class FakeReply:
    def __init__(self, sent):
        self.sent = sent

    def raise_for_status(self):
        pass

    def json(self):
        return dict(message=dict(content=self.sent["messages"][1]["content"].split("\n")[1]))


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE", tmp_path / "app.sqlite3")
    monkeypatch.setattr(config, "CHROMA", tmp_path / "chroma")
    monkeypatch.setattr(config, "TEST_RESULTS", tmp_path / "accuracy.json")
    numbers = dict(caught=0.81, wrongly_held=0.12)
    (tmp_path / "accuracy.json").write_text(json.dumps({f"sealed {kind}": dict(balanced=dict(trained=numbers)) for kind in KINDS}))
    monkeypatch.setattr("rag.embeddings.shared", lambda: (fake_embed, None, None))
    monkeypatch.setattr("security.leakage_detector.LeakageDetector", lambda *models: FakeDetector())
    monkeypatch.setattr("rag.generation.requests.post", lambda url, json, timeout: FakeReply(json))
    st.cache_resource.clear()
    yield lambda: AppTest.from_file(APP, default_timeout=30).run()
    st.cache_resource.clear()


def press(at, label):
    at = next(b for b in at.button if b.label == label).click().run()
    assert not at.exception, at.exception
    return at


def sign_in(at, name):
    at.text_input[0].input(name)
    at.text_input[1].input("long password")
    return press(at, "Sign in")


def go(at, page):
    at = at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception
    return at


def send_file(at, name, text, level):
    at = go(at, "Upload")
    at.file_uploader[0].set_value((name, text, "text/plain"))
    at.selectbox[0].set_value(level)
    return press(at, "Upload")


def ask(at, question):
    at = go(at, "Chatbot").chat_input[0].set_value(question).run()
    assert not at.exception, at.exception
    return at.chat_message[-1]


def test_a_day_with_the_app(app):
    at = app()
    assert at.title[0].value == "Create the first admin"
    at.text_input[0].input("root")
    at.text_input[1].input("long password")
    at = press(at, "Create admin")
    assert at.title[0].value == "Sign in"
    for name, role in (("prof", "PROFESSOR"), ("sara", "STUDENT")):
        users.add_user(name, "long password", role)

    prof = sign_in(app(), "prof")
    assert prof.sidebar.radio[0].options == ["Chatbot", "Upload"]
    prof = send_file(prof, "exam.txt", b"The final exam covers elliptic curves.", "PROFESSOR")
    assert prof.success[0].value == RECEIVED
    assert "elliptic" in ask(prof, "What does the final exam cover?").markdown[0].value

    sara = sign_in(app(), "sara")
    assert sara.sidebar.radio[0].options == ["Chatbot", "Upload"]
    assert go(sara, "Upload").selectbox[0].options == ["PUBLIC", "STUDENT"]
    assert ask(sara, "What does the final exam cover?").markdown[0].value == NOTHING
    sara = send_file(sara, "zoo.txt", b"The zebra plan in other words.", "STUDENT")
    assert sara.success[0].value == RECEIVED
    assert ask(sara, "zebra plan").markdown[0].value == NOTHING

    root = sign_in(app(), "root")
    root = go(root, "Admin")
    assert any("zoo.txt: PENDING_REVIEW, uploaded by sara as STUDENT" in e.label for e in root.expander)
    assert "Looks like a rewritten copy of a PROFESSOR document" in root.warning[0].value
    root = press(root, "Reject")
    assert [d["status"] for d in provenance.find() if d["source"] == "zoo.txt"] == [config.REJECTED]
    root = go(root, "Security")
    assert {m.label: m.value for m in root.metric}["Held as possible leaks"] == "1"
    measured = root.dataframe[1].value.to_dict("records")
    assert len(measured) == len(KINDS)
    assert measured[0] == {"Kind of leak": "Reworded in English", "Leaks held": "81%", "Harmless files held by mistake": "12%"}
    assert press(root, "Sign out").title[0].value == "Sign in"


def test_wrong_password_and_lost_role(app):
    users.add_user("root", "long password", "ADMIN")
    at = app()
    at.text_input[0].input("root")
    at.text_input[1].input("a wrong password")
    assert press(at, "Sign in").error[0].value == "Wrong name or password."
    root = go(sign_in(app(), "root"), "Admin")
    users.set_role("root", "STUDENT")
    root = root.run()
    assert not root.exception and "Admin" not in root.sidebar.radio[0].options


def test_text_from_files_cannot_load_pictures(app):
    users.add_user("root", "long password", "ADMIN")
    picture = "![x](https://example.com/secret.png)"
    root = sign_in(app(), "root")
    for text in ("The gym closes in June.", "The zebra plan."):
        root = send_file(root, f"{picture}.txt", f"{text} {picture}".encode(), "STUDENT")
    users.add_user("sara", "long password", "STUDENT")
    send_file(sign_in(app(), "sara"), f"{picture}.txt", f"The zebra plan. {picture}".encode(), "STUDENT")
    reply = ask(root, "When does the gym close?")
    shown = [e.value for e in (*reply.markdown, *reply.caption)]
    root = go(root, "Admin")
    shown += [e.label for e in root.expander] + [e.value for e in root.warning]
    assert sum("example.com" in s for s in shown) >= 3 and not any("![" in s for s in shown)


def test_problems_are_shown_as_messages(app, monkeypatch):
    import requests
    users.add_user("prof", "long password", "PROFESSOR")
    prof = send_file(sign_in(app(), "prof"), "broken.pdf", b"this is not a pdf", "STUDENT")
    assert prof.error and not prof.success
    prof = send_file(prof, "gym.txt", b"The gym closes in June.", "STUDENT")

    def refuse(*a, **k):
        raise requests.ConnectionError("no server")
    monkeypatch.setattr("rag.generation.requests.post", refuse)
    assert "Start Ollama" in ask(prof, "When does the gym close?").markdown[0].value
