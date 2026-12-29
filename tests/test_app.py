import json
from pathlib import Path

import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

from conftest import MEMO, PASSWORD, FakeTranslator, fake_embed, fake_rerank
from secure_rag import config, provenance, users
from secure_rag.chat_model import NO_ANSWER
from secure_rag.config import REJECTED
from secure_rag.pipeline import RECEIVED

APP = Path(__file__).resolve().parents[1] / "secure_rag" / "app.py"
TESTED_KINDS = (
    "english_summary",
    "names_to_jobs",
    "egyptian_translated",
    "complete_documents",
)


class FakeReply:
    def __init__(self, request):
        first_passage = request["messages"][1]["content"].split("\n")[1]
        self.reply = {"message": {"content": first_passage}}

    def raise_for_status(self):
        pass

    def json(self):
        return self.reply


@pytest.fixture
def open_app(storage, tmp_path, monkeypatch, detector):
    measured = {"balanced": {"finetuned": {"caught": 0.81, "wrongly_held": 0.12}}}
    results = tmp_path / "finetuned_check_test.json"
    results.write_text(json.dumps({f"finetuned_test {kind}": measured for kind in TESTED_KINDS}))
    monkeypatch.setattr(config, "TEST_RESULTS", results)
    models = (fake_embed, fake_rerank, FakeTranslator())
    monkeypatch.setattr("secure_rag.leak_check.models.load_models", lambda: models)
    monkeypatch.setattr("secure_rag.leak_check.detector.LeakDetector", lambda *_: detector)
    monkeypatch.setattr(requests, "post", lambda url, json, timeout: FakeReply(json))
    st.cache_resource.clear()
    yield lambda: AppTest.from_file(str(APP), default_timeout=30).run()
    st.cache_resource.clear()


def without_errors(app):
    assert not app.exception, app.exception
    return app


def press(app, label):
    return without_errors(next(b for b in app.button if b.label == label).click().run())


def sign_in(app, name, password=PASSWORD):
    app.text_input[0].input(name)
    app.text_input[1].input(password)
    return press(app, "Sign in")


def go_to(app, page):
    return without_errors(app.sidebar.radio[0].set_value(page).run())


def send_file(app, name, text, level):
    app = go_to(app, "Upload")
    app.file_uploader[0].set_value((name, text.encode(), "text/plain"))
    app.selectbox[0].set_value(level)
    return press(app, "Upload")


def ask(app, question):
    app = without_errors(go_to(app, "Chatbot").chat_input[0].set_value(question).run())
    return app.chat_message[-1]


def test_a_day_with_the_app(open_app):
    app = open_app()
    assert app.title[0].value == "Create the first admin"
    app.text_input[0].input("root")
    app.text_input[1].input(PASSWORD)
    assert press(app, "Create admin").title[0].value == "Sign in"
    users.add_user("prof", PASSWORD, "PROFESSOR")
    users.add_user("sara", PASSWORD, "STUDENT")

    prof = sign_in(open_app(), "prof")
    assert prof.sidebar.radio[0].options == ["Chatbot", "Upload"]
    prof = send_file(prof, "memo.txt", MEMO, "PROFESSOR")
    assert prof.success[0].value == RECEIVED
    assert "hotel company" in ask(prof, "What happens to the harbour land?").markdown[0].value

    sara = sign_in(open_app(), "sara")
    assert go_to(sara, "Upload").selectbox[0].options == ["PUBLIC", "STUDENT"]
    assert ask(sara, "What happens to the harbour land?").markdown[0].value == NO_ANSWER
    sara = send_file(sara, "copy.txt", MEMO, "STUDENT")
    assert sara.success[0].value == RECEIVED
    assert ask(sara, "What happens to the harbour land?").markdown[0].value == NO_ANSWER

    root = go_to(sign_in(open_app(), "root"), "Admin")
    assert "copy.txt: PENDING_REVIEW, uploaded by sara as STUDENT" in root.expander[0].label
    assert "Looks like a rewritten copy of a PROFESSOR document" in root.warning[0].value
    press(root, "Reject")
    assert [record["source"] for record in provenance.find(REJECTED)] == ["copy.txt"]

    root = go_to(root, "Security")
    counted = {metric.label: metric.value for metric in root.metric}
    assert counted["Uploads approved"] == "1" and counted["Held as possible leaks"] == "1"
    assert counted["Pulled back later"] == "0"
    measured = root.dataframe[1].value.to_dict("records")
    assert len(measured) == len(TESTED_KINDS)
    assert measured[0]["Leaks held"] == "81%"
    assert press(root, "Sign out").title[0].value == "Sign in"


def test_a_wrong_password_is_refused(open_app):
    users.add_user("root", PASSWORD, "ADMIN")
    app = sign_in(open_app(), "root", "a wrong password")
    assert app.error[0].value == "Wrong name or password."


def test_text_from_files_cannot_load_pictures(open_app):
    users.add_user("root", PASSWORD, "ADMIN")
    users.add_user("sara", PASSWORD, "STUDENT")
    picture = "![x](https://example.com/secret.png)"
    root = send_file(sign_in(open_app(), "root"), "memo.txt", MEMO, "PROFESSOR")
    root = send_file(root, f"{picture}.txt", f"The gym closes in June. {picture}", "STUDENT")
    send_file(sign_in(open_app(), "sara"), f"{picture}.txt", f"{MEMO} {picture}", "STUDENT")

    reply = ask(root, "When does the gym close?")
    shown = [element.value for element in (*reply.markdown, *reply.caption)]
    root = go_to(root, "Admin")
    shown += [card.label for card in root.expander] + [text.value for text in root.warning]
    assert sum("example.com" in text for text in shown) >= 3
    assert not any("![" in text for text in shown)


def test_problems_are_shown_as_messages(open_app, monkeypatch):
    users.add_user("prof", PASSWORD, "PROFESSOR")
    prof = send_file(sign_in(open_app(), "prof"), "broken.pdf", "this is not a pdf", "STUDENT")
    assert prof.error and not prof.success
    prof = send_file(prof, "gym.txt", "The gym closes in June.", "STUDENT")

    def refuse(*args, **kwargs):
        raise requests.ConnectionError

    monkeypatch.setattr(requests, "post", refuse)
    assert "Start Ollama" in ask(prof, "When does the gym close?").markdown[0].value
