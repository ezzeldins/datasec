import json

import pandas as pd
import streamlit as st

from secure_rag import provenance, users
from secure_rag.access_control import NotAllowed, readable_levels
from secure_rag.chat_model import ModelUnavailable
from secure_rag.config import (
    APPROVED,
    LEVELS,
    LIMIT,
    PENDING,
    QUARANTINED,
    ROLES,
    TEST_RESULTS,
)
from secure_rag.database import count_events, recent_events
from secure_rag.file_reader import READERS, CannotRead
from secure_rag.leak_check.detector import LeakDetector
from secure_rag.pipeline import SecureRAG
from secure_rag.vector_index import VectorIndex

DOCUMENT_COLUMNS = ("source", "level", "status", "trust", "uploaded_by", "uploaded_at", "sha256")
COUNTED_EVENTS = {
    "Uploads approved": f"upload {APPROVED}",
    "Held as possible leaks": f"upload {PENDING}",
    "Pulled back later": f"withdrawn {PENDING}",
    "Quarantined": f"upload {QUARANTINED}",
    "Answers blocked": "answer BLOCKED",
}
TESTED_UPLOADS = {
    "finetuned_test english_summary": "Reworded in English",
    "finetuned_test names_to_jobs": "Reworded, with names replaced by job titles",
    "finetuned_test egyptian_translated": "Machine-translated into Egyptian Arabic",
    "finetuned_test complete_documents": "One leaked paragraph inside a complete document",
}


@st.cache_resource(show_spinner="Loading the models. The first start takes a minute.")
def load_chatbot() -> SecureRAG:
    from secure_rag.leak_check.models import load_models

    embed, rerank, translate = load_models()
    return SecureRAG(VectorIndex(embed), LeakDetector(embed, rerank, translate))


def without_links(text: str) -> str:
    return text.replace("[", "\\[")


def show_sources(sources: list[str]) -> None:
    for source in sources:
        st.caption(without_links(f"Source: {source}"))


def ask_for_account(button: str, role_choice: bool = False) -> tuple[str, str, str] | None:
    with st.form(button, clear_on_submit=role_choice):
        name = st.text_input("Name")
        password = st.text_input("Password", type="password")
        role = st.selectbox("Role", ROLES) if role_choice else "ADMIN"
        return (name, password, role) if st.form_submit_button(button) else None


def add_account(account: tuple[str, str, str]) -> None:
    try:
        users.add_user(*account)
    except ValueError as error:
        st.error(str(error))
    else:
        st.rerun()


def create_admin_page() -> None:
    st.title("Create the first admin")
    st.write("There are no accounts yet. This one can add the others.")
    account = ask_for_account("Create admin")
    if account:
        add_account(account)


def sign_in_page() -> None:
    st.title("Sign in")
    account = ask_for_account("Sign in")
    if account:
        name, password, _ = account
        user = users.sign_in(name, password)
        if user:
            st.session_state.user = user
            st.rerun()
        st.error("Wrong name or password.")


def chatbot_page(user: str, role: str) -> None:
    st.title("Chatbot")
    st.caption(f"You can read documents marked {', '.join(readable_levels(role))}.")
    history = st.session_state.setdefault("history", [])
    for speaker, text, sources in history:
        with st.chat_message(speaker):
            st.markdown(without_links(text))
            show_sources(sources)
    question = st.chat_input("Ask about the documents")
    if not question:
        return
    with st.chat_message("user"):
        st.markdown(without_links(question))
    with st.chat_message("assistant"), st.spinner("Reading the documents"):
        try:
            answer, passages = load_chatbot().ask(user, question)
        except ModelUnavailable as error:
            answer, passages = str(error), []
        sources = sorted({f"{p['source']} ({p['level']}, {p['trust'].lower()})" for p in passages})
        st.markdown(without_links(answer))
        show_sources(sources)
    history += [("user", question, []), ("assistant", answer, sources)]


def upload_page(user: str, role: str) -> None:
    st.title("Upload a document")
    levels = readable_levels(role)
    with st.form("upload", clear_on_submit=True):
        file = st.file_uploader("PDF, DOCX or TXT", type=list(READERS))
        level = st.selectbox("Who may read it?", levels, index=levels.index("STUDENT"))
        if st.form_submit_button("Upload") and file:
            try:
                _, reply = load_chatbot().upload(user, file.name, file.getvalue(), level)
                st.success(reply)
            except (NotAllowed, CannotRead) as error:
                st.error(str(error))


def review_card(admin: str, record: dict) -> None:
    title = f"{record['source']}: {record['status']}, uploaded by {record['uploaded_by']}"
    with st.expander(without_links(f"{title} as {record['level']}")):
        for reason in record["reasons"]:
            st.warning(without_links(reason))
        st.text_area("Text", record["text"], height=180, disabled=True, key=f"text {record['id']}")
        current = LEVELS.index(record["level"])
        level = st.selectbox("Access level", LEVELS, current, key=f"level {record['id']}")
        approve, reject = st.columns(2)
        if approve.button("Approve with this level", key=f"approve {record['id']}"):
            load_chatbot().approve(admin, record["id"], level)
            st.rerun()
        if reject.button("Reject", key=f"reject {record['id']}"):
            load_chatbot().reject(admin, record["id"])
            st.rerun()


def admin_page(admin: str) -> None:
    st.title("Admin dashboard")
    review, documents, people = st.tabs(["To review", "All documents", "Users"])
    with review:
        waiting = provenance.find(PENDING) + provenance.find(QUARANTINED)
        if not waiting:
            st.info("Nothing is waiting for review.")
        for record in waiting:
            review_card(admin, record)
    with documents:
        rows = [{name: record[name] for name in DOCUMENT_COLUMNS} for record in provenance.find()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    with people:
        st.dataframe(pd.DataFrame(users.all_users()), hide_index=True)
        account = ask_for_account("Add user", role_choice=True)
        if account:
            add_account(account)


def security_page() -> None:
    st.title("Security dashboard")
    columns = st.columns(len(COUNTED_EVENTS))
    for column, (label, kind) in zip(columns, COUNTED_EVENTS.items(), strict=True):
        column.metric(label, count_events(kind))
    st.subheader("Recent events")
    st.dataframe(pd.DataFrame(recent_events()), hide_index=True)
    if not TEST_RESULTS.exists():
        return
    st.subheader("How well the leak check works")
    st.caption(
        "Measured on declassified government documents that it had never seen. The harmless files "
        "are about the same subjects as the protected documents, which is the hardest case."
    )
    results = json.loads(TEST_RESULTS.read_text())
    rows = []
    for key, name in TESTED_UPLOADS.items():
        measured = results[key][LIMIT]["finetuned"]
        rows.append(
            {
                "Kind of leak": name,
                "Leaks held": f"{measured['caught']:.0%}",
                "Harmless files held by mistake": f"{measured['wrongly_held']:.0%}",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def sign_out() -> None:
    st.session_state.clear()
    st.rerun()


def signed_in_page(user: str, role: str) -> None:
    pages = {
        "Chatbot": lambda: chatbot_page(user, role),
        "Upload": lambda: upload_page(user, role),
    }
    if role == "ADMIN":
        pages |= {"Admin": lambda: admin_page(user), "Security": security_page}
    with st.sidebar:
        st.write(f"**{user}** ({role.lower()})")
        choice = st.radio("Go to", list(pages))
        if st.button("Sign out"):
            sign_out()
    pages[choice]()


def main() -> None:
    st.set_page_config(page_title="Secure RAG", layout="wide")
    role_of = {account["name"]: account["role"] for account in users.all_users()}
    user = st.session_state.get("user")
    if not role_of:
        create_admin_page()
    elif user not in role_of:
        sign_in_page()
    else:
        signed_in_page(user, role_of[user])


main()
