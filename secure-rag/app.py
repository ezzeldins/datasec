import json

import pandas as pd
import streamlit as st

import config
from database import users
from database.models import events
from ingestion import provenance
from ingestion.document_loader import CannotRead
from rag.generation import ModelUnavailable
from security.access_control import NotAllowed, current_role, readable_levels

st.set_page_config(page_title="Secure RAG", page_icon="🔒", layout="wide")
MEASURED = {
    "sealed english": "Reworded in English",
    "sealed jobs_english": "Reworded, with names replaced by job titles",
    "sealed egyptian_in_english": "Machine-translated into Egyptian Arabic",
    "sealed whole_documents": "One leaked paragraph inside a complete document",
}


@st.cache_resource(show_spinner="Loading the models. The first start takes a minute.")
def service():
    from rag.embeddings import shared
    from rag.vector_store import VectorStore
    from security.leakage_detector import LeakageDetector
    from service import Service
    models = shared()
    return Service(VectorStore(models[0]), LeakageDetector(*models))


def first_run():
    st.title("Create the first admin")
    st.write("There are no accounts yet. This one can add the others.")
    with st.form("first"):
        name, password = st.text_input("Name"), st.text_input("Password (at least 8 characters)", type="password")
        if st.form_submit_button("Create admin"):
            try:
                users.add_user(name, password, "ADMIN")
                st.rerun()
            except ValueError as error:
                st.error(str(error))


def sign_in():
    st.title("Sign in")
    with st.form("sign in"):
        name, password = st.text_input("Name"), st.text_input("Password", type="password")
        if st.form_submit_button("Sign in"):
            user = users.sign_in(name, password)
            if user:
                st.session_state.user = user["name"]
                st.rerun()
            st.error("Wrong name or password.")


def plain(text):
    return text.replace("[", "\\[")


def chatbot(user, role):
    st.title("Chatbot")
    st.caption(f"You can read documents marked {', '.join(readable_levels(role))}.")
    history = st.session_state.setdefault("chat", [])
    question = st.chat_input("Ask about the documents")
    for who, text, sources in history:
        with st.chat_message(who):
            st.markdown(plain(text))
            for s in sources:
                st.caption(plain(f"Source: {s}"))
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"), st.spinner("Reading the documents"):
            try:
                answer, chunks = service().ask(user, question)
            except ModelUnavailable as error:
                answer, chunks = str(error), []
            sources = sorted({f"{c['source']} ({c['level']}, {c['trust'].lower()})" for c in chunks})
            st.markdown(plain(answer))
            for s in sources:
                st.caption(plain(f"Source: {s}"))
        history += [("user", question, []), ("assistant", answer, sources)]


def upload(user, role):
    st.title("Upload a document")
    with st.form("upload", clear_on_submit=True):
        file = st.file_uploader("PDF, DOCX or TXT", type=["pdf", "docx", "txt"])
        level = st.selectbox("Who may read it?", readable_levels(role), index=min(1, len(readable_levels(role)) - 1))
        if st.form_submit_button("Upload") and file:
            try:
                _, reply = service().upload(user, file.name, file.getvalue(), level)
                st.success(reply)
            except (NotAllowed, CannotRead) as error:
                st.error(str(error))


def admin(user):
    st.title("Admin dashboard")
    review, documents, people = st.tabs(["To review", "All documents", "Users"])
    with review:
        waiting = provenance.find(config.PENDING) + provenance.find(config.QUARANTINED)
        if not waiting:
            st.info("Nothing is waiting for review.")
        for d in waiting:
            with st.expander(plain(f"{d['source']}: {d['status']}, uploaded by {d['uploaded_by']} as {d['level']}")):
                for reason in d["reasons"]:
                    st.warning(plain(reason))
                st.text_area("Text", d["text"], height=180, disabled=True, key=f"text {d['id']}")
                level = st.selectbox("Access level", config.LEVELS, config.LEVELS.index(d["level"]), key=f"level {d['id']}")
                approve, reject = st.columns(2)
                if approve.button("Approve with this level", key=f"yes {d['id']}"):
                    service().review(user, d["id"], config.APPROVED, level)
                    st.rerun()
                if reject.button("Reject", key=f"no {d['id']}"):
                    service().review(user, d["id"], config.REJECTED)
                    st.rerun()
    with documents:
        rows = [{k: d[k] for k in ("source", "level", "status", "trust", "uploaded_by", "uploaded_at", "id")} for d in provenance.find()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    with people:
        st.dataframe(pd.DataFrame(users.all_users()), hide_index=True)
        with st.form("add user", clear_on_submit=True):
            name, password = st.text_input("Name"), st.text_input("Password (at least 8 characters)", type="password")
            new_role = st.selectbox("Role", users.ROLES)
            if st.form_submit_button("Add user"):
                try:
                    users.add_user(name, password, new_role)
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))
                except Exception:
                    st.error("That name is taken.")


def security():
    st.title("Security dashboard")
    log = events()
    count = lambda word: sum(e["kind"].startswith(word) for e in log)
    for column, (label, value) in zip(st.columns(4), {
            "Uploads approved": count("upload APPROVED"), "Held as possible leaks": count("upload PENDING"),
            "Quarantined for injection": count("upload QUARANTINED"), "Answers blocked": count("answer BLOCKED")}.items()):
        column.metric(label, value)
    st.subheader("Recent events")
    st.dataframe(pd.DataFrame([dict(e, detail=e["detail"][:300]) for e in log]), hide_index=True)
    if config.TEST_RESULTS.exists():
        st.subheader("How well the upload check works")
        st.caption("Measured on declassified government documents that it was not tuned on. The harmless files are about the same "
                   "subjects as the protected documents, which is the hardest case.")
        results = json.loads(config.TEST_RESULTS.read_text())
        rows = {name: results[k][config.THRESHOLD]["trained"] for k, name in MEASURED.items()}
        st.dataframe(pd.DataFrame([{"Kind of leak": name, "Leaks held": f"{r['caught']:.0%}",
                                    "Harmless files held by mistake": f"{r['wrongly_held']:.0%}"} for name, r in rows.items()]), hide_index=True)


def main():
    if not users.all_users():
        return first_run()
    user = st.session_state.get("user")
    if not user:
        return sign_in()
    try:
        role = current_role(user)
    except NotAllowed:
        st.session_state.clear()
        return st.rerun()
    pages = ["Chatbot", "Upload"] + (["Admin", "Security"] if role == "ADMIN" else [])
    with st.sidebar:
        st.write(f"**{user}** ({role.lower()})")
        page = st.radio("Go to", pages)
        if st.button("Sign out"):
            st.session_state.clear()
            st.rerun()
    if page == "Chatbot":
        chatbot(user, role)
    elif page == "Upload":
        upload(user, role)
    elif page == "Admin":
        admin(user)
    else:
        security()


main()
