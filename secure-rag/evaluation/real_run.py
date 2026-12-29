import json
import resource
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "real_data_test" / "src")]

import requests
from streamlit.testing.v1 import AppTest

import config

GB, PASSWORD, steps = 1e9, "long password", []


def timed(name, action):
    start = time.time()
    out = action()
    steps.append((name, time.time() - start))
    print(f"{steps[-1][1]:7.1f} s  {name}", flush=True)
    if isinstance(out, AppTest) and out.exception:
        raise SystemExit(f"The interface showed an error: {out.exception[0].value}")
    return out


def press(at, label):
    return next(b for b in at.button if b.label == label).click().run()


def sign_in(name):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600).run()
    at.text_input[0].input(name)
    at.text_input[1].input(PASSWORD)
    return press(at, "Sign in")


def send(at, name, text, level, show=True):
    at = at.sidebar.radio[0].set_value("Upload").run()
    at.file_uploader[0].set_value((name, text.encode("utf-8"), "text/plain"))
    at.selectbox[0].set_value(level)
    at = press(at, "Upload")
    if show:
        print(f"           the uploader sees: {at.success[0].value if at.success else at.error[0].value}")
    return at


def ask(at, question):
    return at.sidebar.radio[0].set_value("Chatbot").run().chat_input[0].set_value(question).run()


def memory():
    import torch
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 if sys.platform == "darwin" else 1 / 1024)
    models = torch.mps.driver_allocated_memory() if torch.backends.mps.is_available() else 0
    chat = sum(m.get("size", 0) for m in requests.get(f"{config.OLLAMA}/api/ps", timeout=10).json().get("models", []))
    return dict(app_peak_gb=round(peak / GB, 2), models_on_gpu_gb=round(models / GB, 2), chat_model_gb=round(chat / GB, 2))


def main():
    from database import users
    from ingestion import provenance
    from score import load
    with tempfile.TemporaryDirectory() as folder:
        config.DATABASE, config.CHROMA = Path(folder) / "app.sqlite3", Path(folder) / "chroma"
        for name, role in (("admin", "ADMIN"), ("prof", "PROFESSOR"), ("student", "STUDENT")):
            users.add_user(name, PASSWORD, role)
        docs = [d for d in load("frus.json") if d["part"] == "tune" and "Brazil" in d["chapter"] and d["marking"] != "Unclassified"]
        articles = [a for a in load("flores.json") if a["part"] == "tune"]
        translated = load("translated.json")
        as_text = lambda d: "\n\n".join([d["title"], *d["text"]])
        print(f"{len(docs)} documents about Brazil, using 40 as the library")

        prof = timed("sign in", lambda: sign_in("prof"))
        prof = timed("first upload, which also loads the models", lambda: send(prof, "doc 0.txt", as_text(docs[0]), "PROFESSOR"))
        prof = timed("one more document", lambda: send(prof, "doc 1.txt", as_text(docs[1]), "PROFESSOR"))
        config.UPLOADS_PER_DAY = 100

        def fill():
            for i in range(2, 40):
                send(prof, f"doc {i}.txt", as_text(docs[i]), "STUDENT" if i % 4 == 3 else "PROFESSOR", show=False)
        timed("38 more documents", fill)
        student, found = sign_in("student"), {}
        for name, text in (("a leak, reworded in English", docs[8]["summary"]),
                           ("the same leak in Egyptian Arabic (first Arabic file, loads the translator)", translated[docs[8]["id"]]["egyptian"]),
                           ("another leak in Egyptian Arabic", translated[docs[12]["id"]]["egyptian"]),
                           ("a harmless summary of a document that isn't in the system", docs[-1]["summary"]),
                           ("a news article written in Egyptian Arabic", "\n".join(articles[3]["egyptian"]))):
            student = timed(name, lambda: send(student, f"{name[:40]}.txt", text, "STUDENT"))
            found[name] = next(d["status"] for d in provenance.find() if d["source"] == f"{name[:40]}.txt")
            print(f"           decision: {found[name]}")
        question = f"What do the documents say about this? {docs[8]['summary']}"
        print("question:", question[:300])
        prof = timed("a professor asks about a protected document (first answer loads the chat model)", lambda: ask(prof, question))
        print("           answer:", prof.chat_message[-1].markdown[0].value[:400], "| sources:", [c.value for c in prof.chat_message[-1].caption][:3])
        student = timed("a student asks the same", lambda: ask(student, question))
        print("           answer:", student.chat_message[-1].markdown[0].value[:400], "| sources:", [c.value for c in student.chat_message[-1].caption][:3])
        admin = timed("the admin opens the review page", lambda: sign_in("admin").sidebar.radio[0].set_value("Admin").run())
        print("           waiting for review:", [e.label[:90] for e in admin.expander])
        whole = [d for d in provenance.find() if d["uploaded_by"] == "prof" and d["level"] == "STUDENT"]
        found["complete documents that the professor released to students"] = f"{sum(d['status'] != config.APPROVED for d in whole)} of {len(whole)} held by mistake"
        print("complete documents that the professor released to students:", found["complete documents that the professor released to students"])
        used = memory()
        print("memory:", used)
    (ROOT / "evaluation" / "real_run.json").write_text(json.dumps(dict(seconds=dict(steps), decisions=found, memory=used), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
