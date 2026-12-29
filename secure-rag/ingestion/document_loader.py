import io
import re

import config


class CannotRead(Exception):
    pass


def read(name, raw):
    if len(raw) > config.MAX_UPLOAD_MB * 1_000_000:
        raise CannotRead(f"The file is larger than {config.MAX_UPLOAD_MB} MB.")
    kind = name.lower().rsplit(".", 1)[-1]
    try:
        if kind == "pdf":
            from pypdf import PdfReader
            text = "\n\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(raw)).pages)
        elif kind == "docx":
            from docx import Document
            doc = Document(io.BytesIO(raw))
            cells = [c.text for t in doc.tables for row in t.rows for c in row.cells]
            text = "\n\n".join([p.text for p in doc.paragraphs] + cells)
        elif kind == "txt":
            text = raw.decode("utf-8-sig")
        else:
            raise CannotRead("Only PDF, DOCX and TXT files can be uploaded.")
    except CannotRead:
        raise
    except Exception as error:
        raise CannotRead(f"The file could not be read ({type(error).__name__}).") from error
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    text = "\n".join(p for p in paragraphs if p)
    if len(text.split()) < 3:
        raise CannotRead("The file has no readable text. A scanned PDF needs text recognition first.")
    return text
