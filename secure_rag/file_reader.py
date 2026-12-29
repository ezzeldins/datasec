import io
import re

from docx import Document
from pypdf import PdfReader

from secure_rag.config import MAX_UPLOAD_MB

FEWEST_WORDS = 3


class CannotRead(Exception):
    pass


def read_pdf(raw: bytes) -> str:
    pages = PdfReader(io.BytesIO(raw)).pages
    return "\n\n".join(page.extract_text() or "" for page in pages)


def read_docx(raw: bytes) -> str:
    document = Document(io.BytesIO(raw))
    cells = [cell.text for table in document.tables for row in table.rows for cell in row.cells]
    return "\n\n".join([*(paragraph.text for paragraph in document.paragraphs), *cells])


def read_txt(raw: bytes) -> str:
    return raw.decode("utf-8-sig")


READERS = {"pdf": read_pdf, "docx": read_docx, "txt": read_txt}


def read(name: str, raw: bytes) -> str:
    if len(raw) > MAX_UPLOAD_MB * 1_000_000:
        raise CannotRead(f"The file is larger than {MAX_UPLOAD_MB} MB.")
    reader = READERS.get(name.lower().rsplit(".", 1)[-1])
    if reader is None:
        raise CannotRead("Only PDF, DOCX and TXT files can be uploaded.")
    try:
        text = reader(raw)
    except Exception as error:
        raise CannotRead(f"The file could not be read ({type(error).__name__}).") from error
    paragraphs = [re.sub(r"\s+", " ", part).strip() for part in re.split(r"\n\s*\n", text)]
    text = "\n".join(paragraph for paragraph in paragraphs if paragraph)
    if len(text.split()) < FEWEST_WORDS:
        raise CannotRead("The file has no readable text. A scanned PDF needs text recognition.")
    return text
