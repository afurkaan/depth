"""Text of an uploaded file: PDF, Word (.docx) or plain text. Nothing is stored; the file stays in memory."""
import io
import os
import re
import zipfile
from xml.etree import ElementTree

MAX_BYTES = 20_000_000
MAX_CHARS = 100_000
WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "\u00ad": "", "\u00a0": " "}


class Unreadable(ValueError):
    """Its message is the key of the note on the page: type, size, locked, broken or empty."""


def plain(data):
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def pdf(data):
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise Unreadable("locked")
    out, size = [], 0
    for page in reader.pages:
        out.append(page.extract_text() or "")
        size += len(out[-1])
        if size > 2 * MAX_CHARS:
            break
    return join_lines(out)


def join_lines(pages):
    """A PDF has lines, not paragraphs: undo line breaks and hyphenation, drop page numbers."""
    text = ""
    for page in pages:
        page = "\n".join(line.strip() for line in page.splitlines() if not re.fullmatch(r"\s*\d{1,4}\s*", line)).strip()
        if page:
            text += ("" if not text else "\n\n" if re.search(r"[.!?:][\"')\]]*$", text) else "\n") + page
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    return re.sub(r"(?<!\n)\n(?!\n)", " ", text)


def docx(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if z.getinfo("word/document.xml").file_size > 100_000_000:
            raise Unreadable("size")
        root = ElementTree.fromstring(z.read("word/document.xml"))
    signs = {WORD + "tab": " ", WORD + "br": "\n", WORD + "cr": "\n", WORD + "noBreakHyphen": "-"}
    return "\n".join("".join(n.text or "" if n.tag == WORD + "t" else signs.get(n.tag, "") for n in p.iter())
                     for p in root.iter(WORD + "p"))


READERS = {".pdf": pdf, ".docx": docx, ".txt": plain, ".md": plain}


def read(name, data):
    reader = READERS.get(os.path.splitext(name.lower())[1])
    if reader is None:
        raise Unreadable("type")
    if len(data) > MAX_BYTES:
        raise Unreadable("size")
    try:
        text = reader(data)
    except Unreadable:
        raise
    except Exception as e:
        raise Unreadable("broken") from e
    text = re.sub("|".join(LIGATURES), lambda m: LIGATURES[m.group()], text.replace("\r\n", "\n").replace("\0", ""))
    text = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", text)).strip()
    if not re.search(r"\w", text):
        raise Unreadable("empty")
    return text[:MAX_CHARS]
