"""Turns pasted text and uploaded files into plain text."""

from __future__ import annotations

import csv
import re
from pathlib import Path

FILE_TYPES = [".pdf", ".csv", ".xlsx", ".ofx", ".qfx", ".txt"]


def split(text: str) -> list[str]:
    """Separate documents with a line holding exactly three dashes. Longer rules belong to the document."""
    return [part.strip() for part in re.split(r"(?m)^[ \t]*---[ \t]*$", text or "") if part.strip()]


def _rows(rows) -> str:
    cells = ([str(cell).strip() for cell in row if cell is not None] for row in rows)
    return "\n".join(", ".join(filter(None, row)) for row in cells if any(row))


def _pdf(path: Path, password: str) -> str:
    import pdfplumber

    with pdfplumber.open(path, password=password) as pdf:
        return "\n".join(filter(None, (page.extract_text() for page in pdf.pages)))


def _excel(path: Path) -> str:
    import openpyxl

    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        return _rows(book.worksheets[0].iter_rows(values_only=True))
    finally:
        book.close()


def _ofx(text: str) -> str:
    def tag(block: str, *names: str) -> str:
        found = (re.search(rf"<{name}>([^<\r\n]*)", block, re.IGNORECASE) for name in names)
        return next((match[1].strip() for match in found if match and match[1].strip()), "")

    rows = []
    # Older files leave out the closing tags, so a transaction ends where the next one starts.
    for block in re.split(r"(?i)<STMTTRN>", text)[1:]:
        date = re.sub(r"^(\d{4})(\d{2})(\d{2}).*", r"\1-\2-\3", tag(block, "DTPOSTED", "DTTRAN"))
        about = " - ".join(filter(None, [tag(block, "NAME", "PAYEE"), tag(block, "MEMO", "TRNTYPE")]))
        rows.append([date, about, tag(block, "TRNAMT")])
    return _rows([["Date", "Description", "Amount"], *rows]) if rows else ""


def read_file(path: Path, password: str = "") -> list[str]:
    kind = path.suffix.lower()
    if kind == ".pdf":
        text = _pdf(path, password)
    elif kind == ".xlsx":
        text = _excel(path)
    else:
        text = path.read_bytes().decode("utf-8-sig", errors="replace")
        if kind == ".csv":
            text = _rows(csv.reader(text.splitlines()))
        elif kind in (".ofx", ".qfx"):
            text = _ofx(text)
        else:
            return split(text)
    return [text] if text.strip() else []


def _is_locked(error: Exception) -> bool:
    return "password" in f"{error!r} {error.__cause__!r} {error.__context__!r}".lower()


def read(pasted: str, files: list[str] | None = None, password: str = "") -> tuple[list[str], list[str]]:
    """Every document found, and what went wrong with the files that could not be read."""
    texts, problems = split(pasted), []
    for file in map(Path, files or []):
        try:
            found = read_file(file, password.strip())
        except Exception as error:  # A damaged file fails in as many ways as there are parsers.
            print(f"{file.name}: {error!r}")
            reason = "needs its password, or the one given is wrong" if _is_locked(error) else "could not be opened"
            problems.append(f"{file.name} {reason}.")
            continue
        if not found:
            problems.append(f"{file.name} has no text to read. A scanned page is a picture, not text.")
        texts.extend(found)
    return texts, problems
