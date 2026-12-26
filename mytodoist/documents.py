"""Validate private task documents without extracting archives or rendering uploads."""

import codecs
import unicodedata
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from django.core.exceptions import ValidationError


OFFICE_PARTS = {".docx": "word/document.xml", ".xlsx": "xl/workbook.xml", ".pptx": "ppt/presentation.xml"}
OFFICE_STREAMS = {".doc": ("WordDocument",), ".xls": ("Workbook", "Book"), ".ppt": ("PowerPoint Document",)}
EXTENSIONS = (".pdf", *OFFICE_PARTS, *OFFICE_STREAMS, ".csv", ".txt")


def _matches(upload, extension):
    header = upload.read(8)
    upload.seek(0)
    if extension == ".pdf":
        return header.startswith(b"%PDF-")
    if extension in OFFICE_PARTS:
        if not header.startswith(b"PK\x03\x04"):
            return False
        try:
            with ZipFile(upload) as archive:
                # Inspect the directory only. Never decompress an Office document.
                names = set(archive.namelist())
                return ("[Content_Types].xml" in names and OFFICE_PARTS[extension] in names
                        and not any(name.lower().endswith("vbaproject.bin") for name in names))
        except (BadZipFile, ValueError, NotImplementedError):
            return False
    if extension in OFFICE_STREAMS:
        if header != bytes.fromhex("D0CF11E0A1B11AE1"):
            return False
        content = upload.read()
        return any((name + "\0").encode("utf-16-le") in content for name in OFFICE_STREAMS[extension])

    encoding = "utf-16" if header.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8"
    decode = codecs.getincrementaldecoder(encoding)()
    try:
        while chunk := upload.read(65536):
            if "\0" in decode.decode(chunk):
                return False
        decode.decode(b"", final=True)
        return True
    except UnicodeDecodeError:
        return False


def document_name(upload):
    # Stored only for display and Content-Disposition, including for multipart requests
    # from clients that don't apply the browser picker restrictions.
    name = upload.name.strip()
    extension = Path(name).suffix.lower()
    if (not upload.size or len(name) > 255 or extension not in EXTENSIONS
            or any(c in "/\\:" or unicodedata.category(c) in {"Cc", "Cf"} for c in name)):
        raise ValidationError("Choose a nonempty PDF, Word, Excel, PowerPoint, CSV or TXT file with a valid name.")
    if not _matches(upload, extension):
        raise ValidationError(f"“{name}” doesn’t match its file type. Remove it or choose another file.")
    upload.seek(0)
    return name
