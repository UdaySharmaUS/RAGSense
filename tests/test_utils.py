from io import BytesIO

import pytest

from src.utils import ValidationError, file_sha256, sanitize_filename, sanitize_question, validate_pdf_upload


def test_sanitize_filename():
    assert sanitize_filename("my file?.pdf") == "my_file_.pdf"


def test_sanitize_question():
    assert sanitize_question("  What\n is\tthis?  ") == "What is this?"


def test_validate_pdf_upload_rejects_non_pdf():
    with pytest.raises(ValidationError):
        validate_pdf_upload("notes.txt", 100)


def test_file_sha256_preserves_position():
    file_obj = BytesIO(b"abc")
    file_obj.seek(1)
    digest = file_sha256(file_obj)
    assert digest == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert file_obj.tell() == 1
