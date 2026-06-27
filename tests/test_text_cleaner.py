from src.text_cleaner import clean_text


def test_clean_text_removes_pdf_artifacts():
    raw = "This is hyphen-\nated text.\n\n\nNext   line."
    assert clean_text(raw) == "This is hyphenated text.\n\nNext line."
