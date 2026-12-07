from app.services.ingestion.cleaner import clean_text


def test_removes_orphan_bullets():
    # Input shape matches what clean_text expects: list of (page_number, text)
    pages = [(1, "Faculty of Law\n• \n• \nFaculty of Arts")]
    result = clean_text(pages)
    assert "•" not in result[0][1]


def test_keeps_real_numbers():
    pages = [(1, "Undergraduate: $5,000 - $8,000")]
    result = clean_text(pages)
    assert "$5,000" in result[0][1]


def test_skips_empty_pages():
    pages = [(1, "   \n  "), (2, "Real content")]
    result = clean_text(pages)
    assert len(result) == 1
    assert result[0][0] == 2

def test_normalizes_ligatures():
    # \ufb01 and \ufb02 are the "fi" and "fl" ligature characters.
    # Escapes are used so an editor can't silently convert them to plain letters.
    pages = [(1, "signi\ufb01cant \ufb02exibility")]
    result = clean_text(pages)
    assert result[0][1] == "significant flexibility"


