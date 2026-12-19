import io

import pytest
from docx import Document

import app


def test_txt_extraction_and_chunk_metadata():
    data = ("word " * 1000).encode()
    pages = app.extract_pages("doc.txt", data)
    assert pages[0][0] == 1

    chunks = app.chunk_pages(pages, "doc.txt")
    assert chunks
    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))
    assert all(c.filename == "doc.txt" and c.page == 1 for c in chunks)
    assert all(len(c.text.split()) <= app.CHUNK_WORDS for c in chunks)


def test_docx_paragraphs_and_tables():
    doc = Document()
    doc.add_paragraph("Hello handbook")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Limit"
    table.rows[0].cells[1].text = "500"
    buffer = io.BytesIO()
    doc.save(buffer)

    pages = app.extract_pages("handbook.docx", buffer.getvalue())
    assert pages[0][0] == 1
    assert "Hello handbook" in pages[0][1]
    assert "Limit | 500" in pages[0][1]


def test_unsupported_suffix():
    with pytest.raises(ValueError):
        app.extract_pages("data.csv", b"a,b\n1,2")
