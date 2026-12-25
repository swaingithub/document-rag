import io
from datetime import date

import pytest
from docx import Document
from openpyxl import Workbook
from pypdf import PdfWriter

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
        app.extract_pages("data.xyz", b"not a real file")
    with pytest.raises(ValueError, match=r"\.xlsx"):
        app.extract_pages("data.xls", b"old excel")


def test_csv_rows_labelled_with_headers():
    data = "Name,Amount,Date\nAlice,500,2026-01-01\nBob,750,2026-01-02\n".encode()
    pages = app.extract_pages("sales.csv", data)
    assert pages[0][0] == 1
    assert "Columns: Name | Amount | Date" in pages[0][1]
    assert "Row 2: Name=Alice | Amount=500 | Date=2026-01-01" in pages[0][1]
    assert "Row 3: Name=Bob | Amount=750 | Date=2026-01-02" in pages[0][1]

    chunks = app.chunk_pages(pages, "sales.csv")
    assert chunks and all(c.filename == "sales.csv" and c.page == 1 for c in chunks)


def test_csv_semicolon_delimiter_and_duplicate_headers():
    data = "Item;Item;\nWidget;3;extra\n".encode()
    pages = app.extract_pages("stock.csv", data)
    assert "Columns: Item | Item_2 | Column3" in pages[0][1]
    assert "Row 2: Item=Widget | Item_2=3 | Column3=extra" in pages[0][1]


def test_tsv_extraction():
    pages = app.extract_pages("notes.tsv", b"Name\tAge\nAlice\t30\n")
    assert "Row 2: Name=Alice | Age=30" in pages[0][1]


def test_xlsx_sheets_dates_and_numbers():
    workbook = Workbook()
    sales = workbook.active
    sales.title = "Sales"
    sales.append(["Name", "Amount", "Date"])
    sales.append(["Alice", 500, date(2026, 1, 1)])
    prices = workbook.create_sheet("Prices")
    prices.append(["Item", "Price"])
    prices.append(["Widget", 19.99])
    buffer = io.BytesIO()
    workbook.save(buffer)

    pages = app.extract_pages("book.xlsx", buffer.getvalue())
    assert [number for number, _ in pages] == [1, 2]
    assert "Sheet: Sales | Rows 2-2" in pages[0][1]
    assert "Row 2: Name=Alice | Amount=500 | Date=2026-01-01" in pages[0][1]
    assert "Sheet: Prices | Rows 2-2" in pages[1][1]
    assert "Row 2: Item=Widget | Price=19.99" in pages[1][1]


def _blank_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(612, 792)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_scanned_pdf_without_ocr_deps(monkeypatch):
    monkeypatch.setattr(app, "_ocr_available", lambda: False)
    with pytest.raises(ValueError, match="OCR is not installed"):
        app.extract_pages("scan.pdf", _blank_pdf_bytes())


def test_mixed_pdf_scanned_page_gets_placeholder(monkeypatch):
    monkeypatch.setattr(app, "_ocr_available", lambda: False)
    pages = app._pdf_pages_with_ocr(b"", [(1, "real extracted text " * 5), (2, "")])
    assert pages[0][1].startswith("real extracted text")
    assert "requirements-ocr" in pages[1][1]


def test_image_without_ocr_deps(monkeypatch):
    monkeypatch.setattr(app, "_ocr_available", lambda: False)
    with pytest.raises(ValueError, match="Image OCR is not installed"):
        app.extract_pages("scan.png", b"not really a png")


def test_scanned_pdf_and_image_ocr():
    pymupdf = pytest.importorskip("pymupdf")
    pytest.importorskip("rapidocr_onnxruntime")
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")

    image = Image.new("RGB", (1000, 300), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 100), "Leave allowance is 25 days per year", fill="black")
    png_buffer = io.BytesIO()
    image.save(png_buffer, format="PNG")
    png_bytes = png_buffer.getvalue()

    image_pages = app.extract_pages("scan.png", png_bytes)
    assert "Leave" in image_pages[0][1]
    assert "25" in image_pages[0][1]

    doc = pymupdf.open()
    page = doc.new_page(width=1000, height=300)
    page.insert_image(pymupdf.Rect(0, 0, 1000, 300), stream=png_bytes)
    pdf_pages = app.extract_pages("scan.pdf", doc.tobytes())
    doc.close()
    assert "Leave" in pdf_pages[0][1]
    assert "25" in pdf_pages[0][1]
