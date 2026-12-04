import pymupdf
import pytest

from rag_app.pdf_loader import load_pdf


def test_load_text_pdf_with_page_metadata(
    tmp_path,
):
    pdf_path = tmp_path / "guide.pdf"

    document = pymupdf.open()
    page = document.new_page()

    page.insert_text(
        (72, 30),
        "Repeated Header",
    )
    page.insert_text(
        (72, 150),
        "RAG keeps evidence traceable.",
    )
    page.insert_text(
        (72, 220),
        "Citations include page metadata.",
    )
    page.insert_text(
        (72, 820),
        "Page 1",
    )

    document.save(pdf_path)
    document.close()

    report = load_pdf(pdf_path)

    combined_text = " ".join(
        item["text"]
        for item in report["documents"]
    )

    assert report["page_count"] == 1
    assert report["document_count"] >= 1
    assert "RAG keeps evidence" in combined_text
    assert "Citations include page" in combined_text
    assert "Repeated Header" not in combined_text
    assert "Page 1" not in combined_text

    first = report["documents"][0]

    assert first["source_file"] == "guide.pdf"
    assert first["page_number"] == 1
    assert first["paragraph_index"] >= 1
    assert first["position"]


def test_reject_empty_or_scanned_pdf(
    tmp_path,
):
    pdf_path = tmp_path / "scan.pdf"

    document = pymupdf.open()
    document.new_page()
    document.save(pdf_path)
    document.close()

    with pytest.raises(
        ValueError,
        match="没有可提取的正文",
    ):
        load_pdf(pdf_path)


def test_reject_damaged_pdf(tmp_path):
    pdf_path = tmp_path / "broken.pdf"
    pdf_path.write_bytes(
        b"this is not a valid pdf"
    )

    with pytest.raises(
        ValueError,
        match="无法打开PDF",
    ):
        load_pdf(pdf_path)