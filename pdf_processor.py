from pathlib import Path
from typing import List, Dict

from pypdf import PdfReader


def extract_pdf_pages(pdf_path: str) -> List[Dict]:
    """
    Extract text from a PDF page by page.

    Returns:

    [
        {
            "text": "PDF text...",
            "page": 1,
            "source": "example.pdf"
        }
    ]
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(
            "The uploaded file must be a PDF."
        )

    reader = PdfReader(str(pdf_path))

    pages = []

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""

        text = text.strip()

        if text:
            pages.append(
                {
                    "text": text,
                    "page": page_number,
                    "source": pdf_path.name,
                }
            )

    return pages


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[str]:
    """
    Split text into overlapping chunks.

    chunk_size and chunk_overlap are measured
    approximately in words.
    """

    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError(
            "chunk_size must be greater than 0."
        )

    if chunk_overlap < 0:
        raise ValueError(
            "chunk_overlap cannot be negative."
        )

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size."
        )

    words = text.split()

    if not words:
        return []

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(
            words[start:end]
        ).strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(words):
            break

        start = end - chunk_overlap

    return chunks


def process_pdf(
    pdf_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Dict]:
    """
    Extract PDF text and split it into chunks.

    Page number and source filename are preserved
    so the application can display citations.
    """

    pages = extract_pdf_pages(pdf_path)

    if not pages:
        return []

    all_chunks = []

    chunk_id = 0

    for page in pages:

        page_chunks = chunk_text(
            page["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        for chunk in page_chunks:

            all_chunks.append(
                {
                    "id": (
                        f"{page['source']}_"
                        f"page_{page['page']}_"
                        f"chunk_{chunk_id}"
                    ),
                    "text": chunk,
                    "source": page["source"],
                    "page": page["page"],
                }
            )

            chunk_id += 1

    return all_chunks