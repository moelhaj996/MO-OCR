"""Document ingestion: converts PDF or image files into page image chunks."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image


def load_image(source: bytes | str | Path) -> Image.Image:
    """Load an image from raw bytes or a file path."""
    if isinstance(source, str | Path):
        return Image.open(source).convert("RGB")
    return Image.open(io.BytesIO(source)).convert("RGB")


def pdf_to_images(pdf_bytes: bytes, dpi: int = 300) -> list[Image.Image]:
    """
    Convert PDF bytes into a list of PIL Images, one per page.

    Requires poppler to be installed (pdf2image dependency).
    """
    try:
        from pdf2image import convert_from_bytes

        pages: list[Image.Image] = list(convert_from_bytes(pdf_bytes, dpi=dpi))
        return pages
    except ImportError as exc:
        raise RuntimeError(
            "pdf2image is required for PDF processing. " "Install it with: pip install pdf2image"
        ) from exc


def process_upload(
    content: bytes,
    content_type: str,
    dpi: int = 300,
) -> list[Image.Image]:
    """
    Convert uploaded file bytes into a list of page images.

    Args:
        content: Raw file bytes.
        content_type: MIME type of the file.
        dpi: Resolution for PDF rasterization.

    Returns:
        A list of PIL Image objects (one per page / one for image files).
    """
    if content_type == "application/pdf":
        return pdf_to_images(content, dpi=dpi)

    img = load_image(content)
    return [img]
