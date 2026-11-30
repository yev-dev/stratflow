"""Document parsing and semantic retrieval using the shared embedding client."""

from .pdf import PDFHit, PDFProcessor, split_document_text

__all__ = ["PDFHit", "PDFProcessor", "split_document_text"]
