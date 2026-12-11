"""Counts a PDF's pages in the child process ``preview_render`` runs, so a
malformed PDF can't crash or exhaust the process that sent it. Imports only
pypdfium2, so the child starts fast."""

import pypdfium2


def page_count(content: bytes, _width: int) -> bytes:
    """A ``preview_render.Renderer``: the page count as ASCII digits."""
    pdf = pypdfium2.PdfDocument(content)
    try:
        return str(len(pdf)).encode()
    finally:
        pdf.close()
