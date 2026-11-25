from pathlib import Path
from pypdf import PdfReader

def load_pdf(path: Path):
    
    reader = PdfReader(path)

    pages = []

    for page_number , page in enumerate(reader.pages,start=1):
        """Return a list of (page_number, text) for each page."""
        text = page.extract_text()
        pages.append((page_number,text))

    return pages
