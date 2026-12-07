import re
import logging
import unicodedata
logger = logging.getLogger(__name__)

def clean_text(pages: list[tuple[int, str | None]]) -> list[tuple[int, str]]:
    """Remove extraction noise while preserving content."""
    cleaned_pages = []

    for page_number ,text in pages:
        text = text or ""
        text = unicodedata.normalize("NFKC", text)
        lines=[]

        for line in text.splitlines():
            # Remove lines containing only bullet characters or whitespace
            if re.fullmatch(r"[\s•●▪◦‣∙·*-]*", line):
                continue

            # Remove lines containing only a page number
            if re.fullmatch(r"\s*\d+\s*", line):
                continue

            # Remove trailing whitespace
            lines.append(line.rstrip())

        # Collapse repeated blank lines to one
        cleaned_text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()

        if not cleaned_text:
        # Skip empty pages, but leave a trace so we know it happened
            logger.warning("Page %d is empty after cleaning, skipping it", page_number)
            continue
        cleaned_pages.append((page_number, cleaned_text))
        

    return cleaned_pages

from app.core import settings
from app.services.ingestion.loader import load_pdf
from pathlib import Path

# pdf_path = Path("database/rag-lewis-2020.pdf")

# pages = clean_text(load_pdf(pdf_path))

# print("number of pages: ",len(pages))
# print("=====================================")
# print("content:", pages[7])

