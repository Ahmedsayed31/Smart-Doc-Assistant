"""Ingestion service: PDF -> clean -> chunk -> embed -> store."""
import logging
from pathlib import Path

from app.services.ingestion.chunker import chunk_pages
from app.services.ingestion.cleaner import clean_text
from app.services.ingestion.loader import load_pdf
from app.storage.vector_store import ChromaStore

logger = logging.getLogger(__name__)


class DuplicateDocumentError(Exception):
    """A document with this name is already stored."""


class EmptyDocumentError(Exception):
    """No text could be extracted (for example a scanned PDF)."""


class IngestionService :
    def __init__(self,embedder,store:ChromaStore):
        self.embedder = embedder
        self.store = store

    def ingest_pdf(self,path:Path)-> int:
        return self.ingest_pages(load_pdf(path=path),source=path.name)
    
    def ingest_pages(self,pages : list[tuple[int,str]],source : str) -> int:
        """Process already-loaded pages. Returns the number of chunks stored."""
        if self.store.has_source(source):
            raise DuplicateDocumentError(source)

        chunks = chunk_pages(pages=clean_text(pages),source=source)

        if not chunks:
            raise EmptyDocumentError(source)
        
        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        self.store.add_chunks(chunks=chunks,embeddings=embeddings)
        logger.info("Ingested %s: %d chunks", source, len(chunks))
        return len(chunks)
        