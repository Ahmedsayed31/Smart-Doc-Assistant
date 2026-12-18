import uuid

import chromadb
import pytest

from app.services.ingestion.service import (
    DuplicateDocumentError,
    EmptyDocumentError,
    IngestionService,
)
from app.storage.vector_store import ChromaStore


class ConstEmbedder:
    """Gives every text the same vector. Ingestion tests do not need real embeddings."""

    def embed_documents(self,text:list[str])->list[list[float]]:
        return [[1.0,0.0] for _ in text]


def make_service() -> tuple[IngestionService, ChromaStore]:
    store = ChromaStore(chromadb.EphemeralClient(), collection_name=f"test_{uuid.uuid4().hex}")
    return IngestionService(ConstEmbedder(),store) , store
PAGES = [(1, "Tuition fees are listed here. " * 20), (2, "The campus has a library. " * 20)]

def test_ingest_stores_chunks_and_lists_the_source():
    service , store = make_service()
    added = service.ingest_pages(pages=PAGES,source="doc.pdf")
    assert added > 0
    assert store.list_sources() == {"doc.pdf": added}

def test_same_document_twice_is_rejected():
    service, _ = make_service()
    service.ingest_pages(PAGES, source="doc.pdf")
    with pytest.raises(DuplicateDocumentError):
        service.ingest_pages(pages=PAGES,source="doc.pdf")


def test_document_without_text_is_rejected():
    service, _ = make_service()
    with pytest.raises(EmptyDocumentError):
        service.ingest_pages(pages=[([1,"   "])], source="empty.pdf")



