import uuid

import chromadb
from fastapi.testclient import TestClient

from app.core.container import Container
from app.main import create_app
from app.services.generation import NO_ANSWER
from app.storage.vector_store import ChromaStore

PAGES = [(1, "Tuition fees are listed here. " * 20), (2, "The campus has a library. " * 20)]


class FakeEmbedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, query):
        return [1.0, 0.0]


class FakeReranker:
    def score(self, query, texts):
        return [1.0 - i * 0.01 for i in range(len(texts))]   # keeps the incoming order


class FakeGenerator:
    def answer(self, question, context):
        return NO_ANSWER if not context.strip() else "fake answer [1]"


def make_client(monkeypatch) -> TestClient:
    # The upload route reads a real PDF; here we replace the PDF reader with fixed pages
    monkeypatch.setattr("app.services.ingestion.service.load_pdf", lambda path: PAGES)
    store = ChromaStore(chromadb.EphemeralClient(), collection_name=f"test_{uuid.uuid4().hex}")
    container = Container(FakeEmbedder(), FakeReranker(), FakeGenerator(), store)
    return TestClient(create_app(container))


def upload(client, name="doc.pdf"):
    return client.post("/documents", files={"file": (name, b"%PDF-fake", "application/pdf")})


def test_upload_then_list(monkeypatch):
    client = make_client(monkeypatch)
    response = upload(client)
    assert response.status_code == 201
    listed = list(client.get("/documents").json())
    assert len(listed)==1
    assert listed[0]["source"] == "doc.pdf"
    assert listed[0]["chunks"]== response.json()["chunks_added"]
    assert listed[0]["chunks"] > 0


def test_ask_before_any_upload_is_409(monkeypatch):
    client = make_client(monkeypatch)
    response = client.post("/ask", json={"question": "What are the fees?"})
    assert response.status_code == 409


def test_ask_after_upload_returns_answer_and_sources(monkeypatch):
    client = make_client(monkeypatch)
    upload(client)
    response = client.post("/ask", json={"question": "What are the fees?"})
    body = response.json()
    assert response.status_code == 200
    assert body["refused"] == False
    assert body["answer"] == "fake answer [1]"
    assert body["sources"]



def test_duplicate_upload_is_409(monkeypatch):
    client = make_client(monkeypatch)
    upload(client)
    sec = upload(client)
    assert sec.status_code == 409

def test_non_pdf_is_400(monkeypatch):
    client = make_client(monkeypatch)
    response = client.post("/documents",files={"file": ("notes.txt",b"Hello","text/plain")})
    response.status_code == 400


def test_delete_then_gone_then_404(monkeypatch):
    client = make_client(monkeypatch)
    upload(client)
    delet_response = client.delete("/documents/doc.pdf")
    assert delet_response.status_code == 204
    assert client.get("/documents").json()==[]
    assert client.delete("/documents/doc.pdf").status_code == 404

def test_too_short_question_is_422(monkeypatch):
    client = make_client(monkeypatch)
    upload(client)
    response = client.post("/ask",json={"question":"hi"})
    assert response.status_code == 422
    