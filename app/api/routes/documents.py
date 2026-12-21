from ast import Delete
from fileinput import filename
import re
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile

from app.api.deps import get_container
from app.core.container import Container
from app.schemas.document import DocumentInfo, UploadResponse
from app.services.ingestion.service import DuplicateDocumentError, EmptyDocumentError

router = APIRouter(prefix="/documents",tags=["documents"])

@router.post("",response_model=UploadResponse,status_code=201)
def upload_document(file : UploadFile ,container : Container = Depends(get_container)):
    filename = Path(file.filename,"").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400,detail="Only PDF files are supported")

    with tempfile.TemporaryDirectory() as tmp :
        path = Path(tmp) / filename
        path.write_bytes(file.file.read())

        try:
            added = container.ingestion.ingest_pdf(path)

        except DuplicateDocumentError:
            raise HTTPException(status_code=409 , detail=f"the document {filename} is already exist")
        
        except EmptyDocumentError:
            raise HTTPException(status_code=400 , detail=f"the {filename} has no extractable text")
        
    container.rebuild()
    return UploadResponse(
        source = filename,
        chunks_added = added
    )


@router.get("",response_model=list[DocumentInfo])
def list_documents(container : Container = Depends(get_container)):
    sources = container.store.list_sources()
    items = sorted(sources.items())
    return [DocumentInfo(source=s,chunks=c) for s ,c in items]
    


@router.delete("/{source}",status_code=204)
def delete_document(source:str , container : Container =Depends(get_container)):
    source = Path(source).name

    existing = container.store.list_sources()

    if source in existing:
        container.store.delete_source(source=source)
    else:
        raise HTTPException(status_code=404,detail=f"Document {source} is not found")
    
    container.rebuild()
    return None







    