"""Pydantic schemas for the question-answering endpoint."""
from pydantic import BaseModel, Field

from app.models.chunk import ScoredChunk

class AskRequest(BaseModel):
    question : str = Field(min_length=3,max_length=1000)

class SourceRef(BaseModel):
    source : str 
    page : int 
    chunk_id : str 
    score : float
    snippet : str

class AskResponse(BaseModel):
    answer : str 
    sources : list[SourceRef]
    refused : bool

def to_source_ref(result : ScoredChunk,snippet_chars : int =200) -> "SourceRef":
    """Convert our internal ScoredChunk into the public SourceRef schema."""
    return SourceRef(
        source=result.chunk.source,
        page=result.chunk.page,
        chunk_id=result.chunk.chunk_id,
        score=result.score,
        snippet=result.chunk.text[:snippet_chars]
    )

