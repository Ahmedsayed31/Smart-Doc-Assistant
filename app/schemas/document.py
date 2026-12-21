"""Pydantic schemas for the documents endpoints."""

from pydantic import BaseModel

class DocumentInfo(BaseModel):
    source : str
    chunks : int

class UploadResponse(BaseModel):
    source : str
    chunks_added : int