"""Question-answering endpoint."""
from fastapi import APIRouter, Depends, HTTPException
import logging
from app.services.generation import GenerationError


from app.api.deps import get_container
from app.core.container import Container
from app.schemas.qa import AskRequest, AskResponse, to_source_ref

logger = logging.getLogger(__name__)
router = APIRouter(tags=["qa"])



@router.post("/ask",response_model=AskResponse)
def ask(request: AskRequest, container: Container = Depends(get_container)):
    if container.pipeline is None:
        raise HTTPException(status_code=409, detail="No documents uploaded yet")
        
    try :
        response = container.pipeline.ask(request.question)

    except GenerationError:
        logger.exception("LLM call failed")
        raise HTTPException(status_code=502,detail="the language model is unavailable, try again")


    return AskResponse(answer=response.answer,sources=[to_source_ref(r) for r in response.sources],refused=response.refused)