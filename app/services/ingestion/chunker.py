from langchain_text_splitters import RecursiveCharacterTextSplitter
from .loader import load_pdf
from app.core.config import settings
from .cleaner import clean_text
from app.models import Chunk

def chunk_pages(pages : list [tuple[int , str]], source : str,settings =settings):
    """ split cleaned page texts into chunk objects with metadata"""

    setting = settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = setting.CHUNK_SIZE,
        chunk_overlap = setting.CHUNK_OVERLAP 
    )

    chunks = []

    for page_number , text in pages :
        for idx , piece in enumerate(splitter.split_text(text)):
            chunk_id = f"{source}_p{page_number}_c{idx}"

            chunks.append(
                Chunk(
                chunk_id=chunk_id,
                text=piece,
                source=source,
                page=page_number)
                )
    return chunks 

