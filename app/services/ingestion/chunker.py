from langchain_text_splitters import RecursiveCharacterTextSplitter
from ...core import settings
from .loader import load_pdf
from .cleaner import clean_text
from ...models import Chunk

def chunk_pages(pages : list [tuple[int , str]], source : str):
    """ split cleaned page texts into chunk objects with metadata"""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = settings.CHUNK_SIZE,
        chunk_overlap = settings.CHUNK_OVERLAP 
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


text = load_pdf("Tips Hindawi University Info.pdf")

cleaned_text = clean_text(text)

chunks = chunk_pages(cleaned_text , "malokty")

print(chunks[1:5])