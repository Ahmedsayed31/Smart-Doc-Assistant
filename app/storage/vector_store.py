"""ChromaDB wrapper: the only file in the project that knows Chroma exists."""
import chromadb
from app.models.chunk import Chunk, ScoredChunk

class ChromaStore:
    def __init__(self,client : chromadb.ClientAPI, collection_name :str = "chunks"):
        # "cosine" tells Chroma to measure distance as 1 - cosine similarity
        self.collection = client.get_or_create_collection(  
            name = collection_name,
            metadata = {"hnsw:space":"cosine"}
        )
        
    def add_chunks(self,chunks:list[Chunk],embeddings:list[list[float]]) -> None :
        # We always pass embeddings ourselves, so Chroma never downloads a model.
        # The Chroma id is our chunk_id, the same id BM25 and RRF use.

        self.collection.add(
            ids = [c.chunk_id for c in chunks],
            embeddings = embeddings,
            documents = [c.text for c in chunks],
            metadatas =[{"source":c.source , "page":c.page} for c in chunks] 
        )
    
    def search(self,query_embedding:list[float],k:int)-> [ScoredChunk] :
        n = min(k,self.collection.count())
        if n == 0:
            return []
        
        res = self.collection.query(query_embeddings=[query_embedding],n_results = n)
        ids , docs = res["ids"][0],res["documents"][0]
        meta ,dists = res["metadatas"][0] , res["distances"][0]

        results=[]
        for ids,docs,meta,dists in zip(ids,docs,meta,dists):
            chunk = Chunk(chunk_id=ids,
            text=docs,
            source=meta["source"],
            page=meta["page"])

            score = 1 - dists
            results.append(ScoredChunk(chunk=chunk,score=score))
        return results

    def delet_source(self,source:str)-> None:
        self.collection.delete(where={"source":source})


        
    

