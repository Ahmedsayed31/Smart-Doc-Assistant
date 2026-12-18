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

    def delete_source(self,source:str)-> None:
        self.collection.delete(where={"source":source})

    
    def has_source(self , source:str)-> bool :
        res = self.collection.get(where={"source":source},limit=1)
        return len(res["ids"])>0

    def list_sources(self) -> dict[str, int]:
        """Return {source: number_of_chunks} for every stored document."""
        res = self.collection.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for meta in res["metadatas"]:
            counts[meta["source"]] = counts.get(meta["source"], 0) + 1
        return counts
    
    def get_all_chunks(self) -> list[Chunk]:
        """Read every stored chunk back; used to rebuild the BM25 index."""
        res = self.collection.get(include=["documents","metadatas"])
        chunks=[]
        for chunk_id , text , meta in zip(res["ids"],res["documents"],res["metadatas"]):
            chunks.append(Chunk(
                chunk_id=chunk_id,
                text=text,
                source=meta["source"],
                page=meta["page"]
            ))
        return chunks




        
    

