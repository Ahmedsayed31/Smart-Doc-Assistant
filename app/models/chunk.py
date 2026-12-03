from dataclasses import dataclass



@dataclass(frozen=True)
class Chunk : 
    chunk_id : str
    text :str 
    source : str
    page : str 

@dataclass(frozen=True)
class ScoredChunk :
    chunk : Chunk
    score : float