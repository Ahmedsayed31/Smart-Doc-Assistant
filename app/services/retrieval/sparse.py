import re

from rank_bm25 import BM25Okapi

from app.models import Chunk,ScoredChunk
from .base import Retriever


STOPWORDS = {"a", "an", "the", "is", "are", "do", "does", "it", "to", "how", "i", "what", "here"}


def tokenize(text: str) -> list[str]:
    """Lowercase the text and split it into word tokens.

    The SAME function must be used for chunks and for queries,
    otherwise words will never match each other.
    """
    tokens = re.findall(r"\w+", text.lower())
    return [word for word in tokens if word not in STOPWORDS]


class BM25Retriever(Retriever):
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        # BM25Okapi expects a list of token lists: one list per chunk
        tokenized = [tokenize(chunk.text) for chunk in chunks]
        self.index = BM25Okapi(tokenized)

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        # One score per chunk, in the same order as self.chunks
        scores = self.index.get_scores(tokenize(query))

        # Sort chunk positions (not the scores) from highest to lowest score
        top_indices = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True,
        )[:k]
        # Return the chunks with the highest scores
        # todo if score = 0 then dont return that that query is not related to the chunk
        # todo if score is not 0 then return the chunk with the highest score
        
        
        return [
            ScoredChunk(chunk=self.chunks[idx], score=float(scores[idx]))
            for idx in top_indices if scores[idx] > 0
        ]

