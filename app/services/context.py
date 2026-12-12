"""Context builder: turns reranked chunks into the text block that goes into the prompt."""

from app.models.chunk import ScoredChunk

def build_context(
    results : list[ScoredChunk],
    max_chars: int = 4000,
    min_score :float=0.0
    )-> tuple[str,list[ScoredChunk]]:
    """Return (context_text, the results actually used) so sources can be shown later."""

    blocks:list[str] = []
    used :list[ScoredChunk] =[]
    total = 0

    for result in results:
        if result.score < min_score:
            continue
        number = len(blocks) + 1
        block = f"[{number}] (source: {result.chunk.source}, page {result.chunk.page})\n{result.chunk.text}"


        if total + len(block) > max_chars :
            break

        blocks.append(block)
        used.append(result)
        total +=len(block)

    return "\n\n".join(blocks), used