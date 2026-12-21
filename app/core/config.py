from pydantic_settings import BaseSettings , SettingsConfigDict  # pyright: ignore[reportMissingImports]
from pydantic import SecretStr


class Settings(BaseSettings):
    # --- Secrets (no default: app must fail if missing) ---
    groq_api_key : SecretStr  
    chroma_dir: str = "database/chroma"    

    embedding_model : str = "BAAI/bge-small-en-v1.5"
    rerank_model : str = "BAAI/bge-reranker-v2-m3"
    groq_model: str = "llama-3.3-70b-versatile"
    #---- CHUNKING-----
    CHUNK_SIZE : int = 500  
    CHUNK_OVERLAP : int = 30

    # ------Retrieval------
    top_k : int = 3

    model_config = SettingsConfigDict(
        env_file = ".env",
        extra = "ignore"
    )

def settings():
    return Settings()
