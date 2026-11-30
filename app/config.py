
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
    env_file=".env",
    extra="ignore",
    env_ignore_empty=True
)

    # Hugging Face Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embed_dim: int = 384

    # Groq LLM
    groq_api_key: str = ""
    groq_chat_model: str = "openai/gpt-oss-20b"

    # PostgreSQL
    database_url: str = ""

    # Local File Storage
    upload_dir: str = "uploaded_docs"
    max_upload_bytes: int = 10485760

    # Pinecone
    pinecone_api_key: str = ""
    pinecone_index_name: str = "medicalindex"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_ready_timeout: int = 180

    # Retrieval
    min_relevance: float = 0.25

    # Human-in-the-loop
    hitl_enabled: bool = True

    # Conversation Memory
    memory_turns: int = 6


@lru_cache
def settings() -> Settings:
    return Settings()
