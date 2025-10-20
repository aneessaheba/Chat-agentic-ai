import os
from functools import lru_cache

from pydantic import BaseModel, Field, ValidationError


class Settings(BaseModel):
    mongodb_uri: str = Field(default_factory=lambda: os.getenv("MONGODB_URI", "mongodb://localhost:27017"))
    mongodb_dbname: str = Field(default_factory=lambda: os.getenv("MONGODB_DBNAME", "ai_memory_db"))
    short_term_n: int = Field(default_factory=lambda: int(os.getenv("SHORT_TERM_N", 8)))
    summarize_every_user_msgs: int = Field(default_factory=lambda: int(os.getenv("SUMMARIZE_EVERY_USER_MSGS", 3)))
    top_k_episodes: int = Field(default_factory=lambda: int(os.getenv("TOP_K_EPISODES", 4)))
    chat_model: str = Field(default_factory=lambda: os.getenv("CHAT_MODEL", "phi3:mini"))
    embed_model: str = Field(default_factory=lambda: os.getenv("EMBED_MODEL", "nomic-embed-text"))
    ollama_host: str = Field(default_factory=lambda: os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    ollama_timeout: float = Field(default_factory=lambda: float(os.getenv("OLLAMA_TIMEOUT", 30.0)))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as exc:
        raise RuntimeError("Invalid configuration detected") from exc


settings: Settings = get_settings()

