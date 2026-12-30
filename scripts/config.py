from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_")

    raw_dir: Path = ROOT / "data" / "raw"
    kb_dir: Path = ROOT / "knowledge_base"
    terms_map: Path = ROOT / "terms_map.json"
    malicious_dir: Path = ROOT / "malicious"
    index_dir: Path = ROOT / "faiss_index"
    log_file: Path = ROOT / "logs" / "bot.txt"
    embedding_model: str = "intfloat/multilingual-e5-base"
    llm_model: str = "Qwen/Qwen3.5-2B"
    top_k: int = Field(default=4, gt=0)
    min_score: float = Field(default=0.75, ge=0, le=1)


settings = Settings()
