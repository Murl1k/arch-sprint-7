from pydantic import BaseModel


class ChunkMetadata(BaseModel):
    chunk_id: str
    source: str
    title: str
    start: int
    end: int


class FoundChunk(BaseModel):
    chunk_id: str
    score: float


class Answer(BaseModel):
    text: str
    chunks: list[FoundChunk]
    dropped: list[str]
