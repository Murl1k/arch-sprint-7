import time

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import ROOT, settings
from index_store import get_embeddings
from schemas import ChunkMetadata

MIN_WORDS = 100
CHUNK_WORDS = 200
MAX_WORDS = 300


def words(text):
    return len(text.split())


def split(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_WORDS,
        chunk_overlap=0,
        length_function=words,
        separators=["\n\n", ". ", " "],
        keep_separator="end",
        add_start_index=True,
    )
    starts = [d.metadata["start_index"] for d in splitter.create_documents([text])]
    spans = list(zip(starts, starts[1:] + [len(text)]))
    merged = []
    for start, end in spans:
        if merged:
            prev = merged[-1][0]
            small = min(words(text[prev:start]), words(text[start:end])) < MIN_WORDS
            if small and words(text[prev:end]) <= MAX_WORDS:
                merged[-1] = (prev, end)
                continue
        merged.append((start, end))
    return merged


def load_chunks():
    chunks = []
    for path in sorted(settings.kb_dir.glob("*.md")) + sorted(settings.malicious_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].removeprefix("# ") if path.suffix == ".md" else path.stem
        for n, (start, end) in enumerate(split(text)):
            chunks.append(Document(
                page_content=text[start:end].strip(),
                metadata=ChunkMetadata(
                    chunk_id=f"{path.stem}-{n}",
                    source=str(path.relative_to(ROOT)),
                    title=title,
                    start=start,
                    end=end,
                ).model_dump(),
            ))
    return chunks


def main():
    chunks = load_chunks()
    embeddings = get_embeddings()
    started = time.perf_counter()
    vectors = embeddings.embed_documents([f"{c.metadata['title']}\n{c.page_content}" for c in chunks])
    index = FAISS.from_embeddings(
        list(zip([c.page_content for c in chunks], vectors)),
        embeddings,
        metadatas=[c.metadata for c in chunks],
        ids=[c.metadata["chunk_id"] for c in chunks],
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )
    index.save_local(str(settings.index_dir))
    elapsed = time.perf_counter() - started
    sizes = [words(c.page_content) for c in chunks]
    print(f"модель: {settings.embedding_model}, размер вектора: {index.index.d}")
    print(f"документов: {len({c.metadata['source'] for c in chunks})}, чанков: {index.index.ntotal}")
    print(f"слов в чанке: от {min(sizes)} до {max(sizes)}")
    print(f"время генерации: {elapsed:.1f} с")


if __name__ == "__main__":
    main()
