import glob, time
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

KNOWLEDGE_BASE_DIR = "knowledge_base"
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "documents"

start_all = time.perf_counter()
docs = []
for path in glob.glob(f"{KNOWLEDGE_BASE_DIR}/*.txt"):
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        content = f.read()
    title = p.stem
    docs.append({"path": str(p), "title": title, "text": content})
print("Файлы прочитаны. Документ для проверки: ")
print(docs[1])

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", " ", ""],
)
chunks = []
for doc_id, doc in enumerate(docs):
    if len(doc["text"]) <= 500:
        doc_chunks = [doc["text"]]
    else:
        doc_chunks = text_splitter.split_text(doc["text"])
    for i, ch in enumerate(doc_chunks):
        chunk_id = f"{doc_id}-{i}"
        chunks.append(
            {
                "id": chunk_id,
                "text": ch,
                "metadata": {
                    "doc_id": doc_id,
                    "chunk_index": i,
                    "path": doc["path"],
                    "title": doc["title"],
                },
            }
        )
print("Разделение на чанки произведено. Количество чанков", len(chunks))

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
texts = [c["text"] for c in chunks]
embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True,
)
print("Эмбеддинги созданы.")

client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection(name=COLLECTION_NAME,metadata={"hnsw:space": "cosine"},)

collection.add(
    ids=[c["id"] for c in chunks],
    embeddings=embeddings.tolist(),
    metadatas=[c["metadata"] for c in chunks],
    documents=[c["text"] for c in chunks],
)
end_all = time.perf_counter()
print(f"Завершено. Время выполнения: {end_all - start_all:.2f} сек")
