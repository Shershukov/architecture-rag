import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "documents"

client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_collection(COLLECTION_NAME)

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

query = "Кто такой Бульбасавр?"
query_emb = model.encode([query], normalize_embeddings=True)[0].tolist()

results = collection.query(
    query_embeddings=[query_emb],
    n_results=2000,
    include=["documents", "metadatas", "distances"],
)

top_doc = results["documents"][0][0]
top_meta = results["metadatas"][0][0]
top_dist = results["distances"][0][0]

print("Самый релевантный документ:")
print(f"- doc_id={top_meta.get('doc_id')} title={top_meta.get('title')}")
print(f"- distance={top_dist:.4f}")
print(top_doc[:100])
