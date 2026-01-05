import time
import chromadb
from chromadb.utils import embedding_functions
from tika import parser
from langchain_text_splitters import CharacterTextSplitter
from pprint import pprint

# -----------------------------
# Start timer
# -----------------------------
start_time = time.perf_counter()

# -----------------------------
# Parse PDF
# -----------------------------
pdf_path = r"C:\projects\chromadb\docs\5g-new-radio-in-bullets.pdf"

parsed = parser.from_file(pdf_path)
text = parsed["content"]

# -----------------------------
# Split into chunks
# -----------------------------
text_splitter = CharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.create_documents([text])

documents = [chunk.page_content for chunk in chunks]
ids = [f"id_{i}" for i in range(len(documents))]

metadatas = [
    {
        "source": "5g-new-radio-in-bullets.pdf",
        "path": pdf_path,
        "chunk_id": i,
    }
    for i in range(len(documents))
]

print(f"Total chunks: {len(documents)}")

# -----------------------------
# ChromaDB embedding function (LOCAL)
# -----------------------------
embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=r"C:\projects\chromadb\all-MiniLM-L6-v2"
)

# -----------------------------
# Persistent ChromaDB client
# -----------------------------
chroma_client = chromadb.PersistentClient(
    path="C:/projects/chromadb/chroma_store"
)

collection = chroma_client.get_or_create_collection(
    name="pdf_collection_3",
    embedding_function=embedding_function
)

# -----------------------------
# Write to ChromaDB
# -----------------------------
print("******** Writing to DB start **********")
collection.add(
    documents=documents,
    ids=ids,
    metadatas=metadatas
)
print("******** Writing to DB end ************")

# =====================================================
# RETRIEVER (PURE CHROMADB)
# =====================================================
def chroma_retriever(query: str, k: int = 3):
    """
    Simple retriever abstraction on top of ChromaDB
    """
    results = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )

    retrieved_docs = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved_docs.append({
            "content": doc,
            "metadata": meta,
            "distance": dist
        })

    return retrieved_docs

# -----------------------------
# Use retriever
# -----------------------------
query = "what is PDU Session Establishment?"

retrieved = chroma_retriever(query, k=3)

print("\n===== RETRIEVER RESULTS =====")
for i, r in enumerate(retrieved, 1):
    print(f"\nResult {i}")
    print("Distance:", r["distance"])
    print("Source:", r["metadata"]["source"])
    print("Chunk ID:", r["metadata"]["chunk_id"])
    print(r["content"][:500])

# -----------------------------
# End timer
# -----------------------------
end_time = time.perf_counter()
print(f"\nScript execution time: {end_time - start_time:.2f} seconds")