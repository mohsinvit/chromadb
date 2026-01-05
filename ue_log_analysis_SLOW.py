import time
from pathlib import Path

from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

LOG_FILE = r"C:\projects\chromadb\docs\ue_logs.txt"
CHROMA_DIR = "C:/projects/chromadb/chroma_store"
COLLECTION_NAME = "ue_logs_collection"

BUFFER_CHAR_LIMIT = 50_000     # When to chunk
BATCH_SIZE = 100               # When to write to DB

# --------------------------------------------------
# TIMER
# --------------------------------------------------

start_time = time.perf_counter()

# --------------------------------------------------
# TEXT SPLITTER
# --------------------------------------------------

splitter = CharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

# --------------------------------------------------
# CHROMA VECTOR STORE (DEFAULT EMBEDDINGS)
# --------------------------------------------------

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=CHROMA_DIR,
    embedding_function=None   # 🔹 Use Chroma default embeddings
)

# --------------------------------------------------
# STREAM + INGEST LOG FILE
# --------------------------------------------------

buffer = ""
documents_batch = []
chunk_counter = 0

print("******** Writing UE logs to Chroma ********")

with open(LOG_FILE, "r", encoding="utf-8", errors="ignore") as f:
    for line_number, line in enumerate(f, start=1):
        buffer += line

        # Chunk when buffer is large enough
        if len(buffer) >= BUFFER_CHAR_LIMIT:
            docs = splitter.create_documents([buffer])

            for doc in docs:
                doc.metadata = {
                    "source": Path(LOG_FILE).name,
                    "path": LOG_FILE,
                    "chunk_id": chunk_counter,
                    "line_hint": line_number
                }
                documents_batch.append(doc)
                chunk_counter += 1

            buffer = ""

        # Write batch to DB
        if len(documents_batch) >= BATCH_SIZE:
            vectorstore.add_documents(documents_batch)
            documents_batch.clear()

# --------------------------------------------------
# FINAL FLUSH (VERY IMPORTANT)
# --------------------------------------------------

if buffer:
    docs = splitter.create_documents([buffer])
    for doc in docs:
        doc.metadata = {
            "source": Path(LOG_FILE).name,
            "path": LOG_FILE,
            "chunk_id": chunk_counter
        }
        documents_batch.append(doc)
        chunk_counter += 1

if documents_batch:
    vectorstore.add_documents(documents_batch)
    documents_batch.clear()

print(f"******** Finished ingesting {chunk_counter} chunks ********")

# --------------------------------------------------
# CREATE RETRIEVER
# --------------------------------------------------

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# --------------------------------------------------
# QUERY (RAG RETRIEVAL STEP)
# --------------------------------------------------

query = "UE attach failure due to authentication rejection"

results = retriever.invoke(query)

print("\n===== RETRIEVAL RESULTS =====\n")

for i, doc in enumerate(results, 1):
    print(f"Result {i}")
    print("Metadata:", doc.metadata)
    print("Content (preview):")
    print(doc.page_content[:500])
    print("-" * 80)

# --------------------------------------------------
# TIMER END
# --------------------------------------------------

end_time = time.perf_counter()
print(f"\nScript execution time: {end_time - start_time:.2f} seconds")
