import tika
from tika import parser
from langchain_text_splitters import CharacterTextSplitter
import chromadb
import time

start_time = time.perf_counter()
# Parse PDF
text = parser.from_file(r"C:\projects\chromadb\docs\5g-new-radio-in-bullets.pdf")
content = text["content"]

# Split text correctly
text_splitter = CharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=200
)

chunks = text_splitter.create_documents([content])  # FIXED
documents = [chunk.page_content for chunk in chunks]

print(f"Total chunks: {len(documents)}")

# Chroma persistent client
chroma_client = chromadb.PersistentClient(
    path="C:/projects/chromadb/chroma_store"
)

collection = chroma_client.get_or_create_collection(
    name="pdf_collection_2"
)

# Batch insert (VERY IMPORTANT)
BATCH_SIZE = 128

for i in range(0, len(documents), BATCH_SIZE):
    batch_docs = documents[i:i + BATCH_SIZE]
    batch_ids = [f"id_{j}" for j in range(i, i + len(batch_docs))]

    collection.add(
        documents=batch_docs,
        ids=batch_ids
    )

    print(f"Inserted {i + len(batch_docs)} / {len(documents)}")

print("✅ Done indexing PDF")

results = collection.query(
    # query_texts=["public transport fares by 7 per cent"],
    query_texts=["what is POU Session Establishment?"],
    n_results=3,
    # include=['documents', 'distances', 'metadatas', 'uris', 'data', 'embeddings'],
    include=['documents', 'distances', 'metadatas', 'uris', 'data'],
    )

end_time = time.perf_counter()
print(f"Script execution time: {end_time - start_time:.6f} seconds")