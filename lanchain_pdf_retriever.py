import time
from pprint import pprint

from tika import parser
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
# from langchain.schema import Document

# -------------------------------
# CONFIG
# -------------------------------

PDF_PATH = r"C:\projects\chromadb\docs\5g-new-radio-in-bullets.pdf"
CHROMA_DIR = "C:/projects/chromadb/chroma_store"
COLLECTION_NAME = "pdf_collection_chroma_default_1"

# -------------------------------
# START TIMER
# -------------------------------

start_time = time.perf_counter()

# -------------------------------
# 1. PARSE PDF
# -------------------------------

parsed = parser.from_file(PDF_PATH)
text = parsed["content"]

if not text:
    raise ValueError("No text extracted from PDF")

# -------------------------------
# 2. SPLIT TEXT INTO CHUNKS
# -------------------------------

splitter = CharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

documents = splitter.create_documents([text])

# Add metadata
for i, doc in enumerate(documents):
    doc.metadata = {
        "source": "5g-new-radio-in-bullets.pdf",
        "path": PDF_PATH,
        "chunk_id": i
    }

print(f"Total chunks: {len(documents)}")

# -------------------------------
# 3. CREATE / LOAD CHROMA VECTORSTORE
# -------------------------------

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=CHROMA_DIR,
    embedding_function=None  # DEFAULT Chroma embedding
)

# -------------------------------
# 4. ADD DOCUMENTS
# -------------------------------

print("******** Writing to DB start **********")

vectorstore.add_documents(documents)

print("******** Writing to DB end ************")

# -------------------------------
# 5. CREATE RETRIEVER
# -------------------------------

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

print(type(retriever))

# -------------------------------
# 6. QUERY
# -------------------------------

query = "What is PDU Session Establishment?"

results = retriever.invoke(query)

print("\n===== RETRIEVAL RESULTS =====\n")

for i, doc in enumerate(results, 1):
    print(f"Result {i}")
    print("Metadata:", doc.metadata)
    print("Content:\n", doc.page_content[:500])
    print("-" * 80)

# -------------------------------
# END TIMER
# -------------------------------

end_time = time.perf_counter()
print(f"\nScript execution time: {end_time - start_time:.2f} seconds")
