# https://www.youtube.com/watch?v=Qs_y0lTJAp0

import os
import chromadb
from chromadb.utils import embedding_functions
from pprint import pprint

# -----------------------------
# Step 1: Force offline mode
# -----------------------------
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HOME"] = r"C:\Users\mohsi\.cache\huggingface"  # optional, just for Transformers cache

# -----------------------------
# Step 2: Define local embedding (optional -> chroma use default ONXX if embedding function is not specified.
# -----------------------------
embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=r"C:\projects\chromadb\all-MiniLM-L6-v2"  # cloned model path: git clone https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
)

# -----------------------------
# Step 3: Initialize Chroma
# -----------------------------
chroma_client = chromadb.Client()

# -----------------------------
# Step 4: Create collection with embedding function
# -----------------------------
collection = chroma_client.get_or_create_collection(
    name="my_collection",
    embedding_function=embedding_function
)

# -----------------------------
# Step 5: Add documents
# -----------------------------
collection.add(
    documents=[
        "This document is about XYZ",
        "This document is about ABC",
    ],
    ids=["id1", "id2"],
)

# -----------------------------
# Step 6: Query
# -----------------------------
results = collection.query(
    query_texts=["This document is about xyz"],
    n_results=2,
    # include=['documents', 'distances', 'embeddings', 'metadatas', 'uris', 'data'],
    include=['documents', 'distances', 'metadatas', 'uris', 'data']

)

pprint(results)