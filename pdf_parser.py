# https://www.youtube.com/watch?v=it84XR6N4hk

import tika
from tika import parser
from langchain_text_splitters import CharacterTextSplitter
import chromadb
from pprint import pprint
import time

start_time = time.perf_counter()

text = parser.from_file("C:\\projects\\chromadb\\docs\\5g-new-radio-in-bullets.pdf")
# print(text['content'])
# print(type(text['content']))  # str

text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.create_documents([text['content']])

chroma_client = chromadb.PersistentClient(path="C:/projects/chromadb/chroma_store")
collection = chroma_client.get_or_create_collection(
    name="pdf_collection_2",
    )

documents = [chunk.page_content for chunk in chunks]
ids = [f"id_{i}" for i in range(len(documents))]
print(len(documents))
metadatas = []
for i, chunk in enumerate(chunks):
    metadatas.append({
        "source": "5g-new-radio-in-bullets.pdf",
        "path": "C:/projects/chromadb/docs/5g-new-radio-in-bullets.pdf",
        "chunk_id": i,
    })

print('******** Writing to DB start **********')
collection.add(
    documents=documents,
    ids=ids,
    metadatas=metadatas,
    )
print('******* Writing to DB end ************')

results = collection.query(
    # query_texts=["public transport fares by 7 per cent"],
    query_texts=["what is POU Session Establishment?",
                 "what is NZP CSI?"],
    n_results=3,
    # include=['documents', 'distances', 'metadatas', 'uris', 'data', 'embeddings'],
    include=['documents', 'distances', 'metadatas', 'uris', 'data'],
    )

# pprint(results) # detailed result
pprint(results['documents'])

end_time = time.perf_counter()
print(f"Script execution time: {end_time - start_time:.6f} seconds")