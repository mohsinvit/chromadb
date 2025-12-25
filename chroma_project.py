# https://www.youtube.com/watch?v=Qs_y0lTJAp0

import polars as pl
import chromadb
from pprint import pprint

df = pl.read_csv("C:\projects\chromadb\kaggle_data\Articles.csv", encoding="ISO-8859-1").with_row_index()
print(df.head())
print(df.describe())

chroma_client = chromadb.PersistentClient(path="C:/projects/chromadb/chroma_store")

collection = chroma_client.get_or_create_collection(
    name="kallgle_data_set_news_articles",
)

documents = df['Article'].to_list()
ids = [f"id_{i}" for i in range(len(documents))]
metadatas = [
    {
        "date": date,
        "heading": heading,
        "type": news_type
    }
    for date, heading, news_type in zip(
        df["Date"].to_list(),
        df["Heading"].to_list(),
        df["NewsType"].to_list()
    )
]

collection.add(
    documents=documents,
    ids=ids,
    metadatas=metadatas

)

results = collection.query(
    # query_texts=["public transport fares by 7 per cent"],
    query_texts=["whats the deal with the price of petrol?"],
    n_results=3,
    # include=['documents', 'distances', 'metadatas', 'uris', 'data', 'embeddings'],
    include=['documents', 'distances', 'metadatas', 'uris', 'data'],

)

pprint(results)
print(collection.count())  # count of articles in chromadb collection


