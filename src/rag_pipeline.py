from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions

def setup_vector_store(docs):
    chroma_client = chromadb.Client()
    sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model=sentence_model)

    collection = chroma_client.create_collection(name="building_docs", embedding_function=ef)
    for idx, doc in enumerate(docs):
        collection.add(documents=[doc], ids=[str(idx)])
    return collection

def retrieve_answer(query, collection):
    results = collection.query(query_texts=[query], n_results=2)
    return results['documents']

if __name__ == "__main__":
    docs = open("data/maintenance_manual.txt").read().split("\n\n")
    docs += open("data/building_specifications.txt").read().split("\n\n")
    collection = setup_vector_store(docs)
    print(retrieve_answer("What to do when AC stops working?", collection))
