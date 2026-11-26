from langchain_community.vectorstores import FAISS
from gemini_config import embeddings

def create_vector_store(chunks):
    vector_store = FAISS.from_texts(
        texts=chunks,embedding=embeddings)
    return vector_store

def search_similar_chunks(vector_store, question):
    results = vector_store.similarity_search(
        query=question,k=3)
    return results