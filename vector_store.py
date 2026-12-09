
from langchain_community.vectorstores import FAISS
from gemini_config import embeddings
from rank_bm25 import BM25Okapi
import re

def create_vector_store(chunks):
    # Create FAISS vector store
    vector_store = FAISS.from_documents(
        documents=chunks,embedding=embeddings)
    # Store original chunks for BM25
    vector_store.documents = chunks
    # Tokenize document chunks for BM25
    tokenized_chunks = [
        re.findall(r"\w+", chunk.page_content.lower())
        for chunk in chunks]
    # Create BM25 index
    vector_store.bm25 = BM25Okapi(tokenized_chunks)
    return vector_store

def search_similar_chunks(
    vector_store, question, source=None, page=None):
    metadata_filter = {}
    if source:
        metadata_filter["source"] = source
    if page is not None:
        metadata_filter["page"] = page
    results = vector_store.similarity_search(query=question,k=3,
        filter=metadata_filter if metadata_filter else None)
    return results

def search_keyword_chunks(
    vector_store, question, source=None, page=None):
    # Tokenize the question
    query_tokens = re.findall(
        r"\w+", question.lower())
    # Calculate BM25 scores
    scores = vector_store.bm25.get_scores(query_tokens)
    # Apply metadata filtering
    filtered_results = []
    for index, score in enumerate(scores):
        document = vector_store.documents[index]
        if source and document.metadata.get("source") != source:
            continue
        if page is not None and document.metadata.get("page") != page:
            continue
        filtered_results.append((document, score))
    # Sort by BM25 relevance score
    filtered_results.sort(
        key=lambda item: item[1],reverse=True)
    return [document for document, score in filtered_results[:3]]

def hybrid_search(
    vector_store, question, source=None, page=None):
    # Get semantic search results
    semantic_results = search_similar_chunks(
        vector_store, question, source, page)
    # Get keyword search results
    keyword_results = search_keyword_chunks(
        vector_store, question, source, page)
    # Reciprocal Rank Fusion
    scores = {}
    documents = {}
    k = 60
    for results in [semantic_results, keyword_results]:
        for rank, document in enumerate(results, start=1):
            doc_id = document.page_content
            scores[doc_id] = scores.get(doc_id, 0) + (
                1 / (k + rank))
            documents[doc_id] = document
    # Sort by combined RRF score
    ranked_results = sorted(
        documents.values(),
        key=lambda doc: scores[doc.page_content],
        reverse=True)
    return ranked_results[:3]
