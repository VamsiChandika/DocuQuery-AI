from sentence_transformers import CrossEncoder

# Load the pretrained reranker model
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank_chunks(question, chunks):

    # Combine question with each retrieved chunk
    pairs = [
        [question, chunk.page_content]
        for chunk in chunks]

    # Calculate relevance scores
    scores = reranker.predict(pairs)

    # Combine chunks with their scores
    ranked_chunks = sorted(zip(chunks, scores),
        key=lambda item: item[1],reverse=True)

    # Return the top 3 relevant chunks
    return [chunk for chunk, score in ranked_chunks[:3]]