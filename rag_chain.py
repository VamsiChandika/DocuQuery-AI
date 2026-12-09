from gemini_config import llm
from vector_store import hybrid_search
from reranker import rerank_chunks
from query_transformer import rewrite_query

def generate_answer(vector_store, question):
    
    # Step 1: Rewrite the user's question
    rewritten_question = rewrite_query(question)
    print("Original Query:", question)
    print("Rewritten Query:", rewritten_question)

    # Step 2: Retrieve chunks using Hybrid Search
    relevant_chunks = hybrid_search(vector_store, rewritten_question)

    # Step 3: Rerank the retrieved chunks
    relevant_chunks = rerank_chunks(question, relevant_chunks)
    
    # Combine retrieved chunks into context
    context = "\n\n".join(
        [chunk.page_content for chunk in relevant_chunks])
    
    # Create prompt for Gemini
    prompt = f"""Answer the question using only the following context.
    Context:{context}
    Question:{question}
    If the answer is not available in the context,
    say "The answer is not available in the document."
    """

    # Generate answer using Gemini
    response = llm.invoke(prompt)
    # Extract the actual text from Gemini's response
    if isinstance(response.content, list):
        answer = "\n".join(
            block["text"]
            for block in response.content
            if block.get("type") == "text")
    else:
        answer = response.content
    return answer