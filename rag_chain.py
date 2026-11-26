from gemini_config import llm
from vector_store import search_similar_chunks

def generate_answer(vector_store, question):
    
    # Retrieve relevant chunks from FAISS
    relevant_chunks = search_similar_chunks(
        vector_store, question)
    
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