
from gemini_config import llm


def rewrite_query(original_query,topic_context=""):
    prompt = f"""
    You are a query rewriting assistant for a document
    question-answering system.
    Rewrite the user's question into a clear search query.
    Topic context: {topic_context}
    Rules:
    1. Preserve the user's original intent and meaning.
    2. Do not change the topic or introduce a new topic.
    3. Do not answer the question.
    4. If the question is ambiguous, make only a minimal
    clarification without guessing.
    5. Return only the rewritten question.
    Original question: {original_query}
    """
    response = llm.invoke(prompt)
    if isinstance(response.content, list):
        rewritten_query = "\n".join(
            block["text"]
            for block in response.content
            if block.get("type") == "text")
    else:
        rewritten_query = response.content
    return rewritten_query.strip()
