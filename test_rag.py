from vector_store import create_vector_store
from rag_chain import generate_answer

# Sample document chunks
chunks = [
    "Python is a high-level programming language.",
    "Django is a Python web framework used for web development.",
    "Django follows the Model Template View (MTV) architecture.",
    "Python supports object-oriented and functional programming."
]

# Create FAISS vector store
vector_store = create_vector_store(chunks)

# Ask a question
question = "What is Django?"

# Generate answer using RAG
answer = generate_answer(vector_store, question)

# Display the answer
print("Question:", question)
print("Answer:", answer)