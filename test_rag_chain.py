from pdf_processor import extract_text_from_pdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from vector_store import create_vector_store
from rag_chain import generate_answer

# Load PDF
documents = extract_text_from_pdf("rag_sample.pdf")

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

# Create FAISS vector store
vector_store = create_vector_store(chunks)

# Ask a question
question = "Who is the Prime Minister of India?"

# Generate answer using RAG
answer = generate_answer(vector_store, question)

print("\nQuestion:", question)
print("\nGemini Answer:", answer)