from pdf_processor import extract_text_from_pdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from gemini_config import embeddings

# Load PDF
documents = extract_text_from_pdf("rag_sample.pdf")

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

# Generate embeddings
texts = [chunk.page_content for chunk in chunks]

vectors = embeddings.embed_documents(texts)

print("Total chunks:", len(chunks))
print("Total vectors:", len(vectors))
print("First vector dimensions:", len(vectors[0]))
print("First vector sample:", vectors[0][:5])