from pdf_processor import extract_text_from_pdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load PDF
documents = extract_text_from_pdf("rag_sample.pdf")

# Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,chunk_overlap=50)

# Split documents into chunks
chunks = text_splitter.split_documents(documents)

print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i+1}:")
    print(chunk.page_content)
    print("Metadata:", chunk.metadata)