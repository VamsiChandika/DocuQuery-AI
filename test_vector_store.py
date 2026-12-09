from pdf_processor import extract_text_from_pdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from vector_store import create_vector_store,search_similar_chunks, hybrid_search

# Step 1: Load PDF
documents = extract_text_from_pdf("rag_sample.pdf")

# Step 2: Split PDF into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,chunk_overlap=50)

chunks = text_splitter.split_documents(documents)

# Step 3: Create FAISS vector store
vector_store = create_vector_store(chunks)

print("FAISS vector store created successfully!")

# Step 4: Search for relevant chunks
question = question = "What is MTV?"

# FAISS-only semantic search
faiss_results = search_similar_chunks(
    vector_store,
    question,
    source="rag_sample.pdf",
    page=0
)

# Hybrid Search (FAISS + BM25 + RRF)
hybrid_results = hybrid_search(
    vector_store,
    question,
    source="rag_sample.pdf",
    page=0
)

# Step 5: Display FAISS-only results
print("\n========== FAISS-ONLY RESULTS ==========")
if faiss_results:
    for i, doc in enumerate(faiss_results, start=1):
        print(f"\nResult {i}:")
        print(doc.page_content)
else:
    print("No chunks retrieved by FAISS.")


# Step 6: Display Hybrid Search results
print("\n========== HYBRID SEARCH RESULTS ==========")
if hybrid_results:
    for i, doc in enumerate(hybrid_results, start=1):
        print(f"\nResult {i}:")
        print(doc.page_content)
else:
    print("No chunks retrieved by Hybrid Search.")

    