import streamlit as st
from pdf_processor import extract_text_from_pdf
from text_splitter import split_text_into_chunks
from gemini_config import llm
from vector_store import create_vector_store
from rag_chain import generate_answer

# Page Configuration
st.set_page_config(
    page_title="DocuQuery AI",
    page_icon="📚",layout="wide")

# Application Title
st.title("📚 DocuQuery AI")

# Welcome Message
st.write("Welcome to DocuQuery AI - Your Intelligent Document Assistant!")

# Description
st.subheader("Ask Questions About Your Documents")

st.info("Upload a PDF document and start asking questions!")

# PDF Upload
uploaded_file = st.file_uploader("Upload your PDF document",type=["pdf"])


# Process Uploaded PDF

# Process Uploaded PDF
if uploaded_file is not None:
    st.success("PDF uploaded successfully!")
    # Extract PDF text
    extracted_text = extract_text_from_pdf(uploaded_file)
    # Split text into chunks
    chunks = split_text_into_chunks(extracted_text)
    st.write("Total Chunks:", len(chunks))
    # Create FAISS vector store
    if st.button("Process Document"):
        with st.spinner("Processing document..."):
            vector_store = create_vector_store(chunks)
            st.session_state.vector_store = vector_store
        st.success("Document processed successfully!")

# Question and Answer Section
if "vector_store" in st.session_state:
    st.subheader("Ask Questions About Your Document")
    question = st.text_input("Enter your question:")
    if st.button("Get Answer"):
        if question:
            with st.spinner("Generating answer..."):
                answer = generate_answer(
                    st.session_state.vector_store,question)
            st.subheader("Answer")
            st.write(answer)
        else:
            st.warning("Please enter a question.")


# Test Gemini Connection
if st.button("Test Gemini Connection"):
    st.write("Button clicked!")
    with st.spinner("Connecting to Gemini..."):
        try:
            response = llm.invoke("Say Hello in one sentence.",
                config={"timeout": 30})
            st.success("Gemini connected successfully!")
            st.write(response.content)
        except Exception as e:
            st.error(f"Gemini Error: {e}")