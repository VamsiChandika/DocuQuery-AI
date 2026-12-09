import os
import tempfile
from langchain_community.document_loaders import PyPDFLoader

def extract_text_from_pdf(pdf_file):
    # Handle Streamlit uploaded PDF
    if hasattr(pdf_file, "getvalue"):
        with tempfile.NamedTemporaryFile(
            suffix=".pdf", delete=False) as temp_file:
            temp_file.write(pdf_file.getvalue())
            temp_path = temp_file.name
        try:
            loader = PyPDFLoader(temp_path)
            documents = loader.load()
            return documents
        finally:
            os.remove(temp_path)
    # Handle normal PDF file paths
    loader = PyPDFLoader(pdf_file)
    documents = loader.load()
    return documents