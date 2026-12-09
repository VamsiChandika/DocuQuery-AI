from pdf_processor import extract_text_from_pdf

pdf_file = "rag_sample.pdf"

documents = extract_text_from_pdf(pdf_file)

print("Total documents:", len(documents))

print("\nFirst document content:")
print(documents[0].page_content)

print("\nFirst document metadata:")
print(documents[0].metadata)