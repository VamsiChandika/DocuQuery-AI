from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

question = "What is Django MTV architecture?"

chunks = [
    "Python is a high-level programming language.",
    "Django follows the Model-Template-View architecture."
]

pairs = [
    [question, chunk]
    for chunk in chunks
]

scores = reranker.predict(pairs)

for chunk, score in zip(chunks, scores):
    print("\nChunk:", chunk)
    print("Relevance Score:", score)