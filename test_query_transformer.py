from query_transformer import rewrite_query

question = "How does it work?"
topic = "Django software architecture (MTV)"
rewritten_question = rewrite_query(question,topic)
print("Original Query:", question)
print("Rewritten Query:", rewritten_question)
