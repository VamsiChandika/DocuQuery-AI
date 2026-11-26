from langchain_core.tools import tool

@tool
def get_student_details(name: str, age: int):
    """Get student details using the student's name and age."""

    return {
        "name": name,
        "age": age,
        "status": "Student details retrieved successfully"
    }


from gemini_config import llm

# Connect the Python tool with Gemini
llm_with_tools = llm.bind_tools([get_student_details])

response = llm_with_tools.invoke(
    "Get student details for Rahul, age 22.")


from langchain_core.messages import ToolMessage, HumanMessage

# Extract the tool call
tool_call = response.tool_calls[0]

# Execute the Python function
tool_result = get_student_details.invoke(tool_call["args"])

# Send the original request, tool call and tool result
messages = [
    HumanMessage(content="Get student details for Rahul, age 22."),
    response,
    ToolMessage(
        content=str(tool_result),
        tool_call_id=tool_call["id"]
    )
]

# Get the final response from Gemini
final_response = llm.invoke(messages)

print("Final Gemini Response:")
print(final_response.text)