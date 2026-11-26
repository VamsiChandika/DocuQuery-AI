from pydantic import BaseModel, Field
from typing import Optional
from gemini_config import llm


# Step 1: Define the expected output structure
class Student(BaseModel):
    name: str = Field(description="Student's full name")
    age: int = Field(description="Student's age")
    marks: Optional[int] = Field(
        default=None, description="Student's marks. Return null if not available.")

# Step 2: Connect Gemini with the Pydantic model
structured_llm = llm.with_structured_output(Student)


# Step 3: Send a prompt
response = structured_llm.invoke(
    """
    Extract student details:
    Kiran is 23 years old.

    His marks are not mentioned.
    If information is unavailable, return null.
    Do not guess or invent information.
    """
)

print(response)
print("Name:", response.name)
print("Age:", response.age)
print("Marks:", response.marks)