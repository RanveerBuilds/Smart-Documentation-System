from openai import OpenAI
from dotenv import load_dotenv
import os

# Load .env
load_dotenv()

# Create OpenRouter client
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)


def generate_answer(query: str, context: str) -> str:
    """
    Generate an answer using the retrieved document context.
    """

    prompt = f"""
You are an AI documentation assistant.

Answer the user's question using ONLY the information
provided in the document context below.

If the answer is not available in the context, say:

"I could not find this information in the uploaded document."

Document Context:
{context}

User Question:
{query}

Answer:
"""

    response = client.chat.completions.create(
        model="openrouter/free",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful AI documentation assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_tokens=500
    )

    return response.choices[0].message.content