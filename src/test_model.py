import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {
            "role": "user",
            "content": """
            Solve the following mathematical problem.

            Find the remainder when 2^10 is divided by 7.

            Explain your mathematical reasoning and give
            your final answer clearly.
            """
        }
    ],
    temperature=0,
    max_tokens=10000,
    extra_body={
        "reasoning": {
            "effort": "high"
        }
    }
)

message = response.choices[0].message

print("\n===== RESPONSE FIELDS =====")
print(message.model_dump().keys())

print("\n===== REASONING =====")
print(getattr(message, "reasoning", None))

print("\n===== FINAL ANSWER =====")
print(message.content)

print("\n===== TOKEN USAGE =====")
print(response.usage)


