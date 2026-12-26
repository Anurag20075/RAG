# import os
# from dotenv import load_dotenv
# from groq import Groq

# load_dotenv()

# MODEL = "llama-3.1-8b-instant"

# client = Groq(
#     api_key=os.getenv("GROQ_API_KEY")
# )


# def generate_answer(prompt: str) -> str:
#     """
#     Generate an answer using Groq's Llama model.
#     """

#     try:
#         response = client.chat.completions.create(
#             model=MODEL,
#             messages=[
#                 {
#                     "role": "user",
#                     "content": prompt
#                 }
#             ],
#             temperature=0
#         )

#         return response.choices[0].message.content.strip()

#     except Exception as e:
#         raise Exception(f"LLM generation failed: {str(e)}")


import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL = "openai/gpt-oss-20b"

client = Groq(
    api_key=os.getenv("GROQ_API_KEY"),
    timeout=30.0,
    max_retries=2,
)


def generate_answer(prompt: str, *, system_prompt: str | None = None) -> str:
    """
    Generate an answer using Groq's GPT-OSS model.
    """

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0,
            reasoning_effort="low",
            include_reasoning=False
        )

        content = response.choices[0].message.content
        if not content or not content.strip():
            raise ValueError("Empty completion.")
        return content.strip()

    except Exception as e:
        raise RuntimeError("LLM generation failed.") from e
