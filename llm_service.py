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
    api_key=os.getenv("GROQ_API_KEY")
)


def generate_answer(prompt: str) -> str:
    """
    Generate an answer using Groq's GPT-OSS model.
    """

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0,
            reasoning_effort="low",
            include_reasoning=False
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        raise Exception(f"LLM generation failed: {str(e)}")