import os

from groq import Groq

from app.core.config import MODEL, PROVIDER_ATTEMPTS, PROVIDER_TIMEOUT_SECONDS, lazy_resource


@lazy_resource
def get_client():
    return Groq(
        api_key=os.getenv("GROQ_API_KEY"),
        timeout=float(PROVIDER_TIMEOUT_SECONDS),
        max_retries=PROVIDER_ATTEMPTS - 1,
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
        response = get_client().chat.completions.create(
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
