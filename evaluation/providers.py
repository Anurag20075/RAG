"""Single-attempt SDK calls. The evaluation quota controller owns retries."""
from functools import cached_property
import os

from app.core.config import EMBEDDING_DIMENSION, EMBEDDING_MODEL, MODEL, PROVIDER_TIMEOUT_SECONDS
from .cache import valid


class Providers:
    @cached_property
    def gemini(self):
        from google import genai
        return genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                            http_options=genai.types.HttpOptions(
                                timeout=PROVIDER_TIMEOUT_SECONDS * 1000,
                                retry_options=genai.types.HttpRetryOptions(attempts=1)))

    @cached_property
    def groq(self):
        from groq import Groq
        return Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=0,
                    timeout=float(PROVIDER_TIMEOUT_SECONDS))

    def close(self):
        for client in vars(self).values():
            client.close()

    def embed(self, text):
        response = self.gemini.models.embed_content(
            model=EMBEDDING_MODEL, contents=text,
            config={"output_dimensionality": EMBEDDING_DIMENSION})
        if not response.embeddings or len(response.embeddings) != 1:
            raise ValueError("Missing embedding")
        vector = response.embeddings[0].values
        if not valid(vector):
            raise ValueError("Invalid vector")
        usage = getattr(response, "usage_metadata", None)
        return (vector, getattr(usage, "total_token_count", None),
                getattr(response.sdk_http_response, "headers", None) or {})

    def answer(self, system, prompt, output):
        raw = self.groq.chat.completions.with_raw_response.create(
            model=MODEL, messages=[{"role": "system", "content": system},
                                   {"role": "user", "content": prompt}],
            temperature=0, reasoning_effort="low", include_reasoning=False,
            max_completion_tokens=output)
        response = raw.parse()
        answer = response.choices[0].message.content
        if not answer or not answer.strip():
            raise ValueError("Empty completion")
        return answer.strip(), getattr(response.usage, "total_tokens", None), raw.headers
