import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


@lru_cache(maxsize=1)
def get_client():
    """Create and cache a Groq client."""
    try:
        from groq import Groq
    except ImportError as exc:
        raise RuntimeError("Groq is not installed. Run: pip install -r requirements.txt") from exc

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it as an environment secret.")

    return Groq(api_key=api_key)


def generate(prompt: str, temperature: float = 0.7, max_tokens: int = 1200) -> str:
    """Generate text through Groq, with friendly errors."""
    if not prompt or not prompt.strip():
        raise ValueError("Please provide text.")

    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    client = get_client()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a precise writing assistant. Preserve meaning and facts."},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    text = response.choices[0].message.content
    if not text:
        raise RuntimeError("The language model returned no text.")
    return text.strip()
