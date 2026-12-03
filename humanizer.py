from llm import generate

AI_PHRASES = (
    "in conclusion", "delve", "it is important to note", "in today's",
    "as an ai", "tapestry", "leverage", "robust", "landscape",
)

INTENSITY_INSTRUCTIONS = {
    "Light": "Keep the structure close; make only a few wording changes.",
    "Medium": "Use varied sentence lengths, natural contractions, and conversational transitions.",
    "Strong": "Use varied sentence rhythms and a clear, accessible voice while preserving the original meaning.",
}


def humanize(text: str, intensity: str = "Medium") -> str:
    """Rewrite text for clarity and natural flow without adding facts."""
    if not text or not text.strip():
        raise ValueError("Enter text to humanize.")

    instruction = INTENSITY_INSTRUCTIONS.get(
        intensity, "Use natural, varied prose while preserving the original meaning."
    )
    prompt = f'''Rewrite this text for clarity and natural flow.
{instruction}
Preserve the original meaning, facts, names, and technical terms. Do not invent information or add notes.
Avoid clichés and formulaic phrases such as: {", ".join(AI_PHRASES)}.
Return only the rewritten text.

TEXT:
{text}'''
    return generate(prompt, temperature=0.8)
