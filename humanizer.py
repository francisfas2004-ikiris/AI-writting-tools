from llm import generate

AI_PHRASES = (
    "in conclusion", "delve", "it is important to note", "in today's",
    "as an ai", "tapestry", "leverage", "robust", "landscape",
)


def humanize(text: str, intensity: str = "Medium") -> str:
    if not text or not text.strip():
        raise ValueError("Enter text to humanize.")

    instruction = {
        "Light": "Keep the structure close; remove only a few stiff expressions.",
        "Medium": "Use varied sentence lengths, natural contractions, and conversational transitions.",
        "Strong": "Write energetically with diverse sentence rhythms and an accessible voice.",
    }.get(intensity, "Use natural, varied prose.")

    prompt = f'''Improve this text so it reads as clear, natural human writing.
{text_instruction if False else instruction}
Preserve the original meaning and facts. Do not invent information.
Avoid clichés and formal AI phrases such as: {", ".join(AI_PHRASES)}.
Keep essential technical terms. Return only the rewritten text.

TEXT:
{text}'''

    return generate(prompt, temperature=0.8)
