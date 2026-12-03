from llm import generate


def paraphrase(text: str, tone: str = "Natural", strength: str = "Medium") -> str:
    if not text or not text.strip():
        raise ValueError("Enter text to paraphrase.")

    strength_instruction = {
        "Light": "Make only minor wording and structure changes.",
        "Medium": "Rephrase substantially while preserving every main idea.",
        "Strong": "Use significantly different wording and sentence structures.",
    }.get(strength, "Rephrase clearly while preserving every main idea.")

    prompt = f'''Paraphrase the text below in a {tone.lower()} tone.
{strength_instruction}
Preserve facts, names, numbers, and the original meaning. Do not add claims.
Return only the rewritten text.

TEXT:
{text}'''

    return generate(prompt, temperature=0.65)
