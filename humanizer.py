import math
from llm import ask_llm, split_chunks
from detector import ai_probability

HUMANIZE_SYSTEM = (
    "You rewrite AI-generated text so it reads like a real human wrote it. "
    "Apply these techniques:\n"
    "1. Vary sentence length dramatically — mix short punchy sentences with longer ones.\n"
    "2. Use contractions (don't, it's, can't, I'm).\n"
    "3. Replace formulaic AI connectors (furthermore, moreover, in conclusion, "
    "delve, utilize, leverage, seamless) with plain words.\n"
    "4. Add natural flow: mild hedging, occasional asides, direct address.\n"
    "5. Never invent facts. Never add explanations or notes.\n"
    "Output ONLY the rewritten text."
)

AI_TELLS = {
    "furthermore": "also", "moreover": "and", "in conclusion": "so",
    "delve into": "look at", "delve": "look", "utilize": "use",
    "leverage": "use", "seamless": "smooth", "pivotal": "key",
    "myriad": "many", "in order to": "to", "it is important to note that": "",
    "facilitate": "help", "commence": "start", "endeavor": "try",
    "a testament to": "proof of", "underscore": "show",
}

def strip_ai_tells(text: str) -> str:
    low = text
    for tell, replacement in AI_TELLS.items():
        low = low.replace(tell, replacement).replace(tell.capitalize(), replacement.capitalize())
    return low

def perplexity(text: str) -> float:
    if not text:
        return 0.0
    words = text.split()
    if len(words) < 5:
        return 0.0
    unique_ratio = len(set(w.lower() for w in words)) / len(words)
    sentences = [s for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    lengths = [len(s.split()) for s in sentences]
    mean = sum(lengths) / len(lengths)
    variance = sum((l - mean) ** 2 for l in lengths) / max(len(lengths), 1)
    burstiness = math.sqrt(variance) / max(mean, 1)
    return round(unique_ratio * 40 + burstiness * 60, 1)

def humanize(text: str, rounds: int = 2) -> tuple[str, dict]:
    """Rewrite text to sound human; return (result, scores)."""
    chunks = split_chunks(text)
    result = "\n\n".join(chunks)
    for _ in range(rounds):
        chunks = split_chunks(result)
        rewritten = [ask_llm(HUMANIZE_SYSTEM, chunk, temperature=0.9) for chunk in chunks]
        result = strip_ai_tells("\n\n".join(rewritten))
    scores = {
        "ai_score_before": ai_probability(text),
        "ai_score_after": ai_probability(result),
    }
    return result, scores
