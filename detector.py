from transformers import pipeline

_detector = pipeline("text-classification",
                     model="openai-community/roberta-base-openai-detector")

def ai_probability(text: str) -> float:
    """
    Return estimated probability (0-100) that text is AI-generated.
    Label mapping for roberta-base-openai-detector:
    LABEL_0 = real (human), LABEL_1 = fake (AI).
    """
    if not text.strip():
        return 0.0
    window = 500
    chunks = [text[i:i + window] for i in range(0, len(text), window)]
    scores = []
    for chunk in chunks:
        try:
            result = _detector(chunk[:1000])[0]
            label, conf = result["label"], result["score"]
            if label in ("LABEL_1", "1", "fake", "machine", "Fake"):
                scores.append(conf)
            else:
                scores.append(1 - conf)
        except Exception:
            continue
    return round(sum(scores) / len(scores) * 100, 1) if scores else 0.0
