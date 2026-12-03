from functools import lru_cache


@lru_cache(maxsize=1)
def _get_detector():
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError(
            "Transformers is not installed. Run: pip install -r requirements.txt"
        ) from exc

    return pipeline(
        "text-classification",
        model="openai-community/roberta-base-openai-detector",
    )


def ai_probability(text: str) -> float:
    """Estimate AI-generated likelihood across 500-character windows (0–100)."""
    if not text or not text.strip():
        return 0.0

    detector = _get_detector()
    scores = []
    for start in range(0, len(text), 500):
        chunk = text[start:start + 500]
        if not chunk.strip():
            continue
        try:
            result = detector(chunk[:1000])[0]
            label = str(result["label"]).strip().lower()
            confidence = float(result["score"])
            if label in {"label_1", "1", "fake", "machine"}:
                scores.append(confidence)
            else:
                scores.append(1.0 - confidence)
        except Exception:
            continue

    return round(sum(scores) / len(scores) * 100.0, 1) if scores else 0.0


def detect_ai(text: str) -> dict[str, str]:
    """Return AI and human likelihoods for the Gradio UI."""
    score = ai_probability(text)
    return {
        "AI-generated likelihood": f"{score:.1f}%",
        "Human-written likelihood": f"{100.0 - score:.1f}%",
    }
