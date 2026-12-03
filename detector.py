from functools import lru_cache


@lru_cache(maxsize=1)
def get_detector():
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Transformers is not installed. Run: pip install -r requirements.txt") from exc

    model_name = "openai-community/roberta-base-openai-detector"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    return tokenizer, model


def _is_ai_label(label, label_index: int) -> bool:
    label = str(label).strip().lower()
    return (
        label in {"label_1", "1"}
        or "fake" in label
        or "machine" in label
        or (not label and label_index == 1)
    )


def ai_probability(text: str) -> float:
    """Return the mean AI-generated likelihood across 500-character windows (0–100)."""
    if not text or not text.strip():
        return 0.0

    import torch

    tokenizer, model = get_detector()
    model.eval()
    scores = []
    id2label = getattr(model.config, "id2label", {}) or {}

    for start in range(0, len(text), 500):
        window = text[start:start + 500]
        if not window.strip():
            continue

        try:
            inputs = tokenizer(window, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                logits = model(**inputs).logits[0]
                probabilities = torch.softmax(logits, dim=-1)

            predicted_index = int(torch.argmax(probabilities).item())
            label = id2label.get(predicted_index, id2label.get(str(predicted_index), f"LABEL_{predicted_index}"))
            confidence = float(probabilities[predicted_index].item())
            window_ai_probability = (
                confidence if _is_ai_label(label, predicted_index) else 1.0 - confidence
            )
            scores.append(window_ai_probability)
        except Exception:
            # A malformed or otherwise failed window should not prevent scoring the rest.
            continue

    if not scores:
        return 0.0
    return round(sum(scores) / len(scores) * 100.0, 1)


def detect_ai(text: str):
    """Return AI and human likelihoods in the format used by the Gradio UI."""
    ai_score = ai_probability(text)
    return {
        "AI-generated likelihood": f"{ai_score:.1f}%",
        "Human-written likelihood": f"{100.0 - ai_score:.1f}%",
    }
