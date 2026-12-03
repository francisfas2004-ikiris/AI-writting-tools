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


def detect_ai(text: str):
    if not text or not text.strip():
        raise ValueError("Enter text to analyze.")

    try:
        import torch
        tokenizer, model = get_detector()
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        model.eval()
        with torch.no_grad():
            logits = model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)[0]
        ai_probability = float(probabilities[1].item())
        return {
            "AI-generated likelihood": f"{ai_probability:.1%}",
            "Human-written likelihood": f"{1 - ai_probability:.1%}",
        }
    except Exception as exc:
        raise RuntimeError(f"AI detector could not run: {exc}") from exc
