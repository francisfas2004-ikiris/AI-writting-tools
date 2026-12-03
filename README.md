---
title: AI Writing Tools
emoji: ✍️
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
python_version: 3.11
---

# AI Writing Tools

A small Python 3.11+ Gradio application containing:

- A Groq-powered paraphraser
- A natural-language humanizer with an AI detector score
- Document plagiarism comparison
- Web plagiarism search
- A standalone AI-text detector

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\\Scripts\\activate
pip install -r requirements.txt
cp .env.example .env
```

Add your Groq key to `.env`:

```text
GROQ_API_KEY=your_key_here
```

Run:

```bash
python app.py
```

Open the local URL printed by Gradio.

## Features

- **Paraphraser:** uses `llama-3.3-70b-versatile` through the Groq API.
- **Humanizer:** rewrites for varied sentence lengths and natural phrasing, then runs the open-source detector where possible.
- **Document checker:** extracts TXT, MD, CSV, PDF, and DOCX text, and compares sentence embeddings using `all-MiniLM-L6-v2` plus exact 5-word grams.
- **Web checker:** searches with DuckDuckGo, fetches candidate pages, and compares extracted text.
- **Detector:** reports model probabilities from `openai-community/roberta-base-openai-detector`.

## Notes

Similarity is not proof of plagiarism. Detector output is probabilistic and should not be treated as definitive.
The first model runs may download several hundred megabytes of model data.

## Security

Never commit `.env`. Groq calls require an active API key and network access. For Hugging Face Spaces, add `GROQ_API_KEY` under the Space's Settings → Variables and secrets as a secret.
