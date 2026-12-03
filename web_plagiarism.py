import re
from urllib.parse import quote_plus

import requests
from bs4 import BeautifulSoup


def fetch_page(url: str) -> str:
    response = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    for element in soup(["script", "style", "nav", "header", "footer", "noscript"]):
        element.decompose()
    text = soup.get_text(" ", strip=True)
    return re.sub(r"\s+", " ", text)


def duckduckgo_search(query: str, max_results: int = 5):
    try:
        from duckduckgo_search import DDGS
    except ImportError as exc:
        raise RuntimeError("duckduckgo-search is not installed.") from exc

    with DDGS() as ddgs:
        return list(ddgs.text(query, max_results=max_results))


def web_check(text: str, max_results: int = 5):
    if not text or not text.strip():
        raise ValueError("Enter text to check.")

    try:
        from sentence_transformers import SentenceTransformer, util
    except ImportError as exc:
        raise RuntimeError("Install sentence-transformers before running this feature.") from exc

    model = SentenceTransformer("all-MiniLM-L6-v2")
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 15]
    if not sentences:
        raise ValueError("Could not find enough sentences to compare.")

    query = " ".join(sentences[:3])[:450]
    results = duckduckgo_search(query, max_results=max_results)

    source_embeddings = model.encode(sentences, normalize_embeddings=True)
    matches = []
    for result in results:
        url = result.get("href") or result.get("url")
        if not url:
            continue
        try:
            page_text = fetch_page(url)
            words = re.findall(r"[A-Za-z0-9]+", page_text.lower())
            ref_sentences = [page_text[i:i + 600] for i in range(0, len(page_text), 500)]
            ref_embeddings = model.encode(ref_sentences, normalize_embeddings=True)
            scores = util.cos_sim(source_embeddings, ref_embeddings).cpu().numpy()
            for i, row in enumerate(scores):
                j = int(row.argmax())
                score = float(row[j])
                if score >= 0.72:
                    matches.append([
                        sentences[i],
                        ref_sentences[j][:500],
                        round(score, 3),
                        url,
                    ])
        except Exception:
            continue

    if not matches:
        return "No strong web matches were found.", []
    return f"Found {len(matches)} strong candidate web matches.", matches
