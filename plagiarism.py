import re
from pathlib import Path
from typing import Iterable, List, Tuple

import fitz

try:
    import docx
except ImportError:
    docx = None


def read_document(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        with fitz.open(path) as pdf:
            return "\n".join(page.get_text() for page in pdf)
    if suffix == ".docx":
        if docx is None:
            raise RuntimeError("python-docx is required for DOCX files.")
        document = docx.Document(path)
        return "\n".join(p.text for p in document.paragraphs)
    if suffix in {".txt", ".md", ".csv"}:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    raise ValueError(f"Unsupported file type: {suffix}")


def split_sentences(text: str) -> List[str]:
    pieces = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    return [re.sub(r"\s+", " ", p).strip() for p in pieces if len(p.strip()) > 15]


def five_gram_matches(text: str, reference: str) -> List[str]:
    words = re.findall(r"[A-Za-z0-9]+", text.lower())
    ref_words = re.findall(r"[A-Za-z0-9]+", reference.lower())
    ref_set = {tuple(ref_words[i:i + 5]) for i in range(len(ref_words) - 4)}
    matches = set()
    for i in range(len(words) - 4):
        gram = tuple(words[i:i + 5])
        if gram in ref_set:
            matches.add(" ".join(gram))
    return sorted(matches)


def check_plagiarism(text: str, document_paths: Iterable[str]):
    if not text or not text.strip():
        raise ValueError("Enter text to check.")

    references = []
    names = []
    for path in document_paths:
        if path:
            names.append(Path(path).name)
            references.append(read_document(path))

    if not references:
        raise ValueError("Upload at least one reference document.")

    try:
        from sentence_transformers import SentenceTransformer, util
    except ImportError as exc:
        raise RuntimeError("Install sentence-transformers before running this feature.") from exc

    model = SentenceTransformer("all-MiniLM-L6-v2")
    source_sentences = split_sentences(text)
    if not source_sentences:
        raise ValueError("Could not find enough sentences to compare.")

    source_embeddings = model.encode(source_sentences, normalize_embeddings=True)
    rows = []
    highest_scores = {}

    for name, reference in zip(names, references):
        ref_sentences = split_sentences(reference)
        if not ref_sentences:
            continue
        ref_embeddings = model.encode(ref_sentences, normalize_embeddings=True)
        similarities = util.cos_sim(source_embeddings, ref_embeddings).cpu().numpy()

        exact = five_gram_matches(text, reference)
        for i, score_row in enumerate(similarities):
            j = int(score_row.argmax())
            score = float(score_row[j])
            highest_scores[name] = max(highest_scores.get(name, 0.0), score)
            if score >= 0.72:
                rows.append([source_sentences[i], ref_sentences[j], round(score, 3), name])

    overall = max(highest_scores.values(), default=0.0)
    exact_count = sum(len(five_gram_matches(text, ref)) for ref in references)
    summary = (
        f"Highest cosine similarity: {overall:.1%}\n"
        f"Exact 5-word gram matches: {exact_count}\n"
        f"Reference documents: {', '.join(names)}"
    )
    return summary, rows
