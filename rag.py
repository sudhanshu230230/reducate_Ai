import math
import re
import time
from collections import Counter
import numpy as np
import ollama
from pypdf import PdfReader
import config

NOT_FOUND = "Not found in the document."
PROMPT = f"""Answer using only the passages below. Be brief.
If the passages do not contain the answer, reply exactly: {NOT_FOUND}"""


def chunk_pages(pages):
    """Split each page separately so every chunk has exactly one page number."""
    step = config.CHUNK_WORDS - config.OVERLAP_WORDS
    chunks = []
    for number, text in enumerate(pages, start=1):
        words = text.split()
        for start in range(0, len(words), step):
            chunks.append((number, " ".join(words[start:start + config.CHUNK_WORDS])))
            if start + config.CHUNK_WORDS >= len(words):
                break
    return chunks


def embed(texts):
    vectors = np.array(ollama.embed(model=config.EMBED_MODEL, input=texts)["embeddings"])
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def build_index():
    pages = [p.extract_text() or "" for p in PdfReader(config.PDF_PATH).pages]
    if len(pages) < 40:
        raise SystemExit(f"The document has {len(pages)} pages; the brief needs at least 40.")
    chunks = chunk_pages(pages)
    if not chunks:
        raise SystemExit("No text found. The PDF may be scanned images.")
    texts = [f"search_document: {t}" for _, t in chunks]
    vectors = np.vstack([embed(texts[i:i + 32]) for i in range(0, len(texts), 32)])
    np.savez(config.INDEX_PATH, vectors=vectors,
             pages=[p for p, _ in chunks], texts=[t for _, t in chunks])
    print(f"Indexed {len(pages)} pages into {len(chunks)} chunks.")


def keyword_scores(question, texts):
    """BM25: scores chunks higher when they share rarer words with the question."""
    docs = [Counter(re.findall(r"\w+", t.lower())) for t in texts]
    average = sum(sum(d.values()) for d in docs) / len(docs)
    scores = np.zeros(len(docs))
    for word in set(re.findall(r"\w+", question.lower())):
        found = sum(word in d for d in docs)
        idf = math.log(1 + (len(docs) - found + 0.5) / (found + 0.5))
        for i, d in enumerate(docs):
            length = sum(d.values()) / average
            scores[i] += idf * d[word] * 2.5 / (d[word] + 1.5 * (0.25 + 0.75 * length))
    return scores


def ranks(scores):
    """Position of each chunk when sorted from best (0) to worst."""
    return np.argsort(np.argsort(-scores, kind="stable"))


def retrieve(question):
    index = np.load(config.INDEX_PATH)
    scores = index["vectors"] @ embed([f"search_query: {question}"])[0]
    if config.RETRIEVAL == "hybrid":
        words = keyword_scores(question, [str(t) for t in index["texts"]])
        # reciprocal rank fusion: combine the two orderings
        scores = 1 / (60 + ranks(scores)) + 1 / (60 + ranks(words))
    best = np.argsort(-scores, kind="stable")[:config.TOP_K]
    return [(int(index["pages"][i]), str(index["texts"][i])) for i in best]


def answer(question):
    start = time.time()
    passages = retrieve(question)
    context = "\n\n".join(f"[PDF page {p}] {t}" for p, t in passages)
    reply = ollama.chat(
        model=config.MODEL,
        messages=[{"role": "system", "content": PROMPT},
                  {"role": "user", "content": f"{context}\n\nQuestion: {question}"}],
        think=False,
        options={"temperature": 0, "seed": 42, "num_ctx": 4096},
    )
    return reply["message"]["content"].strip(), passages, time.time() - start