"""Settings. For Part B, change ONE value at a time and re-run the test."""
MODEL = "qwen3.5:2b"              # must stay under 4 billion parameters
EMBED_MODEL = "nomic-embed-text"
PDF_PATH = "data/document.pdf"
INDEX_PATH = "data/index.npz"
CHUNK_WORDS = 200
OVERLAP_WORDS = 40
TOP_K = 4
RETRIEVAL = "hybrid"              # "vector" was the baseline