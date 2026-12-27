"""One command: download models, index the document, open the app."""
import os
import subprocess
import sys
import ollama
import config
import rag

if not os.path.exists(config.PDF_PATH):
    sys.exit(f"Put your PDF at {config.PDF_PATH}")
for model in (config.MODEL, config.EMBED_MODEL):
    print(f"Getting {model} (slow the first time)")
    ollama.pull(model)
rag.build_index()
subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py",
                "--browser.gatherUsageStats=false"])
