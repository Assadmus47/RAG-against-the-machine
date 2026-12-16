from typing import List

from .chunker import chunk_document
from .index import BM25Index
from .loader import load_documents
from .models import Chunk

# Construire l'index
docs = load_documents("data/raw")
chunks: List[Chunk] = []
for doc in docs:
    chunks.extend(chunk_document(doc, 2000))

index = BM25Index()
index.build(chunks)

# Sauvegarder puis recharger
index.save("data/processed/index.pkl")
loaded = BM25Index.load("data/processed/index.pkl")

# Chercher dans l'index rechargé
for chunk, score in loaded.search("how to use lora", 5):
    print(f"{score:.2f}  {chunk.file_path}")