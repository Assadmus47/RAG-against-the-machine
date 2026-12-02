from .chunker import chunk_document
from .loader import load_documents

docs = load_documents("data/raw")
total = 0
for doc in docs:
    for c in chunk_document(doc, 2000):
        assert len(c.text) <= 2000
        span = doc.content[c.first_character_index:c.last_character_index]
        assert span == c.text
        total += 1
print(f"{len(docs)} documents, {total} chunks, all OK")