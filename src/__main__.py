from .chunker import split_by_size
from .loader import load_documents

docs = load_documents("data/raw")
total = 0
for doc in docs:
    for c in split_by_size(doc, 0, len(doc.content), 2000):
        assert len(c.text) <= 2000
        assert doc.content[c.first_character_index:c.last_character_index] == c.text
        total += 1
print(f"{len(docs)} documents, {total} chunks, all OK")