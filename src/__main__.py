import math

from collections import Counter
from typing import List

from .chunker import chunk_document
from .loader import load_documents
from .models import Chunk
from .tokenizer import tokenize

docs = load_documents("data/raw")

# Tous les chunks dans une seule liste
chunks: List[Chunk] = []
for doc in docs:
    chunks.extend(chunk_document(doc, 2000))

# TF : un Counter par chunk
term_freqs: List[Counter[str]] = [Counter(tokenize(c.text)) for c in chunks]

# DF : dans combien de chunks apparaît chaque mot
doc_freq: Counter[str] = Counter()
for tf in term_freqs:
    doc_freq.update(tf.keys())

print("ss",doc_freq["lora"], doc_freq["self"], doc_freq["the"])

# Recherche simple : les chunks qui contiennent un mot
word = "lora"
found: List[int] = []
for i, tf in enumerate(term_freqs):
    if tf[word] > 0:
        found.append(i)

print(f"'{word}' : {len(found)} chunks")
for i in found[:5]:
    print(chunks[i].file_path, term_freqs[i][word])

doc_lens: List[int] = [sum(tf.values()) for tf in term_freqs]
avg_len: float = sum(doc_lens) / len(doc_lens)
print(avg_len)

def bm25_score(query_tokens: List[str], i: int) -> float:
    k1 = 1.5   # plafond de la répétition
    b = 0.75   # force de la pénalité de longueur
    N = len(chunks)
    score = 0.0

    for word in query_tokens:
        # Idée 2 : rareté du mot (IDF)
        df = doc_freq[word]
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
        
        tf = term_freqs[i][word]
        length_norm = 1 - b + b * doc_lens[i] / avg_len
        points = idf * (tf * (k1 + 1)) / (tf + k1 * length_norm)
        score += points
    
    return score

query = tokenize("how to use lora")
scores = [bm25_score(query, i) for i in range(len(chunks))]
top = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:5]

for i in top:
    print(f"{scores[i]:.2f}  {chunks[i].file_path}")