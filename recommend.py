"""Instant lookup: python recommend.py "Toy Story"   (uses the saved taste vectors, no dataset needed)"""
import sys
import numpy as np

d = np.load("movie_vectors.npz")
vectors, titles, n_ratings = d["vectors"], d["titles"], d["n_ratings"]

query = " ".join(sys.argv[1:]) or input("Type a movie: ")
hits = [i for i, t in enumerate(titles) if query.lower() in t.lower()]
if not hits:
    raise SystemExit(f"No movie matches '{query}'")
best = max(hits, key=lambda i: n_ratings[i])          # most-rated match
scores = vectors @ vectors[best]
scores[best] = -np.inf
top = np.argsort(-scores)[:10]
print(f"\nBecause you liked: {titles[best]}\n")
for rank, j in enumerate(top, 1):
    print(f"{rank:2d}. {titles[j]}  (similarity {scores[j]:.2f})")