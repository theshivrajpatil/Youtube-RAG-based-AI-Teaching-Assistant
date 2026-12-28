"""Offline retrieval evaluation for the YouTube RAG pipeline.

Uses a sample lecture transcript (sample_transcript.txt) and golden questions
(golden_questions.json). Each question has an expected phrase; a retrieved
chunk is relevant if it contains that phrase. Compares chunk sizes and k.
Embeddings: sentence-transformers/all-MiniLM-L6-v2 via fastembed (offline
benchmark; the app itself uses Ollama nomic-embed-text + FAISS).
"""
import json, re
import numpy as np
from fastembed import TextEmbedding

def chunk_text(text, size, overlap):
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks

def main():
    text = open("sample_transcript.txt").read()
    golden = json.load(open("golden_questions.json"))
    model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
    q_emb = np.array(list(model.embed([g["question"] for g in golden])))
    q_emb /= np.linalg.norm(q_emb, axis=1, keepdims=True)
    results = []
    for size in (500, 1000, 1500):
        overlap = int(size * 0.2)
        chunks = chunk_text(text, size, overlap)
        c_emb = np.array(list(model.embed(chunks)))
        c_emb /= np.linalg.norm(c_emb, axis=1, keepdims=True)
        sims = q_emb @ c_emb.T
        for k in (3, 5):
            recalls, precisions, rrs = [], [], []
            for i, g in enumerate(golden):
                top = np.argsort(-sims[i])[:k]
                relevant = [g["expected_phrase"].lower() in chunks[j].lower() for j in top]
                recalls.append(1.0 if any(relevant) else 0.0)
                precisions.append(sum(relevant) / k)
                rr = 0.0
                for rank, rel in enumerate(relevant, 1):
                    if rel:
                        rr = 1.0 / rank; break
                rrs.append(rr)
            row = {"chunk_size": size, "overlap": overlap, "chunks": len(chunks), "k": k,
                   "recall_at_k": round(float(np.mean(recalls)), 4),
                   "precision_at_k": round(float(np.mean(precisions)), 4),
                   "mrr": round(float(np.mean(rrs)), 4)}
            results.append(row); print(row)
    json.dump({"questions": len(golden), "transcript_chars": len(text), "results": results},
              open("retrieval_evaluation_results.json", "w"), indent=2)

if __name__ == "__main__":
    main()
