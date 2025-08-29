# src/retrieval.py
import numpy as np
import faiss
import json, argparse
from pathlib import Path
from sentence_transformers import SentenceTransformer


def build_index(src_sentences_file, model_name, index_path):
    """
    Build FAISS retrieval index from preprocessed dataset.
    - Input: JSONL file with {"id": ..., "src_sentences": [...]}
    - Saves FAISS index + metadata (sentence text, mapping).
    """
    model = SentenceTransformer(model_name)

    sentences, meta = [], []
    with open(src_sentences_file, encoding="utf-8") as fin:
        for line in fin:
            row = json.loads(line)
            row_id = row.get("id")
            for sent_idx, s in enumerate(row.get("src_sentences", [])):
                global_idx = len(sentences)
                sentences.append(s)
                meta.append({
                    "row_id": row_id,
                    "sent_idx": sent_idx,
                    "global_idx": global_idx
                })

    # Encode and normalize embeddings
    embeddings = model.encode(sentences, show_progress_bar=True, convert_to_numpy=True)
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine similarity
    index.add(embeddings)

    # Save index + metadata
    Path(index_path).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, index_path)
    with open(index_path + ".meta.json", "w", encoding="utf-8") as f:
        json.dump({"sentences": sentences, "meta": meta}, f, ensure_ascii=False, indent=2)

    print(f"✅ Built index with {len(sentences)} sentences → {index_path}")


def query(index_path, query_texts, model_name, k=3):
    """
    Query FAISS index with SBERT embeddings.
    query_texts: list of claim strings
    Returns: list of results, one per query
    """
    model = SentenceTransformer(model_name)
    index = faiss.read_index(index_path)
    with open(index_path + ".meta.json", encoding="utf-8") as f:
        metadata = json.load(f)
    sentences, meta = metadata["sentences"], metadata["meta"]

    # Encode queries
    q_emb = model.encode(query_texts, convert_to_numpy=True)
    faiss.normalize_L2(q_emb)

    sims, idxs = index.search(q_emb, k)

    results = []
    for qi, q in enumerate(query_texts):
        q_res = []
        for score, idx in zip(sims[qi], idxs[qi]):
            sent_text = sentences[idx]
            sent_meta = meta[idx]
            q_res.append({
                "query": q,
                "retrieved_sentence": sent_text,
                "similarity": float(score),
                "row_id": sent_meta["row_id"],   # <-- added for downstream linkage
                "sent_idx": sent_meta["sent_idx"]
            })
        results.append(q_res)
    return results


def query_claims_for_example(example, index_path, model_name, k=3):
    """
    Retrieve top-k source sentences for each hypothesis claim in one example.
    example: {"id":..., "hyp_claims":[{"text":...},...]}
    Returns: {claim_text: [retrieved_evidence]}
    """
    claims = [c["text"] for c in example.get("hyp_claims", [])]
    if not claims:
        return {}

    results = query(index_path, claims, model_name, k=k)
    return {claims[i]: results[i] for i in range(len(claims))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["build", "query"], required=True)
    parser.add_argument("--input", help="Input JSONL file (for build)")
    parser.add_argument("--index", required=True, help="Path to FAISS index file")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--query_text", help="Single query text (for query mode)")
    parser.add_argument("--top_k", type=int, default=3)
    args = parser.parse_args()

    if args.mode == "build":
        build_index(args.input, args.model, args.index)
    elif args.mode == "query":
        if not args.query_text:
            raise ValueError("--query_text required for query mode")
        results = query(args.index, [args.query_text], args.model, k=args.top_k)
        print(json.dumps(results, indent=2, ensure_ascii=False))
