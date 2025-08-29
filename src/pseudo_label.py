# src/pseudo_label.py
import json
import spacy
import torch
import numpy as np
import random, math
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ===============================
#  CONFIG
# ===============================
CONFIG = {
    "input_file": "data/preprocessed/claims.jsonl",  # from preprocess.py
    "train_out": "data/preprocessed/pseudo_labels_train.jsonl",
    "val_out": "data/preprocessed/pseudo_labels_val.jsonl",
    "full_out": "data/preprocessed/pseudo_labels.jsonl",

    # Models
    "retrieval_model": "sentence-transformers/all-MiniLM-L6-v2",
    "retrieval_topk": 3,
    "nli_model": "cross-encoder/nli-roberta-base",

    # Weights
    "w_sim": 0.45,
    "w_nli": 0.30,
    "w_kg": 0.15,
    "w_rules": 0.05,
    "w_cf": 0.05,
    "label_thresh": 0.5,

    # Split ratio
    "train_ratio": 0.9,
    "seed": 42
}

# ===============================
#  LOAD MODELS
# ===============================
print("🔹 Loading SBERT...")
sbert = SentenceTransformer(CONFIG["retrieval_model"])

print("🔹 Loading NLI model...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
nli_tokenizer = AutoTokenizer.from_pretrained(CONFIG["nli_model"])
nli_model = AutoModelForSequenceClassification.from_pretrained(CONFIG["nli_model"]).to(device)
nli_model.eval()

print("🔹 Loading spaCy...")
nlp = spacy.load("en_core_web_sm")


# ===============================
#  UTILITIES
# ===============================
def compute_retrieval(claim, src_sents):
    """Return top-k similarity scores and evidence sentences."""
    if not src_sents:
        return [], 0.0, 0.0

    claim_emb = sbert.encode(claim, convert_to_tensor=True)
    src_embs = sbert.encode(src_sents, convert_to_tensor=True)
    sims = util.cos_sim(claim_emb, src_embs)[0].cpu().numpy()
    topk_idx = sims.argsort()[-CONFIG["retrieval_topk"]:][::-1]

    results = [{"evidence": src_sents[i], "score": float(sims[i])} for i in topk_idx]
    return results, float(np.max(sims)), float(np.mean(sims))


def compute_nli(claim, evidences):
    """Run NLI model on (evidence, claim). Aggregate max entail/contrad scores."""
    if not evidences:
        return 0.0, 0.0

    entail_scores, contrad_scores = [], []
    for e in evidences:
        inputs = nli_tokenizer(e, claim, truncation=True, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = nli_model(**inputs).logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        entail, neutral, contrad = probs
        entail_scores.append(entail)
        contrad_scores.append(contrad)

    return float(max(entail_scores)), float(max(contrad_scores))


def extract_triples(text):
    """Lightweight SVO triple extraction using spaCy deps."""
    doc = nlp(text)
    triples = []
    for token in doc:
        if token.dep_ in ("ROOT", "relcl") and token.pos_ == "VERB":
            subj = [w.text for w in token.lefts if w.dep_ in ("nsubj", "nsubjpass")]
            obj = [w.text for w in token.rights if w.dep_ in ("dobj", "pobj")]
            if subj and obj:
                triples.append((" ".join(subj), token.lemma_, " ".join(obj)))
    return triples


def kg_compare(src_triples, hyp_triples):
    """Return mismatch and support counts."""
    support, mismatch = 0, 0
    for h in hyp_triples:
        if h in src_triples:
            support += 1
        else:
            mismatch += 1
    return support, mismatch


def rule_checks(claim, src_sents):
    """Heuristic rules for mismatches (numbers, dates)."""
    doc = nlp(claim)
    rule_flags = 0

    nums = [t.text for t in doc if t.like_num]
    if nums:
        found = any(num in s for num in nums for s in src_sents)
        if not found:
            rule_flags += 1

    dates = [ent.text for ent in doc.ents if ent.label_ in ("DATE", "TIME")]
    if dates:
        found = any(date in s for date in dates for s in src_sents)
        if not found:
            rule_flags += 1

    return rule_flags


def counterfactual_stability(claim, src_sents):
    """Replace a named entity and check stability."""
    doc = nlp(claim)
    ents = [ent for ent in doc.ents if ent.label_ in ("PERSON", "GPE", "ORG", "DATE")]
    if not ents:
        return 1.0

    ent = random.choice(ents).text
    perturbed = claim.replace(ent, "London")
    _, max_sim_orig, _ = compute_retrieval(claim, src_sents)
    _, max_sim_pert, _ = compute_retrieval(perturbed, src_sents)
    return max(0.0, max_sim_orig - max_sim_pert)


def aggregate_signals(sim, entail, contrad, kg_support, kg_mismatch, rules, cf_stab):
    """Weighted combination into hallucination score."""
    hall_score = (
        CONFIG["w_sim"] * (1 - sim) +
        CONFIG["w_nli"] * contrad +
        CONFIG["w_kg"] * (1 if kg_mismatch > 0 else 0) +
        CONFIG["w_rules"] * rules +
        CONFIG["w_cf"] * (1 - cf_stab)
    )
    prob = 1 / (1 + math.exp(-5 * (hall_score - 0.5)))  # sigmoid scaling
    label = 1 if prob > CONFIG["label_thresh"] else 0
    return label, prob, hall_score


# ===============================
#  MAIN PIPELINE
# ===============================
def main():
    # Load
    with open(CONFIG["input_file"], "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]

    out = []
    for row in tqdm(data, desc="Generating pseudo-labels"):
        src_sents = row.get("src_sentences", [])
        claims = row.get("hyp_claims", [])

        enriched_claims = []
        for c in claims:
            claim_text = c["text"]

            evidences, max_sim, _ = compute_retrieval(claim_text, src_sents)
            entail, contrad = compute_nli(claim_text, [e["evidence"] for e in evidences])
            src_triples = extract_triples(" ".join(src_sents))
            hyp_triples = extract_triples(claim_text)
            kg_support, kg_mismatch = kg_compare(src_triples, hyp_triples)
            rule_flags = rule_checks(claim_text, src_sents)
            cf_stab = counterfactual_stability(claim_text, src_sents)

            label, prob, hall_score = aggregate_signals(
                max_sim, entail, contrad, kg_support, kg_mismatch, rule_flags, cf_stab
            )

            enriched_claims.append({
                "claim": claim_text,
                "evidences": evidences,
                "max_sim": max_sim,
                "entail_prob": entail,
                "contrad_prob": contrad,
                "kg_support": kg_support,
                "kg_mismatch": kg_mismatch,
                "rule_flags": rule_flags,
                "cf_stability": cf_stab,
                "label": label,
                "hall_prob": prob
            })

        row_out = {
            "id": row.get("id"),
            "src_text": " ".join(src_sents),
            "hyp_text": " ".join([c["text"] for c in claims]),
            "claims_aug": enriched_claims,
            "label": 1 if any(c["label"] == 1 for c in enriched_claims) else 0
        }
        out.append(row_out)

    # Shuffle + split
    random.seed(CONFIG["seed"])
    random.shuffle(out)
    split_idx = int(CONFIG["train_ratio"] * len(out))
    train_data, val_data = out[:split_idx], out[split_idx:]

    # Save
    Path(CONFIG["train_out"]).parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG["full_out"], "w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(CONFIG["train_out"], "w", encoding="utf-8") as f:
        for row in train_data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(CONFIG["val_out"], "w", encoding="utf-8") as f:
        for row in val_data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"✅ Saved {len(out)} total examples")
    print(f"   ├─ {len(train_data)} train → {CONFIG['train_out']}")
    print(f"   └─ {len(val_data)} val   → {CONFIG['val_out']}")


if __name__ == "__main__":
    main()
