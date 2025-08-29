import json
import argparse
from tqdm import tqdm
import spacy

# Load spaCy once at module level
nlp = spacy.load("en_core_web_sm")  # keep parser+NER for sents & ents

def split_sentences(text: str):
    """Split source text into sentences."""
    if not text:
        return []
    doc = nlp(text)
    return [sent.text.strip() for sent in doc.sents if sent.text.strip()]

def extract_claims(hypothesis: str):
    """
    Extract atomic claims from hypothesis.
    Heuristic: split on ';' and conjunctions, merge short fragments (<6 tokens).
    """
    if not hypothesis:
        return []
    parts = [p.strip() for p in hypothesis.replace("\n", " ").split(";")]
    claims = []
    for p in parts:
        tokens = p.split()
        if len(tokens) < 6 and claims:  # merge small fragments into previous
            claims[-1] = claims[-1] + " " + p
        elif tokens:
            claims.append(p)
    return [c.strip() for c in claims if c.strip()]

def get_ents_nums(text: str):
    """Extract named entities and numeric/date entities."""
    doc = nlp(text)
    ents = [(ent.text, ent.label_) for ent in doc.ents]
    nums = [
        ent.text
        for ent in doc.ents
        if ent.label_ in ("CARDINAL", "DATE", "MONEY", "PERCENT", "QUANTITY")
    ]
    return ents, nums

def main(infile: str, outfile: str):
    """Preprocess dataset: tokenize src, extract claims + entities from hyp."""
    with open(infile, encoding="utf-8") as fin, open(outfile, "w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc="Preprocessing"):
            row = json.loads(line)

            # --- SHROOM: src, hyp always exist ---
            src = row.get("src", "")
            hyp = row.get("hyp", "")

            # --- Extract ---
            src_sents = split_sentences(src)
            hyp_claims = []
            for c in extract_claims(hyp):
                ents, nums = get_ents_nums(c)
                hyp_claims.append({
                    "text": c,
                    "ents": ents,
                    "nums": nums,
                    "tokens": c.split(),
                })

            out = {
                "id": row.get("id"),
                "src_sentences": src_sents,
                "hyp_claims": hyp_claims,
            }

            # --- keep tgt if exists (rare) ---
            if "tgt" in row:
                out["tgt"] = row["tgt"]

            # --- keep label if exists (only in val/dev) ---
            if "label" in row:
                out["label"] = row["label"]

            fout.write(json.dumps(out, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--infile", required=True, help="Path to input SHROOM json file")
    parser.add_argument("--outfile", required=True, help="Path to output preprocessed jsonl")
    args = parser.parse_args()

    main(args.infile, args.outfile)
