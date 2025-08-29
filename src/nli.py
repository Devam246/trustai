# src/nli.py
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np


class NLIModel:
    def __init__(self, name="cross-encoder/nli-roberta-base", device=None, max_length=512):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length

        # Load model + tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.device)
        self.model.eval()

        # Ensure label mapping is correct
        if "mnli" in name.lower():
            # MNLI models usually: 0=contradiction, 1=neutral, 2=entailment
            self.id2label = {0: "contradict", 1: "neutral", 2: "entail"}
        else:
            # Cross-encoder models: 0=entail, 1=neutral, 2=contradict
            self.id2label = {0: "entail", 1: "neutral", 2: "contradict"}

    def score(self, premise, hypothesis):
        """
        Score a single (premise, hypothesis) pair.
        Returns dict: {entail, neutral, contradict}, best_label, confidence.
        """
        inputs = self.tokenizer(
            premise, hypothesis,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

        # Map correctly
        mapped = {self.id2label[i]: float(p) for i, p in enumerate(probs)}
        best_label = max(mapped, key=mapped.get)

        return {
            "entail": mapped.get("entail", 0.0),
            "neutral": mapped.get("neutral", 0.0),
            "contradict": mapped.get("contradict", 0.0),
            "best_label": best_label,
            "confidence": mapped[best_label]
        }

    def batch_score(self, premises, hypotheses, batch_size=16):
        """
        Efficient batch scoring for multiple (premise, hypothesis) pairs.
        Returns list of dicts.
        """
        results = []
        for i in range(0, len(premises), batch_size):
            batch_prem = premises[i:i+batch_size]
            batch_hyp = hypotheses[i:i+batch_size]

            inputs = self.tokenizer(
                batch_prem,
                batch_hyp,
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                logits = self.model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()

            for prob in probs:
                mapped = {self.id2label[i]: float(p) for i, p in enumerate(prob)}
                best_label = max(mapped, key=mapped.get)
                results.append({
                    "entail": mapped.get("entail", 0.0),
                    "neutral": mapped.get("neutral", 0.0),
                    "contradict": mapped.get("contradict", 0.0),
                    "best_label": best_label,
                    "confidence": mapped[best_label]
                })

        return results

    def score_claim_against_sources(self, claim, src_sentences, agg="max"):
        """
        Score one hypothesis claim against multiple source sentences.
        Aggregates scores across all sentences.
        - agg='max' → take the strongest signal
        - agg='mean' → average across all
        Returns dict with aggregated entail/contradict scores.
        """
        premises = src_sentences
        hyps = [claim] * len(src_sentences)

        results = self.batch_score(premises, hyps)
        if not results:
            return {"entail": 0.0, "contradict": 0.0, "neutral": 1.0, "best_label": "neutral"}

        if agg == "max":
            entail = max(r["entail"] for r in results)
            contradict = max(r["contradict"] for r in results)
        elif agg == "mean":
            entail = np.mean([r["entail"] for r in results])
            contradict = np.mean([r["contradict"] for r in results])
        else:
            raise ValueError("agg must be 'max' or 'mean'")

        # Decide final label
        if entail > contradict and entail > 0.5:
            best = "entail"
            conf = entail
        elif contradict > entail and contradict > 0.5:
            best = "contradict"
            conf = contradict
        else:
            best = "neutral"
            conf = max(0.5, 1 - max(entail, contradict))

        return {"entail": entail, "contradict": contradict, "best_label": best, "confidence": conf}


if __name__ == "__main__":
    nli = NLIModel("cross-encoder/nli-roberta-base")

    claim = "The Eiffel Tower is in London."
    sources = [
        "The Eiffel Tower is located in Paris.",
        "It was built in 1889."
    ]
    print(nli.score_claim_against_sources(claim, sources))
