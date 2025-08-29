# src/explain.py
import torch
from captum.attr import IntegratedGradients
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class Explainer:
    """
    Wrapper around HuggingFace transformers + Captum's Integrated Gradients.
    Allows token-level attribution visualization.
    """

    def __init__(self, model_name_or_path: str, device: str = None, max_length: int = 128):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path).to(self.device)
        self.model.eval()
        self.max_length = max_length

        # Captum Integrated Gradients
        self.ig = IntegratedGradients(self.forward_func)

    def forward_func(self, input_ids, attention_mask=None, token_type_ids=None):
        """Forward hook for Captum."""
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        # Assume binary classification → take prob for label=1
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)
        return probs[:, 1]

    def explain(self, text: str, n_steps: int = 30):
        """
        Generate token-level attributions for a single text.
        Returns dict with tokens + attribution scores.
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding="max_length"
        ).to(self.device)

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        # Run IG
        attributions, delta = self.ig.attribute(
            inputs=input_ids,
            additional_forward_args=(attention_mask,),
            n_steps=n_steps,
            return_convergence_delta=True
        )

        attributions = attributions.sum(dim=-1).squeeze(0)  # sum over embedding dim
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])

        # Normalize attribution scores
        attributions = attributions / torch.norm(attributions)
        attributions = attributions.detach().cpu().numpy().tolist()

        result = [
            {"token": tok, "attribution": float(attr)}
            for tok, attr in zip(tokens, attributions)
        ]

        return {
            "tokens": result,
            "delta": float(delta)
        }

if __name__ == "__main__":
    # Example usage
    exp = Explainer("microsoft/deberta-v3-base")
    text = "The Eiffel Tower is in Paris."
    explanation = exp.explain(text)
    print(explanation)
