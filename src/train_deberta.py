# src/train_deberta.py
import json
import argparse
import numpy as np
import torch
from datasets import Dataset
import evaluate
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

def prepare_dataset(jsonl_path, tokenizer, max_len=512):
    """
    Reads dataset from pseudo-labeled JSONL file with fields:
    {
      "id": "...",
      "src_text": "...",
      "hyp_text": "...",
      "label": 0/1,
      "claims_aug": [...]
    }
    Returns HF Dataset with tokenized features + labels.
    """
    rows = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)

            src = r.get("src_text", "")
            hyp = r.get("hyp_text", "")
            label = r.get("label", None)

            if not src or not hyp or label is None:
                continue

            enc = tokenizer(
                src,
                hyp,
                truncation=True,
                padding="max_length",
                max_length=max_len,
            )
            enc["labels"] = int(label)
            rows.append(enc)

    return Dataset.from_list(rows)


# === Metrics ===
metric_acc = evaluate.load("accuracy")
metric_f1 = evaluate.load("f1")
metric_prec = evaluate.load("precision")
metric_rec = evaluate.load("recall")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    acc = metric_acc.compute(predictions=preds, references=labels)
    f1 = metric_f1.compute(predictions=preds, references=labels, average="weighted")
    prec = metric_prec.compute(predictions=preds, references=labels, average="weighted")
    rec = metric_rec.compute(predictions=preds, references=labels, average="weighted")

    # Save logits for calibration
    np.save("checkpoints/deberta/val_logits.npy", logits)
    np.save("checkpoints/deberta/val_labels.npy", labels)

    return {
        "accuracy": acc["accuracy"],
        "f1": f1["f1"],
        "precision": prec["precision"],
        "recall": rec["recall"],
    }


def train(args):
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_ds = prepare_dataset(args.train_jsonl, tokenizer, max_len=args.max_len)
    val_ds = prepare_dataset(args.val_jsonl, tokenizer, max_len=args.max_len)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2
    )

    training_args = TrainingArguments(
        output_dir=args.outdir,
        overwrite_output_dir=True,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        evaluation_strategy="steps",
        save_total_limit=2,
        fp16=args.fp16,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        logging_steps=100,
        save_steps=500,
        eval_steps=500,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(args.outdir + "/final_model")
    tokenizer.save_pretrained(args.outdir + "/final_model")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_jsonl", type=str, required=True,
                        help="Path to pseudo_labels_train.jsonl")
    parser.add_argument("--val_jsonl", type=str, required=True,
                        help="Path to pseudo_labels_val.jsonl")
    parser.add_argument("--model", type=str, default="microsoft/deberta-v3-base")
    parser.add_argument("--outdir", type=str, default="checkpoints/deberta")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(args)
