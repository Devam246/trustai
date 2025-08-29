import json
import random
import argparse
from pathlib import Path

def split_dataset(input_file, train_out, val_out, val_ratio=0.1, seed=42):
    random.seed(seed)

    # Load data
    with open(input_file, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]

    random.shuffle(data)
    n_val = int(len(data) * val_ratio)

    val_data = data[:n_val]
    train_data = data[n_val:]

    # Save splits
    Path(train_out).parent.mkdir(parents=True, exist_ok=True)
    with open(train_out, "w", encoding="utf-8") as f:
        for row in train_data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(val_out, "w", encoding="utf-8") as f:
        for row in val_data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"✅ Split {len(data)} examples → {len(train_data)} train / {len(val_data)} val")
    print(f"   Train saved to: {train_out}")
    print(f"   Val saved to:   {val_out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="Path to pseudo_labels.jsonl")
    parser.add_argument("--train_out", type=str, default="data/preprocessed/pseudo_labels_train.jsonl")
    parser.add_argument("--val_out", type=str, default="data/preprocessed/pseudo_labels_val.jsonl")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Fraction of data for validation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split_dataset(args.input, args.train_out, args.val_out, args.val_ratio, args.seed)
