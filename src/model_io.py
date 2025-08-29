import os, joblib, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# === HuggingFace (DeBERTa or NLI) ===
def save_hf_model(model, tokenizer, outdir):
    os.makedirs(outdir, exist_ok=True)
    model.save_pretrained(outdir)
    tokenizer.save_pretrained(outdir)

def load_hf_model(outdir, device="cpu"):
    model = AutoModelForSequenceClassification.from_pretrained(outdir).to(device)
    tokenizer = AutoTokenizer.from_pretrained(outdir)
    return model, tokenizer

# === XGBoost / Meta learner ===
def save_meta_model(clf, outpath):
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    joblib.dump(clf, outpath)

def load_meta_model(path):
    return joblib.load(path)

# === Calibrator (temperature scaling / isotonic) ===
def save_calibrator(calibrator, outpath):
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    joblib.dump(calibrator, outpath)

def load_calibrator(path):
    return joblib.load(path)
