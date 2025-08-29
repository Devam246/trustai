# src/meta_learner.py
import xgboost as xgb
import joblib
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score

def train_xgb(X, y, outpath, n_splits: int = 5):
    """
    Train XGBoost meta-learner with stratified CV and early stopping.
    Saves the final model to `outpath`.

    Args:
        X (np.ndarray): Features (N, D)
        y (np.ndarray): Labels (N,)
        outpath (str): Path to save trained model
        n_splits (int): Number of CV folds
    Returns:
        clf: Trained XGBoost model
        metrics: dict of averaged metrics across folds
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    all_f1, all_acc, all_prec, all_rec = [], [], [], []

    # Use DMatrix for efficiency
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        Xtrain, Xval = X[train_idx], X[val_idx]
        ytrain, yval = y[train_idx], y[val_idx]

        clf = xgb.XGBClassifier(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            reg_alpha=0.5,
            gamma=1,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",   # efficient training
            eval_metric="logloss",
            use_label_encoder=False
        )

        clf.fit(
            Xtrain, ytrain,
            eval_set=[(Xval, yval)],
            early_stopping_rounds=50,
            verbose=False
        )

        preds = clf.predict(Xval)

        all_f1.append(f1_score(yval, preds, average="weighted"))
        all_acc.append(accuracy_score(yval, preds))
        all_prec.append(precision_score(yval, preds, average="weighted"))
        all_rec.append(recall_score(yval, preds, average="weighted"))

        print(f"✅ Fold {fold+1} → F1: {all_f1[-1]:.4f}, Acc: {all_acc[-1]:.4f}")

    metrics = {
        "f1": float(np.mean(all_f1)),
        "accuracy": float(np.mean(all_acc)),
        "precision": float(np.mean(all_prec)),
        "recall": float(np.mean(all_rec))
    }

    # Re-train on full dataset
    final_clf = xgb.XGBClassifier(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        reg_alpha=0.5,
        gamma=1,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        eval_metric="logloss",
        use_label_encoder=False
    )

    final_clf.fit(X, y)
    joblib.dump(final_clf, outpath)
    print(f"💾 Final model saved to {outpath}")

    return final_clf, metrics
