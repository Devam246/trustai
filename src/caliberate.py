# src/calibrate.py
import numpy as np
from sklearn.isotonic import IsotonicRegression
import joblib
from scipy.optimize import minimize

def softmax(x):
    """Stable softmax for numpy arrays."""
    x = np.array(x)
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

# =====================================================
#  TEMPERATURE SCALING
# =====================================================
def _nll(probs, y_true):
    """Negative log-likelihood."""
    return -np.mean(np.log(probs[np.arange(len(y_true)), y_true] + 1e-12))

def temp_scale(logits_val, y_val):
    """
    Fit optimal temperature scaling parameter using validation logits.
    Args:
        logits_val: np.array, shape (N, C)
        y_val: np.array, shape (N,)
    Returns:
        best_T (float)
    """
    logits_val = np.array(logits_val)
    y_val = np.array(y_val)

    def loss_fn(T):
        probs = softmax(logits_val / T)
        return _nll(probs, y_val)

    res = minimize(loss_fn, x0=[1.0], bounds=[(0.05, 10.0)], method="L-BFGS-B")
    best_T = float(res.x[0])
    return best_T

# =====================================================
#  ISOTONIC REGRESSION
# =====================================================
def fit_isotonic(probs_val, y_val, save_path=None):
    """
    Fit isotonic regression calibration.
    Args:
        probs_val: np.array, shape (N, C)
        y_val: np.array, shape (N,)
    Returns:
        model (IsotonicRegression)
    """
    # For binary classification → use positive class probability
    if probs_val.shape[1] != 2:
        raise ValueError("Isotonic regression currently supports binary probs only.")
    
    pos_probs = probs_val[:, 1]
    ir = IsotonicRegression(out_of_bounds="clip")
    ir.fit(pos_probs, y_val)

    if save_path:
        joblib.dump(ir, save_path)
        print(f"✅ Isotonic model saved to {save_path}")

    return ir

def apply_isotonic(ir_model, probs):
    """
    Apply isotonic regression calibration to predicted probs.
    """
    if probs.shape[1] != 2:
        raise ValueError("Isotonic regression currently supports binary probs only.")
    
    pos_calibrated = ir_model.predict(probs[:, 1])
    probs_calibrated = np.column_stack([1 - pos_calibrated, pos_calibrated])
    return probs_calibrated
