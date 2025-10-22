from typing import Dict
import numpy as np
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import f1_score


def _safe_corr(fn, a: np.ndarray, b: np.ndarray) -> float:
    try:
        v = fn(a, b)
        return float(v if np.isscalar(v) else v[0])
    except Exception:
        return float('nan')


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mse = mean_squared_error(y_true, y_pred)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    pe = _safe_corr(lambda a, b: pearsonr(a.flatten(), b.flatten())[0], y_true, y_pred)
    se = _safe_corr(lambda a, b: spearmanr(a.flatten(), b.flatten())[0], y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    # Binarize for F1
    y_true_bin = (y_true > 0.5).astype(int)
    y_pred_bin = (y_pred > 0.5).astype(int)

    try:
        f1 = f1_score(y_true_bin, y_pred_bin, average='weighted', zero_division=0)
    except ValueError:
        f1 = float('nan')
    
    return {
        'mse': float(mse),
        'mae': float(mae),
        'pearson': float(pe),
        'spearman': float(se),
        'r2': float(r2),
        'f1': float(f1),
    }


def compute_f1_at_threshold(y_true: np.ndarray, y_pred: np.ndarray, threshold: float) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    true_bin = (y_true > threshold).astype(np.int32).ravel()
    pred_bin = (y_pred > threshold).astype(np.int32).ravel()
    try:
        return float(f1_score(true_bin, pred_bin, zero_division=0))
    except Exception:
        return float('nan')


def compute_f1_with_label_and_decision(y_true: np.ndarray, y_pred: np.ndarray, label_threshold: float, decision_threshold: float) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    true_bin = (y_true > label_threshold).astype(np.int32).ravel()
    pred_bin = (y_pred > decision_threshold).astype(np.int32).ravel()
    try:
        return float(f1_score(true_bin, pred_bin, zero_division=0))
    except Exception:
        return float('nan') 