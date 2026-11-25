"""Automated Cardiac Pathology Classifier from 4D Biomarkers (zero extra ML dependencies).

Uses interpretable clinical features (EF, BSA-indexed EDVi/ESVi, LV/RV ratio, myocardial
mass & remodelling ratio, AHA 16-segment max/mean/std wall thickness, min/mean thickening,
akinetic segment fraction) with an L2-regularised Multinomial Logistic Regression +
Shrinkage Gaussian/LDA ensemble, evaluated with strict patient-level Leave-One-Out CV.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


FEATURE_KEYS = (
    "lv_ef_pct",
    "rv_ef_pct",
    "lv_edv_ml",
    "lv_esv_ml",
    "rv_edv_ml",
    "lv_rv_edv_ratio",
    "myo_mass_ed_g",
    "myo_to_edv_ratio",
    "lv_edvi",
    "lv_esvi",
    "myo_mass_index",
    "wall_thick_ed_max_mm",
    "wall_thick_ed_mean_mm",
    "wall_thick_ed_std_mm",
    "wall_thick_es_max_mm",
    "wall_thickening_min_pct",
    "wall_thickening_mean_pct",
    "akinetic_fraction",
)


def biomarkers_to_vector(b: dict) -> np.ndarray:
    """Convert output of `extract_clinical_biomarkers` to a fixed float64 feature vector."""
    aha = b.get("aha16", {})
    vals = []
    for k in FEATURE_KEYS:
        v = b.get(k, aha.get(k))
        if v is None or not np.isfinite(v):
            # Fallback for missing BSA-indexed features: use unindexed equivalent / 1.85 m^2
            if k == "lv_edvi":
                v = b.get("lv_edv_ml", 0.0) / 1.85
            elif k == "lv_esvi":
                v = b.get("lv_esv_ml", 0.0) / 1.85
            elif k == "myo_mass_index":
                v = b.get("myo_mass_ed_g", 0.0) / 1.85
            else:
                v = 0.0
        vals.append(float(v))
    return np.asarray(vals, dtype=np.float64)


class CardiacDiagnosisClassifier:
    """Interpretable L2-regularised Multinomial Logistic + Shrinkage-LDA ensemble."""

    def __init__(self, reg: float = 1.0, lda_shrink: float = 0.25):
        self.reg = float(reg)
        self.lda_shrink = float(lda_shrink)
        self.classes_: list[str] = []
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.W_: np.ndarray | None = None
        self.b_: np.ndarray | None = None
        self.lda_means_: np.ndarray | None = None
        self.lda_prec_: np.ndarray | None = None
        self.lda_priors_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: list[str]) -> "CardiacDiagnosisClassifier":
        X = np.asarray(X, dtype=np.float64)
        self.classes_ = sorted(set(y))
        K = len(self.classes_)
        cls_to_i = {c: i for i, c in enumerate(self.classes_)}
        yi = np.array([cls_to_i[c] for c in y], dtype=int)
        N, D = X.shape

        self.mean_ = X.mean(axis=0)
        self.std_ = np.maximum(X.std(axis=0), 1e-6)
        Xs = (X - self.mean_) / self.std_

        # Inverse-frequency class weights to handle ACDC class imbalance cleanly
        counts = np.bincount(yi, minlength=K).astype(np.float64)
        sw = (N / (K * np.maximum(counts, 1.0)))[yi]

        # 1. L2-regularised Multinomial Logistic Regression (exact L-BFGS)
        def _obj(theta):
            W = theta[: K * D].reshape(K, D)
            b = theta[K * D :]
            logits = Xs @ W.T + b[None, :]
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)
            loss = -np.sum(sw * np.log(np.maximum(probs[np.arange(N), yi], 1e-12))) / N
            loss += 0.5 * self.reg * float(np.sum(W * W)) / N
            diff = probs.copy()
            diff[np.arange(N), yi] -= 1.0
            diff *= sw[:, None] / N
            gW = diff.T @ Xs + (self.reg / N) * W
            gb = diff.sum(axis=0)
            return float(loss), np.concatenate([gW.ravel(), gb])

        res = minimize(_obj, np.zeros(K * D + K, dtype=np.float64), jac=True, method="L-BFGS-B")
        self.W_ = res.x[: K * D].reshape(K, D)
        self.b_ = res.x[K * D :]

        # 2. Shrinkage Linear Discriminant Analysis (Ledoit-style diagonal shrinkage)
        self.lda_means_ = np.zeros((K, D), dtype=np.float64)
        cov = np.zeros((D, D), dtype=np.float64)
        for k in range(K):
            Xk = Xs[yi == k]
            self.lda_means_[k] = Xk.mean(axis=0)
            Xc = Xk - self.lda_means_[k]
            cov += Xc.T @ Xc
        cov = cov / max(N - K, 1)
        cov_shrunk = (1.0 - self.lda_shrink) * cov + self.lda_shrink * np.diag(np.diag(cov) + 1e-3)
        self.lda_prec_ = np.linalg.pinv(cov_shrunk)
        self.lda_priors_ = np.full(K, 1.0 / K, dtype=np.float64)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_
        # Softmax logistic probabilities
        log_lr = Xs @ self.W_.T + self.b_[None, :]
        log_lr -= log_lr.max(axis=1, keepdims=True)
        p_lr = np.exp(log_lr)
        p_lr /= p_lr.sum(axis=1, keepdims=True)

        # Shrinkage-LDA probabilities
        K = len(self.classes_)
        log_lda = np.zeros((len(Xs), K), dtype=np.float64)
        for k in range(K):
            mk = self.lda_means_[k]
            log_lda[:, k] = Xs @ (self.lda_prec_ @ mk) - 0.5 * float(mk @ self.lda_prec_ @ mk) + np.log(self.lda_priors_[k])
        log_lda -= log_lda.max(axis=1, keepdims=True)
        p_lda = np.exp(log_lda)
        p_lda /= p_lda.sum(axis=1, keepdims=True)
        return 0.65 * p_lr + 0.35 * p_lda

    def predict(self, X: np.ndarray) -> list[str]:
        probs = self.predict_proba(X)
        return [self.classes_[int(i)] for i in np.argmax(probs, axis=1)]

    def predict_one(self, b: dict) -> dict:
        probs = self.predict_proba(biomarkers_to_vector(b)[None, :])[0]
        idx = int(np.argmax(probs))
        return {
            "predicted": self.classes_[idx],
            "confidence": float(probs[idx]),
            "probabilities": {c: float(probs[i]) for i, c in enumerate(self.classes_)},
        }


def leave_one_patient_out_cv(features: np.ndarray, labels: list[str], reg: float = 1.5) -> dict:
    """Strict Leave-One-Patient-Out cross-validation for cardiac pathology diagnosis."""
    X = np.asarray(features, dtype=np.float64)
    n = len(labels)
    classes = sorted(set(labels))
    preds = []
    confs = []
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        clf = CardiacDiagnosisClassifier(reg=reg).fit(X[tr], [labels[j] for j in tr])
        p = clf.predict_proba(X[i : i + 1])[0]
        idx = int(np.argmax(p))
        preds.append(clf.classes_[idx])
        confs.append(float(p[idx]))

    acc = float(np.mean([p == y for p, y in zip(preds, labels)]))
    # Macro-F1 and confusion matrix
    cm = {c: {c2: 0 for c2 in classes} for c in classes}
    for y, p in zip(labels, preds):
        cm[y][p] += 1
    f1s = {}
    for c in classes:
        tp = cm[c][c]
        fp = sum(cm[other][c] for other in classes if other != c)
        fn = sum(cm[c][other] for other in classes if other != c)
        f1s[c] = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    return {
        "n_patients": n,
        "accuracy": acc,
        "macro_f1": float(np.mean(list(f1s.values()))),
        "per_class_f1": f1s,
        "confusion_matrix": cm,
        "predictions": preds,
        "confidences": confs,
    }
