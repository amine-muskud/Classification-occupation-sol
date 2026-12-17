from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from occsol.donnees import BANDES, ECHELLE


def metriques(y, proba) -> dict:
    y = np.asarray(y)
    pred = np.asarray(proba).argmax(axis=1)
    n_classes = np.asarray(proba).shape[1]
    precision, rappel, f1, support = precision_recall_fscore_support(
        y, pred, labels=range(n_classes), average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro", labels=range(n_classes))),
        "par_classe": {
            "precision": precision.tolist(),
            "rappel": rappel.tolist(),
            "f1": f1.tolist(),
            "support": support.tolist(),
        },
        "confusion": confusion_matrix(y, pred, labels=range(n_classes)).tolist(),
        "ece": ece(y, proba),
        "log_loss": float(
            -np.mean(np.log(np.clip(np.asarray(proba)[np.arange(len(y)), y], 1e-12, 1)))
        ),
    }


def bootstrap(y, pred, n: int = 1000, graine: int = 0) -> dict:
    y = np.asarray(y)
    pred = np.asarray(pred)
    rng = np.random.default_rng(graine)
    acc, f1 = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        acc.append((y[idx] == pred[idx]).mean())
        f1.append(f1_score(y[idx], pred[idx], average="macro"))
    return {
        "accuracy_ic95": [
            float(np.percentile(acc, 2.5)),
            float(np.percentile(acc, 97.5)),
        ],
        "f1_macro_ic95": [
            float(np.percentile(f1, 2.5)),
            float(np.percentile(f1, 97.5)),
        ],
    }


def ece(y, proba, n_classes_conf: int = 15) -> float:
    proba = np.asarray(proba)
    confiance = proba.max(axis=1)
    correct = proba.argmax(axis=1) == np.asarray(y)
    bornes = np.linspace(0, 1, n_classes_conf + 1)
    total = 0.0
    for a, b in zip(bornes[:-1], bornes[1:], strict=True):
        sel = (confiance > a) & (confiance <= b)
        if sel.any():
            total += sel.mean() * abs(correct[sel].mean() - confiance[sel].mean())
    return float(total)


def fiabilite(y, proba, n_classes_conf: int = 10) -> list[dict]:
    proba = np.asarray(proba)
    confiance = proba.max(axis=1)
    correct = proba.argmax(axis=1) == np.asarray(y)
    bornes = np.linspace(0, 1, n_classes_conf + 1)
    sortie = []
    for a, b in zip(bornes[:-1], bornes[1:], strict=True):
        sel = (confiance > a) & (confiance <= b)
        if sel.any():
            sortie.append(
                {
                    "confiance": float(confiance[sel].mean()),
                    "exactitude": float(correct[sel].mean()),
                    "n": int(sel.sum()),
                }
            )
    return sortie


def temperature(logits, y) -> float:
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y)

    def perte(t):
        return -log_softmax(logits / t, axis=1)[np.arange(len(y)), y].mean()

    return float(minimize_scalar(perte, bounds=(0.05, 20.0), method="bounded").x)


def appliquer_temperature(logits, t: float) -> np.ndarray:
    return softmax(np.asarray(logits, dtype=np.float64) / t, axis=1)


def bruit(ms, niveau: float, graine: int = 0) -> np.ndarray:
    rng = np.random.default_rng(graine)
    x = np.asarray(ms, dtype=np.float32)
    ecart = x.std(axis=(0, 2, 3), keepdims=True)
    return np.clip(x + rng.normal(0, 1, x.shape) * ecart * niveau, 0, 65535).astype(np.uint16)


def flou(ms, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return np.asarray(ms)
    x = np.asarray(ms, dtype=np.float32)
    return gaussian_filter(x, sigma=(0, 0, sigma, sigma)).astype(np.uint16)


def luminosite(ms, facteur: float) -> np.ndarray:
    x = np.asarray(ms, dtype=np.float32) * facteur
    return np.clip(x, 0, 65535).astype(np.uint16)


REFLECTANCE_NUAGE = np.array(
    [0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.30, 0.05, 0.30, 0.25, 0.45]
)


def nuages(ms, couverture: float, graine: int = 0) -> np.ndarray:
    x = np.asarray(ms, dtype=np.float32).copy()
    if couverture <= 0:
        return x.astype(np.uint16)
    rng = np.random.default_rng(graine)
    n, _, h, w = x.shape
    champ = gaussian_filter(rng.normal(size=(n, h, w)), sigma=(0, 6, 6))
    seuils = np.quantile(champ.reshape(n, -1), 1 - couverture, axis=1)[:, None, None]
    opacite = np.clip((champ - seuils) / (champ.std(axis=(1, 2), keepdims=True) * 0.3), 0, 1)
    nuage = (REFLECTANCE_NUAGE * ECHELLE)[None, :, None, None]
    x = x * (1 - opacite[:, None]) + nuage * opacite[:, None]
    return np.clip(x, 0, 65535).astype(np.uint16)


def sans_bandes(ms, bandes: list[int], remplacement: np.ndarray) -> np.ndarray:
    x = np.asarray(ms).copy()
    for b in bandes:
        x[:, b] = np.uint16(round(float(remplacement[b]) * ECHELLE))
    return x


def importance_bandes(predire, ms, y, bandes=None, graine: int = 0) -> dict:
    rng = np.random.default_rng(graine)
    ms = np.asarray(ms)
    y = np.asarray(y)
    reference = (predire(ms).argmax(axis=1) == y).mean()
    sortie = {}
    for b in bandes if bandes is not None else range(ms.shape[1]):
        x = ms.copy()
        x[:, b] = x[rng.permutation(len(x)), b]
        sortie[BANDES[b]] = float(reference - (predire(x).argmax(axis=1) == y).mean())
    return sortie


def occlusion(predire, ms, classes, remplacement, taille: int = 16, pas: int = 4) -> np.ndarray:
    ms = np.asarray(ms)
    classes = np.asarray(classes)
    lignes = np.arange(len(ms))
    valeur = (np.asarray(remplacement) * ECHELLE).astype(ms.dtype)[:, None, None]
    reference = softmax(predire(ms), axis=1)[lignes, classes]
    cote = ms.shape[-1]
    carte = np.zeros((len(ms), cote, cote))
    compte = np.zeros((cote, cote))
    for i in range(0, cote - taille + 1, pas):
        for j in range(0, cote - taille + 1, pas):
            x = ms.copy()
            x[:, :, i : i + taille, j : j + taille] = valeur
            chute = reference - softmax(predire(x), axis=1)[lignes, classes]
            carte[:, i : i + taille, j : j + taille] += chute[:, None, None]
            compte[i : i + taille, j : j + taille] += 1
    return carte / np.maximum(compte, 1)
