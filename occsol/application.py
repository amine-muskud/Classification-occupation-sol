from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import softmax

from occsol.donnees import BANDES, ECHELLE, TAILLE
from occsol.inference import ModeleOnnx, ModeleTflite, charger_entree

MODELES = {
    "ResNet18 13 bandes, PyTorch vers ONNX int8": (
        "onnx",
        "resnet18_ms_int8.onnx",
        "resnet18_ms.entree.json",
    ),
    "EfficientNetB0 RGB, Keras vers TFLite poids int8": (
        "tflite",
        "efficientnet_rgb_poids_int8.tflite",
        "efficientnet_rgb.entree.json",
    ),
}


def charger_modele(nom: str, dossier):
    format_, fichier, fichier_entree = MODELES[nom]
    dossier = Path(dossier)
    entree = charger_entree(dossier / fichier_entree)
    classe = ModeleOnnx if format_ == "onnx" else ModeleTflite
    return classe(dossier / fichier, entree, threads=2)


def charger_echantillon(chemin) -> dict:
    with np.load(chemin) as f:
        return {k: f[k] for k in f.files}


def lire_tif(contenu: bytes) -> np.ndarray:
    from rasterio.io import MemoryFile

    with MemoryFile(contenu) as fichier, fichier.open() as source:
        image = source.read()
    if image.shape != (len(BANDES), TAILLE, TAILLE):
        raise ValueError(
            f"image de forme {image.shape}, "
            f"attendu {len(BANDES)} bandes de {TAILLE}x{TAILLE} pixels"
        )
    return image.astype(np.uint16)


def probabilites(modele, ms: np.ndarray) -> np.ndarray:
    return softmax(modele.predire(ms[None] if ms.ndim == 3 else ms), axis=1)


def _etirer(x: np.ndarray) -> np.ndarray:
    bas, haut = np.percentile(x, (1, 99))
    return np.clip((x - bas) / max(haut - bas, 1e-6), 0, 1)


def composition(ms: np.ndarray, bandes) -> np.ndarray:
    indices = [BANDES.index(b) for b in bandes]
    return (_etirer(ms[indices].astype(np.float32) / ECHELLE).transpose(1, 2, 0) * 255).astype(
        np.uint8
    )


def ndvi(ms: np.ndarray) -> float:
    pir = ms[BANDES.index("B08")].astype(np.float32)
    rouge = ms[BANDES.index("B04")].astype(np.float32)
    return float(np.mean((pir - rouge) / np.maximum(pir + rouge, 1.0)))
