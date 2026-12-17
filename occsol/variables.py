from __future__ import annotations

import numpy as np

from occsol.donnees import BANDES, ECHELLE, RGB, bande

STATS = ["moyenne", "ecart_type", "p10", "p50", "p90"]
INDICES = {
    "NDVI": ("B08", "B04"),
    "NDWI": ("B03", "B08"),
    "NDBI": ("B11", "B08"),
    "NDMI": ("B08", "B11"),
}


def noms(multispectral: bool = True) -> list[str]:
    bandes = BANDES if multispectral else [BANDES[i] for i in RGB]
    sortie = [f"{b}_{s}" for s in STATS for b in bandes]
    if multispectral:
        sortie += [f"{i}_{s}" for i in INDICES for s in ("moyenne", "ecart_type")]
    return sortie


def _indice(x, a, b):
    xa, xb = x[:, bande(a)], x[:, bande(b)]
    return (xa - xb) / (xa + xb + 1e-6)


def statistiques(ms, multispectral: bool = True, taille_lot: int = 1024) -> np.ndarray:
    blocs = []
    for debut in range(0, len(ms), taille_lot):
        x = np.asarray(ms[debut : debut + taille_lot], dtype=np.float32) / ECHELLE
        sel = x if multispectral else x[:, RGB]
        plat = sel.reshape(len(sel), sel.shape[1], -1)
        quantiles = np.percentile(plat, [10, 50, 90], axis=-1)
        parties = [
            plat.mean(-1),
            plat.std(-1),
            quantiles[0],
            quantiles[1],
            quantiles[2],
        ]
        if multispectral:
            for a, b in INDICES.values():
                ind = _indice(x, a, b).reshape(len(x), -1)
                parties += [ind.mean(-1, keepdims=True), ind.std(-1, keepdims=True)]
        blocs.append(np.concatenate(parties, axis=1))
    return np.concatenate(blocs, axis=0)
