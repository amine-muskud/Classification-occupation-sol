from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

PARTS = (0.6, 0.2, 0.2)
ENTRAINEMENT, VALIDATION, TEST = 0, 1, 2
DISTANCE_VOISINE_KM = 0.66
NOMS_PARTS = {ENTRAINEMENT: "entraînement", VALIDATION: "validation", TEST: "test"}


def aleatoire(etiquettes, graine: int = 0, parts=PARTS) -> np.ndarray:
    etiquettes = np.asarray(etiquettes)
    idx = np.arange(len(etiquettes))
    train, reste = train_test_split(
        idx, train_size=parts[0], stratify=etiquettes, random_state=graine
    )
    val, test = train_test_split(
        reste,
        train_size=parts[1] / (parts[1] + parts[2]),
        stratify=etiquettes[reste],
        random_state=graine,
    )
    code = np.empty(len(idx), dtype=np.int8)
    code[train], code[val], code[test] = ENTRAINEMENT, VALIDATION, TEST
    return code


def blocs(x, y, taille_km: float) -> np.ndarray:
    pas = taille_km * 1000.0
    cases = np.stack([np.floor(np.asarray(x) / pas), np.floor(np.asarray(y) / pas)], axis=1)
    _, ident = np.unique(cases, axis=0, return_inverse=True)
    return ident.ravel()


def spatial(x, y, etiquettes, graine: int = 0, taille_km: float = 50.0, parts=PARTS):
    etiquettes = np.asarray(etiquettes)
    ident = blocs(x, y, taille_km)
    n_blocs = ident.max() + 1
    n_classes = etiquettes.max() + 1
    contenu = np.zeros((n_blocs, n_classes))
    np.add.at(contenu, (ident, etiquettes), 1)
    cible = np.outer(np.asarray(parts), contenu.sum(axis=0))
    courant = np.zeros_like(cible)
    rng = np.random.default_rng(graine)
    ordre = rng.permutation(n_blocs)
    ordre = ordre[np.argsort(-contenu[ordre].sum(axis=1), kind="stable")]
    affectation = np.empty(n_blocs, dtype=np.int8)
    for b in ordre:
        manque = ((cible - courant) * contenu[b]).sum(axis=1) / cible.sum(axis=1)
        k = int(np.argmax(manque))
        affectation[b] = k
        courant[k] += contenu[b]
    return affectation[ident]


def distance_plus_proche(xy_reference, xy_requete) -> np.ndarray:
    voisins = NearestNeighbors(n_neighbors=1).fit(np.asarray(xy_reference))
    distances, _ = voisins.kneighbors(np.asarray(xy_requete))
    return distances[:, 0] / 1000.0


def resume(code, etiquettes) -> dict:
    code = np.asarray(code)
    etiquettes = np.asarray(etiquettes)
    n_classes = etiquettes.max() + 1
    return {
        NOMS_PARTS[k]: {
            "n": int((code == k).sum()),
            "par_classe": np.bincount(etiquettes[code == k], minlength=n_classes).tolist(),
        }
        for k in (ENTRAINEMENT, VALIDATION, TEST)
    }


def depuis_listes(fichiers, listes: dict) -> np.ndarray:
    position = {nom.rsplit(".", 1)[0]: i for i, nom in enumerate(fichiers)}
    code = np.full(len(position), -1, dtype=np.int8)
    for partie, noms in listes.items():
        for nom in noms:
            i = position.get(nom.strip().rsplit(".", 1)[0])
            if i is not None:
                code[i] = partie
    return code


def fuite(code, x, y) -> dict:
    code = np.asarray(code)
    xy = np.stack([np.asarray(x), np.asarray(y)], axis=1)
    d = distance_plus_proche(xy[code == ENTRAINEMENT], xy[code == TEST])
    return {
        "mediane_km": float(np.median(d)),
        "p10_km": float(np.percentile(d, 10)),
        "p90_km": float(np.percentile(d, 90)),
        "part_voisine": float((d <= DISTANCE_VOISINE_KM).mean()),
        "part_moins_2km": float((d < 2).mean()),
    }
