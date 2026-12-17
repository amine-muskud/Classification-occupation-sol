from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]
NOMS = {
    "AnnualCrop": "Cultures annuelles",
    "Forest": "Forêt",
    "HerbaceousVegetation": "Végétation herbacée",
    "Highway": "Route",
    "Industrial": "Zone industrielle",
    "Pasture": "Prairie",
    "PermanentCrop": "Cultures permanentes",
    "Residential": "Zone résidentielle",
    "River": "Rivière",
    "SeaLake": "Mer ou lac",
}
BANDES = [
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B09",
    "B10",
    "B11",
    "B12",
    "B8A",
]
RGB = [3, 2, 1]
TAILLE = 64
ECHELLE = 10000.0


@dataclass
class Jeu:
    ms: np.ndarray
    meta: pd.DataFrame

    @property
    def y(self) -> np.ndarray:
        return self.meta["label"].to_numpy()

    def __len__(self) -> int:
        return len(self.meta)

    def sous_ensemble(self, idx) -> Jeu:
        idx = np.asarray(idx)
        return Jeu(np.asarray(self.ms[idx]), self.meta.iloc[idx].reset_index(drop=True))


def bande(nom: str) -> int:
    return BANDES.index(nom)


def _transformateurs(crs, cache: dict):
    from pyproj import Transformer

    cle = crs.to_string()
    if cle not in cache:
        cache[cle] = (
            Transformer.from_crs(crs, "EPSG:4326", always_xy=True),
            Transformer.from_crs(crs, "EPSG:3035", always_xy=True),
        )
    return cache[cle]


def lire_zip(chemin_zip, limite: int | None = None) -> Jeu:
    from rasterio.io import MemoryFile

    with zipfile.ZipFile(chemin_zip) as archive:
        noms = sorted(n for n in archive.namelist() if n.lower().endswith(".tif"))
        if limite is not None:
            noms = noms[:limite]
        ms = np.zeros((len(noms), len(BANDES), TAILLE, TAILLE), dtype=np.uint16)
        lignes = []
        cache: dict = {}
        for i, nom in enumerate(noms):
            classe = Path(nom).parent.name
            with MemoryFile(archive.read(nom)) as fichier, fichier.open() as source:
                image = source.read()
                if image.shape != ms.shape[1:]:
                    raise ValueError(f"{nom} : forme inattendue {image.shape}")
                ms[i] = image
                cx, cy = source.transform @ (source.width / 2, source.height / 2)
                vers_lonlat, vers_laea = _transformateurs(source.crs, cache)
                lon, lat = vers_lonlat.transform(cx, cy)
                x, y = vers_laea.transform(cx, cy)
                epsg = source.crs.to_epsg()
            lignes.append(
                {
                    "fichier": Path(nom).name,
                    "classe": classe,
                    "label": CLASSES.index(classe),
                    "lon": lon,
                    "lat": lat,
                    "x": x,
                    "y": y,
                    "epsg": epsg,
                }
            )
    return Jeu(ms, pd.DataFrame(lignes))


def enregistrer(jeu: Jeu, dossier) -> None:
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    np.save(dossier / "ms.npy", jeu.ms)
    jeu.meta.to_csv(dossier / "meta.csv", index=False)


def charger(dossier, memoire: bool = True) -> Jeu:
    dossier = Path(dossier)
    ms = np.load(dossier / "ms.npy", mmap_mode="r" if memoire else None)
    meta = pd.read_csv(dossier / "meta.csv")
    return Jeu(ms, meta)


def statistiques_bandes(ms, idx, n_max: int = 4000, graine: int = 0):
    rng = np.random.default_rng(graine)
    idx = np.asarray(idx)
    choix = np.sort(rng.choice(idx, size=min(n_max, len(idx)), replace=False))
    x = np.asarray(ms[choix], dtype=np.float32) / ECHELLE
    return x.mean(axis=(0, 2, 3)), x.std(axis=(0, 2, 3)) + 1e-6
