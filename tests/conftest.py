from __future__ import annotations

import zipfile

import numpy as np
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from occsol import donnees
from occsol.donnees import BANDES, CLASSES, TAILLE

N_PAR_CLASSE = 6


def geotiff(image: np.ndarray, x0: float, y0: float, crs: str = "EPSG:32632") -> bytes:
    with MemoryFile() as fichier:
        with fichier.open(
            driver="GTiff",
            width=image.shape[2],
            height=image.shape[1],
            count=image.shape[0],
            dtype="uint16",
            crs=crs,
            transform=from_origin(x0, y0, 10, 10),
        ) as destination:
            destination.write(image)
        return fichier.read()


def image_classe(classe: int, rng) -> np.ndarray:
    image = rng.normal(1000, 60, size=(len(BANDES), TAILLE, TAILLE))
    image[classe] += 2500
    return np.clip(image, 0, 65535).astype(np.uint16)


@pytest.fixture(scope="session")
def zip_synthetique(tmp_path_factory):
    rng = np.random.default_rng(0)
    chemin = tmp_path_factory.mktemp("brut") / "EuroSATallBands.zip"
    with zipfile.ZipFile(chemin, "w") as archive:
        i = 0
        for c, classe in enumerate(CLASSES):
            for k in range(N_PAR_CLASSE):
                x0 = 200_000 + (i % 10) * 60_000
                y0 = 5_000_000 + (i // 10) * 60_000
                archive.writestr(
                    f"EuroSATallBands/{classe}/{classe}_{k + 1}.tif",
                    geotiff(image_classe(c, rng), x0, y0),
                )
                i += 1
    return chemin


@pytest.fixture(scope="session")
def jeu(zip_synthetique):
    return donnees.lire_zip(zip_synthetique)
