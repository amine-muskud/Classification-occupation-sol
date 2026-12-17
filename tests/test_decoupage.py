import numpy as np

from occsol import decoupage
from occsol.decoupage import ENTRAINEMENT, TEST, VALIDATION


def test_aleatoire_stratifie():
    y = np.repeat(np.arange(10), 50)
    code = decoupage.aleatoire(y, graine=1)
    assert set(np.unique(code)) == {ENTRAINEMENT, VALIDATION, TEST}
    for partie, part in zip((ENTRAINEMENT, VALIDATION, TEST), decoupage.PARTS, strict=True):
        assert np.bincount(y[code == partie]).tolist() == [int(50 * part)] * 10


def test_spatial_ne_coupe_aucun_bloc():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1_000_000, 3000)
    y_geo = rng.uniform(0, 1_000_000, 3000)
    etiquettes = rng.integers(0, 10, 3000)
    code = decoupage.spatial(x, y_geo, etiquettes, taille_km=50)
    blocs = decoupage.blocs(x, y_geo, 50)
    for b in np.unique(blocs):
        assert len(np.unique(code[blocs == b])) == 1
    proportions = np.bincount(code, minlength=3) / len(code)
    assert np.allclose(proportions, decoupage.PARTS, atol=0.05)


def test_depuis_listes():
    fichiers = ["A_1.tif", "A_2.tif", "B_1.tif", "B_2.tif"]
    listes = {ENTRAINEMENT: ["A_1.jpg", "B_1.jpg"], TEST: ["A_2.jpg"]}
    assert decoupage.depuis_listes(fichiers, listes).tolist() == [0, 2, 0, -1]


def test_fuite_et_distance():
    x = np.array([0.0, 1000.0, 50_000.0, 51_000.0])
    y = np.zeros(4)
    code = np.array([ENTRAINEMENT, TEST, ENTRAINEMENT, TEST])
    fuite = decoupage.fuite(code, x, y)
    assert fuite["mediane_km"] == 1.0
    assert fuite["part_moins_2km"] == 1.0


def test_resume():
    code = np.array([0, 0, 1, 2])
    resume = decoupage.resume(code, np.array([0, 1, 1, 0]))
    assert resume["entraînement"]["n"] == 2
    assert resume["test"]["par_classe"] == [1, 0]
