import numpy as np
import pytest

from occsol.entrees import Entree, dihedrale


@pytest.fixture
def lot():
    return np.random.default_rng(0).integers(0, 4000, size=(4, 13, 64, 64)).astype(np.uint16)


def test_multispectral(lot):
    entree = Entree("multispectral", np.full(13, 0.2), np.full(13, 0.1), list(range(13)))
    x = entree(lot)
    assert x.shape == (4, 13, 64, 64) and x.dtype == np.float32
    assert entree(lot, canaux_en_premier=False).shape == (4, 64, 64, 13)


@pytest.mark.parametrize("mode", ["rgb_imagenet", "rgb_255"])
def test_rgb(lot, mode):
    x = Entree(mode)(lot)
    assert x.shape == (4, 3, 64, 64)
    if mode == "rgb_255":
        assert 0 <= x.min() and x.max() <= 255


def test_etat(lot):
    entree = Entree("multispectral", np.linspace(0.1, 0.3, 13), np.full(13, 0.05), [3, 2, 1])
    relue = Entree.depuis_etat(entree.etat())
    assert np.allclose(relue(lot), entree(lot), atol=1e-4)


def test_dihedrale_conserve_les_valeurs():
    x = np.random.default_rng(1).normal(size=(16, 3, 8, 8)).astype(np.float32)
    y = dihedrale(x, np.random.default_rng(2))
    for a, b in zip(x, y, strict=True):
        assert np.allclose(np.sort(a.ravel()), np.sort(b.ravel()))
    canaux_fin = dihedrale(
        x.transpose(0, 2, 3, 1), np.random.default_rng(2), canaux_en_premier=False
    )
    assert np.allclose(canaux_fin.transpose(0, 3, 1, 2), y)
