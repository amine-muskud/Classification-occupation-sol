from pathlib import Path

import numpy as np
import pytest

from occsol import application
from occsol.donnees import BANDES, CLASSES
from tests.conftest import geotiff, image_classe

RACINE = Path(__file__).resolve().parents[1]
DEMO = RACINE / "demo"
necessite_demo = pytest.mark.skipif(
    not (DEMO / "echantillon.npz").exists(), reason="échantillon de démonstration absent"
)


@necessite_demo
@pytest.mark.parametrize("nom", list(application.MODELES))
def test_modeles_de_demo(nom):
    echantillon = application.charger_echantillon(DEMO / "echantillon.npz")
    modele = application.charger_modele(nom, DEMO / "modeles")
    proba = application.probabilites(modele, echantillon["ms"])
    assert proba.shape == (len(echantillon["y"]), len(CLASSES))
    assert np.allclose(proba.sum(axis=1), 1, atol=1e-4)
    assert (proba.argmax(1) == echantillon["y"]).mean() >= 0.8


def test_lecture_geotiff():
    image = image_classe(3, np.random.default_rng(0))
    relue = application.lire_tif(geotiff(image, 400_000, 5_000_000))
    assert np.array_equal(relue, image)
    with pytest.raises(ValueError):
        application.lire_tif(geotiff(image[:, :32, :32], 400_000, 5_000_000))


def test_compositions():
    ms = image_classe(7, np.random.default_rng(1))
    assert application.composition(ms, ["B08", "B04", "B03"]).shape == (64, 64, 3)
    assert application.ndvi(ms) > 0.3
    assert len(BANDES) == ms.shape[0]


@necessite_demo
def test_application_streamlit():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=120).run()
    assert not app.exception
    assert app.metric[0].label == "Classe prédite"
    app.selectbox[0].select(5).run()
    assert not app.exception
