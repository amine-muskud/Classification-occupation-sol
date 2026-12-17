import numpy as np

from occsol import donnees
from occsol.donnees import BANDES, CLASSES, TAILLE
from tests.conftest import N_PAR_CLASSE


def test_lecture_zip(jeu):
    assert jeu.ms.shape == (len(CLASSES) * N_PAR_CLASSE, len(BANDES), TAILLE, TAILLE)
    assert jeu.ms.dtype == np.uint16
    assert set(jeu.meta.columns) >= {"fichier", "classe", "label", "lon", "lat", "x", "y", "epsg"}
    assert np.bincount(jeu.y).tolist() == [N_PAR_CLASSE] * len(CLASSES)
    assert (jeu.meta["epsg"] == 32632).all()
    assert jeu.meta["lon"].between(3, 15).all()
    assert jeu.meta["lat"].between(40, 55).all()


def test_coordonnees_au_centre(jeu):
    premiere = jeu.meta.iloc[0]
    assert 0 < premiere["x"] < 8_000_000 and 0 < premiere["y"] < 6_000_000


def test_limite(zip_synthetique):
    assert len(donnees.lire_zip(zip_synthetique, limite=7)) == 7


def test_enregistrer_charger(jeu, tmp_path):
    donnees.enregistrer(jeu, tmp_path)
    relu = donnees.charger(tmp_path)
    assert np.array_equal(np.asarray(relu.ms), jeu.ms)
    assert relu.meta["fichier"].tolist() == jeu.meta["fichier"].tolist()


def test_statistiques_bandes(jeu):
    moyenne, ecart = donnees.statistiques_bandes(jeu.ms, np.arange(len(jeu)))
    assert moyenne.shape == ecart.shape == (len(BANDES),)
    assert np.all(ecart > 0)
    assert 0.09 < moyenne.min() < moyenne.max() < 0.13


def test_sous_ensemble(jeu):
    partie = jeu.sous_ensemble([0, 5, 9])
    assert len(partie) == 3 and partie.ms.shape[0] == 3
