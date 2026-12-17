import numpy as np
import pytest

from occsol import decoupage, donnees
from occsol import modeles_keras as mk
from occsol.entrees import Entree
from occsol.inference import ModeleTflite


@pytest.fixture(scope="module")
def entree(jeu):
    moyenne, ecart = donnees.statistiques_bandes(jeu.ms, np.arange(len(jeu)))
    return Entree("multispectral", moyenne, ecart, list(range(13)))


@pytest.fixture(scope="module")
def modele(jeu, entree):
    code = decoupage.aleatoire(jeu.y, graine=0)
    modele = mk.petit_cnn(13, largeurs=(8, 16))
    historique = mk.entrainer(
        modele,
        entree,
        jeu.ms,
        jeu.y,
        np.flatnonzero(code == 0),
        np.flatnonzero(code == 1),
        epoques=20,
        taille_lot=8,
        lr=1e-2,
    )
    modele.historique_test = historique
    return modele


def test_apprentissage(modele):
    assert len(modele.historique_test) == 20
    assert max(h["accuracy_validation"] for h in modele.historique_test) >= 0.5


def test_efficientnet_sans_poids():
    sortie = mk.efficientnet(pre_entraine=False)(np.zeros((1, 64, 64, 3), dtype=np.float32))
    assert tuple(sortie.shape) == (1, 10)


def test_export_tflite(jeu, entree, modele, tmp_path):
    reference = mk.predire(modele, entree, jeu.ms[:9])
    taille = mk.exporter_tflite(modele, tmp_path / "f.tflite")
    assert taille > 0
    flottant = ModeleTflite(tmp_path / "f.tflite", entree)
    assert np.allclose(flottant.predire(jeu.ms[:9]), reference, atol=1e-3)
    calibration = entree(jeu.ms[:20], canaux_en_premier=False)
    reference_jeu = mk.predire(modele, entree, jeu.ms).argmax(1)
    for mode in ("float16", "poids_int8", "int8"):
        chemin = tmp_path / f"{mode}.tflite"
        assert mk.exporter_tflite(modele, chemin, mode, calibration) < taille
        quantifie = ModeleTflite(chemin, entree)
        accord = (quantifie.predire(jeu.ms).argmax(1) == reference_jeu).mean()
        assert accord >= 0.8
