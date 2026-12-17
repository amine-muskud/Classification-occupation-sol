import numpy as np
import pytest
import torch

from occsol import decoupage, donnees
from occsol import modeles_torch as mt
from occsol.entrees import Entree
from occsol.inference import ModeleOnnx


@pytest.fixture(scope="module")
def entree(jeu):
    moyenne, ecart = donnees.statistiques_bandes(jeu.ms, np.arange(len(jeu)))
    return Entree("multispectral", moyenne, ecart, list(range(13)))


def test_formes():
    x = torch.zeros(2, 13, 64, 64)
    assert mt.PetitCNN(13)(x).shape == (2, 10)
    resnet = mt.ResNet18(13, pre_entraine=False, positions_rgb=[3, 2, 1])
    assert resnet(x).shape == (2, 10)
    assert resnet.base.conv1.in_channels == 13
    assert mt.ResNet18(3, pre_entraine=False, sans_maxpool=True)(
        torch.zeros(1, 3, 64, 64)
    ).shape == (1, 10)


def test_apprentissage(jeu, entree):
    code = decoupage.aleatoire(jeu.y, graine=0)
    torch.manual_seed(0)
    modele = mt.PetitCNN(13, largeurs=(8, 16))
    historique = mt.entrainer(
        modele,
        entree,
        jeu.ms,
        jeu.y,
        np.flatnonzero(code == 0),
        np.flatnonzero(code == 1),
        epoques=12,
        taille_lot=8,
        lr=3e-3,
    )
    assert len(historique) == 12
    assert max(h["accuracy_validation"] for h in historique) >= 0.5
    logits = mt.predire(modele, entree, jeu.ms, taille_lot=7)
    assert logits.shape == (len(jeu), 10)


def test_gradcam(jeu, entree):
    modele = mt.PetitCNN(13, largeurs=(8, 16))
    cartes = mt.gradcam(modele, entree(jeu.ms[:3]))
    assert cartes.shape == (3, 64, 64)
    assert cartes.min() >= 0 and cartes.max() <= 1


def test_export_onnx(jeu, entree, tmp_path):
    modele = mt.PetitCNN(13, largeurs=(8, 16)).eval()
    chemin = tmp_path / "modele.onnx"
    mt.exporter_onnx(modele, 13, chemin)
    onnx = ModeleOnnx(chemin, entree)
    assert np.allclose(onnx.predire(jeu.ms[:9]), mt.predire(modele, entree, jeu.ms[:9]), atol=1e-4)


def test_gradcam_couche_choisie(jeu, entree):
    modele = mt.ResNet18(13, pre_entraine=False)
    cartes = mt.gradcam(modele, entree(jeu.ms[:2]), couche=modele.base.layer3)
    assert cartes.shape == (2, 64, 64)


def test_augmentation_nuages():
    rng = np.random.default_rng(0)
    brut = rng.integers(500, 1500, size=(32, 13, 64, 64)).astype(np.uint16)
    sortie = mt.ajouter_nuages(brut, 1.0, rng)
    assert sortie.shape == brut.shape and sortie.dtype == brut.dtype
    assert sortie.mean() > brut.mean()
    assert np.array_equal(mt.ajouter_nuages(brut, 0.0, rng), brut)


@pytest.mark.parametrize("methode", ["minmax", "entropy", "percentile"])
def test_quantification_onnx(jeu, entree, tmp_path, methode):
    from occsol.export import onnx_int8

    code = decoupage.aleatoire(jeu.y, graine=0)
    torch.manual_seed(0)
    modele = mt.PetitCNN(13, largeurs=(8, 16))
    mt.entrainer(
        modele,
        entree,
        jeu.ms,
        jeu.y,
        np.flatnonzero(code == 0),
        np.flatnonzero(code == 1),
        epoques=6,
        taille_lot=8,
        lr=3e-3,
    )
    mt.exporter_onnx(modele, 13, tmp_path / "f.onnx")
    onnx_int8(tmp_path / "f.onnx", tmp_path / "q.onnx", entree, np.asarray(jeu.ms[:32]), methode)
    assert (tmp_path / "q.onnx").stat().st_size < (tmp_path / "f.onnx").stat().st_size
    reference = mt.predire(modele, entree, jeu.ms).argmax(1)
    quantifie = ModeleOnnx(tmp_path / "q.onnx", entree).predire(jeu.ms).argmax(1)
    assert (quantifie == reference).mean() >= 0.8
