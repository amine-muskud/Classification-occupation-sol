import json
from dataclasses import replace

import numpy as np
import pytest

from occsol import decoupage, experiences, rapport
from occsol.experiences import Experience


@pytest.fixture(scope="module")
def codes(jeu):
    return {"aleatoire": decoupage.aleatoire(jeu.y, graine=0)}


def test_plan_coherent():
    plan = experiences.plan()
    noms = [e.nom for e in plan]
    assert len(noms) == len(set(noms))
    assert {e.decoupage for e in plan} <= {"aleatoire", "spatial", "torchgeo", "torchgeo_spatial"}
    assert {e.cadre for e in plan} == {"sklearn", "torch", "keras"}
    assert experiences.experience(noms[5]).nom == noms[5]


@pytest.mark.parametrize(
    "exp",
    [
        Experience("t__majoritaire", "sklearn", "majoritaire", "aucune"),
        Experience("t__hgb_ms", "sklearn", "hgb", "stats_ms"),
        Experience("t__torch_petit_cnn_ms", "torch", "petit_cnn", "ms", epoques=1, analyses=True),
        Experience("t__keras_petit_cnn_ms", "keras", "petit_cnn", "ms", epoques=1),
        Experience(
            "t__torch_petit_cnn_ms_nuages",
            "torch",
            "petit_cnn",
            "ms",
            epoques=1,
            options={"nuages": 0.5},
        ),
    ],
    ids=lambda e: e.nom,
)
def test_lancer(jeu, codes, tmp_path, exp):
    r = experiences.lancer(exp, jeu, codes, tmp_path, journal=lambda _: None)
    assert 0 <= r["test"]["accuracy"] <= 1
    assert (
        r["intervalles"]["accuracy_ic95"][0]
        <= r["test"]["accuracy"]
        <= r["intervalles"]["accuracy_ic95"][1]
    )
    enregistre = json.loads((tmp_path / f"{exp.nom}.json").read_text(encoding="utf-8"))
    assert enregistre["n_test"] == int((codes["aleatoire"] == 2).sum())
    with np.load(tmp_path / f"{exp.nom}.npz") as f:
        assert f["logits_test"].shape == (enregistre["n_test"], 10)
    if exp.analyses:
        assert set(r["analyses"]["robustesse"]) == set(experiences.PERTURBATIONS)
        assert len(r["analyses"]["importance_bandes"]) == 13
    if exp.cadre != "sklearn":
        modele, entree = experiences.charger_modele(exp, tmp_path)
        with np.load(tmp_path / f"{exp.nom}.npz") as f:
            logits = f["logits_test"]
            idx = f["idx_test"]
        if exp.cadre == "torch":
            from occsol import modeles_torch as mt

            relus = mt.predire(modele, entree, jeu.ms[idx])
        else:
            from occsol import modeles_keras as mk

            relus = mk.predire(modele, entree, jeu.ms[idx])
        assert np.allclose(relus, logits, atol=1e-4)


def test_fraction_reduit_l_entrainement(jeu, codes, tmp_path):
    exp = Experience("t__hgb_ms_f", "sklearn", "hgb", "stats_ms", fraction=0.5)
    r = experiences.lancer(exp, jeu, codes, tmp_path, journal=lambda _: None)
    assert r["n_entrainement"] == int((codes["aleatoire"] == 0).sum()) // 2


def test_rapport(jeu, codes, tmp_path):
    base = Experience("aleatoire__hgb_ms", "sklearn", "hgb", "stats_ms")
    for exp in (base, replace(base, nom="aleatoire__hgb_rgb", entree="stats_rgb")):
        experiences.lancer(exp, jeu, codes, tmp_path / "res", journal=lambda _: None)
    synthese = rapport.produire(tmp_path / "res", tmp_path / "rap", jeu.meta)
    lignes = synthese["principal"]["aleatoire"]
    assert [ligne["modele"] for ligne in lignes] == ["hgb_rgb", "hgb_ms"]
    for ligne in lignes:
        assert ligne["accuracy_ic_bas"] <= ligne["accuracy"] <= ligne["accuracy_ic_haut"]
    assert (tmp_path / "rap" / "resultats.csv").exists()


def test_bootstrap_blocs():
    correct = np.r_[np.ones(80), np.zeros(20)]
    blocs = np.repeat(np.arange(10), 10)
    bas, haut = rapport.bootstrap_blocs(correct, blocs, n=500)
    assert bas < 0.8 < haut
    assert bas >= 0.5
