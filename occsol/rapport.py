from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from occsol import decoupage
from occsol.donnees import BANDES, CLASSES, NOMS

LIBELLES = {
    "majoritaire": "Classe majoritaire",
    "hgb_rgb": "Gradient boosting, statistiques RGB",
    "hgb_ms": "Gradient boosting, statistiques 13 bandes",
    "torch_petit_cnn_ms": "CNN compact 13 bandes, PyTorch",
    "keras_petit_cnn_ms": "CNN compact 13 bandes, Keras",
    "torch_resnet18_rgb": "ResNet18 RGB, PyTorch",
    "torch_resnet18_ms": "ResNet18 13 bandes, PyTorch",
    "keras_efficientnet_rgb": "EfficientNetB0 RGB, Keras",
    "torch_resnet18_ms_sans_pre": "ResNet18 13 bandes sans poids ImageNet",
    "torch_resnet18_ms_sans_aug": "ResNet18 13 bandes sans augmentation",
    "torch_resnet18_ms_nuages": "ResNet18 13 bandes, augmentation nuages",
}
ORDRE = list(LIBELLES)
DECOUPAGES = ("aleatoire", "spatial", "torchgeo", "torchgeo_spatial")
TAILLE_BLOC_KM = 50.0
N_BOOTSTRAP = 2000


def charger(resultats) -> dict:
    sortie = {}
    for chemin in sorted(Path(resultats).glob("*.json")):
        r = json.loads(chemin.read_text(encoding="utf-8"))
        with np.load(chemin.with_suffix(".npz")) as f:
            r["idx_test"] = f["idx_test"]
            r["pred_test"] = f["logits_test"].argmax(1)
        sortie[chemin.stem] = r
    return sortie


def _cle(nom: str) -> str:
    return nom.split("__", 1)[1]


def bootstrap_blocs(correct, blocs, n: int = N_BOOTSTRAP, graine: int = 0):
    correct = np.asarray(correct, dtype=float)
    _, blocs = np.unique(blocs, return_inverse=True)
    somme = np.bincount(blocs, weights=correct)
    effectif = np.bincount(blocs).astype(float)
    rng = np.random.default_rng(graine)
    tirages = rng.integers(0, len(somme), size=(n, len(somme)))
    valeurs = somme[tirages].sum(axis=1) / effectif[tirages].sum(axis=1)
    return float(np.percentile(valeurs, 2.5)), float(np.percentile(valeurs, 97.5))


def _ligne(nom, r, y, blocs) -> dict:
    exp = r["experience"]
    idx = r["idx_test"]
    correct = r["pred_test"] == y[idx]
    bas, haut = bootstrap_blocs(correct, blocs[idx])
    epoques = [h["secondes"] for h in r["historique"]]
    return {
        "nom": nom,
        "decoupage": exp["decoupage"],
        "modele": _cle(nom),
        "libelle": LIBELLES.get(_cle(nom).split("_g")[0].split("_f0")[0], _cle(nom)),
        "cadre": exp["cadre"],
        "graine": exp["graine"],
        "fraction": exp["fraction"],
        "n_entrainement": r["n_entrainement"],
        "n_test": r["n_test"],
        "n_parametres": r["n_parametres"],
        "accuracy": r["test"]["accuracy"],
        "accuracy_ic_bas": bas,
        "accuracy_ic_haut": haut,
        "f1_macro": r["test"]["f1_macro"],
        "ece": r["test"]["ece"],
        "ece_temperature": r["ece_apres_temperature"],
        "temperature": r["temperature"],
        "log_loss": r["test"]["log_loss"],
        "minutes_entrainement": r["duree_entrainement_s"] / 60,
        "secondes_par_epoque": float(np.median(epoques)) if epoques else None,
        "epoques": len(epoques),
        "inference_ms_par_image": r["inference_ms_par_image"],
    }


def ecart_apparie(y, ra, rb, blocs, n: int = N_BOOTSTRAP, graine: int = 0) -> dict:
    assert np.array_equal(ra["idx_test"], rb["idx_test"])
    idx = ra["idx_test"]
    d = (ra["pred_test"] == y[idx]).astype(float) - (rb["pred_test"] == y[idx]).astype(float)
    _, b = np.unique(blocs[idx], return_inverse=True)
    somme = np.bincount(b, weights=d)
    effectif = np.bincount(b).astype(float)
    rng = np.random.default_rng(graine)
    tirages = rng.integers(0, len(somme), size=(n, len(somme)))
    valeurs = somme[tirages].sum(axis=1) / effectif[tirages].sum(axis=1)
    return {
        "ecart": float(d.mean()),
        "ic_bas": float(np.percentile(valeurs, 2.5)),
        "ic_haut": float(np.percentile(valeurs, 97.5)),
    }


COMPARAISONS = [
    ("torch_resnet18_ms", "torch_resnet18_rgb", "13 bandes contre RGB, même ResNet18"),
    ("torch_resnet18_ms", "keras_efficientnet_rgb", "ResNet18 13 bandes contre EfficientNetB0 RGB"),
    ("torch_resnet18_ms", "hgb_ms", "ResNet18 contre gradient boosting, 13 bandes"),
    ("torch_resnet18_ms", "torch_petit_cnn_ms", "ResNet18 contre CNN compact, 13 bandes"),
    (
        "torch_resnet18_ms",
        "torch_resnet18_ms_sans_pre",
        "Poids ImageNet contre initialisation aléatoire",
    ),
    ("torch_resnet18_ms", "torch_resnet18_ms_sans_aug", "Augmentation contre sans augmentation"),
    ("torch_petit_cnn_ms", "keras_petit_cnn_ms", "Même CNN compact, PyTorch contre Keras"),
    ("torch_resnet18_ms_nuages", "torch_resnet18_ms", "Augmentation nuages contre sans"),
]


def produire(resultats, rapports, meta: pd.DataFrame) -> dict:
    rapports = Path(rapports)
    rapports.mkdir(exist_ok=True)
    r = charger(resultats)
    y = meta["label"].to_numpy()
    blocs = decoupage.blocs(meta["x"], meta["y"], TAILLE_BLOC_KM)
    lignes = pd.DataFrame([_ligne(nom, v, y, blocs) for nom, v in r.items()])
    lignes.to_csv(rapports / "resultats.csv", index=False, float_format="%.5f")
    synthese = {"classes": CLASSES, "noms": [NOMS[c] for c in CLASSES], "bandes": BANDES}

    def ligne(dec, cle):
        sel = lignes[(lignes["decoupage"] == dec) & (lignes["modele"] == cle)]
        return None if sel.empty else sel.iloc[0].to_dict()

    synthese["principal"] = {
        dec: [ligne(dec, cle) for cle in ORDRE if ligne(dec, cle) is not None] for dec in DECOUPAGES
    }
    synthese["graines"] = {}
    for dec in ("aleatoire", "spatial"):
        sel = lignes[
            (lignes["decoupage"] == dec) & lignes["modele"].str.match(r"torch_resnet18_ms(_g\d)?$")
        ]
        synthese["graines"][dec] = {
            "n": len(sel),
            "accuracy": sel["accuracy"].tolist(),
            "moyenne": float(sel["accuracy"].mean()) if len(sel) else None,
            "ecart_type": float(sel["accuracy"].std(ddof=1)) if len(sel) > 1 else None,
        }
    synthese["comparaisons"] = {}
    for dec in ("aleatoire", "spatial"):
        synthese["comparaisons"][dec] = []
        for a, b, texte in COMPARAISONS:
            na, nb = f"{dec}__{a}", f"{dec}__{b}"
            if na in r and nb in r:
                d = ecart_apparie(y, r[na], r[nb], blocs)
                d.update({"a": a, "b": b, "texte": texte})
                synthese["comparaisons"][dec].append(d)
    courbe = []
    for _, rang in lignes[lignes["decoupage"] == "aleatoire"].iterrows():
        base = rang["modele"].split("_f0")[0]
        if base in ("torch_resnet18_ms", "torch_resnet18_rgb", "hgb_ms") and rang["graine"] == 0:
            courbe.append(
                {
                    "modele": base,
                    "fraction": rang["fraction"],
                    "n": rang["n_entrainement"],
                    "accuracy": rang["accuracy"],
                }
            )
    synthese["courbe_apprentissage"] = sorted(courbe, key=lambda c: (c["modele"], c["fraction"]))
    synthese["detail"] = {}
    for nom, v in r.items():
        if v["experience"]["graine"] != 0 or v["experience"]["fraction"] != 1.0:
            continue
        synthese["detail"][nom] = {
            "f1_par_classe": v["test"]["par_classe"]["f1"],
            "confusion": v["test"]["confusion"],
            "fiabilite": v["fiabilite"],
            "historique": v["historique"],
            "analyses": v.get("analyses"),
        }
    (rapports / "synthese.json").write_text(
        json.dumps(synthese, indent=1, ensure_ascii=False, default=float), encoding="utf-8"
    )
    print(
        lignes[(lignes["graine"] == 0) & (lignes["fraction"] == 1.0)][
            [
                "nom",
                "accuracy",
                "accuracy_ic_bas",
                "accuracy_ic_haut",
                "f1_macro",
                "ece",
                "minutes_entrainement",
            ]
        ].to_string(index=False, float_format=lambda v: f"{v:.4f}")
    )
    return synthese
