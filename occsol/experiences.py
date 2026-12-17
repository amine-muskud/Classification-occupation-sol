from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.model_selection import train_test_split

from occsol import decoupage, evaluation, variables
from occsol.donnees import RGB, Jeu, statistiques_bandes
from occsol.entrees import Entree

GROUPES_BANDES = {
    "Atmosphère (B01, B09, B10)": [0, 8, 9],
    "Red Edge (B05, B06, B07, B8A)": [4, 5, 6, 12],
    "Proche infrarouge (B08)": [7],
    "Infrarouge court (B11, B12)": [10, 11],
}
PERTURBATIONS = {
    "bruit": [0.0, 0.1, 0.2, 0.4, 0.8],
    "flou": [0.0, 0.5, 1.0, 1.5, 2.0],
    "luminosite": [0.6, 0.8, 1.0, 1.2, 1.4],
    "nuages": [0.0, 0.1, 0.2, 0.3, 0.5],
}
FRACTIONS = {0.01: 100, 0.05: 40, 0.25: 16}
VALIDATION_REDUITE = 1000


@dataclass
class Experience:
    nom: str
    cadre: str
    modele: str
    entree: str
    decoupage: str = "aleatoire"
    graine: int = 0
    epoques: int = 12
    lr: float = 1e-3
    taille_lot: int = 128
    fraction: float = 1.0
    pre_entraine: bool = True
    augmenter: bool = True
    analyses: bool = False
    options: dict = field(default_factory=dict)


TAILLES_BLOCS = (25.0, 50.0, 100.0)
LISTES_TORCHGEO = {
    "torchgeo": ("eurosat-train.txt", "eurosat-val.txt", "eurosat-test.txt"),
    "torchgeo_spatial": (
        "eurosat-spatial-train.txt",
        "eurosat-spatial-val.txt",
        "eurosat-spatial-test.txt",
    ),
}


def decoupages(jeu: Jeu, dossier_donnees=None, taille_km: float = 50.0) -> dict:
    meta = jeu.meta
    codes = {
        "aleatoire": decoupage.aleatoire(jeu.y, graine=0),
        "spatial": decoupage.spatial(meta["x"], meta["y"], jeu.y, graine=0, taille_km=taille_km),
    }
    if dossier_donnees is not None:
        for nom, fichiers in LISTES_TORCHGEO.items():
            chemins = [Path(dossier_donnees) / f for f in fichiers]
            if all(c.exists() for c in chemins):
                listes = {k: c.read_text().split() for k, c in enumerate(chemins)}
                codes[nom] = decoupage.depuis_listes(meta["fichier"], listes)
    return codes


def etude_decoupages(jeu: Jeu, codes: dict) -> dict:
    meta = jeu.meta
    sortie = {}
    for nom, code in codes.items():
        sortie[nom] = {"fuite": decoupage.fuite(code, meta["x"], meta["y"])}
        sortie[nom].update(decoupage.resume(code, jeu.y))
    for taille in TAILLES_BLOCS:
        code = decoupage.spatial(meta["x"], meta["y"], jeu.y, graine=0, taille_km=taille)
        sortie[f"blocs_{int(taille)}km"] = {
            "fuite": decoupage.fuite(code, meta["x"], meta["y"]),
            "n_blocs": int(decoupage.blocs(meta["x"], meta["y"], taille).max() + 1),
        }
        sortie[f"blocs_{int(taille)}km"].update(decoupage.resume(code, jeu.y))
    return sortie


def plan() -> list[Experience]:
    sortie = []
    for dec in ("aleatoire", "spatial", "torchgeo", "torchgeo_spatial"):
        sortie += [
            Experience(f"{dec}__majoritaire", "sklearn", "majoritaire", "aucune", dec),
            Experience(f"{dec}__hgb_rgb", "sklearn", "hgb", "stats_rgb", dec),
            Experience(f"{dec}__hgb_ms", "sklearn", "hgb", "stats_ms", dec),
        ]
    for dec in ("aleatoire", "spatial"):
        sortie += [
            Experience(
                f"{dec}__torch_resnet18_ms",
                "torch",
                "resnet18",
                "ms",
                dec,
                analyses=True,
            ),
            Experience(f"{dec}__torch_resnet18_rgb", "torch", "resnet18", "rgb_imagenet", dec),
            Experience(
                f"{dec}__keras_efficientnet_rgb",
                "keras",
                "efficientnet",
                "rgb_255",
                dec,
                analyses=True,
            ),
            Experience(f"{dec}__torch_petit_cnn_ms", "torch", "petit_cnn", "ms", dec),
        ]
    sortie += [
        Experience("aleatoire__keras_petit_cnn_ms", "keras", "petit_cnn", "ms"),
        Experience(
            "aleatoire__torch_resnet18_ms_sans_pre",
            "torch",
            "resnet18",
            "ms",
            pre_entraine=False,
        ),
        Experience(
            "aleatoire__torch_resnet18_ms_sans_aug",
            "torch",
            "resnet18",
            "ms",
            augmenter=False,
        ),
        Experience(
            "torchgeo_spatial__torch_resnet18_ms",
            "torch",
            "resnet18",
            "ms",
            "torchgeo_spatial",
        ),
        Experience(
            "spatial__torch_resnet18_ms_nuages",
            "torch",
            "resnet18",
            "ms",
            "spatial",
            analyses=True,
            options={"nuages": 0.5},
        ),
    ]
    for dec in ("spatial",):
        for graine in (1, 2):
            sortie.append(
                Experience(
                    f"{dec}__torch_resnet18_ms_g{graine}",
                    "torch",
                    "resnet18",
                    "ms",
                    dec,
                    graine,
                )
            )
    for fraction, epoques in FRACTIONS.items():
        for entree in ("ms", "rgb_imagenet"):
            court = "ms" if entree == "ms" else "rgb"
            sortie.append(
                Experience(
                    f"aleatoire__torch_resnet18_{court}_f{fraction}",
                    "torch",
                    "resnet18",
                    entree,
                    epoques=epoques,
                    fraction=fraction,
                )
            )
        sortie.append(
            Experience(
                f"aleatoire__hgb_ms_f{fraction}",
                "sklearn",
                "hgb",
                "stats_ms",
                fraction=fraction,
            )
        )
    return sortie


def indices(code, partie) -> np.ndarray:
    return np.flatnonzero(np.asarray(code) == partie)


def _sous_echantillon(idx, y, fraction, graine):
    if fraction >= 1.0:
        return idx
    garde, _ = train_test_split(idx, train_size=fraction, stratify=y[idx], random_state=graine)
    return np.sort(garde)


def construire_entree(nom: str, ms, idx_train, graine: int) -> Entree | None:
    if nom in ("ms", "rgb"):
        moyenne, ecart = statistiques_bandes(ms, idx_train, graine=graine)
        bandes = list(range(13)) if nom == "ms" else RGB
        return Entree("multispectral", moyenne, ecart, bandes)
    if nom in ("rgb_imagenet", "rgb_255"):
        return Entree(nom)
    return None


def _variables(jeu: Jeu, multispectral: bool, cache) -> np.ndarray:
    if cache is not None:
        chemin = Path(cache) / f"variables_{'ms' if multispectral else 'rgb'}.npy"
        if chemin.exists():
            return np.load(chemin)
    x = variables.statistiques(jeu.ms, multispectral=multispectral)
    if cache is not None:
        np.save(chemin, x)
    return x


def _modele(exp: Experience, entree: Entree):
    n = entree.n_canaux
    if exp.cadre == "torch":
        from occsol import modeles_torch as mt

        if exp.modele == "petit_cnn":
            return mt.PetitCNN(n)
        if exp.modele == "resnet18":
            return mt.ResNet18(
                n,
                pre_entraine=exp.pre_entraine,
                positions_rgb=RGB if n == 13 else None,
                sans_maxpool=exp.options.get("sans_maxpool", False),
            )
    if exp.cadre == "keras":
        from occsol import modeles_keras as mk

        if exp.modele == "petit_cnn":
            return mk.petit_cnn(n)
        if exp.modele == "efficientnet":
            return mk.efficientnet(pre_entraine=exp.pre_entraine)
    raise ValueError(f"modèle inconnu : {exp.cadre}/{exp.modele}")


def _predicteur(exp: Experience, modele, entree: Entree):
    if exp.cadre == "torch":
        from occsol import modeles_torch as mt

        return lambda ms: mt.predire(modele, entree, ms)
    from occsol import modeles_keras as mk

    return lambda ms: mk.predire(modele, entree, ms)


def _analyses(exp, predire, jeu, idx_test, entree, graine):
    rng = np.random.default_rng(graine)
    idx = np.sort(rng.choice(idx_test, size=min(2000, len(idx_test)), replace=False))
    ms = np.asarray(jeu.ms[idx])
    y = jeu.y[idx]

    def exactitude(x):
        return float((predire(x).argmax(1) == y).mean())

    robustesse = {}
    for nom, niveaux in PERTURBATIONS.items():
        robustesse[nom] = []
        for niveau in niveaux:
            if nom == "bruit":
                x = evaluation.bruit(ms, niveau, graine)
            elif nom == "flou":
                x = evaluation.flou(ms, niveau)
            elif nom == "luminosite":
                x = evaluation.luminosite(ms, niveau)
            else:
                x = evaluation.nuages(ms, niveau, graine)
            robustesse[nom].append({"niveau": niveau, "accuracy": exactitude(x)})
    sortie = {"robustesse": robustesse, "n_analyse": len(idx)}
    if entree is not None and entree.mode == "multispectral" and len(entree.bandes) == 13:
        sortie["bandes_manquantes"] = {
            nom: exactitude(evaluation.sans_bandes(ms, groupe, entree.moyenne))
            for nom, groupe in GROUPES_BANDES.items()
        }
        sortie["importance_bandes"] = evaluation.importance_bandes(predire, ms, y, graine=graine)
    return sortie


def lancer(exp: Experience, jeu: Jeu, codes: dict, dossier, journal=print) -> dict:
    dossier = Path(dossier)
    (dossier / "modeles").mkdir(parents=True, exist_ok=True)
    y = jeu.y
    code = codes[exp.decoupage]
    idx_train = _sous_echantillon(indices(code, 0), y, exp.fraction, exp.graine)
    idx_val, idx_test = indices(code, 1), indices(code, 2)
    idx_selection = idx_val
    if exp.fraction < 1.0 and len(idx_val) > VALIDATION_REDUITE:
        idx_selection, _ = train_test_split(
            idx_val,
            train_size=VALIDATION_REDUITE,
            stratify=y[idx_val],
            random_state=exp.graine,
        )
        idx_selection = np.sort(idx_selection)
    debut = time.time()
    entree = construire_entree(exp.entree, jeu.ms, idx_train, exp.graine)
    historique, n_parametres, predire = [], None, None
    if exp.cadre == "sklearn":
        from sklearn.dummy import DummyClassifier
        from sklearn.ensemble import HistGradientBoostingClassifier

        if exp.modele == "majoritaire":
            x = np.zeros((len(jeu), 1))
            modele = DummyClassifier(strategy="most_frequent")
        else:
            x = _variables(jeu, exp.entree == "stats_ms", dossier)
            modele = HistGradientBoostingClassifier(
                max_iter=500,
                learning_rate=0.1,
                early_stopping=len(idx_train) >= 1000,
                random_state=exp.graine,
            )
        debut = time.time()
        modele.fit(x[idx_train], y[idx_train])
        duree = time.time() - debut
        t0 = time.perf_counter()
        logits_test = np.log(np.clip(modele.predict_proba(x[idx_test]), 1e-9, 1))
        duree_inference = time.perf_counter() - t0
        logits_val = np.log(np.clip(modele.predict_proba(x[idx_val]), 1e-9, 1))
    else:
        modele = _modele(exp, entree)
        if exp.cadre == "torch":
            from occsol import modeles_torch as mt

            mt.configurer()
            n_parametres = mt.n_parametres(modele)
            historique = mt.entrainer(
                modele,
                entree,
                jeu.ms,
                y,
                idx_train,
                idx_selection,
                epoques=exp.epoques,
                taille_lot=exp.taille_lot,
                lr=exp.lr,
                augmenter=exp.augmenter,
                graine=exp.graine,
                journal=lambda ligne: journal(f"{exp.nom} {ligne}"),
                nuages=exp.options.get("nuages", 0.0),
            )
        else:
            from occsol import modeles_keras as mk

            mk.configurer()
            n_parametres = int(modele.count_params())
            historique = mk.entrainer(
                modele,
                entree,
                jeu.ms,
                y,
                idx_train,
                idx_selection,
                epoques=exp.epoques,
                taille_lot=exp.taille_lot,
                lr=exp.lr,
                augmenter=exp.augmenter,
                graine=exp.graine,
                journal=lambda ligne: journal(f"{exp.nom} {ligne}"),
            )
        duree = time.time() - debut
        predire = _predicteur(exp, modele, entree)
        logits_val = predire(jeu.ms[idx_val])
        t0 = time.perf_counter()
        logits_test = predire(jeu.ms[idx_test])
        duree_inference = time.perf_counter() - t0
        _sauver_modele(exp, modele, entree, dossier / "modeles")
    y_test, y_val = y[idx_test], y[idx_val]
    t = evaluation.temperature(logits_val, y_val)
    proba = softmax(logits_test, axis=1)
    resultat = {
        "experience": asdict(exp),
        "n_entrainement": int(len(idx_train)),
        "n_test": int(len(idx_test)),
        "n_parametres": n_parametres,
        "duree_entrainement_s": duree,
        "inference_ms_par_image": 1000 * duree_inference / len(idx_test),
        "historique": historique,
        "test": evaluation.metriques(y_test, proba),
        "validation_accuracy": float((logits_val.argmax(1) == y_val).mean()),
        "intervalles": evaluation.bootstrap(y_test, proba.argmax(1), graine=exp.graine),
        "temperature": t,
        "ece_apres_temperature": evaluation.ece(
            y_test, evaluation.appliquer_temperature(logits_test, t)
        ),
        "fiabilite": evaluation.fiabilite(y_test, proba),
    }
    if exp.analyses and predire is not None:
        resultat["analyses"] = _analyses(exp, predire, jeu, idx_test, entree, exp.graine)
    np.savez_compressed(
        dossier / f"{exp.nom}.npz",
        idx_test=idx_test,
        logits_test=logits_test.astype(np.float32),
        logits_val=logits_val.astype(np.float32),
    )
    (dossier / f"{exp.nom}.json").write_text(
        json.dumps(resultat, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    journal(
        f"{exp.nom} terminé en {duree / 60:.1f} min : accuracy {resultat['test']['accuracy']:.4f}, "
        f"F1 macro {resultat['test']['f1_macro']:.4f}"
    )
    return resultat


def _sauver_modele(exp: Experience, modele, entree: Entree, dossier: Path) -> None:
    from occsol.inference import enregistrer_entree

    enregistrer_entree(entree, dossier / f"{exp.nom}.entree.json")
    if exp.cadre == "torch":
        import torch

        torch.save(modele.state_dict(), dossier / f"{exp.nom}.pt")
    else:
        modele.save(dossier / f"{exp.nom}.keras")


def experience(nom: str) -> Experience:
    for exp in plan():
        if exp.nom == nom:
            return exp
    raise KeyError(nom)


def charger_modele(exp: Experience, dossier):
    from occsol.inference import charger_entree

    dossier = Path(dossier) / "modeles"
    entree = charger_entree(dossier / f"{exp.nom}.entree.json")
    if exp.cadre == "torch":
        import torch

        modele = _modele(replace(exp, pre_entraine=False), entree)
        modele.load_state_dict(torch.load(dossier / f"{exp.nom}.pt", weights_only=True))
        modele.eval()
    else:
        import keras

        modele = keras.models.load_model(dossier / f"{exp.nom}.keras")
    return modele, entree
