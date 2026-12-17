from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from occsol.entrees import Entree, dihedrale


def configurer(threads: int = 4) -> None:
    torch.set_num_threads(threads)


def _etage(entree: int, sortie: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(entree, sortie, 3, padding=1, bias=False),
        nn.BatchNorm2d(sortie),
        nn.ReLU(inplace=True),
        nn.Conv2d(sortie, sortie, 3, padding=1, bias=False),
        nn.BatchNorm2d(sortie),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class PetitCNN(nn.Module):
    def __init__(
        self,
        n_canaux: int,
        n_classes: int = 10,
        largeurs=(32, 64, 128, 256),
        dropout=0.3,
    ):
        super().__init__()
        etages = []
        canaux = n_canaux
        for largeur in largeurs:
            etages.append(_etage(canaux, largeur))
            canaux = largeur
        self.extracteur = nn.Sequential(*etages)
        self.tete = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(canaux, n_classes),
        )

    def forward(self, x):
        return self.tete(self.extracteur(x))

    def couche_cam(self) -> nn.Module:
        return self.extracteur[-1][4]


class ResNet18(nn.Module):
    def __init__(
        self,
        n_canaux: int,
        n_classes: int = 10,
        pre_entraine: bool = True,
        positions_rgb=None,
        sans_maxpool: bool = False,
    ):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pre_entraine else None)
        if n_canaux != 3:
            ancien = base.conv1.weight.data
            nouveau = ancien.mean(dim=1, keepdim=True).repeat(1, n_canaux, 1, 1)
            if positions_rgb is not None:
                for k, position in enumerate(positions_rgb):
                    nouveau[:, position] = ancien[:, k]
            base.conv1 = nn.Conv2d(n_canaux, 64, 7, 2, 3, bias=False)
            base.conv1.weight.data = nouveau * (3.0 / n_canaux)
        if sans_maxpool:
            base.maxpool = nn.Identity()
        base.fc = nn.Linear(base.fc.in_features, n_classes)
        self.base = base

    def forward(self, x):
        return self.base(x)

    def couche_cam(self) -> nn.Module:
        return self.base.layer4


def n_parametres(modele: nn.Module) -> int:
    return sum(p.numel() for p in modele.parameters())


@torch.no_grad()
def predire(modele, entree: Entree, ms, idx=None, taille_lot: int = 512) -> np.ndarray:
    modele.eval()
    idx = np.arange(len(ms)) if idx is None else np.asarray(idx)
    sorties = []
    for debut in range(0, len(idx), taille_lot):
        lot = idx[debut : debut + taille_lot]
        x = torch.from_numpy(entree(ms[lot]))
        sorties.append(modele(x).numpy())
    return np.concatenate(sorties)


def entrainer(
    modele,
    entree: Entree,
    ms,
    y,
    idx_train,
    idx_val,
    epoques: int = 15,
    taille_lot: int = 128,
    lr: float = 1e-3,
    decroissance: float = 1e-4,
    lissage: float = 0.05,
    augmenter: bool = True,
    graine: int = 0,
    journal=None,
    nuages: float = 0.0,
) -> list[dict]:
    torch.manual_seed(graine)
    rng = np.random.default_rng(graine)
    y = np.asarray(y)
    idx_train = np.asarray(idx_train)
    idx_val = np.asarray(idx_val)
    optimiseur = torch.optim.AdamW(modele.parameters(), lr=lr, weight_decay=decroissance)
    pas = math.ceil(len(idx_train) / taille_lot)
    planning = torch.optim.lr_scheduler.OneCycleLR(
        optimiseur, max_lr=lr, total_steps=epoques * pas, pct_start=0.2
    )
    critere = nn.CrossEntropyLoss(label_smoothing=lissage)
    meilleur = (-1.0, None)
    historique = []
    for epoque in range(epoques):
        debut_epoque = time.time()
        modele.train()
        ordre = rng.permutation(idx_train)
        pertes = []
        for debut in range(0, len(ordre), taille_lot):
            lot = np.sort(ordre[debut : debut + taille_lot])
            brut = np.asarray(ms[lot])
            if nuages > 0:
                brut = ajouter_nuages(brut, nuages, rng)
            x = entree(brut)
            if augmenter:
                x = dihedrale(x, rng)
            optimiseur.zero_grad()
            perte = critere(modele(torch.from_numpy(x)), torch.from_numpy(y[lot]).long())
            perte.backward()
            optimiseur.step()
            planning.step()
            pertes.append(perte.item())
        logits = predire(modele, entree, ms, idx_val)
        exactitude = float((logits.argmax(1) == y[idx_val]).mean())
        ligne = {
            "epoque": epoque + 1,
            "perte_entrainement": float(np.mean(pertes)),
            "accuracy_validation": exactitude,
            "secondes": time.time() - debut_epoque,
        }
        historique.append(ligne)
        if journal is not None:
            journal(ligne)
        if exactitude > meilleur[0]:
            meilleur = (exactitude, copy.deepcopy(modele.state_dict()))
    modele.load_state_dict(meilleur[1])
    return historique


def ajouter_nuages(brut: np.ndarray, proportion: float, rng) -> np.ndarray:
    from occsol.evaluation import nuages

    choix = rng.random(len(brut)) < proportion
    if choix.any():
        brut = brut.copy()
        couverture = float(rng.uniform(0.05, 0.4))
        brut[choix] = nuages(brut[choix], couverture, graine=int(rng.integers(1 << 31)))
    return brut


def gradcam(modele, x: np.ndarray, classes=None, couche=None) -> np.ndarray:
    modele.eval()
    memoire = {}

    def accrocher(_module, _entree, sortie):
        memoire["activation"] = sortie
        sortie.register_hook(lambda g: memoire.__setitem__("gradient", g))

    cible = couche if couche is not None else modele.couche_cam()
    poignee = cible.register_forward_hook(accrocher)
    try:
        entree = torch.from_numpy(np.asarray(x, dtype=np.float32))
        logits = modele(entree)
        cibles = logits.argmax(1) if classes is None else torch.as_tensor(classes)
        modele.zero_grad()
        logits[torch.arange(len(entree)), cibles].sum().backward()
        activation, gradient = memoire["activation"], memoire["gradient"]
        poids = gradient.mean(dim=(2, 3), keepdim=True)
        carte = torch.relu((poids * activation).sum(dim=1, keepdim=True))
        carte = F.interpolate(carte, size=entree.shape[-2:], mode="bilinear", align_corners=False)
        carte = carte[:, 0].detach().numpy()
    finally:
        poignee.remove()
    maximum = carte.reshape(len(carte), -1).max(axis=1)[:, None, None]
    return carte / np.maximum(maximum, 1e-8)


def exporter_onnx(modele, n_canaux: int, chemin) -> None:
    modele.eval()
    exemple = torch.zeros(1, n_canaux, 64, 64)
    torch.onnx.export(
        modele,
        (exemple,),
        str(chemin),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "lot"}, "logits": {0: "lot"}},
        opset_version=17,
        dynamo=False,
    )
