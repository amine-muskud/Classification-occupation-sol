from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from occsol.donnees import ECHELLE, RGB

RGB_MAX = 0.30
MOYENNE_IMAGENET = np.array([0.485, 0.456, 0.406], dtype=np.float32)
ECART_IMAGENET = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def rgb_01(lot) -> np.ndarray:
    x = np.asarray(lot, dtype=np.float32)[:, RGB] / ECHELLE
    return np.clip(x / RGB_MAX, 0.0, 1.0)


@dataclass
class Entree:
    mode: str
    moyenne: np.ndarray | None = None
    ecart: np.ndarray | None = None
    bandes: list[int] | None = None

    @property
    def n_canaux(self) -> int:
        if self.mode == "multispectral":
            return len(self.bandes)
        return 3

    def __call__(self, lot, canaux_en_premier: bool = True) -> np.ndarray:
        if self.mode == "multispectral":
            x = np.asarray(lot, dtype=np.float32)[:, self.bandes] / ECHELLE
            moyenne = self.moyenne[self.bandes][None, :, None, None]
            ecart = self.ecart[self.bandes][None, :, None, None]
            x = (x - moyenne) / ecart
        elif self.mode == "rgb_imagenet":
            x = (rgb_01(lot) - MOYENNE_IMAGENET[None, :, None, None]) / ECART_IMAGENET[
                None, :, None, None
            ]
        elif self.mode == "rgb_255":
            x = rgb_01(lot) * 255.0
        else:
            raise ValueError(self.mode)
        x = x.astype(np.float32)
        return x if canaux_en_premier else np.ascontiguousarray(x.transpose(0, 2, 3, 1))

    def etat(self) -> dict:
        return {
            "mode": self.mode,
            "moyenne": None if self.moyenne is None else self.moyenne.tolist(),
            "ecart": None if self.ecart is None else self.ecart.tolist(),
            "bandes": self.bandes,
        }

    @classmethod
    def depuis_etat(cls, etat: dict) -> Entree:
        return cls(
            etat["mode"],
            None if etat["moyenne"] is None else np.array(etat["moyenne"], dtype=np.float32),
            None if etat["ecart"] is None else np.array(etat["ecart"], dtype=np.float32),
            etat["bandes"],
        )


def dihedrale(x: np.ndarray, rng: np.random.Generator, canaux_en_premier: bool = True):
    axes = (2, 3) if canaux_en_premier else (1, 2)
    sortie = np.empty_like(x)
    choix = rng.integers(0, 8, size=len(x))
    for t in range(8):
        sel = choix == t
        if not sel.any():
            continue
        bloc = np.rot90(x[sel], k=t % 4, axes=axes)
        if t >= 4:
            bloc = np.flip(bloc, axis=axes[1])
        sortie[sel] = bloc
    return sortie
