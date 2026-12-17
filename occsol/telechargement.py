from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

SOURCE_OFFICIELLE = "https://zenodo.org/records/7711810"
MIROIR = (
    "https://huggingface.co/datasets/torchgeo/eurosat/resolve/"
    "68508cef507a0dca26a913adda91d5fc60b28d89"
)
FICHIERS = {
    "EuroSATallBands.zip": "5ac12b3b2557aa56e1826e981e8e200e",
    "eurosat-train.txt": "908f142e73d6acdf3f482c5e80d851b1",
    "eurosat-val.txt": "95de90f2aa998f70a3b2416bfe0687b4",
    "eurosat-test.txt": "7ae5ab94471417b6e315763121e67c5f",
    "eurosat-spatial-train.txt": "7be3254be39f23ce4d4d144290c93292",
    "eurosat-spatial-val.txt": "acf392290050bb3df790dc8fc0ebf193",
    "eurosat-spatial-test.txt": "5ec1733f9c16116bf0aa2d921fc613ef",
}
ARCHIVE = "EuroSATallBands.zip"


def md5(chemin, taille_bloc: int = 1 << 22) -> str:
    empreinte = hashlib.md5()
    with open(chemin, "rb") as f:
        while bloc := f.read(taille_bloc):
            empreinte.update(bloc)
    return empreinte.hexdigest()


def telecharger_fichier(nom: str, dossier, base: str = MIROIR) -> Path:
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    cible = dossier / nom
    attendu = FICHIERS[nom]
    if cible.exists() and md5(cible) == attendu:
        return cible
    temporaire = cible.with_name(cible.name + ".part")
    with (
        urllib.request.urlopen(f"{base}/{nom}") as reponse,
        open(temporaire, "wb") as sortie,
    ):
        shutil.copyfileobj(reponse, sortie, length=1 << 22)
    if md5(temporaire) != attendu:
        temporaire.unlink()
        raise ValueError(f"empreinte MD5 inattendue pour {nom}")
    temporaire.rename(cible)
    return cible


def telecharger(dossier) -> dict[str, Path]:
    return {nom: telecharger_fichier(nom, dossier) for nom in FICHIERS}
