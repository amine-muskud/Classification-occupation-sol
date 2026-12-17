from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

TRAVAIL = Path("travail")
DONNEES = TRAVAIL / "donnees"
RESULTATS = TRAVAIL / "resultats"
RAPPORTS = Path("reports")


def _jeu(memoire: bool = False):
    from occsol import donnees

    return donnees.charger(DONNEES, memoire=memoire)


def _codes() -> dict:
    with np.load(TRAVAIL / "decoupages.npz") as f:
        return {k: f[k] for k in f.files}


def telecharger(args) -> None:
    from occsol.telechargement import telecharger as tout

    for nom, chemin in tout(DONNEES).items():
        print(f"{nom} : {chemin}")


def preparer(args) -> None:
    from occsol import donnees

    debut = time.time()
    jeu = donnees.lire_zip(DONNEES / "EuroSATallBands.zip", limite=args.limite)
    donnees.enregistrer(jeu, DONNEES)
    print(f"{len(jeu)} images lues en {time.time() - debut:.0f} s")


def decouper(args) -> None:
    from occsol import experiences

    jeu = _jeu(memoire=True)
    codes = experiences.decoupages(jeu, DONNEES)
    np.savez_compressed(TRAVAIL / "decoupages.npz", **codes)
    etude = experiences.etude_decoupages(jeu, codes)
    RAPPORTS.mkdir(exist_ok=True)
    (RAPPORTS / "decoupages.json").write_text(
        json.dumps(etude, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    for nom, contenu in etude.items():
        f = contenu["fuite"]
        print(f"{nom:22s} distance médiane test vers entraînement {f['mediane_km']:8.1f} km")


def une(args) -> None:
    from occsol import experiences

    exp = experiences.experience(args.nom)
    journal = TRAVAIL / "journal.log"

    def ecrire(ligne):
        texte = f"{time.strftime('%H:%M:%S')} {ligne}"
        print(texte, flush=True)
        with open(journal, "a", encoding="utf-8") as f:
            f.write(texte + "\n")

    experiences.lancer(exp, _jeu(), _codes(), RESULTATS, journal=ecrire)


def lancer_plan(args) -> None:
    from occsol import experiences

    RESULTATS.mkdir(parents=True, exist_ok=True)
    for exp in experiences.plan():
        if args.filtre and args.filtre not in exp.nom:
            continue
        if (RESULTATS / f"{exp.nom}.json").exists():
            continue
        print(f"lancement de {exp.nom}", flush=True)
        retour = subprocess.run([sys.executable, "-m", "occsol", "une", exp.nom])
        if retour.returncode != 0:
            print(f"échec de {exp.nom} (code {retour.returncode})", flush=True)


def exporter(args) -> None:
    from occsol import export

    export.tout(_jeu(), _codes(), RESULTATS, RAPPORTS, Path("demo"))


def diagnostic(args) -> None:
    from occsol import export

    export.diagnostic_tflite(_jeu(), _codes(), RESULTATS, RAPPORTS)


def rapport(args) -> None:
    from occsol import rapport as r

    r.produire(RESULTATS, RAPPORTS, _jeu(memoire=True).meta)


def figures(args) -> None:
    from occsol import figures as f

    f.produire(_jeu(memoire=True), _codes(), RESULTATS, RAPPORTS, Path("docs/img"))


def principal(argv=None) -> None:
    analyseur = argparse.ArgumentParser(prog="occsol")
    sous = analyseur.add_subparsers(dest="commande", required=True)
    sous.add_parser("telecharger").set_defaults(fonction=telecharger)
    p = sous.add_parser("preparer")
    p.add_argument("--limite", type=int, default=None)
    p.set_defaults(fonction=preparer)
    sous.add_parser("decouper").set_defaults(fonction=decouper)
    p = sous.add_parser("experiences")
    p.add_argument("--filtre", default="")
    p.set_defaults(fonction=lancer_plan)
    p = sous.add_parser("une")
    p.add_argument("nom")
    p.set_defaults(fonction=une)
    sous.add_parser("exporter").set_defaults(fonction=exporter)
    sous.add_parser("diagnostic-int8").set_defaults(fonction=diagnostic)
    sous.add_parser("rapport").set_defaults(fonction=rapport)
    sous.add_parser("figures").set_defaults(fonction=figures)
    args = analyseur.parse_args(argv)
    args.fonction(args)


if __name__ == "__main__":
    principal()
