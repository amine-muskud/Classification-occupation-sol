from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from scipy.special import softmax

from occsol import decoupage, evaluation
from occsol.donnees import CLASSES, NOMS
from occsol.entrees import rgb_01

BLEU, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXTE, TEXTE_2, GRILLE, FOND = "#191919", "#666666", "#e6e6e6", "#ffffff"
RAMPE = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQUENTIEL = LinearSegmentedColormap.from_list("bleu", RAMPE)
PARTIES = {0: ("Entraînement", BLEU), 1: ("Validation", AQUA), 2: ("Test", ORANGE)}
DPI = 200

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": GRILLE,
        "axes.labelcolor": TEXTE_2,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXTE,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRILLE,
        "grid.linewidth": 0.6,
        "xtick.color": TEXTE_2,
        "ytick.color": TEXTE_2,
        "text.color": TEXTE,
        "legend.frameon": False,
        "figure.facecolor": FOND,
        "axes.facecolor": FOND,
        "savefig.facecolor": FOND,
        "lines.linewidth": 2,
    }
)


TAILLE_OCCLUSION = 32
BAISSE_PLEINE = 0.5
MIN_PAR_CLASSE_CONF = 30


def _sauver(fig, chemin) -> None:
    fig.savefig(chemin, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"figure : {chemin}")


def affichage_rgb(ms) -> np.ndarray:
    x = rgb_01(ms)
    bas = np.percentile(x, 1, axis=(1, 2, 3), keepdims=True)
    haut = np.percentile(x, 99, axis=(1, 2, 3), keepdims=True)
    x = np.clip((x - bas) / np.maximum(haut - bas, 1e-3), 0, 1)
    return x.transpose(0, 2, 3, 1) ** (1 / 1.2)


def exemples(jeu, dossier, n: int = 3, graine: int = 0) -> None:
    rng = np.random.default_rng(graine)
    fig, axes = plt.subplots(n, len(CLASSES), figsize=(len(CLASSES) * 1.05, n * 1.15))
    for j, classe in enumerate(CLASSES):
        idx = np.sort(rng.choice(np.flatnonzero(jeu.y == j), n, replace=False))
        images = affichage_rgb(np.asarray(jeu.ms[idx]))
        for i in range(n):
            ax = axes[i, j]
            ax.imshow(images[i])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for cote in ax.spines.values():
                cote.set_visible(False)
        axes[0, j].set_title(
            textwrap.fill(NOMS[classe], 12), fontsize=7.5, loc="center", fontweight="normal"
        )
    fig.subplots_adjust(wspace=0.06, hspace=0.06)
    _sauver(fig, Path(dossier) / "exemples.png")


def carte_decoupages(jeu, codes, dossier) -> None:
    meta = jeu.meta
    zone = (4.0, 9.5, 49.0, 53.0)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.2), gridspec_kw={"height_ratios": [1.15, 1]})
    for j, (nom, titre) in enumerate(
        (("aleatoire", "Tirage aléatoire"), ("spatial", "Blocs de 50 km"))
    ):
        code = codes[nom]
        for i, limites in enumerate((None, zone)):
            ax = axes[i, j]
            for partie in (0, 1, 2):
                sel = code == partie
                if limites is not None:
                    sel &= (meta["lon"].between(limites[0], limites[1])) & (
                        meta["lat"].between(limites[2], limites[3])
                    )
                ax.scatter(
                    meta["lon"][sel],
                    meta["lat"][sel],
                    s=0.6 if limites is None else 5,
                    color=PARTIES[partie][1],
                    linewidths=0,
                    label=PARTIES[partie][0],
                    rasterized=True,
                )
            if limites is None:
                ax.set_title(f"{titre}, Europe entière")
                ax.add_patch(
                    plt.Rectangle(
                        (zone[0], zone[2]),
                        zone[1] - zone[0],
                        zone[3] - zone[2],
                        fill=False,
                        edgecolor=TEXTE,
                        linewidth=1,
                    )
                )
            else:
                ax.set_title(f"{titre}, zoom sur le cadre")
                ax.set_xlim(zone[0], zone[1])
                ax.set_ylim(zone[2], zone[3])
            ax.set_aspect(1 / np.cos(np.radians(50)))
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
    poignees = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=c, label=t)
        for t, c in PARTIES.values()
    ]
    fig.legend(handles=poignees, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _sauver(fig, Path(dossier) / "carte_decoupages.png")


def distances(jeu, codes, dossier) -> None:
    meta = jeu.meta
    xy = np.stack([meta["x"], meta["y"]], axis=1)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    series = (
        ("aleatoire", "Tirage aléatoire", BLEU),
        ("spatial", "Blocs de 50 km", ORANGE),
        ("torchgeo_spatial", "TorchGeo spatial", AQUA),
    )
    for nom, titre, couleur in series:
        if nom not in codes:
            continue
        code = codes[nom]
        d = np.sort(decoupage.distance_plus_proche(xy[code == 0], xy[code == 2]))
        f = np.arange(1, len(d) + 1) / len(d)
        ax.plot(np.maximum(d, 0.05), f, color=couleur, label=titre)
        m = np.median(d)
        ax.plot(
            [m], [0.5], "o", color=couleur, markersize=6, markeredgecolor=FOND, markeredgewidth=1.5
        )
        ax.annotate(
            f"{titre}\nmédiane {m:,.1f} km".replace(",", " "),
            (m, 0.5),
            xytext=(8, -26 if nom == "aleatoire" else 6),
            textcoords="offset points",
            fontsize=8,
            color=TEXTE,
        )
    ax.axvline(2, color=TEXTE_2, linewidth=0.8, linestyle=":")
    ax.text(2.1, 0.97, "2 km", color=TEXTE_2, fontsize=8, va="top")
    ax.set_xscale("log")
    ax.set_xlabel(
        "Distance d'une image de test à l'image d'entraînement la plus proche (km, échelle log)"
    )
    ax.set_ylabel("Part des images de test")
    ax.set_title("Proximité entre test et entraînement selon le découpage")
    ax.legend(loc="lower right")
    _sauver(fig, Path(dossier) / "distances_fuite.png")


def comparaison(synthese, dossier) -> None:
    lignes = {}
    for dec in ("aleatoire", "spatial"):
        for ligne in synthese["principal"].get(dec, []):
            if ligne["modele"] == "majoritaire":
                continue
            lignes.setdefault(ligne["modele"], {})[dec] = ligne
    modeles = [m for m, v in lignes.items() if "aleatoire" in v]
    modeles.sort(key=lambda m: lignes[m]["aleatoire"]["accuracy"])
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(modeles) + 1.2))
    for i, m in enumerate(modeles):
        a = lignes[m]["aleatoire"]
        s = lignes[m].get("spatial")
        if s is not None:
            ax.plot(
                [s["accuracy"] * 100, a["accuracy"] * 100],
                [i, i],
                color=GRILLE,
                linewidth=3,
                zorder=1,
            )
        for ligne, couleur, decale in ((a, BLEU, 0.13), (s, ORANGE, -0.13)):
            if ligne is None:
                continue
            ax.errorbar(
                ligne["accuracy"] * 100,
                i + decale,
                xerr=[
                    [100 * (ligne["accuracy"] - ligne["accuracy_ic_bas"])],
                    [100 * (ligne["accuracy_ic_haut"] - ligne["accuracy"])],
                ],
                fmt="o",
                color=couleur,
                markersize=7,
                markeredgecolor=FOND,
                markeredgewidth=1.5,
                elinewidth=1.2,
                capsize=0,
                zorder=3,
            )
        ax.annotate(
            f"{a['accuracy'] * 100:.1f}",
            (a["accuracy"] * 100, i),
            xytext=(7, 4),
            textcoords="offset points",
            fontsize=7.5,
            color=TEXTE,
        )
        if s is not None:
            ax.annotate(
                f"{s['accuracy'] * 100:.1f}",
                (s["accuracy"] * 100, i),
                xytext=(-7, 4),
                textcoords="offset points",
                fontsize=7.5,
                color=TEXTE,
                ha="right",
            )
    ax.set_yticks(range(len(modeles)))
    ax.set_yticklabels([lignes[m]["aleatoire"]["libelle"] for m in modeles])
    ax.set_xlabel("Accuracy sur le test (%), barres : IC 95 % par bootstrap sur blocs de 50 km")
    ax.grid(axis="y", visible=False)
    ax.set_title("Accuracy selon le découpage")
    ax.legend(
        handles=[
            plt.Line2D(
                [], [], marker="o", linestyle="", color=BLEU, markersize=7, label="Tirage aléatoire"
            ),
            plt.Line2D(
                [], [], marker="o", linestyle="", color=ORANGE, markersize=7, label="Blocs de 50 km"
            ),
        ],
        loc="lower right",
    )
    _sauver(fig, Path(dossier) / "comparaison_modeles.png")


def courbe_apprentissage(synthese, dossier) -> None:
    points = synthese.get("courbe_apprentissage", [])
    if not points:
        return
    series = (
        ("torch_resnet18_ms", "ResNet18 13 bandes", BLEU),
        ("torch_resnet18_rgb", "ResNet18 RGB", ORANGE),
        ("hgb_ms", "Gradient boosting 13 bandes", AQUA),
    )
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for cle, titre, couleur in series:
        p = sorted((q for q in points if q["modele"] == cle), key=lambda q: q["n"])
        if not p:
            continue
        n = [q["n"] for q in p]
        a = [100 * q["accuracy"] for q in p]
        ax.plot(
            n,
            a,
            color=couleur,
            marker="o",
            markersize=6,
            markeredgecolor=FOND,
            markeredgewidth=1.5,
            label=titre,
        )
        ax.annotate(
            f"{a[0]:.1f}",
            (n[0], a[0]),
            xytext=(-6, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=7.5,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Images d'entraînement (échelle log)")
    ax.set_ylabel("Accuracy test (%)")
    ax.set_title("Courbe d'apprentissage, tirage aléatoire")
    ax.legend(loc="lower right")
    _sauver(fig, Path(dossier) / "courbe_apprentissage.png")


def confusion(synthese, nom, dossier, fichier) -> None:
    detail = synthese["detail"].get(nom)
    if detail is None:
        return
    m = np.array(detail["confusion"], dtype=float)
    m = 100 * m / m.sum(axis=1, keepdims=True)
    noms = synthese["noms"]
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    ax.imshow(m, cmap=SEQUENTIEL, vmin=0, vmax=100)
    ax.grid(False)
    for i in range(len(m)):
        for j in range(len(m)):
            if round(m[i, j]) >= 1:
                clair = np.dot(to_rgb(SEQUENTIEL(m[i, j] / 100)), [0.299, 0.587, 0.114]) < 0.55
                ax.text(
                    j,
                    i,
                    f"{m[i, j]:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=FOND if clair else TEXTE,
                )
    ax.set_xticks(range(len(noms)))
    ax.set_xticklabels(noms, rotation=40, ha="right")
    ax.set_yticks(range(len(noms)))
    ax.set_yticklabels(noms)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    for cote in ax.spines.values():
        cote.set_visible(False)
    ax.set_title("Matrice de confusion en % de chaque classe réelle")
    _sauver(fig, Path(dossier) / fichier)


def robustesse(synthese, dossier) -> None:
    series = (
        ("spatial__torch_resnet18_ms", "ResNet18 13 bandes", BLEU),
        ("spatial__keras_efficientnet_rgb", "EfficientNetB0 RGB", ORANGE),
        ("spatial__torch_resnet18_ms_nuages", "ResNet18 13 bandes, augmentation nuages", AQUA),
    )
    titres = {
        "bruit": ("Bruit gaussien", "écart type relatif"),
        "flou": ("Flou gaussien", "sigma (pixels)"),
        "luminosite": ("Luminosité", "facteur multiplicatif"),
        "nuages": ("Nuages synthétiques", "couverture"),
    }
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    for ax, (cle, (titre, unite)) in zip(axes, titres.items(), strict=True):
        for nom, libelle, couleur in series:
            analyses = (synthese["detail"].get(nom) or {}).get("analyses")
            if not analyses:
                continue
            p = analyses["robustesse"][cle]
            ax.plot(
                [q["niveau"] for q in p],
                [100 * q["accuracy"] for q in p],
                color=couleur,
                marker="o",
                markersize=5,
                markeredgecolor=FOND,
                label=libelle,
            )
        ax.set_title(titre)
        ax.set_xlabel(unite)
    axes[0].set_ylabel("Accuracy test spatial (%)")
    poignees, textes = axes[0].get_legend_handles_labels()
    fig.legend(poignees, textes, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    _sauver(fig, Path(dossier) / "robustesse.png")


def bandes(synthese, dossier) -> None:
    analyses = (synthese["detail"].get("spatial__torch_resnet18_ms") or {}).get("analyses")
    if not analyses or "importance_bandes" not in analyses:
        return
    imp = analyses["importance_bandes"]
    ordre = sorted(imp, key=imp.get)
    groupes = analyses.get("bandes_manquantes", {})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    ax.barh(range(len(ordre)), [100 * imp[b] for b in ordre], color=BLEU, height=0.6)
    ax.set_yticks(range(len(ordre)))
    ax.set_yticklabels(ordre)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Perte d'accuracy en points quand la bande est permutée")
    ax.set_title("Importance par permutation")
    ax = axes[1]
    if groupes:
        reference = analyses["robustesse"]["bruit"][0]["accuracy"]
        noms_g = list(groupes)
        valeurs = [100 * (reference - groupes[g]) for g in noms_g]
        ax.barh(range(len(noms_g)), valeurs, color=ORANGE, height=0.6)
        ax.set_yticks(range(len(noms_g)))
        ax.set_yticklabels(noms_g)
        for i, v in enumerate(valeurs):
            ax.annotate(
                f"{v:.1f}",
                (v, i),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=7.5,
            )
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Perte d'accuracy en points quand le groupe est remplacé par sa moyenne")
        ax.set_title("Groupes de bandes absents")
    fig.tight_layout()
    _sauver(fig, Path(dossier) / "importance_bandes.png")


def calibration(resultats, jeu, nom, dossier) -> None:
    chemin = Path(resultats) / f"{nom}.npz"
    if not chemin.exists():
        return
    r = json.loads(chemin.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(chemin) as f:
        logits, idx = f["logits_test"], f["idx_test"]
    y = jeu.y[idx]
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([30, 100], [30, 100], color=TEXTE_2, linewidth=0.8, linestyle=":")
    for proba, titre, couleur in (
        (softmax(logits, axis=1), f"Brut, ECE {100 * r['test']['ece']:.2f} %", BLEU),
        (
            evaluation.appliquer_temperature(logits, r["temperature"]),
            f"Température {r['temperature']:.2f}, ECE {100 * r['ece_apres_temperature']:.2f} %",
            ORANGE,
        ),
    ):
        p = [q for q in evaluation.fiabilite(y, proba, 10) if q["n"] >= MIN_PAR_CLASSE_CONF]
        x = [100 * q["confiance"] for q in p]
        v = [100 * q["exactitude"] for q in p]
        ax.plot(x, v, color=couleur, linewidth=1.5, label=titre)
        ax.scatter(
            x,
            v,
            s=[12 + 400 * q["n"] / len(y) for q in p],
            color=couleur,
            edgecolor=FOND,
            linewidth=1,
            zorder=3,
        )
    ax.set_xlabel("Confiance moyenne du modèle (%)")
    ax.set_ylabel("Exactitude observée (%)")
    ax.set_title("Diagramme de fiabilité, test spatial")
    ax.set_xlim(30, 102)
    ax.set_ylim(30, 102)
    ax.text(
        101,
        32,
        f"taille des points : part des images, au moins {MIN_PAR_CLASSE_CONF} par point",
        ha="right",
        fontsize=7,
        color=TEXTE_2,
    )
    ax.legend(loc="upper left", fontsize=8)
    _sauver(fig, Path(dossier) / "calibration.png")


def _sans_cadre(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for cote in ax.spines.values():
        cote.set_visible(False)


def _superposer(ax, image, carte) -> None:
    ax.imshow(image.mean(axis=2), cmap="gray", vmin=0, vmax=1)
    couche = np.zeros((*carte.shape, 4))
    couche[..., :3] = to_rgb(ORANGE)
    couche[..., 3] = 0.85 * carte
    ax.imshow(couche)


def explications(jeu, codes, resultats, dossier, graine: int = 3) -> None:
    from occsol import experiences
    from occsol import modeles_torch as mt

    nom = "spatial__torch_resnet18_ms"
    if not (Path(resultats) / "modeles" / f"{nom}.pt").exists():
        return
    modele, entree = experiences.charger_modele(experiences.experience(nom), resultats)
    rng = np.random.default_rng(graine)
    test = codes["spatial"] == 2
    choix = [
        CLASSES.index(c)
        for c in ("Highway", "River", "Industrial", "Residential", "PermanentCrop", "Pasture")
    ]
    idx = np.array([rng.choice(np.flatnonzero(test & (jeu.y == c))) for c in choix])
    ms = np.asarray(jeu.ms[idx])
    logits = mt.predire(modele, entree, ms)
    pred = logits.argmax(1)
    grad = mt.gradcam(modele, entree(ms), couche=modele.base.layer3)
    occ = evaluation.occlusion(
        lambda x: mt.predire(modele, entree, x),
        ms,
        pred,
        entree.moyenne,
        taille=TAILLE_OCCLUSION,
        pas=4,
    )
    baisse = occ.reshape(len(occ), -1).max(axis=1)
    occ = np.clip(occ / BAISSE_PLEINE, 0, 1)
    images = affichage_rgb(ms)
    fig, axes = plt.subplots(3, len(idx), figsize=(len(idx) * 1.7, 5.9))
    for k in range(len(idx)):
        axes[0, k].imshow(images[k])
        _superposer(axes[1, k], images[k], grad[k])
        _superposer(axes[2, k], images[k], occ[k])
        axes[0, k].set_title(
            textwrap.fill(f"{NOMS[CLASSES[jeu.y[idx[k]]]]}", 14),
            fontsize=8,
            loc="center",
            fontweight="normal",
        )
        axes[1, k].set_title(
            textwrap.fill(f"prédit : {NOMS[CLASSES[pred[k]]]}", 18),
            fontsize=7.5,
            loc="center",
            fontweight="normal",
            color=TEXTE_2,
        )
        for ax in axes[:, k]:
            _sans_cadre(ax)
        axes[2, k].set_xlabel(
            f"baisse max {100 * max(baisse[k], 0):.0f} pts", fontsize=7.5, color=TEXTE_2
        )
    axes[1, 0].set_ylabel("Grad-CAM", color=TEXTE_2)
    axes[2, 0].set_ylabel(f"Occlusion {TAILLE_OCCLUSION} px", color=TEXTE_2)
    fig.subplots_adjust(wspace=0.08, hspace=0.3)
    _sauver(fig, Path(dossier) / "explications.png")


def historiques(synthese, dossier) -> None:
    series = (
        ("aleatoire__torch_resnet18_ms", "ResNet18 13 bandes", BLEU),
        ("aleatoire__torch_resnet18_rgb", "ResNet18 RGB", ORANGE),
        ("aleatoire__keras_efficientnet_rgb", "EfficientNetB0 RGB", AQUA),
    )
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for nom, titre, couleur in series:
        detail = synthese["detail"].get(nom)
        if not detail:
            continue
        h = detail["historique"]
        ax.plot(
            [q["epoque"] for q in h],
            [100 * q["accuracy_validation"] for q in h],
            color=couleur,
            marker="o",
            markersize=4,
            label=titre,
        )
    ax.set_xlabel("Époque")
    ax.set_ylabel("Accuracy validation (%)")
    ax.set_title("Convergence, tirage aléatoire")
    ax.legend(loc="lower right")
    _sauver(fig, Path(dossier) / "convergence.png")


def produire(jeu, codes, resultats, rapports, dossier) -> None:
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    synthese = json.loads((Path(rapports) / "synthese.json").read_text(encoding="utf-8"))
    exemples(jeu, dossier)
    carte_decoupages(jeu, codes, dossier)
    distances(jeu, codes, dossier)
    comparaison(synthese, dossier)
    courbe_apprentissage(synthese, dossier)
    confusion(synthese, "spatial__torch_resnet18_ms", dossier, "confusion_spatial.png")
    robustesse(synthese, dossier)
    bandes(synthese, dossier)
    calibration(resultats, jeu, "spatial__torch_resnet18_ms", dossier)
    explications(jeu, codes, resultats, dossier)
    historiques(synthese, dossier)
