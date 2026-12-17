from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from occsol import application
from occsol.donnees import CLASSES, NOMS

RACINE = Path(__file__).parent
DEMO = RACINE / "demo"
RAPPORTS = RACINE / "reports"
IMAGES = RACINE / "docs" / "img"
BLEU, BLEU_CLAIR, TEXTE_2 = "#257de0", "#b6d5f8", "#666666"

st.set_page_config(page_title="Classification occupation du sol Sentinel-2", layout="wide")


@st.cache_resource
def modele(nom: str):
    return application.charger_modele(nom, DEMO / "modeles")


@st.cache_data
def echantillon() -> dict:
    return application.charger_echantillon(DEMO / "echantillon.npz")


def graphique(proba: np.ndarray) -> go.Figure:
    ordre = np.argsort(proba)
    noms = [NOMS[CLASSES[i]] for i in ordre]
    couleurs = [BLEU if i == ordre[-1] else BLEU_CLAIR for i in ordre]
    fig = go.Figure(
        go.Bar(
            x=100 * proba[ordre],
            y=noms,
            orientation="h",
            marker={"color": couleurs, "cornerradius": 4},
            hovertemplate="%{y} : %{x:.1f} %<extra></extra>",
        )
    )
    fig.update_layout(
        height=330,
        margin={"l": 10, "r": 10, "t": 10, "b": 30},
        xaxis={"title": "Probabilité (%)", "range": [0, 100], "gridcolor": "#e6e6e6"},
        yaxis={"tickfont": {"color": TEXTE_2}},
        plot_bgcolor="white",
        bargap=0.35,
    )
    return fig


st.title("Classification de l'occupation du sol sur images Sentinel-2")
st.caption(
    "Images EuroSAT de 64 x 64 pixels à 10 m, 13 bandes spectrales. Les exemples viennent "
    "de blocs géographiques de 50 km jamais vus à l'entraînement."
)
onglet_demo, onglet_resultats = st.tabs(["Prédiction", "Résultats"])

with onglet_demo:
    nom_modele = st.radio("Modèle", list(application.MODELES), horizontal=True)
    donnees = echantillon()
    source = st.radio(
        "Image", ["Exemple de test", "Fichier GeoTIFF EuroSAT 13 bandes"], horizontal=True
    )
    vraie = None
    ms = None
    if source == "Exemple de test":
        options = list(range(len(donnees["y"])))
        choix = st.selectbox(
            "Exemple",
            options,
            format_func=lambda i: f"{donnees['fichier'][i]}  ({NOMS[CLASSES[donnees['y'][i]]]})",
        )
        ms = donnees["ms"][choix]
        vraie = int(donnees["y"][choix])
        position = f"{donnees['lat'][choix]:.3f} N, {donnees['lon'][choix]:.3f} E"
    else:
        fichier = st.file_uploader("GeoTIFF de 13 bandes, 64 x 64 pixels", type=["tif", "tiff"])
        position = None
        if fichier is not None:
            try:
                ms = application.lire_tif(fichier.getvalue())
            except Exception as erreur:
                st.error(f"Lecture impossible : {erreur}")
    if ms is not None:
        proba = application.probabilites(modele(nom_modele), ms)[0]
        predite = int(np.argmax(proba))
        gauche, milieu, droite = st.columns([1, 1, 2])
        with gauche:
            st.image(
                application.composition(ms, ["B04", "B03", "B02"]),
                caption="Couleurs naturelles",
                width="stretch",
            )
        with milieu:
            st.image(
                application.composition(ms, ["B08", "B04", "B03"]),
                caption="Fausses couleurs infrarouge",
                width="stretch",
            )
        with droite:
            a, b, c = st.columns([2, 1, 1])
            a.metric("Classe prédite", NOMS[CLASSES[predite]])
            b.metric("Confiance", f"{100 * proba[predite]:.1f} %")
            c.metric("NDVI moyen", f"{application.ndvi(ms):.2f}")
            if vraie is not None:
                texte = "correcte" if vraie == predite else "incorrecte"
                st.write(
                    f"Classe réelle : {NOMS[CLASSES[vraie]]}, prédiction {texte}. "
                    f"Position : {position}."
                )
            st.plotly_chart(graphique(proba), width="stretch")

with onglet_resultats:
    synthese_chemin = RAPPORTS / "synthese.json"
    if synthese_chemin.exists():
        synthese = json.loads(synthese_chemin.read_text(encoding="utf-8"))
        lignes = []
        for dec, titre in (("aleatoire", "Tirage aléatoire"), ("spatial", "Blocs de 50 km")):
            for ligne in synthese["principal"].get(dec, []):
                lignes.append(
                    {
                        "Découpage": titre,
                        "Modèle": ligne["libelle"],
                        "Accuracy (%)": round(100 * ligne["accuracy"], 2),
                        "IC 95 % bas": round(100 * ligne["accuracy_ic_bas"], 2),
                        "IC 95 % haut": round(100 * ligne["accuracy_ic_haut"], 2),
                        "F1 macro (%)": round(100 * ligne["f1_macro"], 2),
                        "ECE (%)": round(100 * ligne["ece"], 2),
                    }
                )
        st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
    export_chemin = RAPPORTS / "export.json"
    if export_chemin.exists():
        export = pd.DataFrame(json.loads(export_chemin.read_text(encoding="utf-8")))
        st.subheader("Export et quantification")
        st.dataframe(
            export[
                ["cadre", "format", "taille_mo", "accuracy", "accord_predictions", "latence_ms"]
            ],
            hide_index=True,
            width="stretch",
        )
    for nom in ("comparaison_modeles.png", "distances_fuite.png", "confusion_spatial.png"):
        if (IMAGES / nom).exists():
            st.image(str(IMAGES / nom))
