# Classification de l'occupation du sol sur images Sentinel-2

<p>
<img alt="Deep Learning" src="https://img.shields.io/badge/Deep%20Learning-6A4CE2?style=flat-square">
<img alt="Vision par ordinateur" src="https://img.shields.io/badge/Vision%20par%20ordinateur-257DE0?style=flat-square">
<img alt="Télédétection" src="https://img.shields.io/badge/T%C3%A9l%C3%A9d%C3%A9tection-00B894?style=flat-square">
<img alt="Imagerie multispectrale" src="https://img.shields.io/badge/Imagerie%20multispectrale-D28E05?style=flat-square">
<img alt="Transfer learning" src="https://img.shields.io/badge/Transfer%20learning-E24D8B?style=flat-square">
<img alt="Validation spatiale" src="https://img.shields.io/badge/Validation%20spatiale-EC4647?style=flat-square">
<img alt="Évaluation de modèles" src="https://img.shields.io/badge/%C3%89valuation%20de%20mod%C3%A8les-008A17?style=flat-square">
<img alt="Calibration" src="https://img.shields.io/badge/Calibration-1F5FAD?style=flat-square">
<img alt="Quantification int8" src="https://img.shields.io/badge/Quantification%20int8-F47230?style=flat-square">
<img alt="Explicabilité" src="https://img.shields.io/badge/Explicabilit%C3%A9-9887EF?style=flat-square">
</p>
<p>
<img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white">
<img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&amp;logo=tensorflow&amp;logoColor=white">
<img alt="Keras" src="https://img.shields.io/badge/Keras-D00000?style=flat-square&amp;logo=keras&amp;logoColor=white">
<img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX%20Runtime-005CED?style=flat-square&amp;logo=onnx&amp;logoColor=white">
<img alt="LiteRT" src="https://img.shields.io/badge/LiteRT-425066?style=flat-square">
<img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&amp;logo=scikitlearn&amp;logoColor=white">
<img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=flat-square&amp;logo=numpy&amp;logoColor=white">
<img alt="Rasterio" src="https://img.shields.io/badge/Rasterio-2C7A7B?style=flat-square">
<img alt="Copernicus Sentinel-2" src="https://img.shields.io/badge/Copernicus%20Sentinel--2-0B3D91?style=flat-square">
<img alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square">
<img alt="Plotly" src="https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&amp;logo=plotly&amp;logoColor=white">
<img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&amp;logo=streamlit&amp;logoColor=white">
<img alt="pytest" src="https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&amp;logo=pytest&amp;logoColor=white">
<img alt="GitHub Actions" src="https://img.shields.io/badge/GitHub%20Actions-2088FF?style=flat-square&amp;logo=githubactions&amp;logoColor=white">
</p>

Le projet consiste à classer automatiquement des images satellite selon l'occupation du sol. C'est un problème de classification d'images : chaque image est une petite tuile Sentinel-2 de 64 x 64 pixels, soit 640 m de côté, et le modèle doit dire à laquelle des 10 classes du jeu EuroSAT elle appartient : forêt, rivière, zone résidentielle, zone industrielle, route, prairie, différents types de cultures, etc. En plus des couleurs visibles, le satellite mesure 13 bandes spectrales, dont plusieurs dans l'infrarouge, qui renseignent sur la végétation, l'eau ou le bâti. J'entraîne et je compare plusieurs réseaux de neurones en PyTorch et en TensorFlow/Keras, sur les 13 bandes ou sur l'image couleur seule, face à un modèle plus classique de gradient boosting.

L'essentiel du travail porte sur l'évaluation. Je vérifie que les modèles marchent sur des régions qu'ils n'ont jamais vues, et pas seulement sur des images voisines de celles de l'entraînement. Je mesure aussi si leur niveau de confiance est fiable, comment ils réagissent aux nuages, au bruit ou au flou, quelles bandes ils utilisent et sur quelles zones de l'image ils s'appuient. Enfin, je compresse les modèles en int8 avec ONNX et TFLite pour qu'ils tournent vite sur un simple CPU, et une petite application Streamlit permet de les tester.

![Exemples de tuiles par classe](docs/img/exemples.png)

## Résultats

Accuracy sur le test avec, entre parenthèses, l'intervalle de confiance à 95 % obtenu par bootstrap sur les blocs de 50 km. Le tirage aléatoire laisse des tuiles voisines de part et d'autre de la frontière entre entraînement et test, les blocs de 50 km non.

| Modèle | Paramètres | Tirage aléatoire | Blocs de 50 km | Perte |
|---|---|---|---|---|
| EfficientNetB0 RGB, Keras | 4,06 M | 98,33 % (97,89 à 98,73) | 97,67 % (96,70 à 98,39) | 0,66 pt |
| ResNet18 13 bandes, PyTorch | 11,2 M | 98,26 % (97,83 à 98,62) | 97,54 % (96,44 à 98,35) | 0,72 pt |
| ResNet18 RGB, PyTorch | 11,2 M | 98,13 % (97,67 à 98,53) | 96,78 % (95,59 à 97,74) | 1,35 pt |
| CNN compact 13 bandes, PyTorch | 1,18 M | 97,98 % (97,55 à 98,40) | 96,26 % (94,59 à 97,65) | 1,72 pt |
| Gradient boosting, statistiques 13 bandes | arbres | 92,46 % (91,51 à 93,34) | 88,13 % (85,62 à 90,46) | 4,33 pt |
| Gradient boosting, statistiques RGB | arbres | 79,94 % (78,07 à 81,80) | 73,08 % (67,93 à 78,21) | 6,86 pt |
| Classe majoritaire | 0 | 11,11 % | 11,11 % | |

![Comparaison des modèles selon le découpage](docs/img/comparaison_modeles.png)

Ce que je retiens, avec des écarts appariés mesurés sur les mêmes blocs tirés :

1. Le tirage aléatoire surestime tous les modèles, et d'autant plus que le modèle est faible : 0,7 point pour les deux meilleurs réseaux, 1,4 point pour le ResNet18 RGB, 1,7 point pour le CNN compact, 4,3 et 6,9 points pour les gradient boosting. Les statistiques globales d'une tuile ressemblent beaucoup à celles de sa voisine, ce qui aide surtout les modèles qui ne voient que ces statistiques.
2. Sur les blocs de 50 km, EfficientNetB0 RGB et ResNet18 13 bandes sont à égalité : 0,13 point d'écart en faveur d'EfficientNetB0, avec un intervalle de -0,88 à 0,64 pour la différence ResNet18 moins EfficientNetB0. Le ResNet18 dépasse le CNN compact de 1,28 point (0,11 à 2,65) et le gradient boosting de 9,41 points (7,29 à 11,70).
3. À architecture égale, les 13 bandes apportent 0,76 point sur les blocs de 50 km (0,01 à 1,60) et rien de mesurable en tirage aléatoire (0,13 point, de -0,24 à 0,51). Pour le gradient boosting, le passage du RGB aux 13 bandes vaut 12,5 points en aléatoire et 15 points sur les blocs. Un réseau pré-entraîné compense presque tout avec la texture, des statistiques par bande non.
4. Le pré-entraînement ImageNet apporte 1,17 point (0,69 à 1,66), alors que 10 des 13 bandes n'existent pas dans ImageNet. L'augmentation par symétries apporte 0,24 point, ce qui n'est pas significatif (-0,13 à 0,60).
5. Trois graines du ResNet18 13 bandes sur les blocs de 50 km donnent 97,54 %, 97,37 % et 97,85 %, soit un écart type de 0,24 point. Un écart de moins d'un demi-point entre deux modèles ne se lit donc pas sans intervalle.
6. Le même CNN compact donne 97,98 % en PyTorch et 98,22 % en Keras. La différence PyTorch moins Keras vaut -0,24 point (-0,56 à 0,07), elle n'est pas significative.
7. Sur le découpage spatial de TorchGeo, où le test est à plus de 1 000 km de l'entraînement, le ResNet18 13 bandes garde 95,24 % d'accuracy et 93,35 % de F1 macro, contre 82,67 % et 78,35 % pour le gradient boosting 13 bandes.

![Matrice de confusion du ResNet18 13 bandes sur les blocs de 50 km](docs/img/confusion_spatial.png)

Sur les blocs de 50 km, la classe la plus difficile est celle des cultures permanentes (vergers, vignes) avec 90 % de rappel : 6 % partent en cultures annuelles et 3 % en végétation herbacée. Les autres classes sont entre 96 et 100 %.

### Courbe d'apprentissage

| Images d'entraînement | ResNet18 13 bandes | ResNet18 RGB | Gradient boosting 13 bandes |
|---|---|---|---|
| 162 (1 %) | 85,65 % | 86,83 % | 71,89 % |
| 810 (5 %) | 94,52 % | 94,44 % | 84,52 % |
| 4 050 (25 %) | 97,50 % | 97,39 % | 88,93 % |
| 16 200 (100 %) | 98,26 % | 98,13 % | 92,46 % |

Avec un quart des images, le ResNet18 est déjà à 0,76 point de son score final. Avec 162 images, soit 16 par classe, il fait mieux que le gradient boosting entraîné sur 810 images. Les petites fractions sont entraînées sur plus d'époques (100 à 1 %, 40 à 5 %, 16 à 25 %) pour garder assez de pas d'optimisation.

![Courbe d'apprentissage](docs/img/courbe_apprentissage.png)

### Calibration

Tous les réseaux ont une ECE autour de 4 % et sont sous-confiants : pour le ResNet18 13 bandes sur les blocs de 50 km, 92 % des images sont prédites avec 95 % de confiance en moyenne alors que ces prédictions sont justes à 99,3 %. C'est l'effet attendu du label smoothing, qui empêche le modèle de viser une probabilité de 1. Une température de 0,74, ajustée sur la validation, ramène l'ECE de 4,35 % à 0,56 % sur le test sans changer aucune prédiction.

![Diagramme de fiabilité](docs/img/calibration.png)

### Robustesse

Accuracy sur 2 000 images du test géographique après perturbation.

| Perturbation | ResNet18 13 bandes | EfficientNetB0 RGB | ResNet18 13 bandes entraîné avec nuages |
|---|---|---|---|
| Aucune | 97,5 % | 97,2 % | 96,9 % |
| Bruit, 0,1 écart type | 97,2 % | 67,9 % | 96,8 % |
| Bruit, 0,4 écart type | 47,8 % | 37,8 % | 75,7 % |
| Flou, sigma 1 pixel | 81,8 % | 59,9 % | 89,0 % |
| Flou, sigma 2 pixels | 62,9 % | 27,4 % | 77,9 % |
| Luminosité x 0,6 | 57,0 % | 58,4 % | 54,9 % |
| Luminosité x 1,4 | 87,5 % | 93,1 % | 85,8 % |
| Nuages sur 10 % de la tuile | 52,5 % | 89,4 % | 96,3 % |
| Nuages sur 30 % de la tuile | 16,2 % | 39,6 % | 94,8 % |
| Nuages sur 50 % de la tuile | 11,7 % | 21,8 % | 90,9 % |

![Robustesse aux perturbations](docs/img/robustesse.png)

Le résultat le plus net concerne les nuages. Un nuage sur 10 % de la tuile suffit à faire tomber le ResNet18 13 bandes à 52,5 %, bien plus bas que l'EfficientNetB0 RGB (89,4 %). Un nuage est très réfléchissant dans presque toutes les bandes, y compris dans l'infrarouge court où le sol est normalement sombre : le modèle multispectral reçoit une signature qu'il n'a jamais vue. En ajoutant des nuages synthétiques à une image d'entraînement sur deux, le même modèle garde 90,9 % avec 50 % de couverture, alors qu'il n'a vu que des couvertures de 5 à 40 %. Il devient aussi plus robuste au bruit et au flou. Le coût est de 0,65 point sur le test sans perturbation (intervalle apparié de -1,33 à -0,03).

EfficientNetB0 RGB est très sensible au bruit et au flou : un bruit de 0,1 écart type le fait passer à 67,9 % alors que le ResNet18 13 bandes ne bouge presque pas. Une baisse de luminosité de 40 % fait chuter tous les modèles vers 55 %. La réflectance est une grandeur physique et les modèles ont appris des niveaux absolus : un écart de calibration radiométrique entre deux capteurs ou deux niveaux de traitement poserait donc problème.

### Importance des bandes

![Importance des bandes](docs/img/importance_bandes.png)

Pour le ResNet18 13 bandes, retirer le Red Edge (B05, B06, B07, B8A) coûte 10,1 points, l'infrarouge court 4,0 points, les bandes atmosphériques 3,6 points et le proche infrarouge 2,4 points. En permutation, les bandes les plus utilisées sont B02 (29 points), B03 (24), B11 (20), B04 (19) et B12 (18), alors que B10 (cirrus) ne sert à rien. Le modèle multispectral s'appuie donc beaucoup sur l'infrarouge court, mais le ResNet18 RGB n'est que 0,76 point derrière : l'information est en grande partie redondante avec la texture visible.

### Explicabilité

![Grad-CAM et occlusion](docs/img/explications.png)

Grad-CAM met en avant la route, une partie de la rivière et le bâti dense, ce qui correspond à la classe. L'occlusion, à échelle absolue, est plus parlante : cacher un quart de la tuile fait perdre 91 points sur la zone résidentielle et 85 sur les cultures permanentes, mais moins de 7 points sur les quatre autres exemples. Pour ces tuiles, la décision repose sur une texture répartie sur toute l'image et pas sur un objet précis. Sur la zone industrielle, la carte Grad-CAM est vide : la somme pondérée des activations est négative partout, donc nulle après le ReLU. C'est une limite connue de Grad-CAM, et l'occlusion confirme qu'aucune zone ne compte plus qu'une autre.

## Données

| Élément | Détail |
|---|---|
| Jeu | EuroSAT MS (Helber et al., 2019), version 13 bandes |
| Images | 27 000 tuiles GeoTIFF de 64 x 64 pixels, uint16, réflectance x 10 000 |
| Capteur | Sentinel-2 niveau L1C, bandes rééchantillonnées à 10 m |
| Bandes | B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B11, B12, B8A |
| Classes | 10 classes, de 2 000 à 3 000 tuiles par classe |
| Emprise | Europe, de 21° W à 33,5° E et de 28° N à 65° N, zones UTM 27N à 36N |
| Licence | MIT pour EuroSAT, données Copernicus libres et gratuites |
| Source officielle | [Zenodo 7711810](https://zenodo.org/records/7711810) |
| Téléchargement | miroir Hugging Face de TorchGeo figé sur un commit, empreinte MD5 vérifiée |

Les données ne sont pas versionnées. `python -m occsol telecharger` récupère l'archive de 2,07 Go et les listes de découpage TorchGeo, et vérifie l'empreinte MD5 de chaque fichier avant de le garder. `python -m occsol preparer` lit les 27 000 GeoTIFF directement dans le zip avec rasterio, les empile dans un tableau `uint16` de 27 000 x 13 x 64 x 64 (2,9 Go, relu ensuite en mémoire mappée) et calcule le centre de chaque tuile en WGS84 et en ETRS89 LAEA (EPSG:3035) avec pyproj. Ces coordonnées servent au découpage géographique.

## Découpages et fuite spatiale

Les tuiles EuroSAT sont découpées côte à côte dans les mêmes scènes Sentinel-2 : 48 % des tuiles ont une voisine dont le centre est à moins de 660 m, c'est à dire une tuile qui la touche. Avec un tirage aléatoire, une image de test a donc très souvent une voisine directe dans l'entraînement, avec le même champ, la même route ou la même rivière qui continue d'une tuile à l'autre. J'ai mesuré pour chaque image de test la distance à l'image d'entraînement la plus proche.

| Découpage | Construction | Distance médiane | Test à moins de 660 m | Test à moins de 2 km | Test par classe |
|---|---|---|---|---|---|
| Tirage aléatoire | stratifié 60 / 20 / 20 | 1,1 km | 35,7 % | 68,8 % | 400 à 600 |
| TorchGeo standard | listes officielles TorchGeo | 1,2 km | 36,5 % | 67,7 % | 396 à 609 |
| Blocs de 25 km | grille EPSG:3035, 1 791 blocs | 8,7 km | 1,7 % | 6,8 % | 400 à 600 |
| Blocs de 50 km | grille EPSG:3035, 824 blocs | 19,1 km | 0,4 % | 2,0 % | 400 à 600 |
| Blocs de 100 km | grille EPSG:3035, 362 blocs | 23,5 km | 0,5 % | 2,6 % | 401 à 601 |
| TorchGeo spatial | listes TorchGeo par région | 1 046 km | 0 % | 0 % | 115 à 1 077 |

Le découpage géographique que j'utilise découpe l'Europe en une grille de carrés de 50 km dans la projection LAEA, puis affecte chaque bloc entier à l'entraînement, à la validation ou au test. L'affectation est gloutonne : les blocs sont traités du plus gros au plus petit et chacun va dans la partie dont le déficit, pondéré par les classes qu'il contient, est le plus grand. On garde ainsi les proportions 60 / 20 / 20 dans chaque classe. Avec 50 km, la part d'images de test à moins de 2 km d'une image d'entraînement passe de 69 % à 2 % et les classes restent équilibrées. Passer à 100 km n'apporte presque rien (distance médiane de 23,5 km au lieu de 19,1 km). Le découpage spatial de TorchGeo sépare des régions entières, à plus de 1 000 km les unes des autres, mais ses classes sont très déséquilibrées en test (115 tuiles de pâturage contre 1 077 de forêt). Je l'utilise comme test de transfert à part.

![Carte des découpages](docs/img/carte_decoupages.png)

![Distance entre test et entraînement](docs/img/distances_fuite.png)

## Modèles

| Modèle | Cadre | Entrée | Paramètres | Initialisation |
|---|---|---|---|---|
| Classe majoritaire | scikit-learn | aucune | 0 | aucune |
| HistGradientBoosting RGB | scikit-learn | 15 statistiques par image | arbres | aucune |
| HistGradientBoosting MS | scikit-learn | 73 statistiques par image | arbres | aucune |
| Petit CNN MS | PyTorch et Keras | 13 bandes | 1,18 M | aléatoire |
| ResNet18 MS | PyTorch | 13 bandes | 11,2 M | ImageNet, première couche adaptée |
| ResNet18 RGB | PyTorch | B04, B03, B02 | 11,2 M | ImageNet |
| EfficientNetB0 RGB | Keras | B04, B03, B02 | 4,06 M | ImageNet |

Les deux gradient boosting servent de référence sans deep learning. Pour chaque image, `occsol/variables.py` calcule la moyenne, l'écart type et les quantiles 10, 50 et 90 de chaque bande, plus la moyenne et l'écart type de quatre indices spectraux : NDVI (B08, B04), NDWI (B03, B08), NDBI (B11, B08) et NDMI (B08, B11).

Le petit CNN est écrit deux fois, en PyTorch et en Keras, avec la même architecture : quatre étages de deux convolutions 3 x 3 avec BatchNorm et ReLU suivies d'un max pooling, de 32 à 256 filtres, puis un pooling global, un dropout de 0,3 et une couche linéaire. Il sert à vérifier que les deux cadres donnent le même résultat à architecture égale.

ResNet18 vient de torchvision avec les poids ImageNet. Pour lui donner 13 bandes, je remplace la première convolution : les poids des canaux rouge, vert et bleu sont recopiés sur B04, B03 et B02, les 10 autres bandes reçoivent la moyenne des trois, et l'ensemble est multiplié par 3/13 pour garder la même échelle d'activation qu'avec 3 canaux. EfficientNetB0 vient de `keras.applications` sans sa tête, suivi d'un pooling global, d'un dropout de 0,2 et d'une couche dense.

En multispectral, la réflectance est divisée par 10 000 puis standardisée bande par bande avec la moyenne et l'écart type de l'entraînement. En RGB, les bandes B04, B03 et B02 sont divisées par une réflectance de 0,30 et coupées entre 0 et 1, puis normalisées avec les statistiques ImageNet pour ResNet18, ou ramenées entre 0 et 255 pour EfficientNetB0 qui fait sa propre normalisation. Les paramètres de normalisation sont enregistrés avec chaque modèle dans un fichier JSON, et l'inférence relit ce fichier pour appliquer exactement la même transformation.

## Entraînement

| Réglage | Valeur |
|---|---|
| Optimiseur | AdamW, taux 1e-3, weight decay 1e-4 |
| Planning du taux | montée sur 20 % des pas puis décroissance (OneCycle en PyTorch, CosineDecay avec warmup en Keras) |
| Lot | 128 images |
| Époques | 12 |
| Perte | entropie croisée avec label smoothing de 0,05 |
| Augmentation | une des 8 symétries du carré (rotations de 90° et retournements), tirée par image |
| Sélection | poids de la meilleure époque sur la validation |
| Matériel | CPU 4 cœurs, sans GPU |

![Convergence sur la validation](docs/img/convergence.png)

Les trois réseaux plafonnent sur la validation après 8 à 9 époques, EfficientNetB0 plus vite que les ResNet18. Une vue satellite prise du dessus ne change pas de classe quand on la tourne ou la retourne, donc les 8 symétries du carré sont des augmentations sans risque. Le modèle retenu est celui de la meilleure époque sur la validation, jamais sur le test. Chaque expérience tourne dans un sous-processus séparé et écrit ses prédictions, son historique et ses métriques dans `travail/resultats/`, un fichier JSON et un fichier NPZ par expérience. La file reprend là où elle s'est arrêtée après une coupure, sans refaire les expériences terminées.

En plus des modèles principaux, la file contient ces expériences :

1. ResNet18 MS sans pré-entraînement ImageNet.
2. ResNet18 MS sans augmentation.
3. Petit CNN en Keras, à comparer avec la version PyTorch.
4. ResNet18 MS entraîné avec des nuages synthétiques : une image sur deux reçoit un nuage qui couvre de 5 à 40 % de la tuile.
5. Deux graines supplémentaires du ResNet18 MS sur le découpage géographique, pour mesurer la variance due à l'initialisation et à l'ordre des lots.
6. Courbes d'apprentissage avec 1 %, 5 % et 25 % des images d'entraînement.

## Méthodes d'évaluation

1. Métriques : accuracy, F1 macro, F1 par classe, matrice de confusion, log loss et ECE.
2. Intervalles de confiance : les images voisines sont corrélées, donc tirer les images de test une par une sous-estime l'incertitude. Je tire avec remise les blocs de 50 km du test (2 000 tirages) et je garde les quantiles 2,5 et 97,5 de l'accuracy. Pour comparer deux modèles, le bootstrap est apparié : les deux modèles sont évalués sur les mêmes blocs tirés, et je regarde l'intervalle de la différence.
3. Calibration : ECE sur 15 intervalles de confiance, diagramme de fiabilité et temperature scaling. La température est ajustée sur la validation puis appliquée au test.
4. Robustesse : bruit gaussien proportionnel à l'écart type de chaque bande, flou gaussien, changement de luminosité et nuages synthétiques. Un nuage est un champ aléatoire lissé, seuillé pour couvrir la part voulue de la tuile, avec une réflectance propre à chaque bande et des bords progressifs.
5. Bandes : suppression de groupes de bandes (remplacées par leur moyenne d'entraînement) et importance par permutation, où une bande est mélangée entre les images du test. Les analyses de robustesse et de bandes portent sur 2 000 images tirées dans le test.
6. Explicabilité : Grad-CAM sur le troisième étage de ResNet18 (carte de 4 x 4 au lieu de 2 x 2 sur le dernier étage) et carte d'occlusion, où un carré de 32 pixels, soit un quart de la tuile, remplacé par la moyenne d'entraînement parcourt l'image par pas de 4 pixels. La baisse de probabilité de la classe prédite est affichée à échelle absolue, pour ne pas faire ressortir des baisses de quelques dixièmes de point.

## Export et inférence

Le ResNet18 13 bandes et l'EfficientNetB0 RGB entraînés sur le découpage géographique sont exportés pour l'inférence sur CPU. Le ResNet18 passe en ONNX (opset 17) puis en int8 statique avec ONNX Runtime : poids quantifiés par canal, activations calibrées sur 512 images d'entraînement. L'EfficientNetB0 est converti en TFLite avec cinq niveaux de quantification, du float32 à l'int8 complet, et exécuté avec LiteRT. Pour chaque version, je mesure la taille du fichier, l'accuracy sur le test géographique, l'accord avec le modèle d'origine et la latence médiane sur une image à la fois avec un seul thread.

| Modèle | Format | Taille | Accuracy | Accord avec l'original | Latence |
|---|---|---|---|---|---|
| ResNet18 13 bandes | PyTorch, float32 | | 97,54 % | 100 % | 8,87 ms |
| ResNet18 13 bandes | ONNX Runtime, float32 | 44,8 Mo | 97,54 % | 100 % | 3,30 ms |
| ResNet18 13 bandes | ONNX Runtime, int8 statique | 11,3 Mo | 97,59 % | 99,74 % | 1,03 ms |
| EfficientNetB0 RGB | Keras, tf.function float32 | | 97,67 % | 100 % | 6,05 ms |
| EfficientNetB0 RGB | TFLite float32 | 16,1 Mo | 97,67 % | 100 % | 1,85 ms |
| EfficientNetB0 RGB | TFLite float16 | 8,2 Mo | 97,69 % | 99,98 % | 1,64 ms |
| EfficientNetB0 RGB | TFLite, poids int8 | 4,6 Mo | 97,50 % | 99,26 % | 1,31 ms |
| EfficientNetB0 RGB | TFLite, activations int16 et poids int8 | 5,3 Mo | 97,63 % | 99,74 % | 19,24 ms |
| EfficientNetB0 RGB | TFLite, int8 complet | 4,9 Mo | 72,60 % | 72,97 % | 0,74 ms |

Le ResNet18 en int8 est 4 fois plus petit et 3,2 fois plus rapide que la version ONNX flottante, sans perte d'accuracy. La méthode de calibration compte :

| Calibration ONNX Runtime | Accuracy | Accord avec l'original |
|---|---|---|
| MinMax | 97,26 % | 98,94 % |
| Entropie | 97,26 % | 98,94 % |
| Percentile 99,99 | 97,59 % | 99,74 % |

Avec MinMax, quelques activations extrêmes fixent l'échelle et la plupart des valeurs tombent sur peu de niveaux. Couper au percentile 99,99 garde plus de précision là où se trouvent les valeurs.

EfficientNetB0 ne supporte pas l'int8 complet : 72,60 % au lieu de 97,67 %. J'ai cherché la cause avec le débogueur de quantification de TensorFlow (`python -m occsol diagnostic-int8`), qui compare chaque tenseur quantifié à sa version flottante. Les tenseurs les plus abîmés sont dans les blocs squeeze-and-excitation et dans les sigmoïdes de l'activation swish. Pourtant, garder en float les 10, 40 ou 120 pires tenseurs sur 258 ne donne que 72,5 %, 73,4 % et 75,4 %, et il faut en garder 200 pour remonter à 93,6 %. L'erreur ne vient pas d'une couche isolée mais s'accumule dans tout le réseau. C'est ce qui a motivé EfficientNet-Lite, une variante sans squeeze-and-excitation et avec ReLU6 à la place de swish. Avec des activations en int16, l'accuracy revient (97,63 %) mais LiteRT n'a pas de noyaux optimisés pour ce mode sur CPU et l'inférence prend 19 ms. Pour la démo, je garde donc la version avec poids int8 et activations float : 3,5 fois plus petite que la version flottante, 0,17 point de moins.

Les latences sont des médianes sur 100 à 200 appels, une image à la fois, avec un seul thread, sur le CPU de ma machine de travail. Elles servent à comparer les formats entre eux, pas comme valeur absolue.

## Démo

L'application Streamlit charge le ResNet18 ONNX int8, l'EfficientNetB0 TFLite à poids int8 et 60 tuiles du test géographique (6 par classe) livrées dans `demo/`, ce qui permet de la lancer sans télécharger EuroSAT. On choisit un exemple ou on charge son propre GeoTIFF Sentinel-2 de 64 x 64 pixels à 13 bandes. L'application affiche la tuile en couleurs naturelles et en fausses couleurs infrarouges, le NDVI moyen et les probabilités des 10 classes. Un second onglet reprend les résultats du rapport.

![Application Streamlit](docs/img/demo.png)

## Reproduire

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m occsol telecharger
python -m occsol preparer
python -m occsol decouper
python -m occsol experiences
python -m occsol rapport
python -m occsol exporter
python -m occsol diagnostic-int8
python -m occsol figures
streamlit run app.py
```

Sur un CPU de 4 cœurs sans GPU, les 36 expériences prennent environ 4 h au total : 13 à 15 min pour un ResNet18, 17 à 18 min pour EfficientNetB0, 17 à 22 min pour le CNN compact et moins d'une minute pour un gradient boosting. L'export prend environ 5 min, le diagnostic int8 environ 3 min, le rapport et les figures moins d'une minute. `python -m occsol experiences --filtre spatial` lance seulement les expériences dont le nom contient `spatial`, et `python -m occsol une <nom>` lance une seule expérience. Les résultats bruts restent dans `travail/`, qui n'est pas versionné. Les synthèses utilisées par le README sont dans `reports/`.

## Organisation du code

| Fichier | Rôle |
|---|---|
| `occsol/telechargement.py` | téléchargement et vérification MD5 |
| `occsol/donnees.py` | lecture des GeoTIFF dans le zip, tableau en mémoire mappée, coordonnées |
| `occsol/decoupage.py` | découpages aléatoire, par blocs et TorchGeo, mesure de la fuite spatiale |
| `occsol/variables.py` | statistiques par bande et indices spectraux pour le gradient boosting |
| `occsol/entrees.py` | normalisation des entrées et augmentation par symétries |
| `occsol/modeles_torch.py` | petit CNN, ResNet18, entraînement, nuages, Grad-CAM, export ONNX |
| `occsol/modeles_keras.py` | petit CNN, EfficientNetB0, entraînement, export TFLite |
| `occsol/experiences.py` | plan des expériences, lancement et analyses |
| `occsol/evaluation.py` | métriques, calibration, perturbations, bandes, occlusion |
| `occsol/rapport.py` | bootstrap par blocs, comparaisons appariées, synthèse |
| `occsol/export.py` | quantification ONNX et TFLite, latence, diagnostic int8, fichiers de la démo |
| `occsol/inference.py` | chargement et exécution des modèles exportés |
| `occsol/figures.py` | figures du README |
| `occsol/application.py`, `app.py` | application Streamlit |

## Tests et CI

La suite compte 51 tests et tourne en une quarantaine de secondes sur CPU. Les tests tournent sur un petit zip de GeoTIFF synthétiques généré à la volée, sans télécharger EuroSAT. Ils couvrent la lecture des données, les découpages et la mesure de fuite, la normalisation, les métriques et les perturbations, l'entraînement des modèles PyTorch et Keras sur un problème jouet, Grad-CAM, la quantification int8, le plan des expériences, le rapport et l'application. La CI GitHub Actions installe le projet sous Python 3.12 puis lance `ruff check`, `ruff format --check` et `pytest`.

## Limites

1. Les tuiles EuroSAT ont été choisies pour contenir une seule classe dominante. Sur des tuiles prises au hasard, qui mélangent souvent plusieurs occupations du sol, les scores seraient plus bas.
2. Les dates d'acquisition ne sont pas fournies avec le jeu, donc je ne peux pas étudier l'effet des saisons.
3. Les nuages de synthèse restent une simplification : pas d'ombre portée et une réflectance fixe par bande.
4. Les latences dépendent de la machine. Elles sont mesurées sur un seul CPU, une image à la fois.
5. Le découpage spatial de TorchGeo a des classes très déséquilibrées en test, donc je le regarde surtout avec le F1 macro.

## Licence, données et citations

Le code est sous licence MIT. EuroSAT est distribué sous licence MIT par ses auteurs. Contient des données Copernicus Sentinel modifiées (2015 à 2017). Les auteurs d'EuroSAT ne donnent pas les années d'acquisition : je les déduis de la mise en service de Sentinel-2A en 2015 et de la publication du jeu en 2017. Les listes de découpage viennent de TorchGeo (licence MIT). Les poids ImageNet viennent de torchvision et de `keras.applications`.

1. P. Helber, B. Bischke, A. Dengel, D. Borth. EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2019.
2. P. Helber, B. Bischke, A. Dengel, D. Borth. Introducing EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification. IGARSS, 2018.
3. A. J. Stewart, C. Robinson, I. A. Corley, A. Ortiz, J. M. Lavista Ferres, A. Banerjee. TorchGeo: Deep Learning With Geospatial Data. ACM SIGSPATIAL, 2022.
