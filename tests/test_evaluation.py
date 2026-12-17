import numpy as np
from scipy.special import softmax

from occsol import evaluation, variables
from occsol.donnees import BANDES


def test_metriques_parfaites():
    y = np.repeat(np.arange(10), 5)
    proba = np.eye(10)[y] * 0.99 + 0.001
    m = evaluation.metriques(y, proba)
    assert m["accuracy"] == 1.0 and m["f1_macro"] == 1.0
    assert np.trace(np.array(m["confusion"])) == len(y)


def test_ece_et_temperature():
    rng = np.random.default_rng(0)
    vrais = rng.normal(size=(4000, 10)) * 2
    y = np.array([rng.choice(10, p=p) for p in softmax(vrais, axis=1)])
    assert evaluation.ece(y, softmax(vrais, axis=1)) < 0.03
    surconfiant = vrais * 3
    t = evaluation.temperature(surconfiant, y)
    assert 2.5 < t < 3.5
    assert evaluation.ece(y, evaluation.appliquer_temperature(surconfiant, t)) < evaluation.ece(
        y, softmax(surconfiant, axis=1)
    )


def test_bootstrap_encadre():
    y = np.repeat(np.arange(10), 30)
    pred = y.copy()
    pred[::4] = 0
    ic = evaluation.bootstrap(y, pred, n=200)
    acc = (pred == y).mean()
    assert ic["accuracy_ic95"][0] <= acc <= ic["accuracy_ic95"][1]


def test_perturbations():
    ms = np.random.default_rng(0).integers(500, 3000, size=(3, 13, 64, 64)).astype(np.uint16)
    for x in (
        evaluation.bruit(ms, 0.2),
        evaluation.flou(ms, 1.0),
        evaluation.luminosite(ms, 1.2),
        evaluation.nuages(ms, 0.3),
        evaluation.sans_bandes(ms, [0, 8, 9], np.full(13, 0.15)),
    ):
        assert x.shape == ms.shape and x.dtype == ms.dtype
    assert np.array_equal(evaluation.bruit(ms, 0.0), ms)
    assert evaluation.nuages(ms, 0.5).mean() > ms.mean()


def test_importance_bandes():
    ms = np.random.default_rng(0).integers(0, 3000, size=(200, 13, 4, 4)).astype(np.uint16)
    y = (ms[:, 7].mean(axis=(1, 2)) > 1500).astype(int)

    def predire(x):
        p = (np.asarray(x)[:, 7].mean(axis=(1, 2)) > 1500).astype(int)
        return np.eye(2)[p]

    imp = evaluation.importance_bandes(predire, ms, y)
    assert max(imp, key=imp.get) == BANDES[7]
    assert imp[BANDES[0]] == 0


def test_variables(jeu):
    for multispectral in (True, False):
        x = variables.statistiques(jeu.ms, multispectral=multispectral, taille_lot=7)
        assert x.shape == (len(jeu), len(variables.noms(multispectral)))
        assert np.isfinite(x).all()


def test_occlusion_localise_la_zone_utile():
    rng = np.random.default_rng(0)
    ms = rng.integers(900, 1100, size=(2, 13, 64, 64)).astype(np.uint16)
    ms[:, 7, :16, :16] = 4000

    def predire(x):
        score = np.asarray(x, dtype=float)[:, 7, :16, :16].mean(axis=(1, 2)) / 1000
        return np.stack([score, np.zeros(len(x))], axis=1)

    carte = evaluation.occlusion(predire, ms, [0, 0], np.full(13, 0.1), taille=16, pas=8)
    assert carte.shape == (2, 64, 64)
    assert carte[:, :16, :16].mean() > 5 * np.abs(carte[:, 40:, 40:]).mean()
