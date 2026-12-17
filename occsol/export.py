from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import numpy as np

from occsol import experiences
from occsol.decoupage import ENTRAINEMENT, TEST
from occsol.inference import ModeleOnnx, ModeleTflite, enregistrer_entree, latence_ms

MODELE_TORCH = "spatial__torch_resnet18_ms"
MODELE_KERAS = "spatial__keras_efficientnet_rgb"
N_CALIBRATION = 512
N_DEMO_PAR_CLASSE = 6
FORMATS_TFLITE = {
    "float32": "TFLite float32",
    "float16": "TFLite float16",
    "poids_int8": "TFLite poids int8",
    "int16x8": "TFLite int16 x int8",
    "int8": "TFLite int8",
}


def _calibration(jeu, code, graine: int = 0) -> np.ndarray:
    rng = np.random.default_rng(graine)
    idx = np.sort(rng.choice(np.flatnonzero(code == ENTRAINEMENT), N_CALIBRATION, replace=False))
    return np.asarray(jeu.ms[idx])


METHODES_CALIBRATION = ("minmax", "entropy", "percentile")


def onnx_int8(source, cible, entree, calibration, methode: str = "percentile") -> None:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    lots = [entree(calibration[i : i + 32]) for i in range(0, len(calibration), 32)]

    class Lecteur(CalibrationDataReader):
        def __init__(self):
            self.lots = iter({"image": x} for x in lots)

        def get_next(self):
            return next(self.lots, None)

    methodes = {
        "minmax": (CalibrationMethod.MinMax, {}),
        "entropy": (CalibrationMethod.Entropy, {}),
        "percentile": (CalibrationMethod.Percentile, {"CalibPercentile": 99.99}),
    }
    calibre, options = methodes[methode]
    prepare = Path(cible).with_suffix(".pre.onnx")
    quant_pre_process(str(source), str(prepare))
    quantize_static(
        str(prepare),
        str(cible),
        Lecteur(),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=calibre,
        extra_options=options,
    )
    prepare.unlink()


def _ligne(nom, cadre, format_, chemin, logits, reference, y, latence) -> dict:
    return {
        "modele": nom,
        "cadre": cadre,
        "format": format_,
        "taille_mo": None if chemin is None else Path(chemin).stat().st_size / 1e6,
        "accuracy": float((logits.argmax(1) == y).mean()),
        "accord_predictions": float((logits.argmax(1) == reference.argmax(1)).mean()),
        "ecart_max_logits": float(np.abs(logits - reference).max()),
        "latence_ms": latence,
    }


def tout(jeu, codes, resultats, rapports, demo) -> list[dict]:
    import torch

    from occsol import modeles_keras as mk
    from occsol import modeles_torch as mt

    resultats, rapports, demo = Path(resultats), Path(rapports), Path(demo)
    dossier = resultats / "export"
    dossier.mkdir(parents=True, exist_ok=True)
    code = codes["spatial"]
    idx_test = np.flatnonzero(code == TEST)
    ms_test = np.asarray(jeu.ms[idx_test])
    y = jeu.y[idx_test]
    calibration = _calibration(jeu, code)
    lignes = []

    exp = experiences.experience(MODELE_TORCH)
    modele, entree = experiences.charger_modele(exp, resultats)
    torch.set_num_threads(1)
    reference = mt.predire(modele, entree, ms_test)
    x1 = entree(ms_test[:1])
    with torch.no_grad():
        latence = latence_ms(lambda x: modele(torch.from_numpy(x)), x1)
    lignes.append(
        _ligne(exp.nom, "PyTorch", "eager float32", None, reference, reference, y, latence)
    )
    chemin = dossier / "resnet18_ms.onnx"
    mt.exporter_onnx(modele, entree.n_canaux, chemin)
    calibrations = []
    for methode in METHODES_CALIBRATION:
        c = dossier / f"resnet18_ms_int8_{methode}.onnx"
        onnx_int8(chemin, c, entree, calibration, methode)
        logits = ModeleOnnx(c, entree).predire(ms_test)
        calibrations.append(
            {
                "methode": methode,
                "accuracy": float((logits.argmax(1) == y).mean()),
                "accord_predictions": float((logits.argmax(1) == reference.argmax(1)).mean()),
            }
        )
    chemin_int8 = dossier / "resnet18_ms_int8.onnx"
    shutil.copy(dossier / "resnet18_ms_int8_percentile.onnx", chemin_int8)
    for format_, c in (("ONNX float32", chemin), ("ONNX int8", chemin_int8)):
        m = ModeleOnnx(c, entree)
        logits = m.predire(ms_test)
        lignes.append(
            _ligne(
                exp.nom, "ONNX Runtime", format_, c, logits, reference, y, latence_ms(m.brut, x1)
            )
        )
    enregistrer_entree(entree, dossier / "resnet18_ms.entree.json")

    exp = experiences.experience(MODELE_KERAS)
    mk.configurer(1)
    modele, entree = experiences.charger_modele(exp, resultats)
    reference = mk.predire(modele, entree, ms_test)
    x1 = entree(ms_test[:1], canaux_en_premier=False)
    appel = mk.tf.function(lambda x: modele(x, training=False))
    latence = latence_ms(appel, x1, repetitions=100)
    lignes.append(
        _ligne(exp.nom, "Keras", "tf.function float32", None, reference, reference, y, latence)
    )
    representatif = entree(calibration, canaux_en_premier=False)
    for mode in mk.MODES_TFLITE:
        c = dossier / f"efficientnet_rgb_{mode}.tflite"
        mk.exporter_tflite(modele, c, mode, representatif)
        m = ModeleTflite(c, entree)
        logits = m.predire(ms_test)
        lignes.append(
            _ligne(
                exp.nom,
                "LiteRT",
                FORMATS_TFLITE[mode],
                c,
                logits,
                reference,
                y,
                latence_ms(m.brut, x1),
            )
        )
    enregistrer_entree(entree, dossier / "efficientnet_rgb.entree.json")

    (rapports / "export.json").write_text(
        json.dumps(lignes, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    (rapports / "calibration_int8.json").write_text(
        json.dumps(calibrations, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    preparer_demo(jeu, code, dossier, demo)
    for ligne in lignes:
        print(
            f"{ligne['cadre']:13s} {ligne['format']:15s} accuracy {ligne['accuracy']:.4f} "
            f"accord {ligne['accord_predictions']:.4f} latence {ligne['latence_ms']:.2f} ms"
        )
    return lignes


def preparer_demo(jeu, code, dossier_export, demo, graine: int = 0) -> None:
    demo = Path(demo)
    (demo / "modeles").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(graine)
    y = jeu.y
    idx = []
    for classe in range(10):
        candidats = np.flatnonzero((code == TEST) & (y == classe))
        idx += rng.choice(candidats, N_DEMO_PAR_CLASSE, replace=False).tolist()
    idx = np.sort(np.array(idx))
    meta = jeu.meta.iloc[idx]
    np.savez_compressed(
        demo / "echantillon.npz",
        ms=np.asarray(jeu.ms[idx]),
        y=y[idx],
        fichier=meta["fichier"].to_numpy().astype(str),
        lon=meta["lon"].to_numpy(),
        lat=meta["lat"].to_numpy(),
    )
    for nom in (
        "resnet18_ms_int8.onnx",
        "resnet18_ms.entree.json",
        "efficientnet_rgb_poids_int8.tflite",
        "efficientnet_rgb.entree.json",
    ):
        shutil.copy(Path(dossier_export) / nom, demo / "modeles" / nom)


def _couche(nom_tenseur: str) -> str:
    morceaux = nom_tenseur.split(";")[0].split("/")
    return morceaux[2] if len(morceaux) > 2 else morceaux[-1]


def diagnostic_tflite(jeu, codes, resultats, rapports, paliers=(10, 40, 120, 200)) -> dict:
    import pandas as pd

    from occsol import modeles_keras as mk

    tf = mk.tf
    code = codes["spatial"]
    idx_test = np.flatnonzero(code == TEST)
    ms_test = np.asarray(jeu.ms[idx_test])
    y = jeu.y[idx_test]
    mk.configurer(4)
    modele, entree = experiences.charger_modele(experiences.experience(MODELE_KERAS), resultats)
    representatif = entree(_calibration(jeu, code), canaux_en_premier=False).astype(np.float32)

    def donnees():
        for x in representatif:
            yield [x[None]]

    convertisseur = tf.lite.TFLiteConverter.from_keras_model(modele)
    convertisseur.optimizations = [tf.lite.Optimize.DEFAULT]
    convertisseur.representative_dataset = donnees
    convertisseur.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
        tf.lite.OpsSet.TFLITE_BUILTINS,
    ]
    debogueur = tf.lite.experimental.QuantizationDebugger(
        converter=convertisseur, debug_dataset=donnees
    )
    debogueur.run()
    tampon = io.StringIO()
    debogueur.layer_statistics_dump(tampon)
    tampon.seek(0)
    stats = pd.read_csv(tampon)
    echelle = stats["scale"].replace(0, np.nan)
    stats["erreur_relative"] = (np.sqrt(stats["mean_squared_error"]) / echelle).fillna(0)
    stats = stats.sort_values("erreur_relative", ascending=False)
    noms = stats["tensor_name"].tolist()
    chemin = Path(resultats) / "export" / "efficientnet_rgb_mixte.tflite"
    sortie = {
        "n_tenseurs": len(noms),
        "pires": [
            {"operation": o, "couche": _couche(n), "erreur_relative": float(e)}
            for o, n, e in stats[["op_name", "tensor_name", "erreur_relative"]].head(10).values
        ],
        "erreur_par_operation": stats.groupby("op_name")["erreur_relative"]
        .median()
        .sort_values(ascending=False)
        .to_dict(),
        "paliers": [],
    }
    for k in paliers:
        options = tf.lite.experimental.QuantizationDebugOptions(denylisted_nodes=noms[:k])
        d = tf.lite.experimental.QuantizationDebugger(
            converter=convertisseur, debug_dataset=donnees, debug_options=options
        )
        chemin.write_bytes(d.get_nondebug_quantized_model())
        logits = ModeleTflite(chemin, entree, threads=4).predire(ms_test)
        sortie["paliers"].append(
            {
                "tenseurs_float": k,
                "accuracy": float((logits.argmax(1) == y).mean()),
                "taille_mo": chemin.stat().st_size / 1e6,
            }
        )
        print(sortie["paliers"][-1], flush=True)
    (Path(rapports) / "diagnostic_tflite.json").write_text(
        json.dumps(sortie, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return sortie
