from __future__ import annotations

import math
import time

import keras
import numpy as np
import tensorflow as tf
from keras import layers

from occsol.entrees import Entree, dihedrale


def configurer(threads: int = 4) -> None:
    try:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass


def petit_cnn(n_canaux: int, n_classes: int = 10, largeurs=(32, 64, 128, 256), dropout=0.3):
    entree = keras.Input((64, 64, n_canaux))
    x = entree
    for largeur in largeurs:
        for _ in range(2):
            x = layers.Conv2D(largeur, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    return keras.Model(entree, layers.Dense(n_classes)(x), name="petit_cnn")


def efficientnet(n_classes: int = 10, pre_entraine: bool = True, dropout: float = 0.2):
    base = keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet" if pre_entraine else None,
        input_shape=(64, 64, 3),
    )
    entree = keras.Input((64, 64, 3))
    x = base(entree)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    return keras.Model(entree, layers.Dense(n_classes)(x), name="efficientnet_b0")


class Lots(keras.utils.PyDataset):
    def __init__(
        self,
        ms,
        y,
        idx,
        entree: Entree,
        taille_lot,
        augmenter,
        graine,
        n_classes=10,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.ms = ms
        self.y = np.asarray(y)
        self.idx = np.asarray(idx)
        self.entree = entree
        self.taille_lot = taille_lot
        self.augmenter = augmenter
        self.rng = np.random.default_rng(graine)
        self.n_classes = n_classes
        self.ordre = self.rng.permutation(self.idx) if augmenter else self.idx

    def __len__(self):
        return math.ceil(len(self.idx) / self.taille_lot)

    def __getitem__(self, i):
        lot = np.sort(self.ordre[i * self.taille_lot : (i + 1) * self.taille_lot])
        x = self.entree(self.ms[lot], canaux_en_premier=False)
        if self.augmenter:
            x = dihedrale(x, self.rng, canaux_en_premier=False)
        return x, np.eye(self.n_classes, dtype=np.float32)[self.y[lot]]

    def on_epoch_end(self):
        if self.augmenter:
            self.ordre = self.rng.permutation(self.idx)


class Meilleur(keras.callbacks.Callback):
    def __init__(self, journal=None):
        super().__init__()
        self.score = -1.0
        self.poids = None
        self.journal = journal
        self.historique = []
        self.debut = time.time()

    def on_epoch_begin(self, epoch, logs=None):
        self.debut = time.time()

    def on_epoch_end(self, epoch, logs=None):
        ligne = {
            "epoque": epoch + 1,
            "perte_entrainement": float(logs["loss"]),
            "accuracy_validation": float(logs["val_accuracy"]),
            "secondes": time.time() - self.debut,
        }
        self.historique.append(ligne)
        if self.journal is not None:
            self.journal(ligne)
        if ligne["accuracy_validation"] > self.score:
            self.score = ligne["accuracy_validation"]
            self.poids = self.model.get_weights()

    def on_train_end(self, logs=None):
        if self.poids is not None:
            self.model.set_weights(self.poids)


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
) -> list[dict]:
    keras.utils.set_random_seed(graine)
    pas = math.ceil(len(idx_train) / taille_lot)
    echauffement = int(0.2 * epoques * pas)
    planning = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=lr / 25,
        decay_steps=max(epoques * pas - echauffement, 1),
        warmup_target=lr,
        warmup_steps=echauffement,
        alpha=1e-3,
    )
    modele.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=planning, weight_decay=decroissance),
        loss=keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=lissage),
        metrics=["accuracy"],
    )
    rappel = Meilleur(journal)
    modele.fit(
        Lots(ms, y, idx_train, entree, taille_lot, augmenter, graine),
        validation_data=Lots(ms, y, idx_val, entree, 512, False, graine),
        epochs=epoques,
        callbacks=[rappel],
        verbose=0,
    )
    return rappel.historique


def predire(modele, entree: Entree, ms, idx=None, taille_lot: int = 512) -> np.ndarray:
    idx = np.arange(len(ms)) if idx is None else np.asarray(idx)
    sorties = []
    for debut in range(0, len(idx), taille_lot):
        lot = idx[debut : debut + taille_lot]
        x = entree(ms[lot], canaux_en_premier=False)
        sorties.append(np.asarray(modele(x, training=False)))
    return np.concatenate(sorties)


MODES_TFLITE = ("float32", "float16", "poids_int8", "int16x8", "int8")


def exporter_tflite(modele, chemin, mode: str = "float32", representatif=None) -> int:
    convertisseur = tf.lite.TFLiteConverter.from_keras_model(modele)
    if mode != "float32":
        convertisseur.optimizations = [tf.lite.Optimize.DEFAULT]
    if mode == "float16":
        convertisseur.target_spec.supported_types = [tf.float16]
    if mode in ("int16x8", "int8"):

        def donnees():
            for x in representatif:
                yield [x[None].astype(np.float32)]

        convertisseur.representative_dataset = donnees
        convertisseur.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8
            if mode == "int8"
            else tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8
        ]
    contenu = convertisseur.convert()
    with open(chemin, "wb") as f:
        f.write(contenu)
    return len(contenu)
