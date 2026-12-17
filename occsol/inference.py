from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from occsol.entrees import Entree


def charger_entree(chemin) -> Entree:
    return Entree.depuis_etat(json.loads(Path(chemin).read_text(encoding="utf-8")))


def enregistrer_entree(entree: Entree, chemin) -> None:
    Path(chemin).write_text(json.dumps(entree.etat()), encoding="utf-8")


class ModeleOnnx:
    def __init__(self, chemin, entree: Entree, threads: int = 1):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(chemin), options, providers=["CPUExecutionProvider"]
        )
        self.entree = entree
        self.nom_entree = self.session.get_inputs()[0].name

    def brut(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.nom_entree: x})[0]

    def predire(self, ms, taille_lot: int = 256) -> np.ndarray:
        sorties = []
        for debut in range(0, len(ms), taille_lot):
            sorties.append(self.brut(self.entree(np.asarray(ms[debut : debut + taille_lot]))))
        return np.concatenate(sorties)


class ModeleTflite:
    def __init__(self, chemin, entree: Entree, threads: int = 1):
        from ai_edge_litert.interpreter import Interpreter

        self.interpreteur = Interpreter(model_path=str(chemin), num_threads=threads)
        self.interpreteur.allocate_tensors()
        self.entree = entree
        self.detail_entree = self.interpreteur.get_input_details()[0]
        self.detail_sortie = self.interpreteur.get_output_details()[0]
        self.taille = 1

    def brut(self, x: np.ndarray) -> np.ndarray:
        if len(x) != self.taille:
            self.interpreteur.resize_tensor_input(self.detail_entree["index"], list(x.shape))
            self.interpreteur.allocate_tensors()
            self.taille = len(x)
        self.interpreteur.set_tensor(self.detail_entree["index"], x.astype(np.float32))
        self.interpreteur.invoke()
        return np.array(self.interpreteur.get_tensor(self.detail_sortie["index"]))

    def predire(self, ms, taille_lot: int = 256) -> np.ndarray:
        sorties = []
        for debut in range(0, len(ms), taille_lot):
            x = self.entree(np.asarray(ms[debut : debut + taille_lot]), canaux_en_premier=False)
            sorties.append(self.brut(x))
        return np.concatenate(sorties)


def latence_ms(brut, x: np.ndarray, repetitions: int = 200, echauffement: int = 20) -> float:
    for _ in range(echauffement):
        brut(x)
    mesures = []
    for _ in range(repetitions):
        debut = time.perf_counter()
        brut(x)
        mesures.append(time.perf_counter() - debut)
    return float(np.median(mesures) * 1000)
