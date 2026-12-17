import hashlib

import pytest

from occsol import telechargement


def test_md5(tmp_path):
    chemin = tmp_path / "a.bin"
    chemin.write_bytes(b"sentinel" * 1000)
    assert (
        telechargement.md5(chemin, taille_bloc=100) == hashlib.md5(b"sentinel" * 1000).hexdigest()
    )


def test_telechargement_verifie_l_empreinte(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "liste.txt").write_bytes(b"AnnualCrop_1.jpg\n")
    bonne = hashlib.md5(b"AnnualCrop_1.jpg\n").hexdigest()
    monkeypatch.setattr(telechargement, "FICHIERS", {"liste.txt": bonne})
    cible = telechargement.telecharger_fichier("liste.txt", tmp_path / "cible", source.as_uri())
    assert cible.read_bytes() == b"AnnualCrop_1.jpg\n"
    monkeypatch.setattr(telechargement, "FICHIERS", {"liste.txt": "0" * 32})
    cible.unlink()
    with pytest.raises(ValueError):
        telechargement.telecharger_fichier("liste.txt", tmp_path / "cible", source.as_uri())
    assert not list((tmp_path / "cible").glob("*.part"))
