"""Chargement du jeu de données UNSW-NB15.

Jeu créé par N. Moustafa et J. Slay, « UNSW-NB15: a comprehensive data set for
network intrusion detection systems », MilCIS, 2015. Le fichier est téléchargé
depuis une copie publique sur Hugging Face, et non depuis le site des auteurs.
"""
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import torch

SOURCE = "https://huggingface.co/datasets/Mouwiya/UNSW-NB15/resolve/main/UNSW_NB15_training-set.csv"
# Numéro de ligne, réponse déjà donnée, et deux numéros tirés au hasard par les machines.
A_RETIRER = ["id", "label", "attack_cat", "stcpb", "dtcpb"]


def charger(classes=None, chemin="donnees/unsw_nb15.csv", minimum=300):
    """Renvoie les mesures, le numéro de classe de chaque échange et le nom des classes.

    `classes` choisit les types de trafic à garder. Par défaut : le trafic normal
    et toutes les attaques qui ont au moins `minimum` exemples.
    """
    chemin = Path(chemin)
    if not chemin.exists():
        chemin.parent.mkdir(exist_ok=True)
        print("Téléchargement de UNSW-NB15 (32 Mo)...")
        urlretrieve(SOURCE, chemin)
    tableau = pd.read_csv(chemin)
    noms = tableau["attack_cat"].str.strip()
    mesures = en_nombres(tableau.drop(columns=A_RETIRER))

    # Deux lignes identiques pourraient se retrouver à la fois dans l'entraînement
    # et dans le test, et fausser le score : on n'en garde qu'une.
    garder = ~mesures.assign(classe=noms).duplicated()
    mesures, noms = mesures[garder], noms[garder]

    if classes is None:
        comptes = noms.value_counts()
        attaques = sorted(c for c in comptes.index if c != "Normal" and comptes[c] >= minimum)
        classes = ["Normal", *attaques]
    garder = noms.isin(classes)
    return mesures[garder].to_numpy(np.float32), noms[garder].map(classes.index).to_numpy(), classes


def en_nombres(tableau, valeurs_par_colonne=8):
    """Un réseau ne lit que des nombres : le texte devient des colonnes de 0 et de 1."""
    colonnes = {}
    for nom in tableau.columns:
        serie = tableau[nom]
        if pd.api.types.is_numeric_dtype(serie):
            colonnes[nom] = np.log1p(serie.clip(lower=0))  # réduit les très grandes valeurs
        else:
            for valeur in serie.value_counts().index[:valeurs_par_colonne]:
                colonnes[f"{nom}={valeur}"] = (serie == valeur).astype(float)
    return pd.DataFrame(colonnes).round(4)


def separer_train_test(classe_de, hasard, entrainement=1000, test=300):
    """Choisit des échanges différents pour l'entraînement et pour le test."""
    parts = {"entrainement": {}, "test": {}}
    for c in np.unique(classe_de):
        lignes = hasard.permutation(np.flatnonzero(classe_de == c))
        nombre_test = min(test, len(lignes) // 4)
        parts["test"][int(c)] = lignes[:nombre_test]
        parts["entrainement"][int(c)] = lignes[nombre_test:nombre_test + entrainement]
    return parts


class Banc:
    """Fournit les données au bon format, une fois les classes de départ choisies."""

    def __init__(self, mesures, classe_de, connues, graine):
        self.parts = separer_train_test(classe_de, np.random.default_rng(graine))
        self.mesures = mesures
        # Mise à l'échelle calculée sur les classes de départ : l'avenir reste inconnu.
        depart = mesures[np.concatenate([self.parts["entrainement"][c] for c in connues])]
        ecart = depart.std(0)
        self.moyenne, self.ecart = depart.mean(0), np.where(ecart < 1e-3, 1, ecart)

    def prendre(self, part, classes):
        """Renvoie (points, etiquettes) pour les classes demandées."""
        lignes = [self.parts[part][c] for c in classes]
        points = (self.mesures[np.concatenate(lignes)] - self.moyenne) / self.ecart
        etiquettes = np.repeat(classes, [len(l) for l in lignes])
        return torch.tensor(points.clip(-5, 5), dtype=torch.float32), torch.tensor(etiquettes)
