"""Fonctions communes aux notebooks. Elles sont expliquées dans l'étape 1."""
import matplotlib.pyplot as plt
import torch
from torch import nn

from donnees_reelles import Banc

# Les trois attaques qui ont le plus d'exemples dans UNSW-NB15. Reconnaissance est la nouvelle.
NOMS = ["Normal", "Exploits", "Fuzzers", "Reconnaissance"]
ANCIENNES, NOUVELLE = [0, 1, 2], [3]


def reunir(*jeux):
    """Met plusieurs jeux de données bout à bout."""
    return tuple(torch.cat(parties) for parties in zip(*jeux))


def nouveau_modele(entrees, neurones=32, classes=4):
    """Un petit réseau : une entrée par mesure, une sortie par type de trafic."""
    return nn.Sequential(nn.Linear(entrees, neurones), nn.ReLU(), nn.Linear(neurones, classes))


def entrainer(modele, points, etiquettes, tours=300, pas=0.01, protection=None):
    """Modifie les poids du modèle pour réduire ses erreurs sur ces échanges.

    `protection` est une fonction facultative qui ajoute une pénalité à l'erreur.
    C'est elle qui change d'une méthode à l'autre (étapes 3 à 5).
    """
    optimiseur = torch.optim.Adam(modele.parameters(), lr=pas)
    for _ in range(tours):
        scores = modele(points)
        erreur = nn.functional.cross_entropy(scores, etiquettes)
        if protection is not None:
            erreur = erreur + protection(modele, scores)
        optimiseur.zero_grad()
        erreur.backward()
        optimiseur.step()


def choisir_memoire(points, etiquettes, par_classe=25):
    """Garde quelques exemples de chaque classe, tirés au hasard (étape 2)."""
    gardes = []
    for c in etiquettes.unique():
        positions = torch.where(etiquettes == c)[0]
        gardes.append(positions[torch.randperm(len(positions))[:par_classe]])
    gardes = torch.cat(gardes)
    return points[gardes], etiquettes[gardes]


def bonnes_reponses(modele, points, etiquettes):
    """Pourcentage d'échanges bien reconnus."""
    return 100 * (modele(points).argmax(1) == etiquettes).float().mean().item()


def reponses(modele, points, etiquettes):
    """Tableau des réponses en % : une ligne par vraie classe, une colonne par réponse."""
    donnees = modele(points).argmax(1)
    return [[100 * (donnees[etiquettes == vraie] == r).float().mean().item() for r in range(len(NOMS))]
            for vraie in range(len(NOMS))]


def dessiner(axe, modele, points, etiquettes, titre):
    """Dessine le tableau des réponses. Un modèle parfait aurait 100 % sur toute la diagonale."""
    tableau = reponses(modele, points, etiquettes)
    axe.imshow(tableau, cmap="Blues", vmin=0, vmax=100)
    for ligne, valeurs in enumerate(tableau):
        for colonne, valeur in enumerate(valeurs):
            axe.text(colonne, ligne, f"{valeur:.0f} %", ha="center", va="center", fontsize=12,
                     weight="bold" if ligne == colonne else "normal", color="white" if valeur > 55 else "#222222")
    noms = [nom if c in ANCIENNES else nom + "\n(nouvelle)" for c, nom in enumerate(NOMS)]
    axe.set(title=titre, xticks=range(4), yticks=range(4), xlabel="Réponse du modèle", ylabel="Vrai trafic")
    axe.set_xticklabels(noms, fontsize=9)
    axe.set_yticklabels(noms, fontsize=9)
    axe.tick_params(length=0)
    axe.spines[:].set_visible(False)


def comparer(modeles, points, etiquettes):
    """Dessine côte à côte les réponses de plusieurs modèles : {titre: modèle}."""
    figure, axes = plt.subplots(1, len(modeles), figsize=(5.4 * len(modeles), 5))
    for axe, (titre, modele) in zip(axes, modeles.items()):
        dessiner(axe, modele, points, etiquettes, titre)
    figure.tight_layout()
    return figure


def deux_scores(modele, test_anciennes, test_nouvelle):
    return [bonnes_reponses(modele, *test_anciennes), bonnes_reponses(modele, *test_nouvelle)]


def plusieurs_essais(methodes, mesures, classe_de, essais=10, mesurer=deux_scores):
    """Recommence toute l'expérience en tirant d'autres échanges et un autre réseau de départ.

    `methodes` : {nom: fonction(depart, nouvelles, memoire)}.
    Renvoie {nom: tableau des scores}, avec une ligne par essai.
    """
    resultats = {nom: [] for nom in methodes}
    for essai in range(essais):
        torch.manual_seed(essai)
        banc = Banc(mesures, classe_de, ANCIENNES, graine=essai)
        anciennes = banc.prendre("entrainement", ANCIENNES)
        nouvelles = banc.prendre("entrainement", NOUVELLE)
        tests = banc.prendre("test", ANCIENNES), banc.prendre("test", NOUVELLE)
        depart = nouveau_modele(mesures.shape[1])
        entrainer(depart, *anciennes)
        memoire = choisir_memoire(*anciennes)
        for nom, methode in methodes.items():
            resultats[nom].append(mesurer(methode(depart, nouvelles, memoire), *tests))
    return {nom: torch.tensor(scores) for nom, scores in resultats.items()}


def afficher_tableau(resultats, colonnes=("Anciennes classes", "Nouvelle attaque")):
    """Affiche la moyenne et l'écart-type de chaque méthode."""
    largeur = max(len(nom) for nom in resultats) + 3
    print(" " * largeur + "".join(f"{c:>20s}" for c in colonnes))
    for nom, scores in resultats.items():
        cases = [f"{m:.1f} ± {e:.1f} %" for m, e in zip(scores.mean(0), scores.std(0))]
        print(f"{nom:{largeur}s}" + "".join(f"{case:>20s}" for case in cases))
