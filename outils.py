"""Fonctions communes aux notebooks. Elles sont expliquées dans l'étape 1."""
import matplotlib.pyplot as plt
import torch
from matplotlib.colors import ListedColormap
from torch import nn

NOMS = ["Normal", "Attaque A", "Attaque B", "Attaque C\n(nouvelle)"]
COULEURS = ["#257de0", "#f2a600", "#00b894", "#ec4647"]
CENTRES = torch.tensor([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0], [4.0, 4.0]])
ANCIENNES, NOUVELLE = [0, 1, 2], [3]


def fabriquer_donnees(classes, nombre=200):
    """Crée des points inventés : un nuage de points par type de trafic."""
    points = torch.cat([CENTRES[c] + torch.randn(nombre, 2) for c in classes])
    etiquettes = torch.cat([torch.full((nombre,), c) for c in classes])
    return points, etiquettes


def reunir(*jeux):
    """Met plusieurs jeux de données bout à bout."""
    return tuple(torch.cat(parties) for parties in zip(*jeux))


def nouveau_modele(entrees=2, neurones=32, classes=4):
    """Un petit réseau. Par défaut, le même que dans l'étape 1."""
    return nn.Sequential(nn.Linear(entrees, neurones), nn.ReLU(), nn.Linear(neurones, classes))


def entrainer(modele, points, etiquettes, tours=300, pas=0.01, protection=None):
    """Modifie les poids du modèle pour réduire ses erreurs sur ces points.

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
    """Pourcentage de points bien reconnus."""
    return 100 * (modele(points).argmax(1) == etiquettes).float().mean().item()


def dessiner(axe, modele, points, etiquettes, titre):
    """Colorie chaque zone selon la réponse du modèle, puis ajoute les points."""
    x, y = torch.meshgrid(torch.linspace(-4, 8, 300), torch.linspace(-4, 8, 300), indexing="xy")
    grille = torch.stack([x.flatten(), y.flatten()], dim=1)
    with torch.no_grad():
        reponses = modele(grille).argmax(1).reshape(x.shape)
    axe.pcolormesh(x, y, reponses, cmap=ListedColormap(COULEURS), vmin=-0.5, vmax=3.5, alpha=0.3, rasterized=True)
    for c, nom in enumerate(NOMS):
        choisis = points[etiquettes == c]
        axe.scatter(choisis[:, 0], choisis[:, 1], s=12, color=COULEURS[c], edgecolor="white", linewidth=0.4)
        axe.annotate(nom, CENTRES[c].tolist(), ha="center", va="center", fontsize=10, weight="bold",
                     bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "none", "alpha": 0.9})
    axe.set(title=titre, xticks=[], yticks=[], xlim=(-4, 8), ylim=(-4, 8), aspect="equal")


def comparer(modeles, points, etiquettes):
    """Dessine côte à côte les réponses de plusieurs modèles : {titre: modèle}."""
    figure, axes = plt.subplots(1, len(modeles), figsize=(5.2 * len(modeles), 5.4))
    for axe, (titre, modele) in zip(axes, modeles.items()):
        dessiner(axe, modele, points, etiquettes, titre)
    figure.tight_layout()
    return figure


def plusieurs_essais(methodes, essais=10, nouveaux=200, par_classe=25):
    """Recommence toute l'expérience avec des hasards différents.

    `methodes` : {nom: fonction(depart, nouvelles, memoire)}.
    Renvoie {nom: tableau des scores}, une ligne par essai, avec deux colonnes :
    anciennes classes et nouvelle attaque.
    """
    resultats = {nom: [] for nom in methodes}
    for essai in range(essais):
        torch.manual_seed(essai)
        tests = fabriquer_donnees(ANCIENNES, 500), fabriquer_donnees(NOUVELLE, 500)
        anciennes, nouvelles = fabriquer_donnees(ANCIENNES), fabriquer_donnees(NOUVELLE, nouveaux)
        depart = nouveau_modele()
        entrainer(depart, *anciennes)
        memoire = choisir_memoire(*anciennes, par_classe)
        for nom, methode in methodes.items():
            modele = methode(depart, nouvelles, memoire)
            resultats[nom].append([bonnes_reponses(modele, *test) for test in tests])
    return {nom: torch.tensor(scores) for nom, scores in resultats.items()}


def afficher_tableau(resultats, colonnes=("Anciennes classes", "Nouvelle attaque")):
    """Affiche la moyenne et l'écart-type de chaque méthode."""
    largeur = max(len(nom) for nom in resultats) + 3
    print(" " * largeur + "".join(f"{c:>20s}" for c in colonnes))
    for nom, scores in resultats.items():
        cases = [f"{m:.1f} ± {e:.1f} %" for m, e in zip(scores.mean(0), scores.std(0))]
        print(f"{nom:{largeur}s}" + "".join(f"{case:>20s}" for case in cases))
