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


def nouveau_modele():
    """Le même petit réseau que dans l'étape 1."""
    return nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 4))


def entrainer(modele, points, etiquettes, tours=300):
    """Modifie les poids du modèle pour réduire ses erreurs sur ces points."""
    optimiseur = torch.optim.Adam(modele.parameters(), lr=0.01)
    for _ in range(tours):
        erreur = nn.functional.cross_entropy(modele(points), etiquettes)
        optimiseur.zero_grad()
        erreur.backward()
        optimiseur.step()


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
