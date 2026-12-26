"""Étape 1 : voir l'oubli catastrophique.

Un petit réseau apprend trois types de trafic. On lui montre ensuite une
nouvelle attaque, et seulement elle. Que reste-t-il de ce qu'il savait ?

Lancer :  python etape1_oubli.py
"""
from pathlib import Path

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
    reponses = modele(grille).argmax(1).reshape(x.shape)
    palette = ListedColormap(COULEURS)
    axe.pcolormesh(x, y, reponses, cmap=palette, vmin=-0.5, vmax=3.5, alpha=0.3, rasterized=True)
    for c, nom in enumerate(NOMS):
        choisis = points[etiquettes == c]
        axe.scatter(choisis[:, 0], choisis[:, 1], s=12, color=COULEURS[c], edgecolor="white", linewidth=0.4)
        axe.annotate(nom, CENTRES[c].tolist(), ha="center", va="center", fontsize=10, weight="bold",
                     bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "none", "alpha": 0.9})
    axe.set(title=titre, xticks=[], yticks=[], xlim=(-4, 8), ylim=(-4, 8), aspect="equal")


def main():
    torch.manual_seed(0)  # même hasard à chaque lancement, donc mêmes résultats
    modele = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 4))

    # Points réservés au test : le modèle ne s'entraîne jamais dessus.
    test_anciennes = fabriquer_donnees(ANCIENNES)
    test_nouvelle = fabriquer_donnees(NOUVELLE)
    test_tout = [torch.cat(paire) for paire in zip(test_anciennes, test_nouvelle)]
    figure, axes = plt.subplots(1, 2, figsize=(10, 5.3))

    entrainer(modele, *fabriquer_donnees(ANCIENNES))
    avant = bonnes_reponses(modele, *test_anciennes), bonnes_reponses(modele, *test_nouvelle)
    with torch.no_grad():
        dessiner(axes[0], modele, *test_tout, f"Avant : {avant[0]:.0f} % des anciennes classes reconnues")

    # La mise à jour naïve (fine-tuning) : la nouvelle attaque, et rien d'autre.
    entrainer(modele, *fabriquer_donnees(NOUVELLE))
    apres = bonnes_reponses(modele, *test_anciennes), bonnes_reponses(modele, *test_nouvelle)
    with torch.no_grad():
        dessiner(axes[1], modele, *test_tout, f"Après : {apres[0]:.0f} % des anciennes classes reconnues")

    print("                     avant    après")
    print(f"Anciennes classes   {avant[0]:5.1f} %  {apres[0]:5.1f} %")
    print(f"Nouvelle attaque    {avant[1]:5.1f} %  {apres[1]:5.1f} %")

    figure.tight_layout()
    fichier = Path(__file__).parent / "resultats" / "etape1_oubli.png"
    fichier.parent.mkdir(exist_ok=True)
    figure.savefig(fichier, dpi=160)
    print(f"\nImage enregistrée : {fichier}")


if __name__ == "__main__":
    main()
