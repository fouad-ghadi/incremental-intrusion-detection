"""Les cinq méthodes de mise à jour, expliquées dans les étapes 1 à 5.

Toutes s'utilisent de la même façon : elles reçoivent le modèle de départ, les
données de la nouvelle attaque et la mémoire, et renvoient un modèle mis à jour.
Le modèle de départ n'est jamais modifié.
"""
import copy

import torch
from torch import nn

from outils import choisir_memoire, entrainer, reunir


def ft(depart, nouvelles, memoire):
    """Étape 1 : la nouvelle attaque seulement. La mémoire n'est pas utilisée."""
    modele = copy.deepcopy(depart)
    entrainer(modele, *nouvelles)
    return modele


def ft_mem(depart, nouvelles, memoire):
    """Étape 2 : la nouvelle attaque et quelques anciens exemples."""
    modele = copy.deepcopy(depart)
    entrainer(modele, *reunir(nouvelles, memoire))
    return modele


def mesurer_importance(modele, points, etiquettes):
    """Importance de chaque poids : moyenne du carré de la dérivée de l'erreur (Fisher)."""
    importance = [torch.zeros_like(poids) for poids in modele.parameters()]
    for i in range(len(points)):
        erreur = nn.functional.cross_entropy(modele(points[i:i + 1]), etiquettes[i:i + 1])
        derivees = torch.autograd.grad(erreur, list(modele.parameters()))
        for total, derivee in zip(importance, derivees):
            total += derivee ** 2 / len(points)
    return importance


def ressort(depart, importance, force):
    """Pénalité d'EWC : plus un poids est important, plus il coûte cher de le changer."""
    anciens = [poids.detach().clone() for poids in depart.parameters()]

    def penalite(modele, scores):
        return force / 2 * sum((f * (poids - ancien) ** 2).sum()
                               for f, poids, ancien in zip(importance, modele.parameters(), anciens))
    return penalite


def ewc(depart, nouvelles, memoire, force=10):
    """Étape 3 : FT-Mem, avec un ressort sur les poids importants."""
    modele = copy.deepcopy(depart)
    importance = mesurer_importance(depart, *memoire)
    entrainer(modele, *reunir(nouvelles, memoire), protection=ressort(depart, importance, force))
    return modele


def imiter(depart, points, anciennes_classes, temperature=2.0):
    """Distillation : pénalité si le modèle ne répond plus comme l'ancien."""
    with torch.no_grad():
        anciennes_reponses = torch.softmax(depart(points)[:, anciennes_classes] / temperature, dim=1)

    def penalite(modele, scores):
        reponses = torch.log_softmax(scores[:, anciennes_classes] / temperature, dim=1)
        return -(anciennes_reponses * reponses).sum(1).mean()
    return penalite


def eeil(depart, nouvelles, memoire):
    """Étape 4 : FT-Mem, en imitant l'ancien modèle, puis un second passage équilibré."""
    modele = copy.deepcopy(depart)
    anciennes_classes = memoire[1].unique()

    # 1. Apprendre la nouvelle attaque tout en imitant l'ancien modèle.
    donnees = reunir(nouvelles, memoire)
    entrainer(modele, *donnees, protection=imiter(depart, donnees[0], anciennes_classes))

    # 2. Recommencer plus doucement, avec autant d'exemples pour chaque classe.
    par_classe = len(memoire[1]) // len(anciennes_classes)
    equilibrees = reunir(choisir_memoire(*nouvelles, par_classe), memoire)
    entrainer(modele, *equilibrees, pas=0.001, protection=imiter(depart, equilibrees[0], anciennes_classes))
    return modele


def bic(depart, nouvelles, memoire, mis_de_cote=3):
    """Étape 5 : apprendre comme EEIL, puis corriger le score de la nouvelle attaque."""
    modele = copy.deepcopy(depart)
    anciennes_classes, nouvelle_classe = memoire[1].unique(), int(nouvelles[1][0])

    # Quelques exemples de chaque classe sont mis de côté pour régler la correction.
    memoire, reglage_anciennes = separer(*memoire, mis_de_cote)
    nouvelles, reglage_nouvelle = separer(*nouvelles, mis_de_cote)

    # 1. Apprendre la nouvelle attaque tout en imitant l'ancien modèle.
    donnees = reunir(nouvelles, memoire)
    entrainer(modele, *donnees, protection=imiter(depart, donnees[0], anciennes_classes))

    # 2. Le réseau est figé : on ne règle plus que deux nombres, alpha et bêta.
    points, etiquettes = reunir(reglage_anciennes, reglage_nouvelle)
    alpha, beta = regler_correction(modele(points).detach(), etiquettes, nouvelle_classe)

    # 3. On range la correction dans la dernière couche du réseau.
    with torch.no_grad():
        modele[-1].weight[nouvelle_classe] *= alpha
        modele[-1].bias[nouvelle_classe] = alpha * modele[-1].bias[nouvelle_classe] + beta
    return modele


def separer(points, etiquettes, par_classe):
    """Met de côté quelques exemples de chaque classe. Renvoie (le reste, mis de côté)."""
    cote = torch.zeros(len(points), dtype=torch.bool)
    for c in etiquettes.unique():
        positions = torch.where(etiquettes == c)[0]
        cote[positions[torch.randperm(len(positions))[:par_classe]]] = True
    return (points[~cote], etiquettes[~cote]), (points[cote], etiquettes[cote])


def regler_correction(scores, etiquettes, nouvelle_classe, tours=300):
    """Cherche alpha et bêta : score corrigé = alpha x score + bêta, pour la nouvelle classe."""
    alpha, beta = torch.ones(1, requires_grad=True), torch.zeros(1, requires_grad=True)
    optimiseur = torch.optim.Adam([alpha, beta], lr=0.02)
    for _ in range(tours):
        corriges = scores.clone()
        corriges[:, nouvelle_classe] = alpha * scores[:, nouvelle_classe] + beta
        erreur = nn.functional.cross_entropy(corriges, etiquettes)
        optimiseur.zero_grad()
        erreur.backward()
        optimiseur.step()
    return alpha.item(), beta.item()


METHODES = {"FT": ft, "FT-Mem": ft_mem, "EWC": ewc, "EEIL": eeil, "BiC": bic}
