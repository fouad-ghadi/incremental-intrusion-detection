# Détection d'intrusions incrémentale

Comment un détecteur d'intrusions peut-il apprendre de nouvelles attaques **sans oublier celles qu'il connaît déjà** ?

Ce projet construit la réponse pas à pas, en partant d'un exemple qu'on peut dessiner, jusqu'à de vraies données de trafic réseau.

## Avancement

- [x] **Étape 1.** Voir l'oubli catastrophique
- [ ] **Étape 2.** Garder quelques anciens exemples (FT-Mem)
- [ ] **Étape 3.** Protéger les poids importants (EWC)
- [ ] **Étape 4.** Imiter l'ancien modèle (EEIL)
- [ ] **Étape 5.** Corriger le biais vers la nouvelle classe (BiC)
- [ ] **Étape 6.** Passer à de vraies données réseau
- [ ] **Étape 7.** Ajouter plusieurs attaques à la suite et comparer les méthodes

## Étape 1 : voir l'oubli

Un petit réseau de neurones apprend trois types de trafic. On lui montre ensuite une nouvelle attaque, et rien d'autre : c'est le *fine-tuning*, la mise à jour la plus simple.

![Réponses du modèle avant et après la mise à jour](resultats/etape1_oubli.png)

Chaque point est un échange réseau, inventé pour l'exemple. La couleur du fond indique ce que répond le modèle à cet endroit.

| Bonnes réponses | Avant | Après |
|---|---:|---:|
| Anciennes classes | 97,2 % | 12,2 % |
| Nouvelle attaque | 0,0 % | 100,0 % |

**Ce qu'on observe.** Le modèle reconnaît parfaitement la nouvelle attaque (zone rouge), mais il la voit aussi là où se trouvent les attaques A et B. Seule une partie du trafic normal est encore reconnue.

**Pourquoi.** Pendant la mise à jour, toutes les données portent l'étiquette « Attaque C ». Répondre toujours « Attaque C » suffit donc à ne plus faire d'erreur, et rien ne pousse le réseau à conserver ses anciennes réponses. C'est l'*oubli catastrophique*.

## Lancer le code

Rien à installer : ouvrez le notebook de l'étape dans Google Colab, puis choisissez **Exécution > Tout exécuter**.

| Étape | Notebook |
|---|---|
| 1. Voir l'oubli | [![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fouad-ghadi/incremental-intrusion-detection/blob/main/etape1_oubli.ipynb) |

## Références

- F. Cerasuolo et al., *Attack-adaptive network intrusion detection systems for IoT networks through class incremental learning*, Computer Networks, 2025.
- J. Kirkpatrick et al., *Overcoming catastrophic forgetting in neural networks*, PNAS, 2017.
- F. M. Castro et al., *End-to-End Incremental Learning*, ECCV, 2018.
- Y. Wu et al., *Large Scale Incremental Learning*, CVPR, 2019.

