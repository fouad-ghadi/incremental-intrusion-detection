# Détection d'intrusions incrémentale

Comment un détecteur d'intrusions peut-il apprendre de nouvelles attaques **sans oublier celles qu'il connaît déjà** ?

J'explore cette question pas à pas, en sept notebooks. Toutes les expériences utilisent **UNSW-NB15**, un jeu de données public de trafic réseau.

![F1 moyen de chaque méthode quand six attaques arrivent l'une après l'autre](resultats/etape7_a_la_suite.png)

*Le modèle connaît le trafic normal et deux attaques, puis en apprend six autres une par une. La référence est ré-entraînée avec toutes les données à chaque fois. Moyenne sur 5 ordres d'arrivée.*

## Les étapes

Rien à installer : ouvrez une étape dans Google Colab, puis choisissez **Exécution > Tout exécuter**.

| Étape | Sujet | Notebook |
|---:|---|---|
| 1 | Voir l'oubli catastrophique (FT) | [![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fouad-ghadi/incremental-intrusion-detection/blob/main/etape1_oubli.ipynb) |
| 2 | Garder quelques anciens exemples (FT-Mem) | [![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fouad-ghadi/incremental-intrusion-detection/blob/main/etape2_memoire.ipynb) |
| 3 | Protéger les poids importants (EWC) | [![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fouad-ghadi/incremental-intrusion-detection/blob/main/etape3_ewc.ipynb) |
| 4 | Imiter l'ancien modèle (EEIL) | [![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fouad-ghadi/incremental-intrusion-detection/blob/main/etape4_eeil.ipynb) |
| 5 | Corriger le biais (BiC) | [![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fouad-ghadi/incremental-intrusion-detection/blob/main/etape5_bic.ipynb) |
| 6 | Ajouter chaque attaque à son tour | [![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fouad-ghadi/incremental-intrusion-detection/blob/main/etape6_toutes_les_attaques.ipynb) |
| 7 | Ajouter six attaques à la suite | [![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fouad-ghadi/incremental-intrusion-detection/blob/main/etape7_a_la_suite.ipynb) |

## Le problème

Un petit réseau apprend à reconnaître du trafic normal et deux attaques. Je lui montre ensuite une nouvelle attaque, et rien d'autre. Il la voit alors presque partout : il ne reconnaît plus que 5 % des anciennes classes, contre 86 % avant.

![Réponses du modèle avant et après la mise à jour](resultats/etape1_oubli.png)

## Les cinq méthodes

| Méthode | Idée |
|---|---|
| FT | Apprendre la nouvelle attaque seulement |
| FT-Mem | Remontrer 25 anciens exemples par classe |
| EWC | FT-Mem, et retenir les poids importants |
| EEIL | FT-Mem, imiter l'ancien modèle, puis rééquilibrer |
| BiC | FT-Mem, imiter l'ancien modèle, puis corriger le score de la nouvelle attaque |

## Les données

UNSW-NB15 a été créé par N. Moustafa et J. Slay en 2015, et Mia et al. l'utilisent aussi dans leur article. Le trafic a été enregistré sur un réseau de laboratoire, où un outil générait le trafic normal et lançait les attaques. Chaque ligne décrit un échange réseau : durée, nombre de paquets, protocole, etc.

Après avoir retiré les lignes identiques, il reste 106 020 échanges : du trafic normal et huit types d'attaques. Le nettoyage est dans `donnees_reelles.py`.

## Résultats

| Méthode | F1 après 1 attaque | F1 après 6 attaques | Oubli après 6 attaques |
|---|---:|---:|---:|
| FT | 3,3 ± 1,5 | 5,7 ± 4,0 | 51,4 ± 5,1 |
| FT-Mem | 48,3 ± 5,5 | 47,4 ± 4,6 | 23,4 ± 3,8 |
| EWC | 52,7 ± 6,7 | 46,9 ± 6,6 | 24,8 ± 6,7 |
| EEIL | 60,2 ± 0,6 | 53,6 ± 0,9 | 20,5 ± 1,2 |
| BiC | 61,5 ± 0,9 | 52,5 ± 1,0 | 19,8 ± 2,2 |
| *Ré-entraînement complet* | *68,5 ± 0,5* | *69,0 ± 0,7* | *12,3 ± 0,6* |

*Les deux colonnes de F1 viennent de deux expériences différentes (étapes 6 et 7) et ne se soustraient pas. L'oubli est la baisse du F1 d'une ancienne classe par rapport à son meilleur niveau passé.*

## Ce que je retiens

Garder quelques anciens exemples fait l'essentiel du travail : environ 77 % du gain entre FT et BiC à l'étape 6.

Le modèle n'a pas vraiment tout perdu. À l'étape 3, un modèle protégé par EWC ne reconnaît plus que 8 % des anciennes classes, mais il en retrouve 82 % si on lui interdit de répondre avec la nouvelle attaque. Son savoir est surtout masqué, et c'est ce biais qu'EEIL et BiC corrigent.

Les pertes s'accumulent quand même : l'écart entre BiC et le ré-entraînement complet passe d'environ 7 à 16 points entre la première et la sixième attaque. Mais tout n'est pas de l'oubli. Même la référence perd 12 points, car le problème devient plus difficile quand il y a plus de classes.

## Limites

Je n'ai testé qu'un seul jeu de données, enregistré en laboratoire, avec un petit réseau et 5 ordres d'arrivée. L'ordre dans lequel les attaques arrivent est tiré au hasard : le jeu de données ne donne pas d'ordre réel d'apparition. Mon réseau lit des résumés d'échanges, alors que celui de Cerasuolo et al. est un CNN qui lit les premiers paquets : seules les tendances sont comparables. J'ai aussi simplifié la distillation de BiC, et la mémoire est tirée au hasard.

## Organisation du code

| Fichier | Contenu |
|---|---|
| `etape1_...` à `etape7_...` | Les notebooks, avec leurs résultats |
| `methodes.py` | Les cinq méthodes |
| `outils.py` | Le réseau, l'entraînement et les graphiques |
| `donnees_reelles.py` | Le chargement et le nettoyage de UNSW-NB15 |

## Références

- N. Moustafa et J. Slay, *UNSW-NB15: a comprehensive data set for network intrusion detection systems*, MilCIS, 2015. Le code télécharge une [copie publique](https://huggingface.co/datasets/Mouwiya/UNSW-NB15) de ce jeu.
- F. Cerasuolo et al., *Attack-adaptive network intrusion detection systems for IoT networks through class incremental learning*, Computer Networks, 2025.
- M. Z. A. Mia et al., *Neuromorphic Cybersecurity with Semi-supervised Lifelong Learning*, ICONS, 2025.
- A. Chaudhry et al., *Riemannian Walk for Incremental Learning*, ECCV, 2018.
- J. Kirkpatrick et al., *Overcoming catastrophic forgetting in neural networks*, PNAS, 2017.
- F. M. Castro et al., *End-to-End Incremental Learning*, ECCV, 2018.
- Y. Wu et al., *Large Scale Incremental Learning*, CVPR, 2019.
