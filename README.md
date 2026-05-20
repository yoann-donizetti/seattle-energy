# Prédiction de la consommation énergétique et des émissions de CO₂ des bâtiments non résidentiels à Seattle

## Contexte

Ce projet vise à prédire la **consommation totale d’énergie** et les **émissions de CO₂** des bâtiments non résidentiels de la ville de Seattle, à partir de leurs caractéristiques structurelles (surface, usage, âge, localisation, etc.).  
Les relevés énergétiques officiels sont coûteux et difficiles à obtenir. L’objectif est donc d’exploiter les données déjà collectées pour anticiper les besoins et prioriser les futurs audits.

Ce travail s’inscrit dans une démarche de **transition énergétique** et d’optimisation des politiques publiques, avec une forte visibilité auprès de la mairie de Seattle.

## Objectifs

- **Analyse exploratoire** : Identifier les tendances clés et les facteurs explicatifs dans le jeu de données.
- **Modélisation supervisée** : Tester plusieurs modèles de machine learning pour prédire la consommation énergétique.
- **Interprétabilité** : Déterminer les variables les plus influentes sur la consommation et les émissions.

## Données

Les données proviennent du benchmark énergétique officiel de la ville de Seattle (année 2016).  
Elles sont accessibles publiquement à cette adresse :

[Seattle Building Energy Benchmarking Data 2016](https://data.seattle.gov/dataset/2016-Building-Energy-Benchmarking/2bpz-gwpy)

Le fichier utilisé dans ce projet est disponible dans le dossier `data/raw/`.

## Structure du projet

- `notebook/01_Analyse_exploratoire.ipynb` : Analyse exploratoire et préparation des données
- `notebook/02_modele.ipynb` : Modélisation, comparaison des modèles et interprétation
- `src/` : Fonctions de preprocessing et d’évaluation des modèles

## Installation

1. Installez Python 3.10 ou supérieur.
2. Installez Poetry (gestionnaire de dépendances) :
   ```bash
   pip install poetry
   ```
3. Installez les dépendances du projet avec Poetry :
   ```bash
   poetry install
   ```
   Cela installera automatiquement toutes les librairies définies dans le fichier `pyproject.toml`.

## Dépendances principales

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

## Reproduire l’analyse

1. Téléchargez et placez le fichier de données dans `data/raw/`.
2. Ouvrez le notebook `notebook/01_Analyse_exploratoire.ipynb` dans Jupyter ou VS Code.
3. Exécutez les cellules dans l’ordre pour reproduire l’analyse exploratoire et la préparation des données.
4. Ouvrez le notebook `notebook/02_modele.ipynb` pour tester les modèles et interpréter les résultats.

## Étapes principales de l’analyse

- Import et exploration du jeu de données
- Nettoyage : suppression des doublons, colonnes vides, filtrage des bâtiments non résidentiels
- Sélection des variables explicatives pertinentes
- Construction et comparaison de modèles de prédiction
- Interprétation des facteurs influençant la consommation et les émissions