# Reconnaître les styles d'écriture des manuscrits médiévaux

Projet du cours **Analyse d'images** – Master Humanités Numériques,
Ingénierie des Données, CESR, Université de Tours (2026-2027).

**Auteurs :** Kossi ZANGBE, Kokou DOKANOU, Youvens DAMUS

## Question de recherche

Les styles d'écriture définis par les paléographes sont-ils reconnaissables
par une machine à partir de l'image seule, et ses erreurs suivent-elles
l'histoire de l'écriture ?

## Résultats principaux

- **75,9 %** des pages de test bien classées (540 sur 711), parmi 12 styles ;
- les écritures les plus distinctes (Uncial, Caroline, Humanistic,
  Humanistic Cursive) sont bien reconnues, la plupart des écritures
  gothiques sont plus souvent confondues ;
- **80,7 %** des erreurs attribuent la page à un style de la même époque,
  contre **31,0 %** attendus au hasard, alors que le modèle n'a jamais vu
  les dates.

## Méthode

1. Séparation entraînement / test par manuscrit (`StratifiedGroupKFold`) ;
2. découpage des pages en carrés de 224 × 224 pixels ;
3. ResNet-18 pré-entraîné sur ImageNet, adapté aux 12 styles grâce à
   l'apprentissage par transfert (5 époques) ;
4. vote par page : addition des scores des 20 carrés de chaque page.

## Contenu du dépôt

- `code/` : les quatre notebooks, à lire dans l'ordre :
  - `01_exploration.ipynb` : découverte du corpus ;
  - `02_separation.ipynb` : séparation entraînement / test ;
  - `03_entrainement.ipynb` : découpage, entraînement et évaluation (Google Colab, GPU T4) ;
  - `04_analyse_erreurs.ipynb` : analyse des erreurs selon l'époque.
- `resultats/` : tableaux CSV, figures et modèle entraîné (`resnet18_clamm.pth`).
- `rapport/` : le rapport du projet (PDF).
- `requirements.txt` : les bibliothèques Python nécessaires.

## Installation et exécution

### 1. Cloner le dépôt

```bash
git clone https://github.com/kossi-ctrl/projet_clamm.git
cd projet_clamm
```

### 2. Installer les bibliothèques

Il est conseillé de créer d'abord un environnement virtuel :

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Télécharger les images

Les images ne sont pas incluses dans ce dépôt (5,5 Go). Elles proviennent du
jeu d'entraînement de la compétition ICDAR 2017 CLaMM, disponible sur Zenodo
sous licence CC BY : https://zenodo.org/records/5527690

Télécharger `ICDAR2017_CLaMM_Training.zip`, puis le décompresser dans un
dossier `data/` à la racine du projet :

```bash
mkdir data
unzip ICDAR2017_CLaMM_Training.zip -d data
```

### 4. Lancer les notebooks

```bash
jupyter lab
```

puis ouvrir les notebooks du dossier `code/`, dans l'ordre.

**Remarque :** le notebook `03_entrainement.ipynb` a été exécuté sur Google
Colab, car l'entraînement demande une carte graphique (GPU). Pour l'utiliser,
l'ouvrir dans Colab (Fichier → Importer un notebook), choisir un environnement
avec GPU, puis lancer les cellules dans l'ordre.

## Reproductibilité

Les fichiers `resultats/train.csv` et `resultats/test.csv` indiquent
exactement quelles pages ont servi à l'entraînement et au test.

Le tirage des carrés utilise une graine fixe (42), mais l'entraînement n'est
pas entièrement reproductible (ordre des lots, calculs sur GPU) : un nouvel
entraînement donnerait un score proche, mais pas forcément identique. Pour
retrouver exactement nos résultats sans réentraîner, le notebook 03 contient
une cellule optionnelle qui charge le modèle entraîné
`resultats/resnet18_clamm.pth`.

## Références

- F. Cloppet et al., *ICDAR2017 Competition on the Classification of Medieval
  Handwritings in Latin Script*, ICDAR 2017. DOI : 10.1109/ICDAR.2017.224
- K. He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
- Code DeepFAU (V. Christlein, M. Kestemont et al., licence MIT), dont
  s'inspire l'approche par carrés et vote.

