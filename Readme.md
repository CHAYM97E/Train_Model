# Artificial Neuron — Cat vs Dog Classifier

Un neurone artificiel from scratch en NumPy pour classifier des images de chats et chiens. Pas de framework, juste les maths.

## Ce que ça fait

1. Charge les images (64x64) depuis des fichiers HDF5
2. Normalise les pixels (÷255) et flatten les images en vecteurs
3. Entraîne un neurone avec descente de gradient
4. Évalue sur le test set et affiche les courbes de loss

## Comment ça marche

C'est une régression logistique — un seul neurone avec une sigmoid :

```
X → Z = X·W + b → A = sigmoid(Z) → prédiction 0 ou 1
```

La loss (log loss) mesure l'erreur, les gradients indiquent dans quel sens corriger W et b, et on répète ça n_iter fois.

## Structure du projet

```
.
├── neuron.py           # code principal
├── utilities.py        # fonction load_data()
├── datasets/
│   ├── trainset.hdf5
│   └── testset.hdf5
└── README.md
```

## Installation

```bash
pip install numpy matplotlib scikit-learn plotly h5py
```

## Lancer

```bash
python neuron.py
```

## Ce que j'ai appris

- Implémenter sigmoid, log loss et backprop à la main
- Pourquoi normaliser les pixels (÷255) avant d'entraîner
- Pourquoi flatten les images (64x64x3 → vecteur de 12288)
- Comparer train loss vs test loss pour détecter l'overfitting