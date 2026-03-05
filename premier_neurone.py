# =======================================================
# Projet: Neurone Artificiel / Régression Logistique
# Étapes: Normalisation, Flatten, Training, Evaluation
# =======================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.metrics import accuracy_score
import plotly.graph_objects as go
from utilities import *  # assurez-vous que load_data() est défini ici

# -----------------------------
# Seed pour reproducibilité
# -----------------------------
np.random.seed(0)

# =========================
# STEP 0: Génération dataset blobs (pour test rapide)
# =========================
X, y = make_blobs(n_samples=100, n_features=2, centers=2, random_state=0)
y = y.reshape((y.shape[0], 1))

print('dimensions de X:', X.shape)
print('dimensions de y:', y.shape)

plt.scatter(X[:,0], X[:, 1], c=y, cmap='summer')
plt.title("Scatter plot de blobs")
plt.show()

# =========================
# STEP 1: Fonctions du neurone
# =========================

def initialisation(X):
    W = np.random.randn(X.shape[1], 1)
    b = np.random.randn(1)
    return W, b

def model(X, W, b):
    Z = X.dot(W) + b
    A = 1 / (1 + np.exp(-Z))  # sigmoid
    return A

def log_loss_func(A, y):
    A = np.clip(A, 1e-15, 1-1e-15)  # éviter log(0)
    return 1 / len(y) * np.sum(-y * np.log(A) - (1 - y) * np.log(1 - A))

def gradients(A, X, y):
    dW = 1 / len(y) * np.dot(X.T, (A - y))
    db = 1 / len(y) * np.sum(A - y)
    return dW, db

def update(dW, db, W, b, learning_rate):
    W = W - learning_rate * dW
    b = b - learning_rate * db
    return W, b

def predict(X, W, b):
    A = model(X, W, b)
    return (A >= 0.5).astype(int)

# =========================
# STEP 2: Training
# =========================
def artificial_neuron(X, y, learning_rate=0.01, n_iter=3000):
    W, b = initialisation(X)
    Loss_train = []

    for i in range(n_iter):
        A = model(X, W, b)
        Loss_train.append(log_loss_func(A, y))
        dW, db = gradients(A, X, y)
        W, b = update(dW, db, W, b, learning_rate)

    y_pred = predict(X, W, b)
    print("Accuracy sur train set:", accuracy_score(y, y_pred))

    # Courbe de loss
    plt.plot(Loss_train)
    plt.title("Courbe de Loss sur train set")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.show()

    return W, b, Loss_train

# =========================
# STEP 3: Préparation des données réelles
# =========================
X_train, y_train, X_test, y_test = load_data()

# Normalisation
X_train = X_train / 255
X_test  = X_test / 255

# Flatten
X_train = X_train.reshape(X_train.shape[0], -1)
X_test  = X_test.reshape(X_test.shape[0], -1)

print("X_train shape après flatten :", X_train.shape)
print("X_test shape après flatten  :", X_test.shape)

# Training
learning_rate = 0.01
n_iter = 3000
W, b, Loss_train = artificial_neuron(X_train, y_train, learning_rate, n_iter)

# =========================
# STEP 4: Evaluation sur test_set
# =========================
Loss_test = []

for i in range(n_iter):
    A_test_temp = model(X_test, W, b)
    Loss_test.append(log_loss_func(A_test_temp, y_test))

y_pred_test = predict(X_test, W, b)
test_loss = Loss_test[-1]
test_acc  = accuracy_score(y_test, y_pred_test)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_acc)

# Courbes train vs test
plt.plot(Loss_train, label="Train Loss")
plt.plot(Loss_test, label="Test Loss")
plt.title("Train vs Test Loss")
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.legend()
plt.show()

# =========================
# Vérification rapide des données
# =========================
print(X_train.shape)
print(y_train.shape)
print(np.unique(y_train, return_counts=True))

print(X_test.shape)
print(y_test.shape)
print(np.unique(y_test, return_counts=True))

# =========================
# Visualisation quelques images (reshape back)
# =========================
plt.figure(figsize=(16, 8))
for i in range(9):
    plt.subplot(3, 3, i+1)
    plt.imshow(X_train[i].reshape(64,64), cmap='gray')
    plt.title(int(y_train[i][0]))
    plt.tight_layout()
plt.show()