"""
Facial Recognition with k-Nearest Neighbors
Author: Timothy Champlin

This project uses the Olivetti Faces dataset to classify facial images with
a k-nearest neighbors algorithm written mostly from scratch. I used NumPy for
the distance calculations and implemented the neighbor search, prediction, and
accuracy scoring manually instead of relying on sklearn's KNN classifier.

Dataset: Olivetti Faces, with 400 grayscale images of 40 people.
"""

import time
import numpy as np
from scipy.stats import mode
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split


def l2distance(X, Z=None):
    """
    Pairwise Euclidean distance between rows of X and rows of Z.
    If Z isn't given, just computes distances within X.

    X: n x d
    Z: m x d
    Returns D, an n x m matrix of distances.
    """
    if Z is None:
        Z = X
    X = np.asarray(X)
    Z = np.asarray(Z)

    # expand (x - z)^2 instead of looping over every pair - way faster
    x_sq = np.sum(X ** 2, axis=1).reshape(-1, 1)
    z_sq = np.sum(Z ** 2, axis=1).reshape(1, -1)
    cross = X @ Z.T

    dist_sq = x_sq - 2 * cross + z_sq
    dist_sq[dist_sq < 0] = 0  # rounding errors can make this slightly negative
    return np.sqrt(dist_sq)


def findknn(xTr, xTe, k):
    """
    For every row in xTe, find its k closest rows in xTr.
    Returns indices (I) and distances (D), both k x m.
    """
    dist = l2distance(xTr, xTe)
    I = np.argsort(dist, axis=0)[:k, :]
    D = np.sort(dist, axis=0)[:k, :]
    return I, D


def accuracy(truth, preds):
    """Just the percent of predictions that match the true labels."""
    truth = np.array(truth).flatten()
    preds = np.array(preds).flatten()
    return np.mean(truth == preds)


def knnclassifier(xTr, yTr, xTe, k):
    """
    Classifies each row of xTe by majority vote among its k nearest
    neighbors in xTr.
    """
    yTr = np.asarray(yTr).flatten()
    I, _ = findknn(xTr, xTe, k)

    preds = np.zeros(xTe.shape[0])
    for j in range(xTe.shape[0]):
        preds[j] = mode(yTr[I[:, j]], keepdims=False).mode

    return preds


def load_face_data(test_size=0.25, random_state=42):
    """Pulls the Olivetti dataset and splits it into train/test sets."""
    data = fetch_olivetti_faces()
    X = data.images.reshape(len(data.images), -1)  # 64x64 -> 4096-d vectors
    y = data.target

    xTr, xTe, yTr, yTe = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return xTr, yTr, xTe, yTe


def main():
    print("Loading Olivetti Faces dataset...")
    xTr, yTr, xTe, yTe = load_face_data()

    print(f"Training set: {xTr.shape[0]} images | Test set: {xTe.shape[0]} images")
    print(f"Image dimensionality: {xTr.shape[1]} pixels (64x64 flattened)")
    print(f"Number of distinct individuals (classes): {len(np.unique(yTr))}\n")

    # try a few different k values and see how accuracy changes
    for k in [1, 3, 5]:
        t0 = time.time()
        preds = knnclassifier(xTr, yTr, xTe, k)
        result = accuracy(yTe, preds)
        t1 = time.time()

        print(f"k={k}: {100 * result:.2f}% accuracy ({t1 - t0:.4f}s for {xTe.shape[0]} predictions)")


if __name__ == "__main__":
    main()
