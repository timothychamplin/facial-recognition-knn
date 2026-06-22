# Facial Recognition with k-Nearest Neighbors

A from-scratch implementation of k-NN classification applied to facial
images. I wrote the distance calculations, neighbor search, classification,
and accuracy scoring myself with NumPy instead of using sklearn's built-in
KNN classifier.

## How it works

Given a labeled set of training images, the idea is to classify a new face
by finding the `k` most similar images in the training set (measured by
Euclidean distance in pixel space) and going with whichever label shows up
most among those neighbors.

Main functions:

- `l2distance` - computes pairwise Euclidean distance between two sets of vectors
- `findknn` - finds the k nearest neighbors for each query point
- `knnclassifier` - runs the full k-NN pipeline and predicts a label
- `accuracy` - checks predictions against the true labels

## Dataset

Uses the Olivetti Faces dataset, 400 grayscale 64x64 images of 40 different
people, pulled in automatically through scikit-learn
(`sklearn.datasets.fetch_olivetti_faces`). No manual download needed, the
script grabs it on first run.

## Results

Tested k = 1, 3, and 5 on a 75/25 train/test split:

| k | Accuracy |
|---|----------|
| 1 | 95.00%   |
| 3 | 92.00%   |
| 5 | 87.00%   |

Accuracy actually gets worse as k increases here. Makes sense though, since
there's only about 7-8 training images per person, so a bigger neighborhood
starts pulling in faces from other people and the vote gets diluted.

## Running it

Install dependencies:

```bash
pip install -r requirements.txt
```

Then run:

```bash
python knn_facial_recognition.py
```

First run will take a bit longer since it downloads the dataset. After
that it splits the data, trains, and prints accuracy for k = 1, 3, and 5.

## Background

This started as an assignment in an eCornell machine learning course where
I implemented k-NN from scratch to actually understand the math behind it
instead of just calling a library function. I rebuilt it here as a
standalone project using a public dataset so anyone can clone and run it.

## Author

Timothy Champlin
