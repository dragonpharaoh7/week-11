"""Week 11 exercises: k-means clustering on the diamonds dataset."""

from time import time

import numpy as np
import seaborn as sns
from sklearn.cluster import KMeans


# Exercise 1
def kmeans(X, k):
    """Run k-means on X and return (centroids, labels)."""
    model = KMeans(n_clusters=k, random_state=42).fit(X)
    return model.cluster_centers_, model.labels_


# Exercise 2
diamonds = sns.load_dataset('diamonds')
diamonds_numeric = diamonds.select_dtypes(include=np.number)


def kmeans_diamonds(n, k):
    """Cluster the first n rows of the numeric diamonds data.

    Returns (centroids, labels) for k clusters.
    """
    X = diamonds_numeric.head(n).to_numpy()
    return kmeans(X, k)


# Exercise 3
def kmeans_timer(n, k, n_iter=5):
    """Return the average runtime in seconds of kmeans_diamonds.

    The function is timed over n_iter runs.
    """
    times = []
    for _ in range(n_iter):
        start = time()
        kmeans_diamonds(n, k)
        times.append(time() - start)
    return sum(times) / n_iter
