# K-Means Clustering with Noisy / Overlapping Synthetic Data
# Using Elbow Method

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# -----------------------------
# Generate Noisy Synthetic Dataset
# -----------------------------
np.random.seed(42)

# Create overlapping clusters
cluster1 = np.random.randn(150, 2) * 1.8 + np.array([2, 2])
cluster2 = np.random.randn(150, 2) * 1.8 + np.array([6, 5])
cluster3 = np.random.randn(150, 2) * 1.8 + np.array([4, 8])

# Add random noisy points
noise = np.random.uniform(low=0, high=10, size=(40, 2))

# Combine all data
X = np.vstack((cluster1, cluster2, cluster3, noise))

# -----------------------------
# Plot Original Dataset
# -----------------------------
plt.figure(figsize=(8, 5))

plt.scatter(X[:, 0], X[:, 1])

plt.title("Noisy Synthetic Dataset")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.show()

# -----------------------------
# Elbow Method
# -----------------------------
wcss = []

for k in range(1, 11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X)

    wcss.append(model.inertia_)

# Plot Elbow Graph
plt.figure(figsize=(8, 5))

plt.plot(range(1, 11), wcss, marker='o')

plt.xlabel("Number of Clusters (k)")
plt.ylabel("WCSS")
plt.title("Elbow Method")

plt.show()

# -----------------------------
# Final KMeans Model
# -----------------------------
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

y_pred = kmeans.fit_predict(X)

# -----------------------------
# Plot Clusters
# -----------------------------
plt.figure(figsize=(8, 5))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y_pred,
    cmap="viridis"
)

# Plot centroids
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=300,
    c='red',
    marker='X',
    label='Centroids'
)

plt.title("K-Means Clustering on Noisy Data")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()

plt.show()