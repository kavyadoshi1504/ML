# K-Medoids Clustering with Noisy / Overlapping Synthetic Data

import numpy as np
import matplotlib.pyplot as plt
from sklearn_extra.cluster import KMedoids
from sklearn.metrics import silhouette_score

# -----------------------------
# Generate Noisy Synthetic Dataset
# -----------------------------
np.random.seed(42)

# Create overlapping clusters
cluster1 = np.random.randn(150, 2) * 1.8 + np.array([2, 2])
cluster2 = np.random.randn(150, 2) * 1.8 + np.array([6, 5])
cluster3 = np.random.randn(150, 2) * 1.8 + np.array([4, 8])

# Add random noise
noise = np.random.uniform(low=0, high=10, size=(40, 2))

# Combine data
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
# Find Best k using Silhouette Score
# -----------------------------
scores = []

for k in range(2, 11):

    model = KMedoids(
        n_clusters=k,
        random_state=42
    )

    labels = model.fit_predict(X)

    score = silhouette_score(X, labels)

    scores.append(score)

    print(f"k = {k}, Silhouette Score = {score:.4f}")

# Plot scores
plt.figure(figsize=(8, 5))

plt.plot(range(2, 11), scores, marker='o')

plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.title("K-Medoids Silhouette Method")

plt.show()

# -----------------------------
# Final K-Medoids Model
# -----------------------------
kmedoids = KMedoids(
    n_clusters=3,
    random_state=42
)

y_pred = kmedoids.fit_predict(X)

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

# Plot medoids
plt.scatter(
    kmedoids.cluster_centers_[:, 0],
    kmedoids.cluster_centers_[:, 1],
    s=300,
    c='red',
    marker='X',
    label='Medoids'
)

plt.title("K-Medoids Clustering on Noisy Data")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()

plt.show()