# Expectation Maximization (Gaussian Mixture Model)
# with Noisy / Overlapping Synthetic Data

import numpy as np
import matplotlib.pyplot as plt

from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

# -----------------------------
# Generate Noisy Synthetic Dataset
# -----------------------------
np.random.seed(42)

# Overlapping clusters
cluster1 = np.random.randn(150, 2) * 1.8 + np.array([2, 2])
cluster2 = np.random.randn(150, 2) * 1.8 + np.array([6, 5])
cluster3 = np.random.randn(150, 2) * 1.8 + np.array([4, 8])

# Random noisy points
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
# Find Best k using Silhouette Score
# -----------------------------
scores = []

for k in range(2, 11):

    model = GaussianMixture(
        n_components=k,
        random_state=42
    )

    labels = model.fit_predict(X)

    score = silhouette_score(X, labels)

    scores.append(score)

    print(f"k = {k}, Silhouette Score = {score:.4f}")

# Plot Silhouette Scores
plt.figure(figsize=(8, 5))

plt.plot(range(2, 11), scores, marker='o')

plt.xlabel("Number of Components (k)")
plt.ylabel("Silhouette Score")
plt.title("Expectation Maximization - Silhouette Method")

plt.show()

# -----------------------------
# Final EM Model
# -----------------------------
gmm = GaussianMixture(
    n_components=3,
    random_state=42
)

gmm.fit(X)

# Predict clusters
y_pred = gmm.predict(X)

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

# Plot Gaussian centers
plt.scatter(
    gmm.means_[:, 0],
    gmm.means_[:, 1],
    s=300,
    c='red',
    marker='X',
    label='Gaussian Means'
)

plt.title("Expectation Maximization Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()

plt.show()

# -----------------------------
# Print Probabilities
# -----------------------------
print("\nCluster Membership Probabilities (First 10 Points):")

probabilities = gmm.predict_proba(X)

print(probabilities[:10])