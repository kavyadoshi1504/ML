# PCA (Principal Component Analysis)
# on Noisy Synthetic Dataset

import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Generate Noisy Synthetic Dataset
# -----------------------------
np.random.seed(42)

# Create overlapping clusters
cluster1 = np.random.randn(150, 3) * 1.8 + np.array([2, 2, 2])
cluster2 = np.random.randn(150, 3) * 1.8 + np.array([6, 5, 4])
cluster3 = np.random.randn(150, 3) * 1.8 + np.array([4, 8, 6])

# Add random noise
noise = np.random.uniform(low=0, high=10, size=(40, 3))

# Combine all data
X = np.vstack((cluster1, cluster2, cluster3, noise))

# -----------------------------
# Plot Original 3D Dataset
# -----------------------------
fig = plt.figure(figsize=(8, 6))

ax = fig.add_subplot(111, projection='3d')

ax.scatter(
    X[:, 0],
    X[:, 1],
    X[:, 2]
)

ax.set_title("Original 3D Synthetic Dataset")

ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
ax.set_zlabel("Feature 3")

plt.show()

# -----------------------------
# Standardize Data
# -----------------------------
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# -----------------------------
# Apply PCA
# -----------------------------
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

# -----------------------------
# Explained Variance
# -----------------------------
print("Explained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nTotal Variance Retained:")
print(np.sum(pca.explained_variance_ratio_))

# -----------------------------
# Plot PCA Output
# -----------------------------
plt.figure(figsize=(8, 5))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1]
)

plt.title("PCA - 2D Projection of Data")

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.show()

# -----------------------------
# Plot Variance Explained
# -----------------------------
plt.figure(figsize=(8, 5))

components = np.arange(1, 3)

plt.bar(
    components,
    pca.explained_variance_ratio_
)

plt.xlabel("Principal Components")
plt.ylabel("Explained Variance Ratio")
plt.title("Variance Explained by PCA")

plt.xticks(components)

plt.show()