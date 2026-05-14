# Singular Value Decomposition (SVD)
# on Noisy Synthetic Dataset

import numpy as np
import matplotlib.pyplot as plt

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
# Apply SVD
# -----------------------------
U, S, VT = np.linalg.svd(X_scaled)

# -----------------------------
# Print Singular Values
# -----------------------------
print("Singular Values:")
print(S)

# -----------------------------
# Reduce Dimensions using SVD
# -----------------------------
# Take first 2 components
X_svd = np.dot(U[:, :2], np.diag(S[:2]))

# -----------------------------
# Plot Reduced Data
# -----------------------------
plt.figure(figsize=(8, 5))

plt.scatter(
    X_svd[:, 0],
    X_svd[:, 1]
)

plt.title("SVD - 2D Projection of Data")

plt.xlabel("Component 1")
plt.ylabel("Component 2")

plt.show()

# -----------------------------
# Plot Singular Values
# -----------------------------
plt.figure(figsize=(8, 5))

components = np.arange(1, len(S) + 1)

plt.plot(
    components,
    S,
    marker='o'
)

plt.xlabel("Components")
plt.ylabel("Singular Values")
plt.title("Singular Values from SVD")

plt.show()

# -----------------------------
# Variance Contribution
# -----------------------------
variance_ratio = (S**2) / np.sum(S**2)

print("\nVariance Contribution Ratio:")
print(variance_ratio)

print("\nTotal Variance Retained by First 2 Components:")
print(np.sum(variance_ratio[:2]))