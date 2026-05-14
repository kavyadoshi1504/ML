# Linear Discriminant Analysis (LDA)
# on Noisy Synthetic Dataset

import numpy as np
import matplotlib.pyplot as plt

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# -----------------------------
# Generate Noisy Synthetic Dataset
# -----------------------------
np.random.seed(42)

# Create overlapping clusters
class1 = np.random.randn(150, 3) * 1.8 + np.array([2, 2, 2])
class2 = np.random.randn(150, 3) * 1.8 + np.array([6, 5, 4])
class3 = np.random.randn(150, 3) * 1.8 + np.array([4, 8, 6])

# Combine data
X = np.vstack((class1, class2, class3))

# Create labels
y = np.array([0]*150 + [1]*150 + [2]*150)

# Add noisy samples
noise = np.random.uniform(low=0, high=10, size=(40, 3))
noise_labels = np.random.randint(0, 3, 40)

X = np.vstack((X, noise))
y = np.hstack((y, noise_labels))

# -----------------------------
# Plot Original 3D Dataset
# -----------------------------
fig = plt.figure(figsize=(8, 6))

ax = fig.add_subplot(111, projection='3d')

scatter = ax.scatter(
    X[:, 0],
    X[:, 1],
    X[:, 2],
    c=y,
    cmap='viridis'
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
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Apply LDA
# -----------------------------
lda = LinearDiscriminantAnalysis(n_components=2)

X_train_lda = lda.fit_transform(X_train, y_train)
X_test_lda = lda.transform(X_test)

# -----------------------------
# Train LDA Classifier
# -----------------------------
lda.fit(X_train, y_train)

# Predictions
y_pred = lda.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# -----------------------------
# Plot LDA Projection
# -----------------------------
plt.figure(figsize=(8, 5))

plt.scatter(
    X_train_lda[:, 0],
    X_train_lda[:, 1],
    c=y_train,
    cmap='viridis'
)

plt.title("LDA - 2D Projection")

plt.xlabel("Linear Discriminant 1")
plt.ylabel("Linear Discriminant 2")

plt.show()

# -----------------------------
# Explained Variance Ratio
# -----------------------------
print("\nExplained Variance Ratio:")
print(lda.explained_variance_ratio_)

print("\nTotal Variance Retained:")
print(np.sum(lda.explained_variance_ratio_))