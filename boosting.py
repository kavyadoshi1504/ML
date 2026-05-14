import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# -----------------------------
# Generate Synthetic Data
# -----------------------------
np.random.seed(42)

X = np.random.rand(300, 2) * 10

# Create binary classes
y = (X[:, 0] + X[:, 1] > 10).astype(int)

# Add noise
noise_idx = np.random.choice(300, 30, replace=False)
y[noise_idx] = 1 - y[noise_idx]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Define Models
# -----------------------------
models = {
    "AdaBoost": AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1),
        n_estimators=100,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    ),

    "Random Forest (Bagging)": RandomForestClassifier(
        n_estimators=100,
        max_depth=4,
        random_state=42
    )
}

# -----------------------------
# Train and Compare Models
# -----------------------------
results = []

for name, model in models.items():

    # Train
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test, y_pred)

    results.append([name, acc])

    print(f"{name} Accuracy: {acc:.4f}")

# -----------------------------
# Comparative Table
# -----------------------------
results_df = pd.DataFrame(
    results,
    columns=["Model", "Accuracy"]
)

print("\nComparative Study")
print(results_df)

# -----------------------------
# Plot Accuracy Comparison
# -----------------------------
plt.figure(figsize=(8, 5))

plt.bar(
    results_df["Model"],
    results_df["Accuracy"]
)

plt.ylabel("Accuracy")
plt.title("Boosting vs Bagging Comparison")

plt.ylim(0, 1)

plt.show()

# -----------------------------
# Plot Decision Boundaries
# -----------------------------
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.1),
    np.arange(y_min, y_max, 0.1)
)

for name, model in models.items():

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(7, 5))

    plt.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")

    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=y,
        cmap="coolwarm",
        edgecolors="k"
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title(f"{name} Decision Boundary")

    plt.show()