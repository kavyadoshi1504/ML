import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Generate synthetic data
np.random.seed(42)

X = 2 * np.random.rand(100, 1)
noise = np.random.randn(100, 1) * 2
y = 4 + 3 * X + noise

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Print model details
print("Intercept:", model.intercept_[0])
print("Coefficient:", model.coef_[0][0])
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))

# Plot original dataset
plt.scatter(X, y, label="Original Data")

# Plot regression line
X_line = np.linspace(0, 2, 100).reshape(-1, 1)
y_line = model.predict(X_line)

plt.plot(X_line, y_line, linewidth=2, label="Regression Line")

# Labels and title
plt.xlabel("X")
plt.ylabel("y")
plt.title("Linear Regression on Synthetic Data")
plt.legend()

# Show plot
plt.show()