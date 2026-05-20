# Linear Regression Example

import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Input data (X)
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)

# Output data (y)
y = np.array([2, 4, 6, 8, 10])

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict output
y_pred = model.predict(X)

# Print slope and intercept
print("Slope (Theta1):", model.coef_[0])
print("Intercept (Theta0):", model.intercept_)

# Predict new value
new_value = np.array([[6]])
prediction = model.predict(new_value)

print("Prediction for x = 6:", prediction[0])

# Plot graph
plt.scatter(X, y, label="Actual Data")
plt.plot(X, y_pred, label="Regression Line")

plt.xlabel("X")
plt.ylabel("Y")
plt.title("Linear Regression")

plt.legend()
plt.show()