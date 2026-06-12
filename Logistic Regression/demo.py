from LogisticRegression import LogisticRegression
import numpy as np

np.random.seed(42)

# Generate linearly separable binary data
X = np.random.randn(200)
y = (X + np.random.randn(200) * 0.5 > 0).astype(int)

# Split
X_train, X_test = X[:160], X[160:]
y_train, y_test = y[:160], y[160:]

# Train
model = LogisticRegression(learning_rate=0.1, max_iteration=1000)
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
accuracy = np.mean(predictions == y_test) * 100
print(f"Accuracy: {accuracy:.2f}%")
print(f"Predictions: {predictions}")
print(f"Actual:      {y_test}")
print(f"theta0: {model.theta0:.4f}, theta1: {model.theta1:.4f}")