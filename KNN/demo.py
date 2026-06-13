from KNearestNeighbour import KNeighbourClassifier, KNeighbourRegressor
import numpy as np

np.random.seed(42)

# --- Classification ---
print("=== KNeighbourClassifier ===")

X = np.random.randn(200, 2)
y = (X[:, 0] + X[:, 1] > 0).astype(int)

X_train, X_test = X[:160], X[160:]
y_train, y_test = y[:160], y[160:]

clf = KNeighbourClassifier(k=5)
clf.fit(X_train, y_train)
preds = clf.predict(X_test)

accuracy = np.mean(preds == y_test) * 100
print(f"Accuracy: {accuracy:.2f}%")
print(f"Predictions: {preds}")
print(f"Actual:      {y_test}")

# --- Regression ---
print("\n=== KNeighbourRegressor ===")

y_reg = X[:, 0] * 2 + X[:, 1] + np.random.randn(200) * 0.3

yr_train, yr_test = y_reg[:160], y_reg[160:]

reg = KNeighbourRegressor(k=5)
reg.fit(X_train, yr_train)
preds_r = reg.predict(X_test)

mse = np.mean((preds_r - yr_test) ** 2)
print(f"MSE: {mse:.4f}")
print(f"Predictions: {preds_r[:5].round(2)}")
print(f"Actual:      {yr_test[:5].round(2)}")
