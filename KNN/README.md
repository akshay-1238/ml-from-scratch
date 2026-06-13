# K-Nearest Neighbours From Scratch

Both classifier and regressor implemented from scratch using NumPy — weighted voting, no sklearn for core logic.

---

## Math

**Distance (Euclidean):**

$$d(x, y) = \sqrt{\sum_{i=1}^{n} (x_i - y_i)^2}$$

Computed between the query point and every training row via NumPy broadcasting.

**Weighted Vote (Classification):**

$$w_i = \frac{1}{d_i + \epsilon}$$

Each neighbor votes with weight inversely proportional to its distance. Class with highest total weight wins.

**Weighted Mean (Regression):**

$$\hat{y} = \frac{\sum_{i=1}^{k} w_i \cdot y_i}{\sum_{i=1}^{k} w_i}$$

---

## How the math maps to code

```python
distances = np.sqrt(np.sum((self.x - X_test[i])**2, axis=1))
indices = np.argsort(distances)[:self.k]
weights = 1 / (distances[indices] + 1e-8)

# Classification
np.bincount(classes, weights=weights).argmax()

# Regression
np.sum(weights * values) / np.sum(weights)
```

`1e-8` added to avoid division by zero when a query point lands exactly on a training point.

---

## Key Concepts

| Concept | Detail |
|---|---|
| Training | None — stores X and y as-is |
| Prediction | Computes distance to all training points at runtime |
| K | Odd values preferred to avoid ties in classification |
| Weighting | Closer neighbors contribute more than distant ones |
| Scaling | Must be done by user before calling fit() — unscaled features corrupt distances |

---

## Usage

```python
from KNearestNeighbour import KNeighbourClassifier, KNeighbourRegressor
import numpy as np

# Classification
X = np.random.randn(200, 2)
y = (X[:, 0] + X[:, 1] > 0).astype(int)

clf = KNeighbourClassifier(k=5)
clf.fit(X[:160], y[:160])
preds = clf.predict(X[160:])
print("Accuracy:", np.mean(preds == y[160:]) * 100)

# Regression
yr = X[:, 0] * 2 + X[:, 1] + np.random.randn(200) * 0.3

reg = KNeighbourRegressor(k=5)
reg.fit(X[:160], yr[:160])
preds_r = reg.predict(X[160:])
print("MSE:", np.mean((preds_r - yr[160:])**2))
```

---

## Results

| Task | Metric | Value |
|---|---|---|
| Classification | Accuracy | ~85–90% |
| Regression | MSE | ~0.10–0.15 |
