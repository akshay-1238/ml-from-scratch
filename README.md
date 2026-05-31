# ML From Scratch

Machine Learning algorithms implemented from scratch using Python and NumPy — no ML libraries used for the core logic.

The goal is to understand what actually happens inside these algorithms, not just call `.fit()`.

---

## Algorithms

| Algorithm | Status |
|---|---|
| Linear Regression | ✅ Done |

---

## Linear Regression

### What it does
Finds the best fit line `y = θ₀ + θ₁x` for a given dataset by minimizing the cost function using Gradient Descent.

### Math

**Hypothesis:**

$$h_\theta(x) = \theta_0 + \theta_1 x$$

**Cost Function (Half MSE):**

$$J(\theta_0, \theta_1) = \frac{1}{2m} \sum_{i=1}^{m} (h_\theta(x^{(i)}) - y^{(i)})^2$$

**Gradients (derived using partial derivatives + chain rule):**

$$\frac{\partial J}{\partial \theta_0} = \frac{1}{m} \sum_{i=1}^{m} (h_\theta(x^{(i)}) - y^{(i)})$$

$$\frac{\partial J}{\partial \theta_1} = \frac{1}{m} \sum_{i=1}^{m} (h_\theta(x^{(i)}) - y^{(i)}) \cdot x^{(i)}$$

**Update Rule:**

$$\theta_j := \theta_j - \alpha \frac{\partial J}{\partial \theta_j}$$

### How the math maps to code

The gradient formulas above are just mean error — which is `np.mean()` in NumPy:

```python
grad_theta0 = np.mean(error)               # mean of raw errors
grad_theta1 = np.mean(error * X_train)     # mean of errors weighted by feature
```

No manual loops. NumPy handles the summation over all training examples in one shot.

### Usage

```python
from LinearRegression import LinearRegression
import numpy as np

# Generate data
X = np.random.rand(100)
y = 3 * X + 5 + np.random.randn(100) * 0.1

# Train
model = LinearRegression(learning_rate=0.01, max_iteration=1000)
model.fit(X[:80], y[:80])

# Predict
predictions = model.predict(X[80:])

# Results
print("theta0:", model.theta0)  # ≈ 5
print("theta1:", model.theta1)  # ≈ 3
print("MSE:", np.mean((predictions - y[80:]) ** 2))
```

### Results on test data

| Parameter | True Value | Learned Value |
|---|---|---|
| θ₀ (intercept) | 5.0 | ~5.09 |
| θ₁ (slope) | 3.0 | ~2.85 |
| MSE | — | ~0.013 |

---

## Why not use sklearn?

sklearn's `LinearRegression` uses Ordinary Least Squares (OLS) — a closed form matrix solution, not Gradient Descent. OLS is faster for small datasets but doesn't scale to large data or complex models like neural networks.

Gradient Descent is the backbone of all deep learning. This repo is about understanding that foundation.
