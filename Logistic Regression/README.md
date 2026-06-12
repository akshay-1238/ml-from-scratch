# Logistic Regression From Scratch

Binary classification using Logistic Regression with Gradient Descent — built on top of the linear hypothesis wrapped in a sigmoid function.

---

## Math

**Hypothesis:**

$$h_\theta(x) = g(\theta^T x) = \frac{1}{1 + e^{-\theta^T x}}$$

**Cost Function (Log Loss / Binary Cross Entropy):**

$$\ell(\theta) = \sum_{i=1}^{n} \left[ y^{(i)} \log h_\theta(x^{(i)}) + (1 - y^{(i)}) \log(1 - h_\theta(x^{(i)})) \right]$$

Derived from Maximum Likelihood Estimation (MLE) under Bernoulli distribution assumption.

**Gradient:**

$$\frac{\partial J}{\partial \theta_j} = \frac{1}{m} \sum_{i=1}^{m} (h_\theta(x^{(i)}) - y^{(i)}) \cdot x_j^{(i)}$$

Same form as Linear Regression — sigmoid derivative cancels cleanly during differentiation.

**Update Rule:**

$$\theta_j := \theta_j - \alpha \frac{\partial J}{\partial \theta_j}$$

---

## How the math maps to code

```python
predictions = self.sigmoid(self.theta0 + (self.theta1 * X_train))
error = predictions - y_train

self.theta0 -= learning_rate * np.mean(error)
self.theta1 -= learning_rate * np.mean(error * X_train)
```

Identical structure to Linear Regression — only difference is predictions pass through sigmoid first.

---

## Usage

```python
from LogisticRegression import LogisticRegression
import numpy as np

X = np.random.randn(200)
y = (X + np.random.randn(200) * 0.5 > 0).astype(int)

model = LogisticRegression(learning_rate=0.1, max_iteration=1000)
model.fit(X[:160], y[:160])

predictions = model.predict(X[160:])
accuracy = np.mean(predictions == y[160:]) * 100
print(f"Accuracy: {accuracy:.2f}%")
```

---

## Results

| Metric | Value |
|---|---|
| Accuracy | 95.00% |
| θ₀ (bias) | ~0.63 |
| θ₁ (weight) | ~3.74 |