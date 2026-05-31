from LinearRegression import LinearRegression
import numpy as np

X = np.random.rand(100)
y = 3 * X + 5 + np.random.randn(100) * 0.1

x_train = X[:80]
y_train = y[:80]
x_test = X[80:]
y_test = y[80:]

model = LinearRegression()
model.fit(x_train, y_train)
predictions = model.predict(x_test)
print("Predictions:", predictions)
print("Actual:", y_test)
print("Error:", np.mean((predictions - y_test) ** 2))


print("theta0:", model.theta0)
print("theta1:", model.theta1)
