import numpy as np
import math

class LogisticRegression:
    def __init__(self, learning_rate = 0.01, max_iteration = 1000, threshold = 0.5):
        self.learning_rate = learning_rate
        self.max_iteration = max_iteration
        self.threshold = threshold
        self.theta0 = 0
        self.theta1 = 0

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X_train, Y_train):
        for _ in range(self.max_iteration):
            prediction = self.sigmoid(self.theta0 + (self.theta1 * X_train))
            error = prediction - Y_train

            self.theta0 -= (self.learning_rate * np.mean(error))
            self.theta1 -= (self.learning_rate * np.mean(error * X_train))


    def predict(self, X_test):
        probability = self.sigmoid(self.theta0 + (self.theta1 * X_test))
        return (probability >= self.threshold).astype(int)