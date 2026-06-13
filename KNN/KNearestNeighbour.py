import numpy as np

class KNeighbourClassifier:
    def __init__(self, k = 3):
        self.k = k
        
    def fit(self, X_train, Y_train):
        self.x = X_train
        self.y = Y_train

    def predict(self, X_test):
        predictions = []

        for i in range(X_test.shape[0]):
            distances = np.sqrt(np.sum((self.x - X_test[i])**2, axis=1))
            indices = np.argsort(distances)[:self.k]
            nearest_distances = distances[indices]
            classes = self.y[indices]
            weights = 1 / (nearest_distances + 1e-8)
            predictions.append(np.bincount(classes, weights=weights).argmax())

        return np.array(predictions)

class KNeighbourRegressor:
    def __init__(self, k = 3):
        self.k = k

    def fit(self, X_train, Y_train):
        self.x = X_train
        self.y = Y_train

    def predict(self, X_test):
        predictions = []

        for i in range(X_test.shape[0]):
            distances = np.sqrt(np.sum((self.x - X_test[i])**2, axis = 1))
            indices = np.argsort(distances)[:self.k]
            nearest_distances = distances[indices]
            values = self.y[indices]
            weights = 1 / (nearest_distances + 1e-8)

            predictions.append(np.sum(weights * values) / np.sum(weights))

        return np.array(predictions)