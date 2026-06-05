import numpy as np


class LinearRegression:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weight = 0
        self.bias = 0
        self.losses = []

    def _update_parameters(self, dw, db):
        self.weight = self.weight - self.learning_rate * dw
        self.bias = self.bias - self.learning_rate * db

    def fit(self, X, y):  # X: years of experience, y: salary

        for i in range(self.n_iterations):
            predicted_salary = self.weight * X + self.bias
            error = predicted_salary - y

            weight_gradient = np.mean(error * X)
            bias_gradient = np.mean(error)

            self.losses.append(self._compute_loss(y, predicted_salary))

            self._update_parameters(
                weight_gradient,
                bias_gradient
            )


    def predict(self, X_new):
        prediction = self.weight * X_new + self.bias
        return prediction

    def _compute_loss(self, y_true, y_prediction):
        loss = np.mean((y_prediction - y_true) ** 2)
        return loss

