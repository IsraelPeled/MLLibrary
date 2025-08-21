import numpy as np
from my_ml.base import BaseModel

class LinearRegression(BaseModel):
    def __init__(self, lr=0.01, n_iters=1000):
        super().__init__()
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        for _ in range(self.n_iters):
            y_pred = np.dot(X, self.weights) + self.bias

            dw = (1/n_samples) * np.dot(X.T, (y_pred - y))
            db = (1/n_samples) * np.sum(y_pred - y)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

        self.is_fitted = True
        return self
    
    def predict(self, X):
        self.check_is_fitted()
        y_pred = np.dot(X, self.weights) + self.bias
        return y_pred
