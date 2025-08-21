import numpy as np
from collections import Counter
from ..metrics.distances import *
from ..base import BaseModel

class KNN(BaseModel ):
    def __init__(self, n_neighbours=3, metric=2):
        self.n_neighbours = n_neighbours
        self.metric = metric
    
    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        self.is_fitted = True
        return self #model.fit(X,y).predict(X)

    def _distance(self, a, b):
        if self.metric == 1:
            return manhattan_distance(a, b)
        elif self.metric == 2:
            return euclidean_distance(a, b)
        elif self.metric == 'inf':
            return chebyshev_distance(a, b)
        elif isinstance(self.metric, (int, float)) and self.metric > 0:
            return minkowski_distance(a, b, p=self.metric)
        else:
            raise ValueError(f"Unsupported metric: {self.metric}")

    def predict(self, X):
        self.check_is_fitted()
        predictions = [self.predict_class(new_point) for new_point in X]
        return predictions
    
    def predict_class(self, new_point):
        distances = [self._distance(point, new_point) for point in self.X_train]
        k_nearest_indecies = np.argsort(distances)[:self.n_neighbours]
        k_nearest_label = [self.y_train[i] for i in k_nearest_indecies]
        most_common = Counter(k_nearest_label).most_common(1)[0][0]
        return most_common
