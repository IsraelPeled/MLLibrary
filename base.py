from abc import ABC, abstractmethod

class BaseModel(ABC):
    def __init__(self):
        super().__init__()
        # if the model already trained
        self.is_fitted = False

    @abstractmethod
    def fit(self, X, y):
        pass

    @abstractmethod
    def predict(self, X):
        pass

    def check_is_fitted(self):
        # check if the model already trained
        if not self.is_fitted:
            raise ValueError("Model is not fitted yet. Call fit() before predict().")