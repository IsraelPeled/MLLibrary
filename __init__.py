from .base import BaseModel
from .neighbors import KNN
from .linear_models.LinearRegression import LinearRegression

__version__ = "0.1.0"

__all__ = [
    "BaseModel",
    "KNN",
]