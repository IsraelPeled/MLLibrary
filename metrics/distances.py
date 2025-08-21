import numpy as np

def euclidean_distance(a, b):
    return np.sqrt(np.sum((b-a)**2))

def manhattan_distance(a, b):
    return np.sum(np.abs(b-a))

def chebyshev_distance(a, b):
    return np.max(np.abs(b - a))

def minkowski_distance(a, b, p=3):
    return (np.sum((b-a)**p))**(1/p)