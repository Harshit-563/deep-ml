import numpy as np

def log_softmax(scores: np.ndarray) -> np.ndarray:
    return scores - max(scores) - np.log(np.sum(np.exp(scores-max(scores))))