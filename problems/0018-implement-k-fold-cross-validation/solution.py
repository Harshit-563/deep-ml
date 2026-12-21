import numpy as np
from typing import List, Tuple

def k_fold_cross_validation(n_samples: int, k: int = 5, shuffle: bool = True) -> List[Tuple[List[int], List[int]]]:
    indices = np.arange(n_samples)

    if shuffle:
        np.random.shuffle(indices)

    folds = np.array_split(indices, k)

    result = []

    for i in range(k):
        test_indices = folds[i].tolist()

        train_indices = []
        for j in range(k):
            if i != j:
                train_indices.extend(folds[j].tolist())

        result.append((train_indices, test_indices))

    return result