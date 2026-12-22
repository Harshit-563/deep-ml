
import numpy as np

def r_squared(y_true, y_pred):
    # Write your code here
    mean = np.mean(y_true)
    ssr = np.sum(np.square(y_true-y_pred))
    sst = np.sum(np.square(y_true-mean))
    return 1 - (ssr/sst)
