
import numpy as np

def jaccard_index(y_true, y_pred):
    # Write your code here
    inter = np.sum((y_pred==1) & (y_true==1))
    union = np.sum((y_pred==1) | (y_true==1))
    if union == 0.0:
        return 0
    result = inter/union  
    return round(result, 3)

