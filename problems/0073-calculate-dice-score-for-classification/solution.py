
import numpy as np

def dice_score(y_true, y_pred):
    # Write your code here
    tp = np.sum((y_pred==1) & (y_true==1))
    fp = np.sum((y_pred==1) & (y_true==0))
    fn = np.sum((y_pred==0) & (y_true==1))
    res = (2*tp)/(2*tp+fp+fn) if 2*tp+fp+fn != 0 else 0.0
    return round(res, 3)
