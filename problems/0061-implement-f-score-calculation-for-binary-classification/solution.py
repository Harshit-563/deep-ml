import numpy as np

def f_score(y_true, y_pred, beta):
    """
    Calculate F-Score for a binary classification task.

    :param y_true: Numpy array of true labels
    :param y_pred: Numpy array of predicted labels
    :param beta: Weight of recall relative to precision (beta > 1 favours recall)
    :return: F-Score rounded to three decimal places
    """
    tp = np.sum((y_pred==1)&(y_true==1))
    fp = np.sum((y_pred==1)&(y_true==0))
    fn = np.sum((y_pred==0)&(y_true==1))
    p = tp/(tp+fp) if (tp+fp)!=0 else 0
    r = tp/(tp+fn) if (tp+fp)!=0 else 0
    return np.round((1+np.square(beta)) * (p*r)/(np.square(beta)*p+r) if (np.square(beta)*p+r)!= 0 else 0,3)
