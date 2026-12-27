from collections import Counter

def confusion_matrix(data):
    ctr = Counter(map(tuple, data))

    TP = ctr[(1, 1)]
    TN = ctr[(0, 0)]
    FP = ctr[(0, 1)]
    FN = ctr[(1, 0)]

    return [[TP, FN], [FP, TN]]