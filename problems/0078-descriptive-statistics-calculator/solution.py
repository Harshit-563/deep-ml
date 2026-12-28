import numpy as np

def descriptive_statistics(data: list | np.ndarray) -> dict:
    """
    Calculate various descriptive statistics metrics for a given dataset.
    
    Args:
        data: List or numpy array of numerical values
    
    Returns:
        Dictionary containing mean, median, mode, variance, standard deviation,
        percentiles (25th, 50th, 75th), and interquartile range (IQR)
    """
    # Your code here
    mea = np.mean(data)
    mid = np.median(data)
    vals, counts = np.unique(data, return_counts=True)
    mode = vals[np.argmax(counts)]
    var = np.var(data)
    std = np.std(data)
    n25 = np.percentile(data,25)
    n75 = np.percentile(data,75)
    iqr = n75-n25
    return {
        'mean': mea, 'median': mid, 'mode': mode, 'variance': var, 'standard_deviation': std , 
        '25th_percentile':n25,'50th_percentile':mid,'75th_percentile':n75,'interquartile_range':iqr
    }