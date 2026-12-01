def fit_score(actual, predicted):
    mean_actual = sum(actual) / len(actual)

    ss_res = 0
    ss_tot = 0

    for i in range(len(actual)):
        ss_res += (actual[i] - predicted[i]) ** 2
        ss_tot += (actual[i] - mean_actual) ** 2

    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0

    return 1 - (ss_res / ss_tot)