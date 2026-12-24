def estimate(ratings, asked_chances, wanted_chances):
    total = 0

    for rating, asked, wanted in zip(ratings, asked_chances, wanted_chances):
        weight = wanted / asked
        total += rating * weight

    return total / len(ratings)