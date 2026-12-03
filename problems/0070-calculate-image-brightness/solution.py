def calculate_brightness(image):
    if not image or not image[0]:
        return -1

    cols = len(image[0])

    total = 0
    count = 0

    for row in image:
        if len(row) != cols:
            return -1

        for pixel in row:
            if pixel < 0 or pixel > 255:
                return -1

            total += pixel
            count += 1

    return total / count