def compressed_col_sparse_matrix(dense_matrix):
    values = []
    row_indices = []
    col_ptr = [0]

    if not dense_matrix:
        return values, row_indices, col_ptr

    rows = len(dense_matrix)
    cols = len(dense_matrix[0])

    for j in range(cols):
        for i in range(rows):
            if dense_matrix[i][j] != 0:
                values.append(dense_matrix[i][j])
                row_indices.append(i)

        col_ptr.append(len(values))

    return values, row_indices, col_ptr