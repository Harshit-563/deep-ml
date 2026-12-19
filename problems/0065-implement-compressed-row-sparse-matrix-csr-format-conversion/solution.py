import numpy as np

def compressed_row_sparse_matrix(dense_matrix):
    """
    Convert a dense matrix to its Compressed Row Sparse (CSR) representation.
    """
    values = []
    col_indices = []
    row_ptr = [0]

    for row in dense_matrix:
        for j, value in enumerate(row):
            if value != 0:
                values.append(value)
                col_indices.append(j)

        row_ptr.append(len(values))

    return values, col_indices, row_ptr