# Matrix operations from scratch (no NumPy) + validation against NumPy/SciPy
# matmul, transpose, determinant, LU decomposition (Doolittle, no pivoting)
# Yashraj Sunil Patil

def matmul(m1, m2):
    # m1 is p x q, m2 is q x r, result is p x r
    if not m1 or not m1[0] or not m2 or not m2[0]:
        raise ValueError("Empty matrix")

    p, q1 = len(m1), len(m1[0])
    q2, r = len(m2), len(m2[0])

    if any(len(row) != q1 for row in m1):
        raise ValueError("Ragged matrix: m1 rows have inconsistent length")
    if any(len(row) != r for row in m2):
        raise ValueError("Ragged matrix: m2 rows have inconsistent length")

    if q1 != q2:
        raise ValueError(f"Dimension mismatch: {p}x{q1} vs {q2}x{r}")

    m3 = [[0] * r for _ in range(p)]
    for k in range(p):
        for j in range(r):
            for i in range(q1):
                m3[k][j] += m1[k][i] * m2[i][j]

    return m3


def transpose_matrix(matrix):
    if not matrix or not matrix[0]:
        raise ValueError("Empty matrix")

    rows = len(matrix)
    cols = len(matrix[0])

    if any(len(row) != cols for row in matrix):
        raise ValueError("Ragged matrix: rows have inconsistent length")

    transpose = [[0] * rows for _ in range(cols)]
    for i in range(rows):
        for j in range(cols):
            transpose[j][i] = matrix[i][j]

    return transpose


def submatrix(a, row, col):
    # drops the given row/col, used by deter() for cofactor expansion
    n = len(a)
    return [
        [a[i][j] for j in range(n) if j != col]
        for i in range(n) if i != row
    ]


def deter(a):
    # recursive cofactor expansion along row 0. O(n!) - fine up to maybe
    # 6x6 or so, not what real libraries use (they factor via LU instead)
    n = len(a)
    if n == 0 or len(a[0]) != n or any(len(row) != n for row in a):
        raise ValueError("Determinant requires a non-empty square matrix")

    if n == 1:
        return a[0][0]
    if n == 2:
        return a[0][0] * a[1][1] - a[0][1] * a[1][0]

    res = 0
    for col in range(n):
        s = submatrix(a, 0, col)
        res += (-1) ** col * a[0][col] * deter(s)
    return res


def lu_decomposition(A):
    # Doolittle's method - L gets a 1-diagonal, U is upper triangular
    # no pivoting, so a zero pivot just fails loudly instead of guessing
    n = len(A)
    if n == 0 or any(len(row) != n for row in A):
        raise ValueError("LU decomposition requires a non-empty square matrix")

    L = [[0.0] * n for _ in range(n)]
    U = [[0.0] * n for _ in range(n)]

    for i in range(n):
        for k in range(i, n):
            total = sum(L[i][j] * U[j][k] for j in range(i))
            U[i][k] = A[i][k] - total

        if U[i][i] == 0:
            raise ValueError("Zero pivot - this implementation has no partial pivoting")

        L[i][i] = 1.0
        for k in range(i + 1, n):
            total = sum(L[k][j] * U[j][i] for j in range(i))
            L[k][i] = (A[k][i] - total) / U[i][i]

    return L, U


def read_matrix():
    # kept separate from the math so the functions above stay importable
    # without blocking on stdin every time someone runs the module
    rows = int(input("Enter number of rows: "))
    cols = int(input("Enter number of cols: "))
    a = []
    for i in range(rows):
        row = []
        for j in range(cols):
            val = int(input(f"Enter value [{i}][{j}]: "))
            row.append(val)
        a.append(row)
    return a


if __name__ == "__main__":
    import math
    import numpy as np
    from scipy.linalg import lu

    A = [[1, 2], [3, 4]]
    B = [[5, 6], [7, 8]]
    C = [[2, 1, 1], [4, -6, 0], [-2, 7, 2]]

    def close(a, b):
        # tolerance-based check - exact equality is unsafe once floats
        # are involved (division, decimal inputs, etc.)
        return np.allclose(np.array(a, dtype=float), np.array(b, dtype=float))

    print("=== matmul ===")
    mine = matmul(A, B)
    ref = np.matmul(np.array(A), np.array(B)).tolist()
    print(f"mine  = {mine}")
    print(f"numpy = {ref}")
    print(f"match = {close(mine, ref)}")

    print("\n=== transpose ===")
    mine = transpose_matrix(A)
    ref = np.transpose(np.array(A)).tolist()
    print(f"mine  = {mine}")
    print(f"numpy = {ref}")
    print(f"match = {close(mine, ref)}")

    print("\n=== determinant ===")
    mine = deter(C)
    ref = np.linalg.det(np.array(C, dtype=float))
    print(f"mine  = {mine}")
    print(f"numpy = {ref}")
    print(f"match = {math.isclose(mine, ref, abs_tol=1e-9)}")

    print("\n=== LU decomposition ===")
    L, U = lu_decomposition(C)
    print(f"L = {L}")
    print(f"U = {U}")
    # scipy pivots by default so raw L/U won't match mine even when both
    # are correct - reconstructing L @ U is the actual check
    reconstructed = matmul(L, U)
    print(f"L @ U reconstructs C: {close(reconstructed, C)}")

    P, sL, sU = lu(np.array(C, dtype=float))
    print(f"scipy pivoted? P != identity -> {not np.allclose(P, np.eye(3))}")
