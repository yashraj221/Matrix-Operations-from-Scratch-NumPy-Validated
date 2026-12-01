# Matrix operations from scratch (pure Python, zero NumPy in core math) + NumPy/SciPy validation
# Includes: matmul, transpose, determinant (cofactor O(n!) & PLU O(n^3)),
# naive LU, partial-pivoted PLU, Cholesky (SPD), linear solvers, inverse, and condition number.
# Yashraj Sunil Patil

import math


def _validate_rectangular(m, name="matrix"):
    if not m or not m[0]:
        raise ValueError(f"Empty {name}")
    cols = len(m[0])
    if any(len(row) != cols for row in m):
        raise ValueError(f"Ragged {name}: rows have inconsistent length")
    return len(m), cols


def _validate_square(m, name="matrix"):
    rows, cols = _validate_rectangular(m, name)
    if rows != cols:
        raise ValueError(f"{name} must be square, got {rows}x{cols}")
    return rows


def matmul(m1, m2):
    # m1 is p x q, m2 is q x r, result is p x r
    p, q1 = _validate_rectangular(m1, "m1")
    q2, r = _validate_rectangular(m2, "m2")

    if q1 != q2:
        raise ValueError(f"Dimension mismatch: {p}x{q1} vs {q2}x{r}")

    m3 = [[0.0] * r for _ in range(p)]
    for k in range(p):
        for j in range(r):
            for i in range(q1):
                m3[k][j] += m1[k][i] * m2[i][j]

    return m3


def transpose_matrix(matrix):
    rows, cols = _validate_rectangular(matrix, "matrix")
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
    # 6x6 or so, kept for comparison against O(n^3) det_lu()
    n = _validate_square(a, "Determinant input")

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
    n = _validate_square(A, "LU input")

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


def plu_decomposition(A, tol=1e-14):
    """
    PA = LU decomposition with partial (row) pivoting in O(n^3) time.
    Returns (P, L, U, swap_count) so det(A) = (-1)^swap_count * prod(U_ii).
    """
    n = _validate_square(A, "PLU input")
    U = [[float(A[i][j]) for j in range(n)] for i in range(n)]
    L = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    P = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    swap_count = 0

    for k in range(n):
        # Find row >= k with largest |U[r][k]| for numerical stability
        pivot_row = max(range(k, n), key=lambda r: abs(U[r][k]))
        if abs(U[pivot_row][k]) < tol:
            raise ValueError(f"Matrix is singular or nearly singular at column {k}")

        if pivot_row != k:
            U[k], U[pivot_row] = U[pivot_row], U[k]
            P[k], P[pivot_row] = P[pivot_row], P[k]
            # Swap already-computed entries of L to the left of column k
            for j in range(k):
                L[k][j], L[pivot_row][j] = L[pivot_row][j], L[k][j]
            swap_count += 1

        for i in range(k + 1, n):
            factor = U[i][k] / U[k][k]
            L[i][k] = factor
            for j in range(k, n):
                U[i][j] -= factor * U[k][j]

    return P, L, U, swap_count


def det_lu(A):
    """Computes determinant in O(n^3) time using partial-pivoted PLU."""
    n = _validate_square(A, "Determinant input")
    try:
        _, _, U, swap_count = plu_decomposition(A)
    except ValueError:
        return 0.0

    prod = 1.0
    for i in range(n):
        prod *= U[i][i]
    return (-1.0 if swap_count % 2 else 1.0) * prod


def _forward_substitution(L, b):
    n = len(L)
    y = [0.0] * n
    for i in range(n):
        s = sum(L[i][j] * y[j] for j in range(i))
        y[i] = (b[i] - s) / L[i][i]
    return y


def _backward_substitution(U, y):
    n = len(U)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = sum(U[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (y[i] - s) / U[i][i]
    return x


def solve_plu(A, b):
    """Solves linear system Ax = b via PA = LU without explicit inversion."""
    n = _validate_square(A, "solve_plu input")
    if len(b) != n:
        raise ValueError(f"Vector length {len(b)} does not match matrix size {n}")

    P, L, U, _ = plu_decomposition(A)
    # Pb = P @ b
    pb = [sum(P[i][j] * b[j] for j in range(n)) for i in range(n)]
    y = _forward_substitution(L, pb)
    return _backward_substitution(U, y)


def cholesky_decomposition(A, tol=1e-10):
    """
    Cholesky-Banachiewicz factorization A = L @ L^T in O(n^3 / 3) time.
    Requires A to be symmetric positive-definite (SPD).
    """
    n = _validate_square(A, "Cholesky input")

    for i in range(n):
        for j in range(i + 1, n):
            if abs(A[i][j] - A[j][i]) > tol:
                raise ValueError("Cholesky requires a symmetric matrix (A == A^T)")

    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            dot_sum = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                diag_val = A[i][i] - dot_sum
                if diag_val <= 0.0:
                    raise ValueError(f"Matrix is not positive definite at pivot {i}")
                L[i][i] = math.sqrt(diag_val)
            else:
                L[i][j] = (A[i][j] - dot_sum) / L[j][j]

    return L


def solve_cholesky(A, b):
    """Solves SPD linear system Ax = b via A = L L^T in O(n^3 / 3) time."""
    n = _validate_square(A, "solve_cholesky input")
    if len(b) != n:
        raise ValueError(f"Vector length {len(b)} does not match matrix size {n}")

    L = cholesky_decomposition(A)
    y = _forward_substitution(L, b)
    L_T = transpose_matrix(L)
    return _backward_substitution(L_T, y)


def inverse_plu(A):
    """Computes A^{-1} by solving A x_j = e_j for each standard basis vector."""
    n = _validate_square(A, "Inverse input")
    P, L, U, _ = plu_decomposition(A)

    inv = [[0.0] * n for _ in range(n)]
    for col in range(n):
        pb = [P[i][col] for i in range(n)]
        y = _forward_substitution(L, pb)
        x = _backward_substitution(U, y)
        for row in range(n):
            inv[row][col] = x[row]
    return inv


def matrix_inf_norm(A):
    """Computes ||A||_inf = max_i sum_j |A_ij|."""
    _validate_rectangular(A, "Norm input")
    return max(sum(abs(val) for val in row) for row in A)


def condition_number_inf(A):
    """Computes infinity-norm condition number kappa_inf(A) = ||A||_inf * ||A^-1||_inf."""
    inv_A = inverse_plu(A)
    return matrix_inf_norm(A) * matrix_inf_norm(inv_A)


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
    import numpy as np
    from scipy.linalg import lu

    A = [[1, 2], [3, 4]]
    B = [[5, 6], [7, 8]]
    C = [[2, 1, 1], [4, -6, 0], [-2, 7, 2]]
    SPD = [[4.0, 12.0, -16.0], [12.0, 37.0, -43.0], [-16.0, -43.0, 98.0]]
    b_vec = [5.0, -2.0, 9.0]

    def close(a, b, atol=1e-9):
        return np.allclose(np.array(a, dtype=float), np.array(b, dtype=float), atol=atol)

    print("=== 1. matmul & transpose ===")
    assert close(matmul(A, B), np.matmul(A, B))
    assert close(transpose_matrix(A), np.transpose(A))
    print("matmul & transpose: PASS")

    print("\n=== 2. determinant: O(n!) cofactor vs O(n^3) PLU ===")
    d_cof = deter(C)
    d_lu = det_lu(C)
    d_np = float(np.linalg.det(np.array(C, dtype=float)))
    assert math.isclose(d_cof, d_np, abs_tol=1e-9)
    assert math.isclose(d_lu, d_np, abs_tol=1e-9)
    print(f"cofactor={d_cof:.6f}, det_lu={d_lu:.6f}, numpy={d_np:.6f} -> PASS")

    print("\n=== 3. naive LU vs partial-pivoted PLU ===")
    L_naive, U_naive = lu_decomposition(C)
    assert close(matmul(L_naive, U_naive), C)
    P, L_piv, U_piv, _ = plu_decomposition(C)
    assert close(matmul(P, C), matmul(L_piv, U_piv))
    sP, sL, sU = lu(np.array(C, dtype=float))
    print(f"P @ C == L @ U verified. SciPy pivoted? {not np.allclose(sP, np.eye(3))}")

    # Numerical stability test: tiny pivot eps = 1e-12
    ill = [[1e-12, 1.0], [1.0, 1.0]]
    rhs = [1.0, 2.0]
    x_plu = solve_plu(ill, rhs)
    x_np = np.linalg.solve(np.array(ill), np.array(rhs))
    assert close(x_plu, x_np)
    # Naive LU without pivoting loses precision here because 1 / 1e-12 introduces catastrophic cancellation
    Ln, Un = lu_decomposition(ill)
    y_n = _forward_substitution(Ln, rhs)
    x_naive = _backward_substitution(Un, y_n)
    err_naive = float(np.max(np.abs(np.array(x_naive) - x_np)))
    err_plu = float(np.max(np.abs(np.array(x_plu) - x_np)))
    print(f"Tiny-pivot error -> naive LU: {err_naive:.2e} vs partial-pivoted PLU: {err_plu:.2e}")

    print("\n=== 4. Cholesky decomposition & SPD solver (A = L @ L^T) ===")
    L_chol = cholesky_decomposition(SPD)
    assert close(matmul(L_chol, transpose_matrix(L_chol)), SPD)
    assert close(L_chol, np.linalg.cholesky(np.array(SPD)))
    x_chol = solve_cholesky(SPD, b_vec)
    assert close(x_chol, np.linalg.solve(np.array(SPD), np.array(b_vec)))
    print("Cholesky L @ L^T == SPD & solve_cholesky == np.linalg.solve -> PASS")

    print("\n=== 5. Inverse & Condition Number ===")
    inv_C = inverse_plu(C)
    assert close(matmul(C, inv_C), np.eye(3))
    kappa = condition_number_inf(C)
    kappa_np = float(np.linalg.cond(np.array(C, dtype=float), np.inf))
    assert math.isclose(kappa, kappa_np, rel_tol=1e-9)
    print(f"kappa_inf(C) = {kappa:.4f} (numpy: {kappa_np:.4f}) -> PASS")
    print("\nAll pure-Python validations passed!")
