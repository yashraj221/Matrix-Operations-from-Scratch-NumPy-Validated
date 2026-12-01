# Matrix Operations from Scratch (No NumPy) + Validation Against NumPy/SciPy

Pure Python implementations of core numerical linear algebra operations — no NumPy or SciPy used inside the math functions themselves. Every implementation is validated against NumPy/SciPy using floating-point tolerance checks (`numpy.allclose` / `math.isclose`).

## Operations

**Matrix Multiplication (`matmul`) & Transpose (`transpose_matrix`)**
Standard row-by-column dot product ($C_{ij} = \sum_k A_{ik} B_{kj}$) and transpose ($(A^T)_{ij} = A_{ji}$) with explicit checks for empty, ragged, or incompatible dimensions.

**Determinant: Cofactor (`deter`) vs. PLU (`det_lu`)**
- `deter(A)`: Recursive cofactor expansion along row 0 in $O(n!)$ time (good for understanding and small matrices).
- `det_lu(A)`: Computes $\det(A) = (-1)^{\text{swaps}} \prod_{i=1}^n U_{ii}$ via partial-pivoted PLU in $O(n^3)$ time, matching how real numerical libraries compute determinants.

**LU (`lu_decomposition`) & Partial-Pivoted PLU (`plu_decomposition`)**
- `lu_decomposition(A)`: Doolittle's method ($A = LU$, unit diagonal on $L$) with no pivoting. Raises `ValueError` on a zero pivot.
- `plu_decomposition(A)`: Factors $PA = LU$ with partial row pivoting in $O(n^3)$ time. Swapping the largest-magnitude pivot prevents catastrophic cancellation on ill-conditioned or near-zero-pivot inputs (verified in the test block on $\begin{bmatrix} 10^{-12} & 1 \\ 1 & 1 \end{bmatrix}$, where naive LU drifts while PLU stays at machine precision).

**Cholesky Decomposition (`cholesky_decomposition`) & SPD Solver (`solve_cholesky`)**
Factors any symmetric positive-definite matrix $A = L L^T$ in $O(\frac{1}{3}n^3)$ operations — half the cost of LU due to symmetry. Validates symmetry and strict positive pivots ($\sqrt{\cdot} > 0$), and solves $L L^T \mathbf{x} = \mathbf{b}$ via forward and backward substitution without explicit matrix inversion.

**Linear Solver (`solve_plu`), Inverse (`inverse_plu`), and Condition Number (`condition_number_inf`)**
Solves $A\mathbf{x} = \mathbf{b}$ via forward/backward substitution, computes $A^{-1}$ column-by-column, and reports the infinity-norm condition number $\kappa_\infty(A) = \|A\|_\infty \|A^{-1}\|_\infty$ to diagnose numerical sensitivity.

## Requirements
- Python 3.8+
- NumPy and SciPy (only required for the validation block in `__main__`; all core functions have zero external dependencies)

```bash
pip install numpy scipy
```

## Usage

```python
from matrix_ops import (
    matmul,
    transpose_matrix,
    deter,
    det_lu,
    lu_decomposition,
    plu_decomposition,
    cholesky_decomposition,
    solve_plu,
    solve_cholesky,
    condition_number_inf,
)

C = [[2, 1, 1], [4, -6, 0], [-2, 7, 2]]
SPD = [[4.0, 12.0, -16.0], [12.0, 37.0, -43.0], [-16.0, -43.0, 98.0]]

L_chol = cholesky_decomposition(SPD)
x = solve_plu(C, [5.0, -2.0, 9.0])
kappa = condition_number_inf(C)
```

Run the full validation suite against NumPy and SciPy:
```bash
python matrix_ops.py
```

## Author
Yashraj Sunil Patil
