from Matrix_Operations import matrix_shape
from Vector_Operations import vector_check, vector_dotproduct, vector_sub
from Vector_Operations import multiplecasescheck, invalid_case_check, input_mutation_check
import copy
import numpy as np

A = [[2, 1, -1],
     [-3, -1, 2],
     [-2, 1, 2]]

x = [1, 2, -1]

b = [8, -11, -3]

M = [[2, 1, -1, 8],
     [-3, -1, 2, -11],
     [-2, 1, 2, -3]]

x1 = [2, 3, -1]

x2 = [1, 2, -1]

L = [[2, 0, 0],
     [3, 1, 0],
     [1, -1, 2]]

b_lower = [4, 7, 5]

U = [[2, 3, -1],
     [0, 4, 2],
     [0, 0, 5]]

b_upper = [14, 10, -5]

def augmented_matrix(A, b):
    """Construct an augmented matrix from a coefficient matrix and vector.

    Args:
        A (list of lists): Coefficient matrix.
        b (list of integers or floats): Right-hand side vector.

    Returns:
        list of lists: Augmented matrix containing b as the last column.

    Raises:
        ValueError: If the input matrix or vector is invalid.
        ValueError: If the number of rows in A differs from the length of b.
    """
    rows, cols = matrix_shape(A)
    vector_check(b)
    if rows!= len(b):
        raise ValueError("The number of rows in A must equal the length of b")
    result = copy.deepcopy(A)
    for j in range(rows):
        result[j].append(b[j])
    return(result)

def split_aug_matrix(M):
    """Split an augmented matrix into its coefficient matrix and vector.

    Args:
        M (list of lists): Augmented matrix.

    Returns:
        tuple: Coefficient matrix A and right-hand side vector b.

    Raises:
        ValueError: If the input matrix is invalid.
        ValueError: If the matrix contains fewer than two columns.
    """
    rows,cols = matrix_shape(M)
    if cols<2:
        raise ValueError("Matrix M needs atleast 2 columns.")
    A=[]
    b=[]
    for i in range (rows):
        bnum = M[i][-1]
        Anum = M[i][0:cols-1]
        b.append(bnum)
        A.append(Anum)
    return(A,b)

def matrix_vector_mult(A,x):
    """Calculate the product of a matrix and a vector.

    Args:
        A (list of lists): Input matrix.
        x (list of integers or floats): Input vector.

    Returns:
        list: Result of matrix-vector multiplication.

    Raises:
        ValueError: If the input matrix or vector is invalid.
        ValueError: If the number of columns in A differs from the length of x.
    """
    rows, cols = matrix_shape(A)
    result = []
    for i in range(rows):
        res = vector_dotproduct(A[i], x)
        result.append(res)
    return result

def residual(A, x, b):
    """Calculate the residual vector of a linear system using Ax - b.

    Args:
        A (list of lists): Coefficient matrix.
        x (list of integers or floats): Proposed solution vector.
        b (list of integers or floats): Right-hand side vector.

    Returns:
        list: Residual vector representing the difference between Ax and b.

    Raises:
        ValueError: If any input matrix or vector is invalid.
        ValueError: If the input dimensions are incompatible.
    """
    resin = matrix_vector_mult(A,x)
    return vector_sub(resin, b)

def is_soln(A,x,b,tolerance = 1e-9):
    """Determine whether a proposed solution satisfies a linear system.

    Args:
        A (list of lists): Coefficient matrix.
        x (list of integers or floats): Proposed solution vector.
        b (list of integers or floats): Right-hand side vector.
        tolerance (float, optional): Maximum absolute residual permitted
            for each component. Defaults to 1e-9.

    Returns:
        bool: True if every residual component lies within the specified
            tolerance, False otherwise.

    Raises:
        ValueError: If the tolerance is negative.
        ValueError: If any input matrix or vector is invalid.
        ValueError: If the input dimensions are incompatible.
    """
    if tolerance <0:
        raise ValueError("Tolerance must be non-negative.")
    resid = residual(A,x,b)
    for elt in resid:
        if(-1*tolerance <= elt <= tolerance):
            continue
        else:
            return False
    return True

def forward_subs(L, b_Lower):
    """Solve a lower triangular linear system using forward substitution.

    Args:
        L (list of lists): Lower triangular coefficient matrix.
        b_Lower (list of integers or floats): Right-hand side vector.

    Returns:
        list: Solution vector of the linear system.

    Raises:
        ValueError: If the input matrix or vector is invalid.
        ValueError: If the input matrix is not square.
        ValueError: If the input dimensions are incompatible.
        ValueError: If the matrix is not lower triangular.
        ValueError: If any diagonal element is zero.
    """
    row, col = matrix_shape(L)
    vector_check(b_Lower)
    if row!= col:
        raise ValueError("The input matrix must be a square matrix.")
    if row!= len(b_Lower):
        raise ValueError("Incompatible vector dimensions.")
    result = []
    for i in range(row):
        if any(L[i][i+1:]):
            raise ValueError("Matrix must be lower triangular.")
        if L[i][i] == 0:
            raise ValueError("Diagonal elements cannot be zero.")
        previous = 0
        if i > 0:
            previous = vector_dotproduct(L[i][:i], result)
        x = (b_Lower[i] - previous)/L[i][i]
        result.append(x)
    return result

def backward_subs(U, b_upper):
    """Solve an upper triangular linear system using backward substitution.

    Args:
        U (list of lists): Upper triangular coefficient matrix.
        b_upper (list of integers or floats): Right-hand side vector.

    Returns:
        list: Solution vector in the original variable order.

    Raises:
        ValueError: If the input matrix or vector is invalid.
        ValueError: If the input matrix is not square.
        ValueError: If the input dimensions are incompatible.
        ValueError: If the matrix is not upper triangular.
        ValueError: If any diagonal element is zero.
    """
    row, col = matrix_shape(U)
    vector_check(b_upper)
    if row!= col:
        raise ValueError("The input matrix must be a square matrix.")
    if row!= len(b_upper):
        raise ValueError("Incompatible vector dimensions.")
    result = []
    for i in range(row-1, -1, -1):
        if any(U[i][:i]):
            raise ValueError("Matrix must be upper triangular.")
        if U[i][i] == 0:
            raise ValueError("Diagonal elements cannot be zero.")
        previous = 0
        if i < row-1:
            previous = vector_dotproduct(U[i][:i:-1], result)
        x = (b_upper[i] - previous)/U[i][i]
        result.append(x)
    return result[::-1]

def reference_augmented_matrix(A, b):
    """Construct an augmented matrix using NumPy."""
    return np.column_stack((A, b))

def reference_split_aug_matrix(M):
    """Split an augmented matrix using NumPy."""
    M = np.array(M)
    return M[:, :-1], M[:, -1]

def reference_residual(A, x, b):
    """Calculate the residual vector using NumPy."""
    return np.dot(A, x) - np.array(b)

def reference_is_soln(A, x, b, tolerance=1e-9):
    """Verify a proposed solution using NumPy."""
    return np.allclose(np.dot(A, x), b, atol=tolerance, rtol=0)

def split_case_check(custom_function, reference_function, valid_cases):
    """Compare both outputs of the augmented matrix splitting function.

    Args:
        custom_function (callable): Function being tested.
        reference_function (callable): NumPy reference function.
        valid_cases (list of tuples): Valid input cases.

    Returns:
        tuple: Number of passed tests and total tests.
    """
    passed = 0
    total = len(valid_cases)

    for index, args in enumerate(valid_cases, start=1):
        expected_A, expected_b = reference_function(*args)
        actual_A, actual_b = custom_function(*args)

        status = (
            np.shape(expected_A) == np.shape(actual_A)
            and np.shape(expected_b) == np.shape(actual_b)
            and np.allclose(expected_A, actual_A)
            and np.allclose(expected_b, actual_b)
        )

        if status:
            passed += 1

        print(f"Case {index}: {status}")

    return passed, total

if __name__ == "__main__":

    augmented_cases = [
        (A, b),
        ([[1]], [5]),
        ([[1, 2], [3, 4]], [5, 6]),
        ([[1, 2, 3], [4, 5, 6]], [7, 8]),
        ([[1.5, -2.5], [3.5, 4.5]], [0.5, -1.5])
    ]

    split_cases = [
        (M,),
        ([[1, 5]],),
        ([[1, 2, 5], [3, 4, 6]],),
        ([[1, 2, 3, 7], [4, 5, 6, 8]],),
        ([[1.5, -2.5, 0.5], [3.5, 4.5, -1.5]],)
    ]

    matrix_vector_cases = [
        (A, x),
        ([[5]], [3]),
        ([[1, 2], [3, 4]], [0, 0]),
        ([[1, 2, 3], [4, 5, 6]], [1, 2, 3]),
        ([[1.5, -2.5], [3.5, 4.5]], [-2, 0.5])
    ]

    residual_cases = [
        (A, x1, b),
        (A, x2, b),
        ([[2]], [3], [6]),
        ([[1, 2], [3, 4]], [1, 2], [5, 11]),
        ([[1, 2, 3], [4, 5, 6]], [1, 2, 3], [10, 20])
    ]

    solution_cases = [
        (A, x1, b),
        (A, x2, b),
        ([[2]], [3], [6]),
        ([[2]], [3], [7]),
        ([[1]], [1.0000000001], [1], 1e-9),
        ([[1]], [1.001], [1], 1e-9),
        ([[1]], [1], [1], 0),
        ([[1]], [0.5], [0], 0.5),
        ([[1, 2, 3]], [1, 2, 3], [14])
    ]

    forward_cases = [
        (L, b_lower),
        ([[2]], [8]),
        ([[1, 0], [0, 1]], [4, 5]),
        ([[2, 0], [-3, 4]], [6, 7]),
        ([[1.5, 0], [2.5, 3.5]], [3, 12]),
        ([[2, 0, 0, 0],
          [1, 3, 0, 0],
          [4, 2, 5, 0],
          [1, 2, 3, 4]], [2, 7, 23, 30])
    ]

    backward_cases = [
        (U, b_upper),
        ([[2]], [8]),
        ([[1, 0], [0, 1]], [4, 5]),
        ([[2, -3], [0, 4]], [6, 8]),
        ([[1.5, 2.5], [0, 3.5]], [3, 7]),
        ([[2, 1, 4, 1],
          [0, 3, 2, 2],
          [0, 0, 5, 3],
          [0, 0, 0, 4]], [10, 12, 15, 16])
    ]

    invalid_augmented_cases = [
        ([], [1]),
        ([[]], [1]),
        ([[1, 2], [3]], [1, 2]),
        ([[1, 2]], []),
        ([[1, 2], [3, 4]], [1]),
        ([[1]], [1, 2])
    ]

    invalid_split_cases = [
        ([],),
        ([[]],),
        ([[1]],),
        ([[1], [2]],),
        ([[1, 2], [3]],)
    ]

    invalid_matrix_vector_cases = [
        ([], [1]),
        ([[]], [1]),
        ([[1, 2], [3]], [1]),
        ([[1, 2]], []),
        ([[1, 2]], [1]),
        ([[1]], [1, 2])
    ]

    invalid_residual_cases = [
        ([], [1], [1]),
        ([[]], [1], [1]),
        ([[1, 2], [3]], [1], [1]),
        ([[1]], [], [1]),
        ([[1]], [1], []),
        ([[1, 2]], [1], [1]),
        ([[1]], [1], [1, 2])
    ]

    invalid_solution_cases = invalid_residual_cases + [
        (A, x1, b, -1),
        ([[1]], [1], [1], -0.001)
    ]

    invalid_forward_cases = [
        ([], [1]),
        ([[]], [1]),
        ([[1, 2], [3]], [1, 2]),
        ([[1, 2, 3], [4, 5, 6]], [1, 2]),
        ([[1, 0], [2, 3]], []),
        ([[1, 0], [2, 3]], [1]),
        ([[1, 2], [3, 4]], [1, 2]),
        ([[0, 0], [2, 3]], [1, 2]),
        ([[1, 0], [2, 0]], [1, 2]),
        ([[0]], [1])
    ]

    invalid_backward_cases = [
        ([], [1]),
        ([[]], [1]),
        ([[1, 2], [3]], [1, 2]),
        ([[1, 2, 3], [4, 5, 6]], [1, 2]),
        ([[1, 2], [0, 3]], []),
        ([[1, 2], [0, 3]], [1]),
        ([[1, 2], [3, 4]], [1, 2]),
        ([[0, 2], [0, 3]], [1, 2]),
        ([[1, 2], [0, 0]], [1, 2]),
        ([[0]], [1])
    ]

    test_groups = [
        ("Augmented Matrix", augmented_matrix,
         reference_augmented_matrix, augmented_cases, invalid_augmented_cases),

        ("Split Augmented Matrix", split_aug_matrix,
         reference_split_aug_matrix, split_cases, invalid_split_cases),

        ("Matrix Vector Multiplication", matrix_vector_mult,
         np.dot, matrix_vector_cases, invalid_matrix_vector_cases),

        ("Residual", residual,
         reference_residual, residual_cases, invalid_residual_cases),

        ("Solution Verification", is_soln,
         reference_is_soln, solution_cases, invalid_solution_cases),

        ("Forward Substitution", forward_subs,
         np.linalg.solve, forward_cases, invalid_forward_cases),

        ("Backward Substitution", backward_subs,
         np.linalg.solve, backward_cases, invalid_backward_cases)
    ]

    valid_passed = 0
    valid_total = 0
    invalid_passed = 0
    invalid_total = 0
    mutation_passed = 0
    mutation_total = 0

    for name, custom, reference, valid, invalid in test_groups:

        print(f"{name} - Valid Cases")

        if custom is split_aug_matrix:
            passed, total = split_case_check(custom, reference, valid)
        else:
            passed, total = multiplecasescheck(custom, reference, valid)

        valid_passed += passed
        valid_total += total

        print(f"{name} - Invalid Cases")

        passed, total = invalid_case_check(custom, invalid)

        invalid_passed += passed
        invalid_total += total

        print(f"{name} - Input Mutation")

        passed, total = input_mutation_check(custom, valid)

        mutation_passed += passed
        mutation_total += total

    total_passed = valid_passed + invalid_passed + mutation_passed
    total_tests = valid_total + invalid_total + mutation_total

    print("Test Summary")
    print(f"Valid Cases: {valid_passed}/{valid_total}")
    print(f"Invalid Cases: {invalid_passed}/{invalid_total}")
    print(f"Input Mutation: {mutation_passed}/{mutation_total}")
    print(f"Total Passed: {total_passed}/{total_tests}")
    print(f"Total Failed: {total_tests-total_passed}")

