import numpy as np

from Vector_Operations import (
    vector_add,
    vector_sub,
    vector_mult,
    vector_dotproduct,
    multiplecasescheck,
    invalid_case_check,
    input_mutation_check
)


def matrix_check(A):
    """Validate the structure of an input matrix.

    Args:
        A (list of lists): Input matrix.

    Raises:
        ValueError: If the matrix is empty, contains empty rows,
            or contains rows of unequal lengths.
    """
    if not A:
        raise ValueError("Empty Matrix Detected")

    exp = len(A[0])

    for i in A:
        if len(i) != exp:
            raise ValueError("Rows must have equal lengths.")
        elif not i:
            raise ValueError("Empty Matrix Detected")


def matrix_shape(A):
    """Determine the dimensions of a matrix.

    Args:
        A (list of lists): Input matrix.

    Returns:
        tuple: Number of rows and columns.

    Raises:
        ValueError: If the matrix is invalid.
    """
    matrix_check(A)

    rows = len(A)
    columns = len(A[0])

    return rows, columns


def matrix_addition(A, B):
    """Calculate the element-wise addition of two matrices.

    Args:
        A (list of lists): First matrix.
        B (list of lists): Second matrix.

    Returns:
        list of lists: Result of matrix addition.

    Raises:
        ValueError: If either matrix is invalid or the matrices
            have unequal dimensions.
    """
    if matrix_shape(A) != matrix_shape(B):
        raise ValueError("Matrices must have equal dimensions")

    result = []

    for i in range(len(A)):
        res = vector_add(A[i], B[i])
        result.append(res)

    return result


def matrix_subtraction(A, B):
    """Calculate the element-wise subtraction of two matrices.

    Args:
        A (list of lists): First matrix.
        B (list of lists): Second matrix.

    Returns:
        list of lists: Result of matrix subtraction.

    Raises:
        ValueError: If either matrix is invalid or the matrices
            have unequal dimensions.
    """
    if matrix_shape(A) != matrix_shape(B):
        raise ValueError("Matrices must have equal dimensions")

    result = []

    for i in range(len(A)):
        res = vector_sub(A[i], B[i])
        result.append(res)

    return result


def matrix_mult_scalar(A, k):
    """Multiply a matrix by a scalar.

    Args:
        A (list of lists): Input matrix.
        k (int or float): Scalar multiplier.

    Returns:
        list of lists: Result of scalar multiplication.

    Raises:
        ValueError: If the matrix is invalid.
    """
    matrix_check(A)

    result = []

    for i in range(len(A)):
        res = vector_mult(A[i], k)
        result.append(res)

    return result


def matrix_transpose(A):
    """Calculate the transpose of a matrix.

    Args:
        A (list of lists): Input matrix.

    Returns:
        list of lists: Transposed matrix.

    Raises:
        ValueError: If the matrix is invalid.
    """
    result = []
    rows, columns = matrix_shape(A)

    for j in range(columns):
        res = []

        for i in range(rows):
            res.append(A[i][j])

        result.append(res)

    return result


def matrix_mult(A, B):
    """Calculate the matrix product of two matrices.

    Args:
        A (list of lists): First matrix.
        B (list of lists): Second matrix.

    Returns:
        list of lists: Result of matrix multiplication.

    Raises:
        ValueError: If either matrix is invalid or the number
            of columns in A differs from the number of rows in B.
    """
    rowsa, columnsa = matrix_shape(A)
    rowsb, columnsb = matrix_shape(B)

    if rowsb != columnsa:
        raise ValueError("Incompatible dimensions for matrix multiplication")

    result = []
    restrans = matrix_transpose(B)

    for i in range(rowsa):
        res = []

        for j in range(columnsb):
            res.append(vector_dotproduct(A[i], restrans[j]))

        result.append(res)

    return result


def identity_matrix(n):
    """Generate an identity matrix of size n by n.

    Args:
        n (int): Positive integer representing the matrix dimensions.

    Returns:
        list of lists: Identity matrix.

    Raises:
        ValueError: If n is not a positive integer.
    """
    if type(n) is not int or n <= 0:
        raise ValueError("n must be a positive integer")

    result = []

    for i in range(n):
        res = []

        for j in range(n):
            if i == j:
                res.append(1)
            else:
                res.append(0)

        result.append(res)

    return result


if __name__ == "__main__":

    unary_cases = [
        ([[1, 2], [3, 4]],),
        ([[1, 2, 3], [4, 5, 6]],),
        ([[1], [2], [3]],),
        ([[5]],),
        ([[1.5, -2.5, 0]],)
    ]

    binary_cases = [
        ([[1, 2], [3, 4]], [[5, 6], [7, 8]]),
        ([[1, 2, 3]], [[4, 5, 6]]),
        ([[1], [2]], [[3], [4]]),
        ([[-1, -2], [3, -4]], [[0, 2], [-3, 4]]),
        ([[1.5, 2.5]], [[0.5, -1.5]])
    ]

    scalar_cases = [
        ([[1, 2], [3, 4]], 2),
        ([[1, 2], [3, 4]], -1),
        ([[1, 2], [3, 4]], 0),
        ([[2, 4, 6]], 0.5),
        ([[5]], 3)
    ]

    multiplication_cases = [
        ([[1, 2], [3, 4]], [[5, 6], [7, 8]]),
        ([[1, 2, 3]], [[4], [5], [6]]),
        ([[1], [2]], [[3, 4]]),
        ([[1, 2, 3], [4, 5, 6]], [[7, 8], [9, 10], [11, 12]]),
        ([[1.5, -2], [0, 3]], [[2], [4]])
    ]

    identity_cases = [
        (1,),
        (2,),
        (3,),
        (5,),
        (10,)
    ]

    invalid_matrix_cases = [
        ([],),
        ([[]],),
        ([[1, 2], [3]],),
        ([[1, 2], []],)
    ]

    invalid_binary_cases = [
        ([], [[1]]),
        ([[1]], []),
        ([[1, 2], [3]], [[1, 2], [3, 4]]),
        ([[1, 2]], [[1], [2]]),
        ([[1, 2], [3, 4]], [[1, 2]])
    ]

    invalid_scalar_cases = [
        ([], 3),
        ([[]], 2),
        ([[1, 2], [3]], 5),
        ([[1, 2], []], 0)
    ]

    invalid_multiplication_cases = [
        ([], [[1]]),
        ([[1]], []),
        ([[1, 2], [3]], [[1], [2]]),
        ([[1, 2]], [[3, 4]]),
        ([[1, 2, 3]], [[1, 2], [3, 4]])
    ]

    invalid_identity_cases = [
        (0,),
        (-2,),
        (2.5,),
        ("3",),
        (None,),
        (True,)
    ]

    operations = [
        (
            "Matrix Shape",
            matrix_shape,
            np.shape,
            unary_cases,
            invalid_matrix_cases
        ),
        (
            "Matrix Addition",
            matrix_addition,
            np.add,
            binary_cases,
            invalid_binary_cases
        ),
        (
            "Matrix Subtraction",
            matrix_subtraction,
            np.subtract,
            binary_cases,
            invalid_binary_cases
        ),
        (
            "Matrix Scalar Multiplication",
            matrix_mult_scalar,
            np.multiply,
            scalar_cases,
            invalid_scalar_cases
        ),
        (
            "Matrix Transpose",
            matrix_transpose,
            np.transpose,
            unary_cases,
            invalid_matrix_cases
        ),
        (
            "Matrix Multiplication",
            matrix_mult,
            np.matmul,
            multiplication_cases,
            invalid_multiplication_cases
        ),
        (
            "Identity Matrix",
            identity_matrix,
            np.eye,
            identity_cases,
            invalid_identity_cases
        )
    ]

    valid_passed = 0
    valid_total = 0

    invalid_passed = 0
    invalid_total = 0

    mutation_passed = 0
    mutation_total = 0

    for name, custom, reference, valid, invalid in operations:
        print(name)

        for args in valid:
            assert np.shape(custom(*args)) == np.shape(reference(*args))

        passed, total = multiplecasescheck(custom, reference, valid)
        valid_passed += passed
        valid_total += total

    print("Matrix Validation - Invalid Cases")
    passed, total = invalid_case_check(matrix_check, invalid_matrix_cases)
    invalid_passed += passed
    invalid_total += total

    for name, custom, reference, valid, invalid in operations:
        print(f"{name} - Invalid Cases")
        passed, total = invalid_case_check(custom, invalid)
        invalid_passed += passed
        invalid_total += total

    for name, custom, reference, valid, invalid in operations:
        print(f"{name} - Mutation Cases")
        passed, total = input_mutation_check(custom, valid)
        mutation_passed += passed
        mutation_total += total

    total_passed = valid_passed + invalid_passed + mutation_passed
    total_tests = valid_total + invalid_total + mutation_total
    total_failed = total_tests - total_passed
    success_rate = (total_passed / total_tests) * 100

    print("Test Summary")
    print(f"Valid input tests: {valid_passed}/{valid_total}")
    print(f"Invalid input tests: {invalid_passed}/{invalid_total}")
    print(f"Mutation tests: {mutation_passed}/{mutation_total}")
    print(f"Total tests: {total_tests}")
    print(f"Passed: {total_passed}")
    print(f"Failed: {total_failed}")
    print(f"Success rate: {success_rate:.2f}%")