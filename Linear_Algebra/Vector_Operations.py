import math
import numpy as np

def vector_check(a, b=None):
    """Validate one or two input vectors.

    Args:
        a (list of integers or floats): First vector.
        b (list of integers or floats, optional): Second vector.

    Raises:
        ValueError: If any input vector is empty.
        ValueError: If the vectors are of unequal lengths.
    """
    if b is None:
        if not a:
            raise ValueError("Empty Vector Provided")
    else:
        if not a or not b:
            raise ValueError("Empty Vector Provided")

        elif len(a) != len(b):
            raise ValueError("Vectors must be of equal length")


def vector_add(a, b):
    """Addition of two vectors.

    Args:
        a (list of integers or floats): First vector.
        b (list of integers or floats): Second vector.

    Returns:
        list: Result of vector addition.

    Raises:
        ValueError: If the vectors are empty.
        ValueError: If the vectors are of unequal lengths.
    """
    vector_check(a, b)

    result = []
    for i in range(len(a)):
        result.append(a[i] + b[i])

    return result


def vector_sub(a, b):
    """Subtraction of two vectors.

    Args:
        a (list of integers or floats): First vector.
        b (list of integers or floats): Second vector.

    Returns:
        list: Result of vector subtraction.

    Raises:
        ValueError: If the vectors are empty.
        ValueError: If the vectors are of unequal lengths.
    """
    vector_check(a, b)

    result = []
    for i in range(len(a)):
        result.append(a[i] - b[i])

    return result


def vector_mult(a, k):
    """Multiplication of a vector by a scalar.

    Args:
        a (list of integers or floats): Input vector.
        k (int or float): Scalar multiplier.

    Returns:
        list: Result of scalar multiplication.

    Raises:
        ValueError: If the input vector is empty.
    """
    vector_check(a)

    result = []
    for elt in a:
        result.append(elt * k)

    return result


def vector_dotproduct(a, b):
    """Dot product of two vectors.

    Args:
        a (list of integers or floats): First vector.
        b (list of integers or floats): Second vector.

    Returns:
        int or float: Result of vector dot product.

    Raises:
        ValueError: If the vectors are empty.
        ValueError: If the vectors are of unequal lengths.
    """
    vector_check(a, b)

    result = 0
    for i in range(len(a)):
        result += a[i] * b[i]

    return result


def vector_norm(a):
    """Calculate the L2 norm of a vector.

    Args:
        a (list of integers or floats): Input vector.

    Returns:
        float: Euclidean norm of the vector.

    Raises:
        ValueError: If the vector is empty.
    """
    result = vector_dotproduct(a, a)
    return math.sqrt(result)


def unit_vector(a):
    """Determine the unit vector of an input vector.

    Args:
        a (list of integers or floats): Input vector.

    Returns:
        list: Unit vector of a.

    Raises:
        ValueError: If the vector is empty.
        ValueError: If the norm of the vector is zero.
    """
    norm = vector_norm(a)

    if norm == 0:
        raise ValueError("Vector has 0 norm")

    return vector_mult(a, k =1 / norm)


def cosine_similarity(a, b):
    """Calculate the cosine similarity between two vectors.

    Args:
        a (list of integers or floats): First vector.
        b (list of integers or floats): Second vector.

    Returns:
        float: Cosine similarity between the vectors.

    Raises:
        ValueError: If the vectors are empty.
        ValueError: If the vectors are of unequal lengths.
        ValueError: If either vector has zero norm.
    """
    u1 = unit_vector(a)
    u2 = unit_vector(b)

    return vector_dotproduct(u1, u2)


def result_check(expected_result, actual_result):
    """Compare expected and actual numerical results.

    Args:
        expected_result (int, float, list, or np.ndarray): Reference result.
        actual_result (int, float, list, or np.ndarray): Computed result.

    Returns:
        bool: True if the results match within numerical tolerance,
            False otherwise.
    """
    return np.allclose(expected_result, actual_result)

def multiplecasescheck(custom_function, reference_function, valid_cases):
    """Execute multiple test cases and compare results against a reference.

    Args:
        custom_function (callable): Function being tested.
        reference_function (callable): Function used to generate expected results.
        valid_cases (list of tuples): Test cases containing positional
            arguments for both functions.

    Returns:
        None: Prints the comparison status for each test case.
    """
    for index, args in enumerate(valid_cases, start=1):
        expected_result = reference_function(*args)
        actual_result = custom_function(*args)

        status = result_check(expected_result, actual_result)
        print(f"Case {index}: {status}")

# Testing Portion

binary_cases = [
    ([3, 5, 2], [1, 5, -2]),
    ([0, 0], [3, 4]),
    ([-1, -2], [-3, -4]),
    ([1.5, 2.5], [0.5, 1.5]),
    ([5], [3])
]

scalar_cases = [
    ([3, 5, 2], 3),
    ([0, 0], 5),
    ([-1, -2], -3),
    ([1.5, 2.5], 0.5),
    ([5], 0)
]

unary_cases = [
    ([3, 5, 2],),
    ([0, 0],),
    ([-1, -2],),
    ([1.5, 2.5],),
    ([5],)
]

print("Vector Addition")
multiplecasescheck(vector_add, np.add, binary_cases)

print("Vector Subtraction")
multiplecasescheck(vector_sub, np.subtract, binary_cases)

print("Scalar Multiplication")
multiplecasescheck(vector_mult, np.multiply, scalar_cases)

print("Dot Product")
multiplecasescheck(vector_dotproduct, np.dot, binary_cases)

print("Vector Norm")
multiplecasescheck(vector_norm, np.linalg.norm, unary_cases)