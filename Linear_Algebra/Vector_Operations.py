import math
import numpy as np
import copy

def vector_check(a, b=None):
    """Validate one or two nonempty vectors.

    Args:
        a (list of int or float): First vector.
        b (list of int or float, optional): Second vector. Defaults to None.

    Returns:
        None: Completes normally if validation succeeds.

    Raises:
        ValueError: If a supplied vector is empty or two supplied
            vectors have unequal lengths.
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
    """Add two vectors element by element.

    Args:
        a (list of int or float): First vector.
        b (list of int or float): Second vector.

    Returns:
        list: Element-wise sum of the vectors.

    Raises:
        ValueError: If either vector is empty or their lengths differ.
    """
    vector_check(a, b)

    result = []
    for i in range(len(a)):
        result.append(a[i] + b[i])

    return result


def vector_sub(a, b):
    """Subtract the second vector from the first element by element.

    Args:
        a (list of int or float): First vector.
        b (list of int or float): Second vector.

    Returns:
        list: Element-wise difference of the vectors.

    Raises:
        ValueError: If either vector is empty or their lengths differ.
    """
    vector_check(a, b)

    result = []
    for i in range(len(a)):
        result.append(a[i] - b[i])

    return result


def vector_mult(a, k):
    """Multiply a vector by a scalar.

    Args:
        a (list of int or float): Input vector.
        k (int or float): Scalar multiplier.

    Returns:
        list: Scaled vector.

    Raises:
        ValueError: If the input vector is empty.
    """
    vector_check(a)

    result = []
    for elt in a:
        result.append(elt * k)

    return result


def vector_dotproduct(a, b):
    """Calculate the dot product of two vectors.

    Args:
        a (list of int or float): First vector.
        b (list of int or float): Second vector.

    Returns:
        int or float: Sum of the element-wise products.

    Raises:
        ValueError: If either vector is empty or their lengths differ.
    """
    vector_check(a, b)

    result = 0
    for i in range(len(a)):
        result += a[i] * b[i]

    return result


def vector_norm(a):
    """Calculate the Euclidean (L2) norm of a vector.

    Args:
        a (list of int or float): Input vector.

    Returns:
        float: Euclidean norm of the vector.

    Raises:
        ValueError: If the input vector is empty.
    """
    result = vector_dotproduct(a, a)
    return math.sqrt(result)


def unit_vector(a):
    """Normalize a vector to unit length while preserving its direction.

    Args:
        a (list of int or float): Input vector.

    Returns:
        list of float: Normalized vector.

    Raises:
        ValueError: If the input vector is empty or has zero norm.
    """
    norm = vector_norm(a)

    if norm == 0:
        raise ValueError("Vector has 0 norm")

    return vector_mult(a, k =1 / norm)


def cosine_similarity(a, b):
    """Calculate the cosine similarity between two vectors.

    Args:
        a (list of int or float): First vector.
        b (list of int or float): Second vector.

    Returns:
        float: Dot product of the two normalized vectors.

    Raises:
        ValueError: If either vector is empty, their lengths differ,
            or either vector has zero norm.
    """
    u1 = unit_vector(a)
    u2 = unit_vector(b)

    return vector_dotproduct(u1, u2)


def result_check(expected_result, actual_result):
    """Compare numerical results using NumPy's default tolerances.

    Args:
        expected_result (int, float, list, or np.ndarray): Reference result.
        actual_result (int, float, list, or np.ndarray): Computed result.

    Returns:
        bool: True if the values are numerically close, False otherwise.

    Note:
        NumPy broadcasting may apply when the result shapes differ.
    """
    return np.allclose(expected_result, actual_result)

def multiplecasescheck(custom_function, reference_function, valid_cases):
    """Compare a custom function against a reference across valid cases.

    Prints the comparison status for each test case.

    Args:
        custom_function (callable): Function being tested.
        reference_function (callable): Function generating expected results.
        valid_cases (list of tuples): Positional arguments for each test.

    Returns:
        tuple: Number of passed tests and total number of tests.
    """
    passed = 0
    for index, args in enumerate(valid_cases, start=1):
        expected_result = reference_function(*args)
        actual_result = custom_function(*args)

        status = result_check(expected_result, actual_result)
        if status:
            passed += 1

        print(f"Case {index}: {status}")
    return passed, len(valid_cases)

def reference_unit_vector(a):
    """Calculate a reference unit vector using NumPy.

    Args:
        a (list of int or float): Nonempty vector with nonzero norm.

    Returns:
        np.ndarray: Normalized input vector.
    """
    norm = np.linalg.norm(a)
    return np.array(a) / norm

def reference_cosine_similarity(a, b):
    """Calculate reference cosine similarity using NumPy.

    Args:
        a (list of int or float): Nonempty vector with nonzero norm.
        b (list of int or float): Nonempty vector of equal length with
            nonzero norm.

    Returns:
        float: Cosine similarity between the vectors.
    """
    norm1 = np.linalg.norm(a)
    norm2 = np.linalg.norm(b)
    dot = np.dot(a,b)
    return (dot/(norm1*norm2))

def invalid_case_check(custom_function, invalid_cases):
    """Verify that a custom function raises ValueError for invalid inputs.

    Prints the outcome of each test, including unexpected exceptions.

    Args:
        custom_function (callable): Function being tested.
        invalid_cases (list of tuples): Invalid positional arguments for
            each test.

    Returns:
        tuple: Number of passed tests and total number of tests.
    """
    passed = 0
    for index, args in enumerate(invalid_cases, start=1):
        try:
            custom_function(*args)
        except ValueError:
            print(f"Case {index}: True - ValueError raised")
            passed += 1
        except Exception as e:
            print(f"Case {index}: False - Unexpected exception: {e}")
        else:
            print(f"Case {index}: False - No exception raised")
    return passed, len(invalid_cases)

def input_mutation_check(custom_function, valid_cases):
    """Verify that a custom function leaves its input arguments unchanged.

    Creates a deep copy before each call and prints the comparison status.

    Args:
        custom_function (callable): Function being tested.
        valid_cases (list of tuples): Positional arguments for each test.

    Returns:
        tuple: Number of passed tests and total number of tests.
    """
    passed = 0
    for index, args in enumerate(valid_cases, start=1):
        original_args = copy.deepcopy(args)
        custom_function(*args)
        status = args == original_args
        if status:
            passed += 1
        print(f"Case {index}: {status}")
    return passed, len(valid_cases)


            
# Testing Portion
if __name__ == "__main__":
    invalid_binary_cases = [
        ([], []),
        ([], [1, 2]),
        ([1, 2], []),
        ([1, 2], [3]),
        ([1], [2, 3])
    ]

    invalid_scalar_cases = [
        ([], 3)
    ]

    invalid_unary_cases = [
        ([],)
    ]

    invalid_unit_vector_cases = [
        ([],),
        ([0],),
        ([0, 0, 0],)
    ]

    invalid_cosine_similarity_cases = invalid_binary_cases + [
        ([0, 0], [1, 2]),
        ([1, 2], [0, 0]),
        ([0, 0], [0, 0])
    ]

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

    unit_vector_cases = [
        ([3, 4],),
        ([-3, -4],),
        ([1.5, 2.5, 3.5],),
        ([5],),
        ([0, 4, 0, -3],)
    ]

    cosine_similarity_cases = [
        ([1, 2, 3], [2, 4, 6]),
        ([1, 2, 3], [-1, -2, -3]),
        ([1, 0], [0, 1]),
        ([3, 5, 2], [1, 5, -2]),
        ([5], [-3])
    ]

    operations = [
        ("Vector Addition", vector_add, np.add, binary_cases, invalid_binary_cases),
        ("Vector Subtraction", vector_sub, np.subtract, binary_cases, invalid_binary_cases),
        ("Scalar Multiplication", vector_mult, np.multiply, scalar_cases, invalid_scalar_cases),
        ("Dot Product", vector_dotproduct, np.dot, binary_cases, invalid_binary_cases),
        ("Vector Norm", vector_norm, np.linalg.norm, unary_cases, invalid_unary_cases),
        ("Unit Vector", unit_vector, reference_unit_vector, unit_vector_cases, invalid_unit_vector_cases),
        ("Cosine Similarity", cosine_similarity, reference_cosine_similarity, cosine_similarity_cases, invalid_cosine_similarity_cases)
    ]

    valid_passed = 0
    valid_total = 0

    invalid_passed = 0
    invalid_total = 0

    mutation_passed = 0
    mutation_total = 0

    for name, custom, reference, valid, invalid in operations:
        print(name)
        passed, total = multiplecasescheck(custom, reference, valid)
        valid_passed += passed
        valid_total += total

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