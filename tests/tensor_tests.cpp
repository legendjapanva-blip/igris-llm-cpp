
#include "engine/tensor/tensor.hpp"
#include "test_utils.hpp"

#include <limits>
#include <stdexcept>
#include <vector>

using igris::engine::Tensor;

bool run_tensor_tests() {
    TestSuite tests;

    std::cout << "\n===== TENSOR TESTS =====\n";

    // Tensor foundation

    Tensor tensor({2, 3});

    tests.check(tensor.size() == 6, "Tensor size");
    tests.check(tensor.dimensions() == 2, "Tensor dimensions");

    tests.check(
        tensor.shape() == std::vector<std::size_t>{2, 3},
        "Tensor shape"
    );

    tests.check(
        tensor.strides() == std::vector<std::size_t>{3, 1},
        "Tensor strides"
    );

    tensor.at({1, 2}) = 42.0f;

    tests.check(
        tensor.at({1, 2}) == 42.0f,
        "Coordinate indexing"
    );

    tensor[0] = 10.0f;

    tests.check(
        tensor.at({0, 0}) == 10.0f,
        "Flat indexing"
    );

    tests.check_throws<std::invalid_argument>(
        [] {
            std::vector<std::size_t> empty_shape;
            Tensor invalid(empty_shape);
        },
        "Reject empty shape"
    );

    tests.check_throws<std::invalid_argument>(
        [] { Tensor invalid({2, 0}); },
        "Reject zero dimension"
    );

    tests.check_throws<std::out_of_range>(
        [&] { tensor.at({2, 0}); },
        "Reject invalid coordinate"
    );

    tests.check_throws<std::invalid_argument>(
        [&] { tensor.at({1}); },
        "Reject incorrect coordinate rank"
    );

    tests.check_throws<std::overflow_error>(
        [] {
            Tensor invalid({
                std::numeric_limits<std::size_t>::max(),
                2
            });
        },
        "Reject size overflow"
    );

    // Tensor arithmetic

    Tensor tensor_a({2, 2});
    Tensor tensor_b({2, 2});

    tensor_a[0] = 1;
    tensor_a[1] = 2;
    tensor_a[2] = 3;
    tensor_a[3] = 4;

    tensor_b[0] = 5;
    tensor_b[1] = 6;
    tensor_b[2] = 7;
    tensor_b[3] = 8;

    Tensor addition_result = tensor_a + tensor_b;

    tests.check(
        addition_result[0] == 6 &&
        addition_result[3] == 12,
        "Tensor addition"
    );

    Tensor subtraction_result = tensor_b - tensor_a;

    tests.check(
        subtraction_result[0] == 4 &&
        subtraction_result[3] == 4,
        "Tensor subtraction"
    );

    Tensor multiplication_result = tensor_a * tensor_b;

    tests.check(
        multiplication_result[0] == 5 &&
        multiplication_result[3] == 32,
        "Element-wise multiplication"
    );

    Tensor scalar_result = tensor_a * 2.0f;

    tests.check(
        scalar_result[0] == 2 &&
        scalar_result[3] == 8,
        "Scalar multiplication"
    );

    tests.check_throws<std::invalid_argument>(
        [&] {
            Tensor incompatible({3, 2});
            Tensor invalid = tensor_a + incompatible;
        },
        "Reject incompatible arithmetic shapes"
    );

    // Matrix multiplication

    Tensor matrix_a({2, 2});
    Tensor matrix_b({2, 2});

    matrix_a[0] = 1;
    matrix_a[1] = 2;
    matrix_a[2] = 3;
    matrix_a[3] = 4;

    matrix_b[0] = 5;
    matrix_b[1] = 6;
    matrix_b[2] = 7;
    matrix_b[3] = 8;

    Tensor matrix_result = matrix_a.matmul(matrix_b);

    tests.check(
        matrix_result[0] == 19 &&
        matrix_result[1] == 22 &&
        matrix_result[2] == 43 &&
        matrix_result[3] == 50,
        "Matrix multiplication"
    );

    tests.check_throws<std::invalid_argument>(
        [&] {
            Tensor incompatible({3, 2});
            matrix_a.matmul(incompatible);
        },
        "Reject incompatible matrix dimensions"
    );

    tests.check_throws<std::invalid_argument>(
        [&] {
            Tensor vector({4});
            matrix_a.matmul(vector);
        },
        "Reject non-2D multiplication"
    );

    // Tensor utilities

    Tensor utility_tensor({2, 3});

    for (std::size_t i = 0; i < 6; ++i) {
        utility_tensor[i] = static_cast<float>(i + 1);
    }

    Tensor transposed = utility_tensor.transpose();

    tests.check(
        transposed.shape() == std::vector<std::size_t>{3, 2},
        "Transpose shape"
    );

    tests.check(
        transposed.at({2, 1}) == 6.0f,
        "Transpose values"
    );

    Tensor reshaped = utility_tensor.reshape({3, 2});

    tests.check(
        reshaped.shape() == std::vector<std::size_t>{3, 2},
        "Reshape shape"
    );

    tests.check(
        reshaped[5] == 6.0f,
        "Reshape preserves data"
    );

    tests.check(
        utility_tensor.sum() == 21.0f,
        "Tensor sum"
    );

    tests.check(
        utility_tensor.mean() == 3.5f,
        "Tensor mean"
    );

    tests.summary();
    return tests.passed();
}
