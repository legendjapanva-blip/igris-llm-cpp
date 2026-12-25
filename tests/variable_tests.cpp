
#include "engine/autograd/variable.hpp"
#include "test_utils.hpp"

#include <stdexcept>

using igris::engine::Tensor;
using igris::engine::Variable;

bool run_variable_tests() {
    TestSuite tests;

    std::cout << "\n===== TENSOR AUTOGRAD TESTS =====\n";

    // Addition gradients

    Tensor input_a({2, 2}, 2.0f);
    Tensor input_b({2, 2}, 3.0f);

    Variable var_a(input_a);
    Variable var_b(input_b);

    Variable addition_result = var_a + var_b;
    Variable addition_loss = addition_result.sum();

    addition_loss.backward();

    tests.check(
        addition_result.data()[0] == 5.0f,
        "Variable addition forward"
    );

    tests.check(
        var_a.grad()[0] == 1.0f &&
        var_b.grad()[0] == 1.0f,
        "Variable addition gradients"
    );

    // Element-wise multiplication gradients

    Tensor multiply_a({2, 2}, 2.0f);
    Tensor multiply_b({2, 2}, 3.0f);

    Variable var_multiply_a(multiply_a);
    Variable var_multiply_b(multiply_b);

    Variable multiplication_result =
        var_multiply_a * var_multiply_b;

    Variable multiplication_loss = multiplication_result.sum();

    multiplication_loss.backward();

    tests.check(
        var_multiply_a.grad()[0] == 3.0f &&
        var_multiply_b.grad()[0] == 2.0f,
        "Variable multiplication gradients"
    );

    // Matrix multiplication gradients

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

    Variable var_matrix_a(matrix_a);
    Variable var_matrix_b(matrix_b);

    Variable matrix_product =
    matmul(var_matrix_a, var_matrix_b);
    
    Variable matrix_loss = matrix_product.sum();

    matrix_loss.backward();

    tests.check(
        matrix_product.data()[0] == 19 &&
        matrix_product.data()[3] == 50,
        "Variable matrix multiplication forward"
    );

    tests.check(
        var_matrix_a.grad()[0] == 11 &&
        var_matrix_a.grad()[1] == 15 &&
        var_matrix_a.grad()[2] == 11 &&
        var_matrix_a.grad()[3] == 15,
        "Matrix multiplication left gradients"
    );

    tests.check(
        var_matrix_b.grad()[0] == 4 &&
        var_matrix_b.grad()[1] == 4 &&
        var_matrix_b.grad()[2] == 6 &&
        var_matrix_b.grad()[3] == 6,
        "Matrix multiplication right gradients"
    );

    // Reject non-scalar backward

    tests.check_throws<std::invalid_argument>(
        [&] {
            Variable non_scalar(input_a);
            non_scalar.backward();
        },
        "Reject non-scalar backward"
    );

    tests.summary();
    return tests.passed();
}
