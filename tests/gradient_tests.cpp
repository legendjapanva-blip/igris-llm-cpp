
#include "engine/autograd/value.hpp"
#include "engine/autograd/variable.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <iostream>

using igris::engine::Value;
using igris::engine::Tensor;
using igris::engine::Variable;

namespace {

constexpr float EPSILON = 0.001f;
constexpr float TOLERANCE = 0.002f;

bool close_enough(float a, float b) {
    return std::fabs(a - b) < TOLERANCE;
}

// Numerical derivative using central differences.
float numerical_derivative(
    float x,
    float (*function)(float)
) {
    const float upper = function(x + EPSILON);
    const float lower = function(x - EPSILON);

    return (upper - lower) / (2.0f * EPSILON);
}

float square_function(float x) {
    return x * x;
}

float cubic_function(float x) {
    return x * x * x;
}

float relu_function(float x) {
    return x > 0.0f ? x : 0.0f;
}

}

bool run_gradient_tests() {
    TestSuite tests;

    std::cout << "\n===== NUMERICAL GRADIENT TESTS =====\n";

    // Test 1: Square function

    Value square_input(3.0f);
    Value square_output = square_input * square_input;

    square_output.backward();

    float square_numerical =
        numerical_derivative(3.0f, square_function);

    tests.check(
        close_enough(square_input.grad(), square_numerical),
        "Square gradient numerical verification"
    );

    // Test 2: Cubic function

    Value cubic_input(2.0f);
    Value cubic_output =
        cubic_input * cubic_input * cubic_input;

    cubic_output.backward();

    float cubic_numerical =
        numerical_derivative(2.0f, cubic_function);

    tests.check(
        close_enough(cubic_input.grad(), cubic_numerical),
        "Cubic gradient numerical verification"
    );

    // Test 3: ReLU positive input

    Value relu_input(4.0f);
    Value relu_output = relu_input.relu();

    relu_output.backward();

    float relu_numerical =
        numerical_derivative(4.0f, relu_function);

    tests.check(
        close_enough(relu_input.grad(), relu_numerical),
        "ReLU positive numerical verification"
    );

    // Test 4: ReLU negative input

    Value negative_input(-4.0f);
    Value negative_output = negative_input.relu();

    negative_output.backward();

    float negative_numerical =
        numerical_derivative(-4.0f, relu_function);

    tests.check(
        close_enough(negative_input.grad(), negative_numerical),
        "ReLU negative numerical verification"
    );

    // Test 5: Tensor multiplication gradients

    Tensor a({2, 2});
    Tensor b({2, 2});

    a[0] = 2.0f;
    a[1] = 3.0f;
    a[2] = 4.0f;
    a[3] = 5.0f;

    b[0] = 3.0f;
    b[1] = 4.0f;
    b[2] = 5.0f;
    b[3] = 6.0f;

    Variable tensor_a(a);
    Variable tensor_b(b);

    Variable product = tensor_a * tensor_b;
    Variable loss = product.sum();

    loss.backward();

    tests.check(
        tensor_a.grad()[0] == b[0] &&
        tensor_a.grad()[1] == b[1] &&
        tensor_a.grad()[2] == b[2] &&
        tensor_a.grad()[3] == b[3],
        "Tensor multiplication gradient verification"
    );

    tests.summary();

    return tests.passed();
}
