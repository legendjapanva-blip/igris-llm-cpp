
#include "model/layers/linear.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <iostream>

using igris::engine::Tensor;
using igris::engine::Variable;
using igris::model::Linear;

bool run_linear_tests() {
    TestSuite tests;

    std::cout << "\n===== LINEAR LAYER TESTS =====\n";

    // Test 1: Output shape
    Linear layer(3, 2, 42);

    Tensor input_data({1, 3});
    input_data[0] = 1.0f;
    input_data[1] = 2.0f;
    input_data[2] = 3.0f;

    Variable input(input_data);
    Variable output = layer.forward(input);

    tests.check(
        output.data().shape() == std::vector<std::size_t>{1, 2},
        "Linear output shape"
    );

    // Test 2: Bias initialization
    tests.check(
        layer.bias().data()[0] == 0.0f &&
        layer.bias().data()[1] == 0.0f,
        "Linear bias initialized to zero"
    );

    // Test 3: Deterministic initialization
    Linear layer_again(3, 2, 42);

    bool same_weights = true;

    for (std::size_t i = 0; i < layer.weights().data().size(); ++i) {
        if (layer.weights().data()[i] !=
            layer_again.weights().data()[i]) {
            same_weights = false;
            break;
        }
    }

    tests.check(
        same_weights,
        "Linear deterministic weight initialization"
    );

    // Test 4: Weight gradients
    Variable loss = output.sum();
    loss.backward();

    bool valid_weight_gradients = true;

    for (std::size_t i = 0; i < layer.weights().grad().size(); ++i) {
        if (!std::isfinite(layer.weights().grad()[i])) {
            valid_weight_gradients = false;
        }
    }

    tests.check(
        valid_weight_gradients,
        "Linear weight gradients are finite"
    );

    // Test 5: Bias gradients
    tests.check(
        std::fabs(layer.bias().grad()[0] - 1.0f) < 0.001f &&
        std::fabs(layer.bias().grad()[1] - 1.0f) < 0.001f,
        "Linear bias gradients"
    );

    // Test 6: Invalid input shape
    Tensor invalid_data({1, 2});
    Variable invalid_input(invalid_data);

    tests.check_throws<std::invalid_argument>(
        [&]() {
            layer.forward(invalid_input);
        },
        "Linear rejects invalid input shape"
    );

    tests.summary();
    return tests.passed();
}
