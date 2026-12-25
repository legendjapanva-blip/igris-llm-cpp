
#include "model/sequential.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <iostream>

using igris::engine::Tensor;
using igris::engine::Variable;
using igris::model::Sequential;

bool run_sequential_tests() {

    TestSuite tests;

    std::cout << "\n===== SEQUENTIAL TESTS =====\n";

    Sequential network;

    network
        .add_linear(3, 4, 42)
        .add_relu()
        .add_linear(4, 3, 43)
        .add_softmax();

    tests.check(
        network.layer_count() == 4,
        "Sequential layer registration"
    );

    Tensor input_data({1, 3});

    input_data[0] = 0.5f;
    input_data[1] = 1.0f;
    input_data[2] = -0.5f;

    Variable input(input_data);

    Variable output = network.forward(input);

    tests.check(
        output.data().shape() ==
            std::vector<std::size_t>({1, 3}),
        "Sequential output shape"
    );

    tests.check(
        std::fabs(output.data().sum() - 1.0f) < 0.001f,
        "Sequential Softmax normalization"
    );

    bool valid = true;

    for (std::size_t i = 0;
         i < output.data().size();
         ++i) {

        if (!std::isfinite(output.data()[i]) ||
            output.data()[i] < 0.0f ||
            output.data()[i] > 1.0f) {

            valid = false;
        }
    }

    tests.check(
        valid,
        "Sequential output validity"
    );

    // Backward propagation through the complete network

Tensor target_data({1, 3});

target_data[0] = 1.0f;
target_data[1] = 0.0f;
target_data[2] = 0.0f;

Variable target(target_data);

Variable difference = output - target;

Variable squared = difference * difference;

Variable loss = squared.sum();

loss.backward();

bool gradients_valid = true;

for (std::size_t i = 0;
     i < input.grad().size();
     ++i) {

    if (!std::isfinite(input.grad()[i])) {
        gradients_valid = false;
    }
}

tests.check(
    gradients_valid,
    "Sequential input gradient validity"
);

const auto parameters = network.parameters();

tests.check(
    parameters.size() == 4,
    "Sequential parameter registration"
);

bool parameter_gradients_valid = true;

for (const auto* parameter : parameters) {

    for (std::size_t i = 0;
         i < parameter->grad().size();
         ++i) {

        if (!std::isfinite(parameter->grad()[i])) {
            parameter_gradients_valid = false;
        }
    }
}

tests.check(
    parameter_gradients_valid,
    "Sequential parameter gradient validity"
);

    tests.summary();

    return tests.passed();
}
