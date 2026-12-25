
#include "engine/autograd/variable.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <iostream>
#include <vector>

using igris::engine::Tensor;
using igris::engine::Variable;

bool run_relu_tests() {
    TestSuite tests;

    std::cout << "\n===== RELU TESTS =====\n";

    // Forward pass
    Tensor input_data({1, 4});

    input_data[0] = 3.0f;
    input_data[1] = -2.0f;
    input_data[2] = 0.0f;
    input_data[3] = 5.0f;

    Variable input(input_data);
    Variable output = input.relu();

    tests.check(
        output.data()[0] == 3.0f &&
        output.data()[1] == 0.0f &&
        output.data()[2] == 0.0f &&
        output.data()[3] == 5.0f,
        "ReLU forward pass"
    );
    std::cout << "ReLU forward: "
          << output.data()[0] << ", "
          << output.data()[1] << ", "
          << output.data()[2] << ", "
          << output.data()[3] << '\n';

    // Backward pass
    Variable loss = output.sum();
    loss.backward();
    std::cout << "\nReLU gradients:\n";

for (std::size_t i = 0; i < input.grad().size(); ++i) {
    std::cout << "grad[" << i << "] = "
              << input.grad()[i] << '\n';
}

    tests.check(
        input.grad()[0] == 1.0f &&
        input.grad()[1] == 0.0f &&
        input.grad()[2] == 0.0f &&
        input.grad()[3] == 1.0f,
        "ReLU backward gradients"
    );
    std::cout << "ReLU forward: "
          << output.data()[0] << ", "
          << output.data()[1] << ", "
          << output.data()[2] << ", "
          << output.data()[3] << '\n';
    std::cout << "ReLU backward: "
          << input.grad()[0] << ", "
          << input.grad()[1] << ", "
          << input.grad()[2] << ", "
          << input.grad()[3] << '\n';
    // Gradient propagation through another operation
    Tensor second_data({1, 2});
    second_data[0] = 2.0f;
    second_data[1] = -4.0f;

    Variable second_input(second_data);

    Variable result = (second_input * second_input).relu();
    Variable second_loss = result.sum();

    second_loss.backward();
    std::cout << "\nPropagation gradients:\n";

for (std::size_t i = 0; i < second_input.grad().size(); ++i) {
    std::cout << "grad[" << i << "] = "
              << second_input.grad()[i] << '\n';
} 

   tests.check(
    std::fabs(second_input.grad()[0] - 4.0f) < 0.001f &&
    std::fabs(second_input.grad()[1] + 8.0f) < 0.001f,
    "ReLU gradient propagation"
);
    std::cout << "ReLU propagation: "
          << second_input.grad()[0] << ", "
          << second_input.grad()[1] << '\n';
    std::cout << "ReLU forward: "
          << output.data()[0] << ", "
          << output.data()[1] << ", "
          << output.data()[2] << ", "
          << output.data()[3] << '\n';

    tests.summary();

    return tests.passed();
}
