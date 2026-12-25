
#include "engine/autograd/variable.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <iostream>

using igris::engine::Tensor;
using igris::engine::Variable;

bool run_sigmoid_tests() {
    TestSuite tests;

    std::cout << "\n===== SIGMOID TESTS =====\n";

    Tensor input_data({1, 4});

    input_data[0] = 0.0f;
    input_data[1] = 2.0f;
    input_data[2] = -2.0f;
    input_data[3] = 10.0f;

    Variable input(input_data);
    Variable output = input.sigmoid();

    // Forward verification
    tests.check(
        std::fabs(output.data()[0] - 0.5f) < 0.001f &&
        output.data()[1] > 0.88f &&
        output.data()[2] < 0.12f &&
        output.data()[3] > 0.99f,
        "Sigmoid forward values"
    );

    // Output range
    bool valid_range = true;

    for (std::size_t i = 0; i < output.data().size(); ++i) {
        if (!(output.data()[i] > 0.0f &&
              output.data()[i] < 1.0f)) {
            valid_range = false;
        }
    }

    tests.check(valid_range, "Sigmoid output range");

    // Backward verification
    Variable loss = output.sum();
    loss.backward();

    bool valid_gradients = true;

    for (std::size_t i = 0; i < input.grad().size(); ++i) {
        const float y = output.data()[i];
        const float expected = y * (1.0f - y);

        if (std::fabs(input.grad()[i] - expected) > 0.001f) {
            valid_gradients = false;
        }
    }

    tests.check(valid_gradients, "Sigmoid backward gradients");

    // Large input stability
    Tensor extreme_data({1, 2});
    extreme_data[0] = 100.0f;
    extreme_data[1] = -100.0f;

    Variable extreme_input(extreme_data);
    Variable extreme_output = extreme_input.sigmoid();

    tests.check(
        std::isfinite(extreme_output.data()[0]) &&
        std::isfinite(extreme_output.data()[1]),
        "Sigmoid numerical stability"
    );

    tests.summary();

    return tests.passed();
}
