
#include "engine/autograd/variable.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <iostream>

using igris::engine::Tensor;
using igris::engine::Variable;

bool run_softmax_tests() {
    TestSuite tests;

    std::cout << "\n===== SOFTMAX TESTS =====\n";

    Tensor input_data({3});

    input_data[0] = 2.0f;
    input_data[1] = 1.0f;
    input_data[2] = 0.1f;

    Variable input(input_data);
    Variable output = input.softmax();

    const float probability_sum =
        output.data().sum();

    tests.check(
        std::fabs(probability_sum - 1.0f) < 0.001f,
        "Softmax probabilities sum to one"
    );

    tests.check(
        output.data()[0] > output.data()[1] &&
        output.data()[1] > output.data()[2],
        "Softmax preserves score ordering"
    );

    bool valid_range = true;

    for (std::size_t i = 0; i < output.data().size(); ++i) {
        if (output.data()[i] < 0.0f ||
            output.data()[i] > 1.0f) {
            valid_range = false;
        }
    }

    tests.check(valid_range, "Softmax probability range");

    // Test backward propagation with a weighted loss.
    Tensor gradient_weights({3});

    gradient_weights[0] = 1.0f;
    gradient_weights[1] = 0.0f;
    gradient_weights[2] = 0.0f;

    Variable weights(gradient_weights);

    Variable weighted_output = output * weights;
    Variable loss = weighted_output.sum();

    loss.backward();

    const float p0 = output.data()[0];
    const float p1 = output.data()[1];

   tests.check(
    std::fabs(input.grad()[0] -
        p0 * (1.0f - p0)) < 0.001f &&

    std::fabs(input.grad()[1] +
        p0 * p1) < 0.001f &&

    std::fabs(input.grad()[2] +
        p0 * output.data()[2]) < 0.001f,

    "Softmax backward gradient"
);  

    // Numerical stability
    Tensor extreme_data({3});

    extreme_data[0] = 1000.0f;
    extreme_data[1] = 1001.0f;
    extreme_data[2] = 999.0f;

    Variable extreme_input(extreme_data);
    Variable extreme_output = extreme_input.softmax();

    tests.check(
        std::isfinite(extreme_output.data()[0]) &&
        std::fabs(extreme_output.data().sum() - 1.0f) < 0.001f,
        "Softmax numerical stability"
    );

    tests.summary();

    return tests.passed();
}
