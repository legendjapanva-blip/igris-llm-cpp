#include "test_utils.hpp"

#include "training/sgd.hpp"

#include <cmath>
#include <limits>
#include <vector>
#include <stdexcept>

using namespace igris::engine;
using namespace igris::training;

bool run_sgd_tests() {

    TestSuite suite;

    // Test 1: Basic parameter update
    Tensor initial({1}, 2.0f);

    Variable parameter(initial);

    Variable loss = (parameter * parameter).sum();

    loss.backward();

    std::vector<Variable*> parameters = {
        &parameter
    };

    SGD optimizer(parameters, 0.1f);

    optimizer.step();

    suite.check(
        std::fabs(parameter.data()[0] - 1.6f) < 0.001f,
        "SGD updates parameter correctly"
    );

    // Test 2: Parameter count
    suite.check(
        optimizer.parameter_count() == 1,
        "SGD parameter count"
    );

    // Test 3: Learning rate getter
    suite.check(
        std::fabs(optimizer.learning_rate() - 0.1f) < 0.001f,
        "SGD learning rate getter"
    );

    // Test 4: Learning rate setter
    optimizer.set_learning_rate(0.01f);

    suite.check(
        std::fabs(optimizer.learning_rate() - 0.01f) < 0.001f,
        "SGD learning rate setter"
    );

    // Test 5: Reject zero learning rate
    suite.check_throws<std::invalid_argument>(
        [] {
            SGD invalid({}, 0.0f);
        },
        "SGD rejects invalid learning rate"
    );

    // Test 6: Reject empty parameter list
    suite.check_throws<std::invalid_argument>(
        [] {
            SGD invalid({}, 0.1f);
        },
        "SGD rejects empty parameter list"
    );

    // Test 7: Reject non-finite learning rate
    suite.check_throws<std::invalid_argument>(
        [] {
            SGD invalid(
                {},
                std::numeric_limits<float>::infinity()
            );
        },
        "SGD rejects infinite learning rate"
    );

    // Test 8: Reject null parameter
    suite.check_throws<std::invalid_argument>(
        [] {
            std::vector<Variable*> invalid_parameters = {
                nullptr
            };

            SGD invalid(invalid_parameters, 0.1f);
        },
        "SGD rejects null parameters"
    );

    suite.summary();

    return suite.passed();
}