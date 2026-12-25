#include "test_utils.hpp"

#include "engine/tensor/tensor.hpp"
#include "engine/autograd/variable.hpp"
#include "engine/autograd/gradient_check.hpp"

#include "model/layers/linear.hpp"
#include "training/sgd.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

using igris::engine::Tensor;
using igris::engine::Variable;
using igris::engine::GradientCheckOptions;
using igris::engine::GradientCheckResult;
using igris::engine::check_gradient;

using igris::model::Linear;
using igris::training::SGD;

bool run_numerical_tests() {
    TestSuite suite;

    std::cout
        << "\n===== NUMERICAL IMPROVEMENT TESTS =====\n";

    // --------------------------------------------------
    // Test 1: Accurate tensor summation
    // --------------------------------------------------

    Tensor cancellation({3});

    cancellation[0] = 100000000.0f;
    cancellation[1] = 1.0f;
    cancellation[2] = -100000000.0f;

    suite.check(
        cancellation.sum() == 1.0f,
        "Double accumulation preserves small terms"
    );

    // --------------------------------------------------
    // Test 2: Mean avoids intermediate float overflow
    // --------------------------------------------------

    const float maximum =
        std::numeric_limits<float>::max();

    Tensor large_values({2}, maximum);

    suite.check(
        std::isfinite(large_values.mean()) &&
        large_values.mean() == maximum,
        "Mean remains finite for large values"
    );

    // --------------------------------------------------
    // Test 3: Accurate matrix multiplication
    // --------------------------------------------------

    Tensor matrix_a({1, 3});

    matrix_a[0] = 100000000.0f;
    matrix_a[1] = 1.0f;
    matrix_a[2] = -100000000.0f;

    Tensor matrix_b({3, 1}, 1.0f);

    const Tensor product =
        matrix_a.matmul(matrix_b);

    suite.check(
        product[0] == 1.0f,
        "Matrix multiplication uses precise accumulation"
    );

    // --------------------------------------------------
    // Test 4: Gradient checking for multiplication
    // --------------------------------------------------

    Tensor input({1, 3});

    input[0] = 0.5f;
    input[1] = -0.75f;
    input[2] = 1.25f;

    const GradientCheckResult square_result =
        check_gradient(
            input,
            [](const Variable& x) {
                return (x * x).sum();
            }
        );

    suite.check(
        square_result.passed &&
        square_result.checked_elements == 3 &&
        square_result.failed_elements == 0,
        "Square gradients match numerical derivatives"
    );

    // --------------------------------------------------
    // Test 5: Gradient checking for sigmoid
    // --------------------------------------------------

    const GradientCheckResult sigmoid_result =
        check_gradient(
            input,
            [](const Variable& x) {
                return x.sigmoid().sum();
            }
        );

    suite.check(
        sigmoid_result.passed,
        "Sigmoid gradients pass numerical checking"
    );

    // --------------------------------------------------
    // Test 6: Gradient checking for ReLU
    // --------------------------------------------------

    const GradientCheckResult relu_result =
        check_gradient(
            input,
            [](const Variable& x) {
                return x.relu().sum();
            }
        );

    suite.check(
        relu_result.passed,
        "ReLU gradients pass numerical checking"
    );

    // --------------------------------------------------
    // Test 7: Softmax gradient checking
    // --------------------------------------------------

    Tensor weights_data({1, 3});

    weights_data[0] = 1.0f;
    weights_data[1] = -0.5f;
    weights_data[2] = 0.25f;

    const GradientCheckResult softmax_result =
        check_gradient(
            input,
            [weights_data](const Variable& x) {

                Variable weights(weights_data);

                return (
                    x.softmax() * weights
                ).sum();
            }
        );

    suite.check(
        softmax_result.passed,
        "Softmax gradients pass numerical checking"
    );

    // --------------------------------------------------
    // Test 8: Matrix multiplication gradients
    // --------------------------------------------------

    Tensor fixed_matrix({3, 2});

    fixed_matrix[0] = 0.5f;
    fixed_matrix[1] = -0.25f;
    fixed_matrix[2] = 1.0f;
    fixed_matrix[3] = 0.75f;
    fixed_matrix[4] = -0.5f;
    fixed_matrix[5] = 1.25f;

    const GradientCheckResult matmul_result =
        check_gradient(
            input,
            [fixed_matrix](const Variable& x) {

                Variable right(fixed_matrix);

                return matmul(x, right).sum();
            }
        );

    suite.check(
        matmul_result.passed,
        "Matrix multiplication gradients pass numerical checking"
    );

    // --------------------------------------------------
    // Test 9: Invalid gradient check settings
    // --------------------------------------------------

    GradientCheckOptions invalid_options;

    invalid_options.epsilon = 0.0f;

    suite.check_throws<std::invalid_argument>(
        [&] {
            check_gradient(
                input,
                [](const Variable& x) {
                    return (x * x).sum();
                },
                invalid_options
            );
        },
        "Gradient checker rejects zero epsilon"
    );

    suite.check_throws<std::invalid_argument>(
        [&] {
            check_gradient(
                input,
                [](const Variable& x) {
                    return x;
                }
            );
        },
        "Gradient checker rejects non-scalar output"
    );

    // --------------------------------------------------
    // Test 10: Xavier initialization bounds
    // --------------------------------------------------

    Linear layer(8, 4, 42);

    const double limit =
        std::sqrt(6.0 / 12.0);

    bool valid_weights = true;

    const Tensor& initialized =
        layer.weights().data();

    for (std::size_t i = 0;
         i < initialized.size();
         ++i) {

        if (!std::isfinite(initialized[i]) ||
            std::abs(
                static_cast<double>(initialized[i])
            ) > limit + 0.000001) {
            valid_weights = false;
            break;
        }
    }

    suite.check(
        valid_weights,
        "Xavier weights remain inside initialization bounds"
    );

    // --------------------------------------------------
    // Test 11: SGD rejects duplicate parameters
    // --------------------------------------------------

    Variable parameter(
        Tensor({1}, 1.0f)
    );

    suite.check_throws<std::invalid_argument>(
        [&] {
            std::vector<Variable*> duplicate = {
                &parameter,
                &parameter
            };

            SGD optimizer(
                duplicate,
                0.01f
            );
        },
        "SGD rejects duplicate parameters"
    );

    // --------------------------------------------------
    // Test 12: SGD rejects non-finite gradients
    // --------------------------------------------------

    Variable good_parameter(
        Tensor({1}, 2.0f)
    );

    Variable bad_parameter(
        Tensor({1}, maximum)
    );

    // The bad parameter produces an infinite gradient.
    Variable loss =
        good_parameter +
        bad_parameter * bad_parameter;

    loss.backward();

    SGD optimizer(
        {&good_parameter, &bad_parameter},
        0.01f
    );

    const float original_good =
        good_parameter.data()[0];

    const float original_bad =
        bad_parameter.data()[0];

    suite.check_throws<std::runtime_error>(
        [&] {
            optimizer.step();
        },
        "SGD rejects non-finite gradients"
    );

    suite.check(
        good_parameter.data()[0] == original_good &&
        bad_parameter.data()[0] == original_bad,
        "Rejected SGD update preserves all parameters"
    );

    // --------------------------------------------------
    // Test 13: Valid SGD update
    // --------------------------------------------------

    Variable valid_parameter(
        Tensor({1}, 2.0f)
    );

    Variable valid_loss =
        valid_parameter * valid_parameter;

    valid_loss.backward();

    SGD valid_optimizer(
        {&valid_parameter},
        0.1f
    );

    valid_optimizer.step();

    suite.check(
        std::abs(
            valid_parameter.data()[0] - 1.6f
        ) < 0.00001f,
        "SGD performs valid parameter updates"
    );

    suite.summary();

    return suite.passed();
}