
#include "engine/autograd/value.hpp"
#include "test_utils.hpp"

#include <stdexcept>

using igris::engine::Value;

bool run_value_tests() {
    TestSuite tests;

    std::cout << "\n===== SCALAR AUTOGRAD TESTS =====\n";

    Value x(3.0f);
    Value y = x * x;

    y.backward();

    tests.check(y.data() == 9.0f, "Autograd multiplication");
    tests.check(x.grad() == 6.0f, "Autograd multiplication gradient");

    Value value_a(4.0f);
    Value value_b(5.0f);

    Value value_c = value_a + value_b;
    value_c.backward();

    tests.check(
        value_a.grad() == 1.0f &&
        value_b.grad() == 1.0f,
        "Autograd addition gradients"
    );

    Value value_p(10.0f);
    Value value_q(4.0f);

    Value value_r = value_p - value_q;
    value_r.backward();

    tests.check(
        value_p.grad() == 1.0f &&
        value_q.grad() == -1.0f,
        "Autograd subtraction gradients"
    );

    Value shared_value(3.0f);

    Value shared_result =
        shared_value * shared_value + shared_value;

    shared_result.backward();

    tests.check(
        shared_value.grad() == 7.0f,
        "Autograd shared gradient accumulation"
    );

    // Division

    Value div_a(12.0f);
    Value div_b(3.0f);

    Value div_result = div_a / div_b;
    div_result.backward();

    tests.check(
        div_result.data() == 4.0f,
        "Autograd division forward"
    );

    tests.check(
        div_a.grad() == 1.0f / 3.0f,
        "Autograd division numerator gradient"
    );

    tests.check(
        div_b.grad() == -12.0f / 9.0f,
        "Autograd division denominator gradient"
    );

    // Power

    Value power_input(3.0f);
    Value power_result = power_input.pow(2.0f);

    power_result.backward();

    tests.check(
        power_result.data() == 9.0f,
        "Autograd power forward"
    );

    tests.check(
        power_input.grad() == 6.0f,
        "Autograd power gradient"
    );

    // ReLU

    Value relu_positive(5.0f);
    Value relu_result = relu_positive.relu();

    relu_result.backward();

    tests.check(
        relu_result.data() == 5.0f &&
        relu_positive.grad() == 1.0f,
        "ReLU positive gradient"
    );

    Value relu_negative(-5.0f);
    Value relu_negative_result = relu_negative.relu();

    relu_negative_result.backward();

    tests.check(
        relu_negative_result.data() == 0.0f &&
        relu_negative.grad() == 0.0f,
        "ReLU negative gradient"
    );

    tests.check_throws<std::domain_error>(
        [] {
            Value numerator(5.0f);
            Value denominator(0.0f);
            Value invalid = numerator / denominator;
        },
        "Reject division by zero"
    );

    tests.summary();
    return tests.passed();
}
