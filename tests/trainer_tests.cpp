#include "test_utils.hpp"

#include "model/sequential.hpp"
#include "training/sgd.hpp"
#include "training/trainer.hpp"
#include "training/loss.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

using namespace igris::engine;
using namespace igris::model;
using namespace igris::training;

bool run_trainer_tests() {

    TestSuite suite;

    // Create a small neural network.
    Sequential model;

    model.add_linear(1, 1, 42);

    // Create optimizer.
    SGD optimizer(model.parameters(), 0.05f);

    // Create trainer.
    Trainer trainer(model, optimizer);

    // Training sample:
    // Input:  1
    // Target: 2
    Tensor input({1, 1}, 1.0f);
    Tensor target({1, 1}, 2.0f);

    // Train for 100 epochs.
    std::vector<float> history =
        trainer.train(input, target, 100);

    // Test 1: Training history length.
    suite.check(
        history.size() == 100,
        "Training records every epoch"
    );

    // Test 2: Initial loss is finite.
    suite.check(
        std::isfinite(history.front()),
        "Initial training loss is finite"
    );

    // Test 3: Final loss is finite.
    suite.check(
        std::isfinite(history.back()),
        "Final training loss is finite"
    );

    // Test 4: Loss decreases.
    suite.check(
        history.back() < history.front(),
        "Training reduces loss"
    );

    // Test 5: Training rejects zero epochs.
    suite.check_throws<std::invalid_argument>(
        [&] {
            trainer.train(input, target, 0);
        },
        "Trainer rejects zero epochs"
    );

    // Test 6: Loss function rejects mismatched shapes.
    suite.check_throws<std::invalid_argument>(
        [&] {
            Variable a(Tensor({1, 2}, 1.0f));
            Variable b(Tensor({1, 3}, 1.0f));

            squared_error_loss(a, b);
        },
        "Loss rejects mismatched tensor shapes"
    );

    // Test 7: One additional training step works.
    float next_loss = trainer.train_step(input, target);

    suite.check(
        std::isfinite(next_loss),
        "Single training step produces finite loss"
    );

    suite.summary();

    return suite.passed();
}