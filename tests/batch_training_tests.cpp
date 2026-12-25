
#include "test_utils.hpp"

#include "model/sequential.hpp"
#include "training/dataset.hpp"
#include "training/dataloader.hpp"
#include "training/sgd.hpp"
#include "training/trainer.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

using namespace igris::engine;
using namespace igris::model;
using namespace igris::training;

bool run_batch_training_tests() {
    TestSuite suite;

    // Create a simple neural network.
    Sequential model;
    model.add_linear(1, 1, 42);

    SGD optimizer(model.parameters(), 0.01f);

    Trainer trainer(model, optimizer);

    // Create a dataset.
    Dataset dataset;

    for (int i = 1; i <= 4; ++i) {
        Tensor input({1, 1}, static_cast<float>(i));
        Tensor target({1, 1}, static_cast<float>(i * 2));

        dataset.add(input, target);
    }

    // Two samples per batch.
    DataLoader loader(dataset, 2, false);

    suite.check(
        loader.batch_count() == 2,
        "Batch training uses two batches per epoch"
    );

    // Train for 200 epochs.
    std::vector<float> history =
        trainer.train(loader, 200);

    suite.check(
        history.size() == 200,
        "Batch trainer records every epoch"
    );

    suite.check(
        std::isfinite(history.front()),
        "Initial batch loss is finite"
    );

    suite.check(
        std::isfinite(history.back()),
        "Final batch loss is finite"
    );

    suite.check(
        history.back() < history.front(),
        "Batch training reduces loss"
    );

    // Empty batch rejection.
    suite.check_throws<std::invalid_argument>(
        [&] {
            std::vector<const TrainingSample*> empty_batch;
            trainer.train_batch(empty_batch);
        },
        "Trainer rejects empty batches"
    );

    // Null sample rejection.
    suite.check_throws<std::invalid_argument>(
        [&] {
            std::vector<const TrainingSample*> invalid_batch = {
                nullptr
            };

            trainer.train_batch(invalid_batch);
        },
        "Trainer rejects null samples"
    );

    // Zero epoch rejection.
    suite.check_throws<std::invalid_argument>(
        [&] {
            trainer.train(loader, 0);
        },
        "Batch trainer rejects zero epochs"
    );

    suite.summary();

    return suite.passed();
}
