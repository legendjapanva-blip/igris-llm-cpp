#include "test_utils.hpp"

#include "training/dataset.hpp"
#include "training/dataloader.hpp"

#include <stdexcept>
#include <vector>

using namespace igris::engine;
using namespace igris::training;

bool run_dataloader_tests() {
    TestSuite suite;

    Dataset dataset;

    for (int i = 0; i < 10; ++i) {
        Tensor input({1, 1}, static_cast<float>(i));
        Tensor target({1, 1}, static_cast<float>(i * 2));

        dataset.add(input, target);
    }

    suite.check(
        dataset.size() == 10,
        "Dataset stores ten samples"
    );

    suite.check(
        !dataset.empty(),
        "Dataset reports non-empty"
    );

    DataLoader loader(dataset, 3, false);

    suite.check(
        loader.batch_count() == 4,
        "DataLoader calculates batch count"
    );

    std::size_t total_samples = 0;
    std::vector<float> received;

    while (loader.has_next()) {
        auto batch = loader.next();

        total_samples += batch.size();

        for (const TrainingSample* sample : batch) {
            received.push_back(sample->input.data()[0]);
        }
    }

    suite.check(
        total_samples == 10,
        "DataLoader processes every sample"
    );

    suite.check(
        received.size() == 10,
        "DataLoader returns all ten samples"
    );

    suite.check(
        received.front() == 0.0f &&
        received.back() == 9.0f,
        "Non-shuffled loader preserves sample order"
    );

    loader.reset();

    suite.check(
        loader.current_position() == 0,
        "DataLoader resets its position"
    );

    suite.check(
        loader.has_next(),
        "DataLoader can iterate again after reset"
    );

    suite.check_throws<std::invalid_argument>(
        [&] {
            DataLoader invalid(dataset, 0);
        },
        "DataLoader rejects zero batch size"
    );

    suite.check_throws<std::out_of_range>(
        [&] {
            dataset.at(100);
        },
        "Dataset rejects invalid indices"
    );

    suite.check_throws<std::out_of_range>(
        [&] {
            DataLoader exhausted(dataset, 20, false);
            while (exhausted.has_next()) {
                exhausted.next();
            }
            exhausted.next();
        },
        "DataLoader rejects reading beyond final batch"
    );

    suite.summary();

    return suite.passed();
}