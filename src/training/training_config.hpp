#pragma once

#include "model/sequential.hpp"
#include "training/dataset.hpp"
#include "training/training_intelligence.hpp"

#include <cstddef>
#include <iosfwd>

namespace igris::training {

struct TrainingConfig {
    std::size_t epochs = 100;
    std::size_t batch_size = 16;

    float learning_rate = 0.01f;

    bool shuffle = true;
    unsigned int seed = 42;

    EarlyStoppingConfig early_stopping;
};

// Reject invalid hyperparameters.
void validate_training_config(
    const TrainingConfig& config
);

// Save configuration in a versioned text format.
void save_training_config(
    std::ostream& output,
    const TrainingConfig& config
);

// Read and validate a configuration.
TrainingConfig load_training_config(
    std::istream& input
);

// Construct the optimizer, trainer and loader using
// the supplied configuration.
TrainingReport train_configured(
    igris::model::Sequential& model,
    const Dataset& training_dataset,
    const Dataset& validation_dataset,
    const TrainingConfig& config
);

}