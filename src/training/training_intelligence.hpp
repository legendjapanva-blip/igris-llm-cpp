#pragma once

#include "model/sequential.hpp"
#include "training/dataset.hpp"
#include "training/dataloader.hpp"
#include "training/trainer.hpp"

#include <cstddef>
#include <iosfwd>
#include <vector>

namespace igris::training {

// Metrics averaged over samples.
//
// mean_squared_error_sum is the average SSE per sample.
// mean_absolute_error is the average absolute error
// across all output elements.
struct ValidationMetrics {
    std::size_t sample_count = 0;
    std::size_t element_count = 0;

    double mean_squared_error_sum = 0.0;
    double mean_absolute_error = 0.0;
};

// Stores parameter tensors in Sequential registration order.
struct ModelCheckpoint {
    std::vector<igris::engine::Tensor> parameters;
};

// Capture the current model parameters.
ModelCheckpoint capture_checkpoint(
    igris::model::Sequential& model
);

// Restore parameters into an existing model.
void restore_checkpoint(
    igris::model::Sequential& model,
    const ModelCheckpoint& checkpoint
);

// Write a checkpoint to an output stream.
void save_checkpoint(
    std::ostream& output,
    const ModelCheckpoint& checkpoint
);

// Read a checkpoint and validate it against the model.
//
// This function does not change model parameters.
ModelCheckpoint load_checkpoint(
    std::istream& input,
    igris::model::Sequential& model
);

// Evaluate the model without backpropagation
// or optimizer updates.
ValidationMetrics evaluate(
    const igris::model::Sequential& model,
    const Dataset& dataset
);

struct EarlyStoppingConfig {
    std::size_t patience = 5;

    double min_delta = 0.0;

    bool restore_best = true;
};

struct TrainingIntelligenceConfig {
    std::size_t epochs = 100;

    EarlyStoppingConfig early_stopping;
};

struct EpochReport {
    std::size_t epoch = 0;

    double training_loss = 0.0;

    ValidationMetrics validation;

    bool improved = false;
};

struct TrainingReport {
    std::vector<EpochReport> epochs;

    std::size_t best_epoch = 0;

    double best_validation_loss = 0.0;

    bool stopped_early = false;
};

// Train using the existing Trainer.
//
// The trainer must reference the supplied model.
TrainingReport train_with_validation(
    Trainer& trainer,
    igris::model::Sequential& model,
    DataLoader& training_loader,
    const Dataset& validation_dataset,
    const TrainingIntelligenceConfig& config
);

// Export epoch statistics as CSV.
void write_training_report(
    std::ostream& output,
    const TrainingReport& report
);

}