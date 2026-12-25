#pragma once

#include "model/sequential.hpp"
#include "training/dataset.hpp"
#include "training/training_config.hpp"
#include "training/training_intelligence.hpp"

#include <cstddef>
#include <iosfwd>
#include <vector>

namespace igris::training {

// Step learning-rate schedule.
//
// The learning rate is multiplied by decay_factor
// every step_size epochs.
//
// minimum_rate prevents the rate from becoming
// arbitrarily small.
struct StepScheduleConfig {
    std::size_t step_size = 10;

    float decay_factor = 0.5f;

    float minimum_rate = 0.000001f;
};

// Validate scheduler settings.
void validate_schedule_config(
    float initial_rate,
    const StepScheduleConfig& config
);

// Calculate the learning rate for a zero-based epoch.
//
// Epoch index 0 uses the initial learning rate.
float learning_rate_for_epoch(
    float initial_rate,
    const StepScheduleConfig& config,
    std::size_t epoch_index
);

// Statistics calculated from a sequence of losses.
struct LossStatistics {
    std::size_t count = 0;

    double minimum = 0.0;
    double maximum = 0.0;

    double mean = 0.0;

    // Sample standard deviation.
    // Zero when there are fewer than two values.
    double standard_deviation = 0.0;

    double final_value = 0.0;
};

// Calculate statistics using Welford's algorithm.
LossStatistics summarize_losses(
    const std::vector<double>& losses
);

// Information recorded for one epoch.
struct ScheduledEpochReport {
    EpochReport metrics;

    float learning_rate = 0.0f;
};

// Complete scheduled training result.
struct ScheduledTrainingReport {
    std::vector<ScheduledEpochReport> epochs;

    std::size_t best_epoch = 0;

    double best_validation_loss = 0.0;

    bool stopped_early = false;

    LossStatistics training_statistics;

    LossStatistics validation_statistics;
};

// Train using SGD and a step learning-rate schedule.
ScheduledTrainingReport train_scheduled(
    igris::model::Sequential& model,
    const Dataset& training_dataset,
    const Dataset& validation_dataset,
    const TrainingConfig& training_config,
    const StepScheduleConfig& schedule_config
);

// Write per-epoch metrics as CSV.
void write_scheduled_report(
    std::ostream& output,
    const ScheduledTrainingReport& report
);

// Write aggregate training statistics.
void write_training_summary(
    std::ostream& output,
    const ScheduledTrainingReport& report
);

}