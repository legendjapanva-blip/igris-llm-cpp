#include "training/training_schedule.hpp"

#include "training/dataloader.hpp"
#include "training/sgd.hpp"
#include "training/trainer.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace igris::training {

namespace {

void write_checked(
    std::ostream& output,
    const std::string& text
) {
    output << text;

    if (!output) {
        throw std::runtime_error(
            "Failed to write training report."
        );
    }
}

}

// --------------------------------------------------
// Schedule validation
// --------------------------------------------------

void validate_schedule_config(
    float initial_rate,
    const StepScheduleConfig& config
) {
    if (!std::isfinite(initial_rate) ||
        initial_rate <= 0.0f) {
        throw std::invalid_argument(
            "Initial learning rate must be finite and positive."
        );
    }

    if (config.step_size == 0) {
        throw std::invalid_argument(
            "Schedule step size must be positive."
        );
    }

    if (!std::isfinite(config.decay_factor) ||
        config.decay_factor <= 0.0f ||
        config.decay_factor > 1.0f) {
        throw std::invalid_argument(
            "Decay factor must be finite and in (0, 1]."
        );
    }

    if (!std::isfinite(config.minimum_rate) ||
        config.minimum_rate <= 0.0f ||
        config.minimum_rate > initial_rate) {
        throw std::invalid_argument(
            "Minimum rate must be positive and no greater "
            "than the initial rate."
        );
    }
}

// --------------------------------------------------
// Learning-rate calculation
// --------------------------------------------------

float learning_rate_for_epoch(
    float initial_rate,
    const StepScheduleConfig& config,
    std::size_t epoch_index
) {
    validate_schedule_config(
        initial_rate,
        config
    );

    const std::size_t decay_steps =
        epoch_index / config.step_size;

    const double multiplier = std::pow(
        static_cast<double>(config.decay_factor),
        static_cast<double>(decay_steps)
    );

    const double scheduled_rate =
        static_cast<double>(initial_rate) *
        multiplier;

    const double bounded_rate = std::max(
        scheduled_rate,
        static_cast<double>(config.minimum_rate)
    );

    return static_cast<float>(bounded_rate);
}

// --------------------------------------------------
// Loss statistics
// --------------------------------------------------

LossStatistics summarize_losses(
    const std::vector<double>& losses
) {
    if (losses.empty()) {
        throw std::invalid_argument(
            "Loss statistics require at least one value."
        );
    }

    LossStatistics result;

    result.minimum = losses.front();
    result.maximum = losses.front();

    // Welford's algorithm maintains the running mean
    // and the sum of squared deviations.
    double mean = 0.0;
    double m2 = 0.0;

    for (const double loss : losses) {

        if (!std::isfinite(loss)) {
            throw std::invalid_argument(
                "Loss statistics require finite values."
            );
        }

        ++result.count;

        result.minimum = std::min(
            result.minimum,
            loss
        );

        result.maximum = std::max(
            result.maximum,
            loss
        );

        const double delta =
            loss - mean;

        mean += delta /
            static_cast<double>(result.count);

        const double delta_after =
            loss - mean;

        m2 += delta * delta_after;

        if (!std::isfinite(mean) ||
            !std::isfinite(m2)) {
            throw std::overflow_error(
                "Loss statistics exceeded numeric range."
            );
        }
    }

    result.mean = mean;

    result.final_value =
        losses.back();

    if (result.count > 1) {

        const double variance =
            m2 /
            static_cast<double>(result.count - 1);

        // Protect against tiny negative rounding errors.
        result.standard_deviation = std::sqrt(
            std::max(0.0, variance)
        );
    }

    return result;
}

// --------------------------------------------------
// Scheduled training
// --------------------------------------------------

ScheduledTrainingReport train_scheduled(
    igris::model::Sequential& model,
    const Dataset& training_dataset,
    const Dataset& validation_dataset,
    const TrainingConfig& training_config,
    const StepScheduleConfig& schedule_config
) {
    validate_training_config(
        training_config
    );

    validate_schedule_config(
        training_config.learning_rate,
        schedule_config
    );

    if (training_dataset.empty()) {
        throw std::invalid_argument(
            "Training dataset cannot be empty."
        );
    }

    if (validation_dataset.empty()) {
        throw std::invalid_argument(
            "Validation dataset cannot be empty."
        );
    }

    DataLoader loader(
        training_dataset,
        training_config.batch_size,
        training_config.shuffle,
        training_config.seed
    );

    SGD optimizer(
        model.parameters(),
        training_config.learning_rate
    );

    Trainer trainer(
        model,
        optimizer
    );

    ScheduledTrainingReport report;

    report.best_validation_loss =
        std::numeric_limits<double>::infinity();

    ModelCheckpoint best_checkpoint;

    std::size_t epochs_without_improvement = 0;

    std::vector<double> training_losses;
    std::vector<double> validation_losses;

    for (std::size_t epoch_index = 0;
         epoch_index < training_config.epochs;
         ++epoch_index) {

        // Calculate the rate for this epoch.
        const float current_rate =
            learning_rate_for_epoch(
                training_config.learning_rate,
                schedule_config,
                epoch_index
            );

        // Apply the scheduled rate before training.
        optimizer.set_learning_rate(
            current_rate
        );

        // Run one epoch using the existing trainer.
        const std::vector<float> history =
            trainer.train(
                loader,
                1
            );

        const double training_loss =
            static_cast<double>(
                history.at(0)
            );

        if (!std::isfinite(training_loss)) {
            throw std::runtime_error(
                "Training produced a non-finite loss."
            );
        }

        // Evaluate without updating parameters.
        const ValidationMetrics validation =
            evaluate(
                model,
                validation_dataset
            );

        const double validation_loss =
            validation.mean_squared_error_sum;

        const bool improved =
            report.best_epoch == 0 ||
            validation_loss <
                report.best_validation_loss -
                training_config.early_stopping.min_delta;

        if (improved) {

            report.best_epoch =
                epoch_index + 1;

            report.best_validation_loss =
                validation_loss;

            best_checkpoint =
                capture_checkpoint(model);

            epochs_without_improvement = 0;

        } else {

            ++epochs_without_improvement;
        }

        ScheduledEpochReport epoch_report;

        epoch_report.metrics.epoch =
            epoch_index + 1;

        epoch_report.metrics.training_loss =
            training_loss;

        epoch_report.metrics.validation =
            validation;

        epoch_report.metrics.improved =
            improved;

        epoch_report.learning_rate =
            current_rate;

        report.epochs.push_back(
            epoch_report
        );

        training_losses.push_back(
            training_loss
        );

        validation_losses.push_back(
            validation_loss
        );

        // Early stopping.
        if (epochs_without_improvement >=
            training_config.early_stopping.patience) {

            report.stopped_early =
                epoch_index + 1 <
                training_config.epochs;

            break;
        }
    }

    // Restore the best accepted parameters.
    if (training_config.early_stopping.restore_best &&
        report.best_epoch != 0) {

        restore_checkpoint(
            model,
            best_checkpoint
        );
    }

    // Calculate statistics for completed epochs.
    report.training_statistics =
        summarize_losses(
            training_losses
        );

    report.validation_statistics =
        summarize_losses(
            validation_losses
        );

    return report;
}

// --------------------------------------------------
// Per-epoch CSV report
// --------------------------------------------------

void write_scheduled_report(
    std::ostream& output,
    const ScheduledTrainingReport& report
) {
    std::ostringstream buffer;

    buffer.imbue(
        std::locale::classic()
    );

    buffer << std::setprecision(
        std::numeric_limits<double>::max_digits10
    );

    buffer
        << "epoch,"
        << "learning_rate,"
        << "training_loss,"
        << "validation_sse,"
        << "validation_mae,"
        << "validation_samples,"
        << "improved\n";

    for (const ScheduledEpochReport& epoch :
         report.epochs) {

        buffer
            << epoch.metrics.epoch << ','
            << epoch.learning_rate << ','
            << epoch.metrics.training_loss << ','
            << epoch.metrics.validation
                   .mean_squared_error_sum << ','
            << epoch.metrics.validation
                   .mean_absolute_error << ','
            << epoch.metrics.validation
                   .sample_count << ','
            << (epoch.metrics.improved ? 1 : 0)
            << '\n';
    }

    if (!buffer) {
        throw std::runtime_error(
            "Failed to format scheduled training report."
        );
    }

    write_checked(
        output,
        buffer.str()
    );
}

// --------------------------------------------------
// Training summary
// --------------------------------------------------

void write_training_summary(
    std::ostream& output,
    const ScheduledTrainingReport& report
) {
    std::ostringstream buffer;

    buffer.imbue(
        std::locale::classic()
    );

    buffer << std::setprecision(
        std::numeric_limits<double>::max_digits10
    );

    buffer
        << "IGRIS-N1 Training Summary\n"
        << "=========================\n";

    buffer
        << "Completed epochs: "
        << report.epochs.size()
        << '\n';

    buffer
        << "Best epoch: "
        << report.best_epoch
        << '\n';

    buffer
        << "Best validation loss: "
        << report.best_validation_loss
        << '\n';

    buffer
        << "Stopped early: "
        << (report.stopped_early ? "yes" : "no")
        << '\n';

    buffer
        << "\nTraining loss statistics\n";

    buffer
        << "Minimum: "
        << report.training_statistics.minimum
        << '\n';

    buffer
        << "Maximum: "
        << report.training_statistics.maximum
        << '\n';

    buffer
        << "Mean: "
        << report.training_statistics.mean
        << '\n';

    buffer
        << "Standard deviation: "
        << report.training_statistics.standard_deviation
        << '\n';

    buffer
        << "Final value: "
        << report.training_statistics.final_value
        << '\n';

    buffer
        << "\nValidation loss statistics\n";

    buffer
        << "Minimum: "
        << report.validation_statistics.minimum
        << '\n';

    buffer
        << "Maximum: "
        << report.validation_statistics.maximum
        << '\n';

    buffer
        << "Mean: "
        << report.validation_statistics.mean
        << '\n';

    buffer
        << "Standard deviation: "
        << report.validation_statistics.standard_deviation
        << '\n';

    buffer
        << "Final value: "
        << report.validation_statistics.final_value
        << '\n';

    if (!buffer) {
        throw std::runtime_error(
            "Failed to format training summary."
        );
    }

    write_checked(
        output,
        buffer.str()
    );
}

}